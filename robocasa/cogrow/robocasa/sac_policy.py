"""Shared-trunk SAC policy for CoGrow's existing phase IDs.

Construct the exact baseline first, then copy only the small actor/critic output
layers. No task priors, simulator, replay logic or online-controller integration.
"""
from copy import deepcopy
import math

import torch
from torch import nn
from stable_baselines3.sac.policies import MultiInputPolicy

def phases(observation, capacity):
    phase = observation['phase_id'].reshape(-1)
    index = phase.long()
    if not torch.equal(phase, index.to(phase.dtype)) or torch.any((index < 0) | (index >= capacity)):
        raise ValueError('Phase IDs must be integral indices within head capacity')
    return index


class PhaseLinear(nn.Module):
    def __init__(self, original, capacity):
        super().__init__()
        if not isinstance(original, nn.Linear):
            raise TypeError('Expected an ordinary SAC output layer')
        self.heads = nn.ModuleList([original, *(deepcopy(original) for _ in range(capacity-1))])
        self.phase = None

    def forward(self, value):
        if self.phase is None or len(self.phase) != len(value):
            raise RuntimeError('Routing must be set for the current observation batch')
        active = torch.unique(self.phase).tolist()
        if len(active) == 1:
            return self.heads[active[0]](value)
        result = None
        for index in active:
            rows = torch.where(self.phase == index)[0]
            selected = self.heads[index](value.index_select(0,rows))
            if result is None:
                result = selected.new_zeros((len(value), selected.shape[-1]))
            result = result.index_copy(0,rows,selected)
        return result


class SharedActor(nn.Module):
    def __init__(self, original, capacity):
        super().__init__()
        if original.use_sde or original.optimizer.state:
            raise ValueError('Only a fresh ordinary SAC actor is supported')
        optimizer = original.optimizer
        del original.optimizer
        original.mu = PhaseLinear(original.mu, capacity)
        original.log_std = PhaseLinear(original.log_std, capacity)
        self.native = original
        self.capacity = capacity
        self.optimizer = type(optimizer)(self.parameters(), **deepcopy(optimizer.defaults))

    @property
    def head_layers(self):
        return [self.native.mu, self.native.log_std]

    def get_action_dist_params(self, observation):
        index = phases(observation,self.capacity)
        for layer in self.head_layers:
            layer.phase = index
        return self.native.get_action_dist_params(observation)

    def forward(self, observation, deterministic=False):
        mean, std, extra = self.get_action_dist_params(observation)
        return self.native.action_dist.actions_from_params(mean,std,deterministic=deterministic,**extra)

    def action_log_prob(self, observation):
        mean, std, extra = self.get_action_dist_params(observation)
        return self.native.action_dist.log_prob_from_params(mean,std,**extra)

    def set_training_mode(self, mode):
        self.train(mode)


class SharedCritic(nn.Module):
    def __init__(self, original, capacity):
        super().__init__()
        if original.share_features_extractor:
            raise ValueError('The original baseline uses separate actor/critic feature extractors')
        optimizer = getattr(original,'optimizer',None)
        if optimizer is not None:
            if optimizer.state:
                raise ValueError('Only fresh critics are supported at construction')
            del original.optimizer
        for network in original.q_networks:
            network[-1] = PhaseLinear(network[-1],capacity)
        self.native = original
        self.capacity = capacity
        if optimizer is not None:
            self.optimizer = type(optimizer)(self.parameters(), **deepcopy(optimizer.defaults))

    @property
    def head_layers(self):
        return [network[-1] for network in self.native.q_networks]

    def _route(self,observation):
        index = phases(observation,self.capacity)
        for layer in self.head_layers:
            layer.phase = index

    def forward(self,observation,actions):
        self._route(observation)
        return self.native(observation,actions)

    def q1_forward(self,observation,actions):
        self._route(observation)
        return self.native.q1_forward(observation,actions)

    def set_training_mode(self,mode):
        self.train(mode)


class SharedRoutedSACPolicy(MultiInputPolicy):
    capacity = 3

    def _build(self,lr_schedule):
        super()._build(lr_schedule)
        self.actor = SharedActor(self.actor,self.capacity)
        self.critic = SharedCritic(self.critic,self.capacity)
        self.critic_target = SharedCritic(self.critic_target,self.capacity)
        self.critic_target.set_training_mode(False)

    @torch.no_grad()
    def remap_heads(self,sources):
        if (not 1 <= len(sources) <= self.capacity
                or any(type(i) is not int or not 0 <= i < self.capacity for i in sources)):
            raise ValueError('Invalid head remapping')
        for module in (self.actor,self.critic,self.critic_target):
            optimizer = getattr(module,'optimizer',None)
            for layer in module.head_layers:
                states = [deepcopy(head.state_dict()) for head in layer.heads]
                moments = None if optimizer is None else [
                    {name:deepcopy(optimizer.state.get(parameter))
                     for name,parameter in head.named_parameters()} for head in layer.heads]
                for destination,source in enumerate(sources):
                    head = layer.heads[destination]
                    head.load_state_dict(states[source])
                    if optimizer is not None:
                        for name,parameter in head.named_parameters():
                            state = moments[source][name]
                            if state is None:
                                optimizer.state.pop(parameter,None)
                            else:
                                optimizer.state[parameter] = deepcopy(state)


@torch.no_grad()
def apply_exploration_controls(policy, curriculum, changes):
    """Reset selected pre-tanh Gaussian scales without scripting action means.

SAC scales depend on state. Zero the selected log-std output rows and set their
bias to log(std); SAC subsequently learns state dependence again. Clear only
the affected Adam moment rows, retaining scalar optimizer steps and the trunk.
"""
    from .informed_planner import ACTION_GROUPS
    from .adaptive_planner import validate_controls
    selected = {key:value for key,value in changes.items()
                if key == 'phase_action_stds' or key.startswith('std_')}
    validate_controls(selected)
    names = [leaf['name'] for leaf in curriculum['leaves']]
    if set(selected.get('phase_action_stds',{})) - set(names):
        raise ValueError('SAC exploration overrides must name active leaves')
    operations = []
    for group,(start,end) in ACTION_GROUPS.items():
        if 'std_'+group in selected:
            operations.extend((head,start,end,selected['std_'+group])
                              for head in range(policy.capacity))
    for name,groups in selected.get('phase_action_stds',{}).items():
        for group,value in groups.items():
            start,end = ACTION_GROUPS[group]
            operations.append((names.index(name),start,end,value))
    optimizer = policy.actor.optimizer
    for head,start,end,value in operations:
        output = policy.actor.native.log_std.heads[head]
        output.weight[start:end].zero_()
        output.bias[start:end].fill_(math.log(value))
        for parameter in (output.weight,output.bias):
            state = optimizer.state.get(parameter,{})
            for key in ('exp_avg','exp_avg_sq','max_exp_avg_sq'):
                if key in state:
                    state[key][start:end].zero_()
