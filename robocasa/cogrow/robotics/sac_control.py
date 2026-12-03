"""SAC-specific CoGrow controls with objective-consistent transition replay.

Native phase-entry replay is managed separately by the existing environment.
This module never resets a native environment or changes its task predicates.
"""
from copy import deepcopy
import hashlib
import json

import numpy as np
import torch
from stable_baselines3 import SAC

from .train import OnlineControl
from cogrow.robocasa.sac_policy import apply_exploration_controls


def objective_signature(curriculum,config,focus):
    """Exclude policy-only controls; include every variable used by the reward."""
    defaults = dict(gamma=.99,dense_reward_scale=1.,dense_metric_weight=0.,
                    distance_scale=.5,front_offset=.12,native_success_credit=False)
    objective = dict(task=curriculum['task'],leaves=deepcopy(curriculum['leaves']),
                     focus=focus,reward_config={key:config.get(key,value) for key,value in defaults.items()})
    serialized = json.dumps(objective,sort_keys=True,separators=(',',':'),allow_nan=False)
    return hashlib.sha256(serialized.encode()).hexdigest()


class ObjectiveAwareSAC(SAC):
    """Original SAC until an actual objective change invalidates its replay."""
    revision_warmup_transitions = 1024

    def reset_objective_replay(self):
        removed = self.replay_buffer.size()*self.n_envs
        self.replay_buffer.reset()
        self._cogrow_waiting_for_replay = True
        self._cogrow_replay_resets = getattr(self,'_cogrow_replay_resets',0)+1
        return int(removed)

    def train(self,gradient_steps,batch_size=64):
        if getattr(self,'_cogrow_waiting_for_replay',False):
            transitions = self.replay_buffer.size()*self.n_envs
            if transitions < self.revision_warmup_transitions:
                self.logger.record('train/objective_replay_warmup_transitions',transitions)
                return
            self._cogrow_waiting_for_replay = False
        return super().train(gradient_steps,batch_size)


class SACOnlineControl(OnlineControl):
    control_stride = 512

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._objective_signature = None
        self._std_counts = np.zeros(3,dtype=np.int64)
        self._std_sums = np.zeros((3,12),dtype=np.float64)
        self._std_minima = np.full((3,12),np.inf)
        self._std_maxima = np.full((3,12),-np.inf)

    def _control_stride(self):
        return self.control_stride

    def _on_rollout_start(self):
        if self.model.num_timesteps % self.control_stride == 0:
            super()._on_rollout_start()

    def _saved_model_class(self):
        return SAC

    def _on_learner_context_changed(self,reason):
        signature = objective_signature(self.curriculum,self.config,self.focus_queue[self.focus_index])
        if self._objective_signature is not None and signature != self._objective_signature:
            removed = self.model.reset_objective_replay()
            self.emit('sac_objective_replay_reset',reason=reason,revision=self.curriculum['revision'],
                focus=self.focus_queue[self.focus_index],discarded_transitions=removed,
                objective_signature=signature,warmup_transitions=self.model.revision_warmup_transitions,
                reset_scope='SAC transition replay only; native entry banks are managed separately')
        self._objective_signature = signature
        if reason in ('training_start','curriculum_change'):
            self._std_counts.fill(0)
            self._std_sums.fill(0)
            self._std_minima.fill(np.inf)
            self._std_maxima.fill(-np.inf)

    @torch.no_grad()
    def _observe_learner_step(self):
        # OffPolicyAlgorithm calls the callback before _store_transition, so
        # _last_obs still denotes the state that generated the executed action.
        previous_frame = self.model.num_timesteps-self.training_env.num_envs
        if previous_frame < self.model.learning_starts:
            return  # Initial uniformly random actions have no learned Gaussian.
        observation,_ = self.model.policy.obs_to_tensor(self.model._last_obs)
        _,log_std,_ = self.model.actor.get_action_dist_params(observation)
        stds = log_std.exp().cpu().numpy()
        phases = observation['phase_id'].reshape(-1).cpu().numpy().astype(int)
        for index,(phase,std) in enumerate(zip(phases,stds)):
            if phase != self.locals['infos'][index]['phase_id']:
                raise RuntimeError('SAC action-phase telemetry does not match the executed transition')
            self._std_counts[phase] += 1
            self._std_sums[phase] += std
            self._std_minima[phase] = np.minimum(self._std_minima[phase],std)
            self._std_maxima[phase] = np.maximum(self._std_maxima[phase],std)

    def _add_learner_evidence(self,evidence):
        scales = []
        for index,leaf in enumerate(self.curriculum['leaves']):
            count = int(self._std_counts[index])
            scales.append(dict(name=leaf['name'],policy_action_count=count,
                mean=None if not count else (self._std_sums[index]/count).tolist(),
                minimum=None if not count else self._std_minima[index].tolist(),
                maximum=None if not count else self._std_maxima[index].tolist()))
        temperature = float(self.model.log_ent_coef.detach().exp().cpu())
        evidence['learner_evidence'] = dict(
            learner='shared_trunk_SAC_v1',control_stride=self.control_stride,
            parameter_count_including_targets=sum(p.numel() for p in self.model.policy.parameters()),
            gradient_updates=int(self.model._n_updates),learning_starts=self.model.learning_starts,
            target_entropy=float(self.model.target_entropy),learned_entropy_temperature=temperature,
            replay_valid_transitions=int(self.model.replay_buffer.size()*self.model.n_envs),
            replay_objective_resets=int(getattr(self.model,'_cogrow_replay_resets',0)),
            objective_signature=self._objective_signature,
            replay_warmup_pending=bool(getattr(self.model,'_cogrow_waiting_for_replay',False)),
            revision_warmup_transitions=self.model.revision_warmup_transitions,
            phase_latent_std_statistics=scales,
            scale_definition='Pre-tanh Gaussian std on actual policy-driven training actions since this revision. Uniform initial exploration is excluded. These are state-dependent latent scales, not physical action standard deviations. No extra actions, environments or random draws are used.')

    def _apply_learner_update(self,curriculum,sources,changes):
        self.planner.validate_controls(changes,replay_supported=self.config['frontier_replay_supported'])
        self.model.policy.remap_heads(sources)
        self.config.update(changes)
        self.model.gamma = self.config['gamma']
        lr = self.config['learning_rate']
        self.model.learning_rate = lr
        self.model.lr_schedule = lambda _:lr
        for optimizer in (self.model.actor.optimizer,self.model.critic.optimizer,self.model.ent_coef_optimizer):
            for group in optimizer.param_groups:
                group['lr'] = lr
        self.model.target_entropy = float(self.config['sac_target_entropy'])
        apply_exploration_controls(self.model.policy,curriculum,changes)
        if 'phase_action_stds' in self.config:
            names = {leaf['name'] for leaf in curriculum['leaves']}
            self.config['phase_action_stds'] = {name:value for name,value in self.config['phase_action_stds'].items()
                                               if name in names}
