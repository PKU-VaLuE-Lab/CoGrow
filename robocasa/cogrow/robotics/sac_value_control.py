"""Optional executed-action critic telemetry and explicit one-shot output resets."""
from collections import deque
import math

import numpy as np
import torch

from .sac_control import SACOnlineControl


@torch.no_grad()
def reset_critic_outputs(policy, indices):
    """Keep actors/trunks; reset selected twin-Q/target outputs and their Adam states."""
    if (not isinstance(indices, list) or not indices
            or any(type(index) is not int or not 0 <= index < policy.capacity for index in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('Select unique existing critic head indices')
    for module in (policy.critic, policy.critic_target):
        optimizer = getattr(module, 'optimizer', None)
        for layer in module.head_layers:
            for index in indices:
                for parameter in layer.heads[index].parameters():
                    parameter.zero_()
                    if optimizer is not None:
                        optimizer.state.pop(parameter, None)


def stationary_soft_return_reference(curriculum, config, focus, temperature, action_dimension):
    """Conservative reference with current temperature held fixed, not a Q clamp.

Within each phase, nonnegative potential shaping telescopes. At each possible
phase boundary, bound the positive residual by the exited phase's potential
mass. Focus completion terminates the episode; root permits every boundary.
Native reward occurs at most once. Count every possible bonus conservatively.
"""
    gamma = float(config['gamma'])
    if not 0 < gamma < 1 or not math.isfinite(temperature) or temperature < 0:
        raise ValueError('Reference requires a valid discount and temperature')
    leaves = curriculum['leaves']
    names = [leaf['name'] for leaf in leaves]
    terminal_phase = len(leaves)-1 if focus == 'root' else names.index(focus)
    masses = [sum(value for key, value in leaf['reward'].items()
                  if key not in ('native', 'phase_bonus')) for leaf in leaves]
    native = max(float(leaf['reward']['native']) for leaf in leaves)
    if config.get('native_success_credit', False):
        native = max(1., native)
    bonuses = sum(float(leaf['reward']['phase_bonus']) for leaf in leaves)
    boundaries = float(config.get('dense_reward_scale', 1.))*sum(masses[:terminal_phase])
    dense = float(config.get('dense_metric_weight', 0.))*max(masses)/(1.-gamma)
    entropy_upper = action_dimension*math.log(2.)
    entropy = temperature*entropy_upper/(1.-gamma)
    return dict(value=native+bonuses+boundaries+dense+entropy,
        native_term=native, all_phase_bonuses=bonuses,
        potential_boundary_terms=boundaries, dense_metric_terms=dense,
        soft_entropy_term=entropy, temperature=temperature, gamma=gamma,
        focus=focus, metric_range=[0., 1.], normalized_action_range=[-1., 1.],
        action_dimension=action_dimension,
        definition='Stationary upper reference holding the current temperature/objective fixed; not a bound imposed on transient learned predictions, a causal diagnosis, or an automatic reset rule.')


class SACValueOnlineControl(SACOnlineControl):
    value_window_transitions = 1024

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._value_samples = deque(maxlen=self.value_window_transitions)
        self._critic_reset_count = 0
        self._last_critic_reset = None

    def _on_learner_context_changed(self, reason):
        super()._on_learner_context_changed(reason)
        self._value_samples.clear()

    @torch.no_grad()
    def _observe_learner_step(self):
        super()._observe_learner_step()
        previous_frame = self.model.num_timesteps-self.training_env.num_envs
        if previous_frame < self.model.learning_starts:
            return
        observation, _ = self.model.policy.obs_to_tensor(self.model._last_obs)
        actions = torch.as_tensor(self.locals['buffer_actions'], device=self.model.device)
        if actions.shape != (self.training_env.num_envs, 12):
            raise ValueError('Expected executed normalized 12-dimensional SAC actions')
        if not torch.isfinite(actions).all() or torch.any(actions.abs() > 1.):
            raise ValueError('Executed SAC actions must be finite and normalized')
        qs = torch.cat(self.model.critic(observation, actions), dim=1)
        mean, log_std, _ = self.model.actor.get_action_dist_params(observation)
        distribution = self.model.actor.native.action_dist.proba_distribution(mean, log_std)
        log_prob = distribution.log_prob(actions)
        if not torch.isfinite(qs).all() or not torch.isfinite(log_prob).all():
            raise RuntimeError('Non-finite executed-action SAC value feedback')
        values, probabilities = qs.cpu().numpy(), log_prob.cpu().numpy()
        phases = observation['phase_id'].reshape(-1).cpu().numpy().astype(int)
        stds = log_std.exp().cpu().numpy()
        deterministic_actions = mean.tanh().cpu().numpy()
        executed_actions = actions.cpu().numpy()
        for index, phase in enumerate(phases):
            info = self.locals['infos'][index]
            self._value_samples.append(dict(frame=int(self.model.num_timesteps), phase=int(phase),
                q_min=float(values[index].min()), q_max=float(values[index].max()),
                twin_disagreement=float(abs(values[index, 0]-values[index, 1])),
                log_prob=float(probabilities[index]), latent_std=stds[index].tolist(),
                deterministic_action=deterministic_actions[index].tolist(),
                executed_action=executed_actions[index].tolist(),
                reward=float(self.locals['rewards'][index]),
                native_success=bool(info.get('native_success', info['is_success'])),
                episode_end=bool(self.locals['dones'][index])))

    def _add_learner_evidence(self, evidence):
        super()._add_learner_evidence(evidence)
        learner = evidence['learner_evidence']
        learner['learner'] = 'shared_trunk_SAC_value_feedback_v1'
        rows = list(self._value_samples)
        summaries = []
        for index, leaf in enumerate(self.curriculum['leaves']):
            observed = [row for row in rows if row['phase'] == index]
            count = len(observed)
            commands = np.asarray([row['deterministic_action'] for row in observed])
            actions = np.asarray([row['executed_action'] for row in observed])
            summaries.append(dict(name=leaf['name'], executed_policy_transitions=count,
                minimum_twin_q_mean=None if not count else float(np.mean([row['q_min'] for row in observed])),
                minimum_twin_q_range=None if not count else [min(row['q_min'] for row in observed), max(row['q_min'] for row in observed)],
                twin_disagreement_mean=None if not count else float(np.mean([row['twin_disagreement'] for row in observed])),
                shaped_reward_mean=None if not count else float(np.mean([row['reward'] for row in observed])),
                empirical_differential_entropy=None if not count else float(-np.mean([row['log_prob'] for row in observed])),
                recent_latent_std_mean=None if not count else np.mean([row['latent_std'] for row in observed], axis=0).tolist(),
                deterministic_action_mean=None if not count else commands.mean(axis=0).tolist(),
                deterministic_action_abs_mean=None if not count else np.abs(commands).mean(axis=0).tolist(),
                deterministic_action_std=None if not count else commands.std(axis=0).tolist(),
                deterministic_action_abs_ge_095_fraction=None if not count else (np.abs(commands) >= .95).mean(axis=0).tolist(),
                executed_minus_deterministic_rms=None if not count else np.sqrt(np.square(actions-commands).mean(axis=0)).tolist(),
                native_success_transitions=sum(row['native_success'] for row in observed),
                episode_ends=sum(row['episode_end'] for row in observed)))
        focus = self.focus_queue[self.focus_index]
        learner['critic_feedback'] = dict(window_capacity=self.value_window_transitions,
            executed_policy_transitions=len(rows), first_frame=None if not rows else rows[0]['frame'],
            last_frame=None if not rows else rows[-1]['frame'], focus=focus,
            revision=self.curriculum['revision'], phases=summaries,
            stationary_soft_return_reference=stationary_soft_return_reference(
                self.curriculum, self.config, focus, learner['learned_entropy_temperature'], 12),
            reset_operations=self._critic_reset_count, last_reset=self._last_critic_reset,
            definition='Most recent <=1024 actual policy-driven training transitions since the last objective/revision context change. Q/log-density use the actual pre-step observation and executed normalized action before that transition gradient update. Deterministic actions are tanh of the learned Gaussian mean, not the expectation of the squashed stochastic policy. Their statistics and executed-minus-deterministic RMS are per action coordinate; variation across states is not Gaussian exploration noise. Initial uniform exploration is excluded. No extra RNG draw, action or environment transition is used. Empirical log-density averages are finite-sample estimates, not guaranteed entropy bounds.')

    def _apply_learner_update(self, curriculum, sources, changes):
        self.planner.validate_controls(changes, replay_supported=self.config['frontier_replay_supported'])
        names = [leaf['name'] for leaf in curriculum['leaves']]
        requested = changes.get('reset_critic_heads')
        if requested is not None and set(requested)-set(names):
            raise ValueError('Critic reset must name resulting active leaves')
        ordinary = {key: value for key, value in changes.items() if key != 'reset_critic_heads'}
        super()._apply_learner_update(curriculum, sources, ordinary)
        if requested is not None:
            reset_critic_outputs(self.model.policy, [names.index(name) for name in requested])
            self._critic_reset_count += 1
            self._last_critic_reset = self.emit('sac_critic_output_reset',
                revision=curriculum['revision'], leaves=list(requested),
                reset_operation=self._critic_reset_count,
                gradient_updates=int(self.model._n_updates),
                scope='Selected twin-critic and target outputs plus their Adam states only; actor/shared trunks/entropy retained. Replay validity is handled separately by the existing objective-context check.')
