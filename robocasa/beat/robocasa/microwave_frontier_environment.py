"""Experimental replay of this learner's native microwave phase entries.

Initial replay probability is zero. Evaluation always uses native fresh resets.
Native continuation validation is required before this adapter is used to train.
"""
from copy import deepcopy

from .frontier_environment import FrontierReplayMixin
from .microwave_environment import MicrowaveRobocasaEnv
from .microwave_frontier_planner import CONTROL_KEYS, validate_controls, validate_curriculum


class MicrowaveFrontierRobocasaEnv(FrontierReplayMixin, MicrowaveRobocasaEnv):
    PRESERVE_LIVE_FRESH_STREAM = True

    def set_curriculum(self, curriculum, config=None):
        validate_curriculum(curriculum)
        if curriculum['task'] != self.task:
            raise ValueError('Cannot change the native task')
        cfg = deepcopy(self.config if config is None else config)
        validate_controls({k:v for k,v in cfg.items() if k in CONTROL_KEYS}, replay_supported=True)
        if set(cfg.get('phase_action_stds', {})) - {leaf['name'] for leaf in curriculum['leaves']}:
            raise ValueError('Phase std overrides must refer to current leaf names')
        self._pending_curriculum, self._pending_config = deepcopy(curriculum), cfg

    def _frontier_fixture(self):
        return self._native.microwave

    def _capture_fixture_runtime(self):
        return {'turned_on': bool(self._native.microwave._turned_on)}

    def _restore_fixture_runtime(self, state):
        if set(state) != {'turned_on'} or type(state['turned_on']) is not bool:
            raise RuntimeError('A captured native microwave on/off state is required')
        self._native.microwave._turned_on = state['turned_on']

    def get_prior(self):
        prior = super().get_prior()
        prior['protocol_version'] = 'robocasa_microwave_frontier_v1_experimental'
        prior['frontier_replay']['fixture_runtime'] = (
            'The native microwave Python on/off state is captured with an actual '
            'phase entry and restored with its native model/data/controller state.')
        prior['frontier_replay']['fresh_stream'] = (
            'Fresh training resets retain their live native/NumPy RNG stream. '
            'The stream is preserved immediately before entering a replay branch '
            'and restored when returning to fresh resets.')
        prior['phase_exploration'] = (
            'Optional phase_action_stds resets the existing per-head Gaussian '
            'scales for named action groups. No initial phase order or per-phase '
            'std is supplied, and policy capacity/initial parameters are unchanged.')
        return prior

    def frontier_status(self):
        status = super().frontier_status()
        status['remaining_steps_by_phase'] = {}
        for leaf in self.curriculum['leaves']:
            remaining = [self.horizon-e['state']['steps'] for e in self._entries
                         if e['state']['phase_name'] == leaf['name']]
            status['remaining_steps_by_phase'][leaf['name']] = (
                dict(minimum=min(remaining), maximum=max(remaining),
                     mean=sum(remaining)/len(remaining)) if remaining else None)
        return status
