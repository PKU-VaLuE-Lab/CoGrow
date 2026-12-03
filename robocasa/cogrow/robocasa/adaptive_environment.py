"""Frontier-v3 native physics with the phase-exploration control schema."""
from copy import deepcopy

from .frontier_environment import FrontierRobocasaEnv
from .adaptive_planner import CONTROL_KEYS, validate_controls, validate_curriculum


class AdaptiveRobocasaEnv(FrontierRobocasaEnv):
    def set_curriculum(self, curriculum, config=None):
        validate_curriculum(curriculum)
        if curriculum['task'] != self.task:
            raise ValueError('Cannot change native task')
        cfg = deepcopy(self.config if config is None else config)
        validate_controls({k:v for k,v in cfg.items() if k in CONTROL_KEYS}, replay_supported=True)
        if set(cfg.get('phase_action_stds', {})) - {leaf['name'] for leaf in curriculum['leaves']}:
            raise ValueError('Phase std records must refer to current leaf names')
        self._pending_curriculum, self._pending_config = deepcopy(curriculum), cfg

    def get_prior(self):
        prior = super().get_prior()
        prior['protocol_version'] = 'robocasa_adaptive_v4'
        prior['phase_exploration'] = (
            'The existing three policy heads already have separate Gaussian std parameters. '
            'Online phase_action_stds can reset named action groups of individual heads within '
            '[.03,1.5], then learning continues. All initial scales remain unchanged; no '
            'predefined phase sequence, action mean, demonstration or new reward feature is supplied.')
        return prior

    def frontier_status(self):
        status = super().frontier_status()
        remaining = {}
        for leaf in self.curriculum['leaves']:
            steps = [self.horizon-entry['state']['steps'] for entry in self._entries
                     if entry['state']['phase_name'] == leaf['name']]
            remaining[leaf['name']] = (dict(minimum=min(steps), maximum=max(steps),
                mean=sum(steps)/len(steps)) if steps else None)
        status['remaining_steps_by_phase'] = remaining
        return status
