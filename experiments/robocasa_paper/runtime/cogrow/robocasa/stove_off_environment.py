"""Native TurnOffStove with the already verified knob geometry and state."""
from .stove_on_environment import StoveKnobEnv


class StoveOffEnv(StoveKnobEnv):
    supported_tasks = ('TurnOffStove',)

    def _measure(self):
        metrics = super()._measure()
        metrics['goal'] = 1. - metrics['goal']
        metrics['task_progress'] = .4 * metrics['reach_long'] + .6 * metrics['goal']
        return metrics

    def get_prior(self):
        prior = super().get_prior()
        prior['protocol_version'] = 'native_stove_off_transfer_20261112'
        prior['metric_facts']['goal'] = 'One minus selected knob joint qpos normalized to its actual joint range, clipped to[0,1]; larger is closer to off.'
        prior['metric_facts']['native_success'] = 'Original TurnOffStove predicate is NOT is_burner_on for the selected native knob. Burner-on is wrapped angle in[0.35,2*pi-0.35]. The shaping goal is NOT this predicate.'
        return prior
