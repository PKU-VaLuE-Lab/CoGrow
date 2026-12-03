"""The existing microwave adapter with accurate SAC learner metadata only."""
from .microwave_frontier_environment import MicrowaveFrontierRobocasaEnv


class MicrowaveSACRobocasaEnv(MicrowaveFrontierRobocasaEnv):
    def get_prior(self):
        prior = super().get_prior()
        prior['protocol_version'] = 'robocasa_microwave_frontier_sac_v1'
        prior['phase_exploration'] = (
            'Optional phase_action_stds resets selected state-dependent pre-tanh '
            'Gaussian log-std output rows. SAC subsequently learns them again. '
            'These latent scales are not physical action standard deviations. '
            'No initial phase order or per-phase std is supplied.')
        prior['learner_variant'] = (
            'Shared-trunk SAC with three small actor/critic output heads. The '
            'initial active head matches the unchanged SAC baseline, but total '
            'parameters including targets are 156500 versus 149276 (+4.84%). '
            'This subclass changes only descriptive metadata; native resets, '
            'observations, physics, action processing and success are inherited.')
        return prior
