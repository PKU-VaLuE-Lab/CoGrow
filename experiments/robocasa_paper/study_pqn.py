"""RoboCasa PQN-AC with the nine-task study's configurable state representation."""
import torch

from cogrow_core.algorithms.pqn.continuous import ContinuousPQN, network, q_lambda_targets


class PQNAC(ContinuousPQN):
    def __init__(self, env=None, seed=0, total_steps=524288, n_steps=256,
                 batch_size=256, epochs=4, actor_hidden=(512, 256, 128),
                 critic_hidden=(1024, 512, 256), gamma=.99, trace_lambda=.70, device='cpu', raw_features=False, state_dim=None):
        state_dim = state_dim or env.observation_space['state'].shape[0]
        self.raw_features = raw_features
        super().__init__(env, seed, total_steps, n_steps, batch_size, epochs, actor_hidden,
                         critic_hidden, gamma, trace_lambda, device, state_dim=state_dim, action_dim=12)
        self.config.update(raw_features=raw_features, state_dim=state_dim)

    def encode_state(self, state):
        if self.raw_features:
            return state
        from cogrow.robocasa.optimization import compact_geometry

        return compact_geometry(torch.as_tensor(state)).numpy()
