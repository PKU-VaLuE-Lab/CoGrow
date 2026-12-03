"""RoboCasa PQN-AC with the four-task study's state representation."""
import torch

from cogrow_core.algorithms.pqn.continuous import ContinuousPQN, network, q_lambda_targets
from cogrow.robocasa.informed_policy import geometric_state


class PQNAC(ContinuousPQN):
    def __init__(self, env=None, seed=0, total_steps=524288, n_steps=256,
                 batch_size=256, epochs=4, actor_hidden=(512, 256, 128),
                 critic_hidden=(1024, 512, 256), gamma=.99, trace_lambda=.70, device='cpu'):
        super().__init__(env, seed, total_steps, n_steps, batch_size, epochs, actor_hidden,
                         critic_hidden, gamma, trace_lambda, device, state_dim=88, action_dim=12)

    def encode_state(self, state):
        return geometric_state(torch.as_tensor(state)).numpy()
