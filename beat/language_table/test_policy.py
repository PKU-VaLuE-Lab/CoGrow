"""Targeted CPU checks for routing, split inheritance, and serialization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from beat.language_table.policy import HeadActorCriticPolicy, StateOnlyExtractor


class HeadPolicyTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(0)
        self.observation_space = spaces.Dict({
            "state": spaces.Box(-1, 1, shape=(5,), dtype=np.float32),
            "phase_id": spaces.Box(0, 2, shape=(1,), dtype=np.int64),
        })
        self.action_space = spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.policy = self.make_policy()
        self.obs = {"state": torch.ones(3, 5), "phase_id": torch.arange(3).reshape(-1, 1)}

    def make_policy(self):
        return HeadActorCriticPolicy(self.observation_space, self.action_space, lambda _: 3e-4)

    def test_initialization_and_all_routes(self):
        torch.manual_seed(0)
        other = self.make_policy()
        for name, value in self.policy.state_dict().items():
            torch.testing.assert_close(value, other.state_dict()[name], rtol=0, atol=0)
        for parameter in [self.policy.log_std, *self.policy.actor_heads.parameters(), *self.policy.critic_heads.parameters()]:
            torch.testing.assert_close(parameter, parameter[:1].expand_as(parameter), rtol=0, atol=0)
        actions, values, _ = self.policy(self.obs, deterministic=True)
        torch.testing.assert_close(actions, actions[:1].expand_as(actions))
        torch.testing.assert_close(values, values[:1].expand_as(values))
        torch.testing.assert_close(StateOnlyExtractor(self.observation_space)(self.obs), self.obs["state"])
        with torch.no_grad():
            self.policy.actor_heads[-1].weight.zero_()
            self.policy.actor_heads[-1].bias.copy_(torch.tensor([[0.1], [0.2], [0.3]]).expand(3, 2))
            self.policy.critic_heads[-1].weight.zero_()
            self.policy.critic_heads[-1].bias.copy_(torch.tensor([[1.], [2.], [3.]]))
            self.policy.log_std.copy_(torch.tensor([[-1.], [0.], [1.]]).expand(3, 2))
        actions, values, log_prob = self.policy(self.obs, deterministic=True)
        distribution = self.policy.get_distribution(self.obs)
        torch.testing.assert_close(actions, torch.tensor([[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]))
        torch.testing.assert_close(values, torch.tensor([[1.], [2.], [3.]]))
        torch.testing.assert_close(distribution.distribution.mean, actions)
        torch.testing.assert_close(distribution.distribution.stddev, self.policy.log_std.exp())
        evaluated_values, evaluated_log_prob, entropy = self.policy.evaluate_actions(self.obs, actions)
        torch.testing.assert_close(evaluated_values, values)
        torch.testing.assert_close(evaluated_log_prob, log_prob)
        torch.testing.assert_close(entropy, distribution.entropy())
        torch.testing.assert_close(self.policy.predict_values(self.obs), values)
        numpy_obs = {name: value.numpy() for name, value in self.obs.items()}
        np.testing.assert_array_equal(self.policy.predict(numpy_obs, deterministic=True)[0], actions.detach().numpy())

    def test_remap_preserves_optimizer_and_clones_moments(self):
        policy = self.policy
        actions, values, log_prob = policy(self.obs)
        loss = values.square().mean() + log_prob.mean() + actions.square().mean()
        loss.backward()
        policy.optimizer.step()
        head_parameters = [policy.log_std, *policy.actor_heads.parameters(), *policy.critic_heads.parameters()]
        with torch.no_grad():
            for parameter in head_parameters:
                for row in range(3):
                    parameter[row].fill_(row + 1)
                    policy.optimizer.state[parameter]["exp_avg"][row].fill_(row + 4)
                    policy.optimizer.state[parameter]["exp_avg_sq"][row].fill_(row + 7)
        parameters = list(policy.parameters())
        before = [parameter.detach().clone() for parameter in parameters]
        states = [{name: value.clone() for name, value in policy.optimizer.state[p].items()} for p in parameters]
        optimizer = policy.optimizer
        policy.remap_heads([1, 0])
        self.assertIs(policy.optimizer, optimizer)
        for parameter, old, old_state in zip(parameters, before, states):
            is_head = any(parameter is head for head in head_parameters)
            expected = old[[1, 0, 1]] if is_head else old
            torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
            for name, value in policy.optimizer.state[parameter].items():
                expected = old_state[name][[1, 0, 1]] if is_head and name != "step" else old_state[name]
                torch.testing.assert_close(value, expected, rtol=0, atol=0)
        self.assertTrue(all(old is new for old, new in zip(parameters, policy.parameters())))
        self.assertEqual(policy.optimizer.param_groups[0]["lr"], 3e-4)

    def test_save_load_actions(self):
        self.policy.remap_heads([0, 0, 1])
        numpy_obs = {name: value.numpy() for name, value in self.obs.items()}
        expected = self.policy.predict(numpy_obs, deterministic=True)[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            self.policy.save(path)
            restored = HeadActorCriticPolicy.load(path, device="cpu")
            actual = restored.predict(numpy_obs, deterministic=True)[0]
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
