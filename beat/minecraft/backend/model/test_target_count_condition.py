from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from .policy_backend import (
    batch_policy_observation,
    forward_policy,
    merge_policy_observations,
    normalize_policy_condition,
    policy_input_from_images,
)
from .task_heads import attach_task_heads
from .test_task_heads import _StevePolicy
from .vpt_actor import load_vpt_state_from_checkpoint, save_checkpoint
from ..training.algo_common import policy_value_norm_from_latent


class TargetCountConditionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    @staticmethod
    def _policy(count_dim):
        policy = _StevePolicy()
        with torch.no_grad():
            policy.value_head.linear.weight.zero_()
            policy.value_head.linear.bias.zero_()
        attach_task_heads(policy, num_tasks=1, rank=2, button_actions=4,
                          camera_actions=3, target_count_dim=count_dim)
        return policy

    def test_zero_padded_count_columns_preserve_original_outputs(self):
        original = self._policy(0)
        with torch.no_grad():
            original.task_heads.heads[0].buttons_up.weight.fill_(0.2)
            original.task_heads.heads[0].camera_up.weight.fill_(0.1)
        policy = self._policy(4)
        state = original.state_dict()
        for key in ("task_heads.heads.0.down.weight", "task_heads.heads.0.value.weight"):
            state[key] = torch.nn.functional.pad(state[key], (0, 4))
        policy.load_state_dict(state)
        images = torch.zeros((2, 1, 2, 2, 3), dtype=torch.uint8)
        conditions = [{"text": "oak", "cond_scale": 2.0, "target_count": count}
                      for count in (1, 4)]
        before = forward_policy(original, policy_input_from_images(original, images, conditions),
                                head_indices=[0, 0])
        after = forward_policy(policy, policy_input_from_images(policy, images, conditions),
                               head_indices=[0, 0])
        for key in before.logits:
            torch.testing.assert_close(before.logits[key], after.logits[key], rtol=0, atol=0)
        torch.testing.assert_close(after.value_norm, torch.zeros_like(after.value_norm), rtol=0, atol=0)

    def test_count_reaches_single_batch_replay_and_detached_critic(self):
        policy = self._policy(4)
        head = policy.task_heads.heads[0]
        with torch.no_grad():
            head.down.weight.zero_()
            head.down.weight[0, 3] = 1.0
            head.down.weight[0, 6] = 4.0
            head.buttons_up.weight[0, 0] = 0.3
            head.value.weight[0, 3] = 0.25
            head.value.weight[0, 6] = 0.75
        conditions = [{"text": "oak", "cond_scale": 2.0, "target_count": count}
                      for count in (1, 4)]
        observations = [{"image": np.zeros((2, 2, 3), dtype=np.uint8), "condition": condition}
                        for condition in conditions]
        batched = forward_policy(policy, merge_policy_observations(policy, observations),
                                 head_indices=[0, 0])
        replay = forward_policy(policy, policy_input_from_images(
            policy, torch.zeros((2, 1, 2, 2, 3), dtype=torch.uint8), conditions), head_indices=[0, 0])
        self.assertFalse(torch.allclose(batched.logits["buttons"][0], batched.logits["buttons"][1]))
        torch.testing.assert_close(batched.value_norm.reshape(-1), torch.tensor([0.25, 0.75]))
        for index, observation in enumerate(observations):
            single = forward_policy(policy, batch_policy_observation(policy, observation), head_indices=[0])
            for key in single.logits:
                torch.testing.assert_close(single.logits[key][0], batched.logits[key][index])
                torch.testing.assert_close(replay.logits[key][index], batched.logits[key][index])
            torch.testing.assert_close(single.value_norm[0], batched.value_norm[index])
        detached = policy_value_norm_from_latent(policy, replay.value_latent.detach(),
                                                 torch.tensor([0, 0]), [1, 4])
        torch.testing.assert_close(detached, batched.value_norm)
        detached.sum().backward()
        self.assertIsNone(policy.net.projection.weight.grad)
        self.assertIsNone(head.down.weight.grad)
        torch.testing.assert_close(head.value.weight.grad[0, 3:], torch.tensor([1., 0., 0., 1.]))
        self.assertEqual(normalize_policy_condition({"text": "oak", "cond_scale": 2.0,
                                                    "target_count": np.array([4])})["target_count"], 4)
        with self.assertRaises(ValueError):
            policy_input_from_images(policy, torch.zeros((1, 1, 2, 2, 3), dtype=torch.uint8),
                                     [{"text": "oak", "cond_scale": 2.0}])
        with self.assertRaises(RuntimeError):
            policy.task_heads.value_norm(replay.value_latent.detach(), [0, 0], [0, 4])

    def test_checkpoint_rebuilds_count_conditioned_head(self):
        policy = self._policy(4)
        with torch.no_grad():
            policy.task_heads.heads[0].value.weight[0, -1] = 0.8
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save_checkpoint(path, vpt_policy=policy, vpt_train_scope="full_vpt",
                            include_value_head=True, metadata={})
            restored = self._policy(0)
            load_vpt_state_from_checkpoint(restored, path)
        self.assertEqual(restored.task_heads.config()["target_count_dim"], 4)
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
