from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from ..model.policy_backend import forward_policy, policy_input_from_images
from ..model.task_heads import attach_task_heads
from ..model import test_task_heads as fixtures
from ..model.test_task_heads import _StevePolicy
from .ppo import (
    _attach_tbptt_ppo_targets, _gae_returns, _pretrained_kl,
    _tbptt_optimizer_batches, _tbptt_ppo_chunk_loss,
    concat_ppo_trajectories, train_ppo_policy,
)
from .algo_common import sequence_initial_vpt_state


class ContextPPOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_40_context_batch_covers_once_and_stops_at_real_resets(self):
        lengths = [605] + [129] * 40
        sequences = [dict(advantage=np.zeros(length), recurrent_reset_steps=[600] if index == 0 else [])
                     for index, length in enumerate(lengths)]
        batches = list(_tbptt_optimizer_batches(sequences, list(range(41)), 128, 1, 40, "context"))
        self.assertEqual(len(batches[0][1]), 40)
        self.assertLess(len(batches[-1][1]), 40)
        seen = [np.zeros(length, dtype=np.int64) for length in lengths]
        for indices, fragments in batches:
            self.assertLessEqual(len(fragments), 40)
            self.assertEqual(len(set(indices)), len(indices))
            for selected, start, length in fragments:
                self.assertEqual(len(selected), 1)
                self.assertTrue(0 < length <= 128)
                index = selected[0]
                self.assertFalse(index == 0 and start < 600 < start + length)
                seen[index][start:start + length] += 1
        for row in seen:
            np.testing.assert_array_equal(row, np.ones_like(row))
        rewards = np.zeros(605, dtype=np.float32)
        rewards[-1] = 1.0
        _advantage, returns = _gae_returns(rewards, np.zeros_like(rewards), 0.999, 0.95)
        self.assertGreater(returns[599], 0.0)
        self.assertAlmostEqual(float(returns[-1]), 1.0)

    @staticmethod
    def _case(policy, index, count, steps):
        condition = {"text": "oak", "cond_scale": 2.0, "target_count": count}
        images = np.zeros((steps, 2, 2, 3), dtype=np.uint8)
        result = fixtures.TaskHeadsTest._trajectory_result(index, index, [0.0] * (steps - 1) + [1.0])
        values = {key: [] for key in ("latent", "value_latent", "base_buttons", "base_camera", "old_buttons", "old_camera", "old_logprob")}
        boundaries = [0, 600, steps] if steps > 600 else [0, steps]
        with torch.no_grad():
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                output = forward_policy(policy, policy_input_from_images(
                    policy, torch.as_tensor(images[start:end][None]), [condition]), head_indices=[0])
                for key, tensor in (("latent", output.pi_latent), ("value_latent", output.value_latent),
                                    ("base_buttons", output.base_logits["buttons"]), ("base_camera", output.base_logits["camera"]),
                                    ("old_buttons", output.logits["buttons"]), ("old_camera", output.logits["camera"])):
                    values[key].append(tensor[0].numpy())
                values["old_logprob"].append((output.logits["buttons"][0, :, 0, 0] + output.logits["camera"][0, :, 0, 0]).numpy())
        result["trajectory"].update({key: np.concatenate(rows) for key, rows in values.items()})
        result["trajectory"].update(vpt_image=images, policy_condition=condition,
                                    recurrent_reset_steps=[600] if steps > 600 else [])
        return result

    def test_context_adam_tail_rnn_and_count_critic(self):
        torch.manual_seed(81)
        policy = _StevePolicy()
        bank = attach_task_heads(policy, num_tasks=1, rank=2, button_actions=4,
                                 camera_actions=3, target_count_dim=4)
        with torch.no_grad():
            bank.heads[0].value.weight.zero_()
            bank.heads[0].value.bias.zero_()
            bank.heads[0].value.weight[0, 3] = 0.25
            bank.heads[0].value.weight[0, 6] = 0.75
        args = SimpleNamespace(
            policy_train_scope="full_vpt", ppo_gamma=0.999, ppo_gae_lambda=0.95,
            no_ppo_advantage_norm=True, ppo_epochs=1, ppo_mini_batch_size=256,
            ppo_clip_ratio=0.2, value_clip_ratio=0.2, value_loss_coef=0.5,
            kl_coef=0.0, pretrained_kl_coef=0.2, pretrained_kl_direction="reference_current",
            entropy_coef=0.0, grad_clip=5.0, tbptt_t=128, tbptt_b=1,
            tbptt_optimizer_b=2, tbptt_loss_normalization="context",
            ppo_detach_value_backbone=True, ppo_post_update_prefix_diagnostic=False,
        )
        data, _ = concat_ppo_trajectories([self._case(policy, 0, 1, 605), self._case(policy, 1, 4, 17)], args)
        np.testing.assert_array_equal(data["target_count"], [1] * 605 + [4] * 17)
        np.testing.assert_array_equal(data["loss_weight"], np.ones(622))
        _attach_tbptt_ppo_targets(policy, data, args, "cpu")
        np.testing.assert_allclose(data["old_value"], [0.25] * 605 + [0.75] * 17)
        observed = []

        def chunk(*positional, **kwargs):
            output = _tbptt_ppo_chunk_loss(*positional, **kwargs)
            observed.append((positional[2], positional[3], positional[4], positional[9], positional[11], output[1]))
            return output

        optimizer = torch.optim.Adam(policy.parameters(), lr=0.0)
        reference = deepcopy(policy)
        del reference.task_heads  # The frozen STEVE reference has no task-head bank.
        module = "beat.minecraft.backend.training.ppo"
        with patch(module + ".np.random.shuffle"), patch(module + "._tbptt_ppo_chunk_loss", side_effect=chunk):
            metrics = train_ppo_policy(policy, "wood", data, args, "cpu", optimizer, reference_policy=reference)
        self.assertEqual(metrics["optimizer_steps"], 6)
        self.assertEqual(metrics["ppo_optimizer_fragment_counts"], [2, 1, 1, 1, 1, 1])
        self.assertEqual(metrics["ppo_optimizer_transition_counts"], [145, 128, 128, 128, 88, 5])
        self.assertEqual(metrics["ppo_fragment_count"], 7)
        self.assertEqual(sum(metrics["ppo_optimizer_transition_counts"]), 622)
        self.assertEqual(metrics["tbptt_actual_b"], 1)
        self.assertTrue(all(int(state["step"]) == 6 for state in optimizer.state.values()))
        self.assertAlmostEqual(metrics["pretrained_kl"], 0.0, places=6)
        for indices, start, length, denominator, scale, row in observed:
            self.assertEqual(scale, 1.0)
            self.assertLess(row["logprob_abs_error_max"], 1e-5)
            self.assertAlmostEqual(row["value_pred_sum"], length * (0.25 if indices[0] == 0 else 0.75), places=5)
        self.assertEqual(observed[-1][1:4], (600, 5, 5))

    def test_reference_current_kl_uses_reference_expectation(self):
        policy = _StevePolicy()
        current = {"buttons": torch.tensor([[0.7, 0.3]]).log().requires_grad_()}
        reference = {"buttons": torch.tensor([[0.2, 0.8]]).log()}
        args = SimpleNamespace(pretrained_kl_direction="reference_current")
        actual = _pretrained_kl(policy, current, reference, args)
        expected = (reference["buttons"].exp() * (reference["buttons"] - current["buttons"])).sum(-1)
        torch.testing.assert_close(actual, expected)
        self.assertFalse(torch.allclose(actual, policy.pi_head.kl_divergence(current, reference)))
        actual.sum().backward()
        torch.testing.assert_close(current["buttons"].grad, -reference["buttons"].exp())

    def test_context_preserves_task_weights_without_episode_length_weight(self):
        rows = [
            fixtures.TaskHeadsTest._trajectory_result(0, 0, [0.0]),
            fixtures.TaskHeadsTest._trajectory_result(0, 1, [0.0] * 10),
            fixtures.TaskHeadsTest._trajectory_result(1, 2, [0.0] * 4),
        ]
        args = SimpleNamespace(policy_train_scope="task_heads", tbptt_loss_normalization="context")
        data, _ = concat_ppo_trajectories(rows, args)
        np.testing.assert_allclose(data["loss_weight"], [15 / 19] * 11 + [30 / 19] * 4)
        self.assertAlmostEqual(float(data["loss_weight"].mean()), 1.0, places=6)

    def test_accumulated_16_and_tail_equal_direct_valid_transition_objective(self):
        self._check_accumulated_objective(17, 0, [list(range(16)), [16]])

    def test_capped_two_adam_steps_preserve_all_samples_and_valid_transition_objective(self):
        self._check_accumulated_objective(50, 2, [list(range(25)), list(range(25, 50))])

    def _check_accumulated_objective(self, root_count, max_optimizer_steps, expected_groups):
        torch.manual_seed(32)
        policy = _StevePolicy()
        attach_task_heads(policy, num_tasks=1, rank=2, button_actions=4,
                          camera_actions=3, target_count_dim=4)
        args = SimpleNamespace(
            policy_train_scope="full_vpt", ppo_gamma=0.999, ppo_gae_lambda=0.95,
            no_ppo_advantage_norm=True, ppo_epochs=1, ppo_mini_batch_size=256,
            ppo_clip_ratio=0.2, value_clip_ratio=0.2, value_loss_coef=0.5,
            kl_coef=0.1, pretrained_kl_coef=0.2, pretrained_kl_direction="reference_current",
            entropy_coef=0.01, grad_clip=0.15, tbptt_t=128, tbptt_b=1,
            tbptt_optimizer_b=1, tbptt_loss_normalization="context",
            ppo_detach_value_backbone=False, ppo_post_update_prefix_diagnostic=False,
            ppo_gradient_accumulation_steps=16,
            ppo_max_optimizer_steps_per_epoch=max_optimizer_steps,
        )
        rows = [self._case(policy, index, 1 + index % 4, 1 + index % 5) for index in range(root_count)]
        for index, row in enumerate(rows):
            row["trajectory"]["task_index"] = index % 3
        data, _ = concat_ppo_trajectories(rows, args)
        _attach_tbptt_ppo_targets(policy, data, args, "cpu")
        reference = deepcopy(policy)
        del reference.task_heads
        with torch.no_grad():
            reference.net.final_ln.bias.add_(0.1)  # Exercise nonzero reference KL.
        direct_policy = deepcopy(policy)
        optimizer = torch.optim.Adam(policy.parameters(), lr=2e-5)
        direct_optimizer = torch.optim.Adam(direct_policy.parameters(), lr=2e-5)
        sequences = data["sequences"]
        lengths = [len(sequence["reward"]) for sequence in sequences]
        direct_gradients = []
        clip_grad_norm = torch.nn.utils.clip_grad_norm_

        # Tiny CPU graphs permit an independent single backward over each
        # complete group's transition-weighted objective.
        for indices in expected_groups:
            direct_optimizer.zero_grad(set_to_none=True)
            valid_count = sum(lengths[index] for index in indices)
            losses = []
            for index in indices:
                loss, *_ = _tbptt_ppo_chunk_loss(
                    direct_policy, sequences, [index], 0, lengths[index],
                    [sequence_initial_vpt_state(sequences[index], direct_policy, "cpu")],
                    reference, [sequence_initial_vpt_state(sequences[index], reference, "cpu")],
                    lengths, valid_count, len(indices), 1.0, args, "cpu",
                )
                losses.append(loss)
            torch.stack(losses).sum().backward()
            direct_gradients.append({name: parameter.grad.clone() for name, parameter in direct_policy.named_parameters()
                                     if parameter.grad is not None})
            clip_grad_norm(direct_policy.parameters(), args.grad_clip)
            direct_optimizer.step()

        actual_gradients = []

        def clip_once(parameters, max_norm):
            actual_gradients.append({name: parameter.grad.clone() for name, parameter in policy.named_parameters()
                                     if parameter.grad is not None})
            return clip_grad_norm(parameters, max_norm)

        module = "beat.minecraft.backend.training.ppo"
        with patch(module + ".np.random.shuffle"), patch(module + ".torch.nn.utils.clip_grad_norm_", side_effect=clip_once) as clipped:
            metrics = train_ppo_policy(policy, "wood", data, args, "cpu", optimizer, reference_policy=reference)
        self.assertEqual(clipped.call_count, 2)
        self.assertEqual(metrics["optimizer_steps"], 2)
        self.assertEqual(metrics["ppo_minibatch_count"], root_count)
        self.assertEqual(metrics["ppo_optimizer_minibatch_counts"], [len(group) for group in expected_groups])
        self.assertEqual(metrics["ppo_max_optimizer_steps_per_epoch"], max_optimizer_steps)
        self.assertEqual(metrics["ppo_actual_max_accumulated_minibatches"], max(map(len, expected_groups)))
        self.assertEqual(metrics["ppo_minibatch_transition_counts"], lengths)
        self.assertEqual(metrics["ppo_optimizer_transition_counts"], [sum(lengths[index] for index in group) for group in expected_groups])
        self.assertEqual(metrics["ppo_fragment_count"], root_count)
        self.assertEqual(sum(metrics["ppo_optimizer_transition_counts"]), len(data["reward"]))
        for actual, expected in zip(actual_gradients, direct_gradients):
            self.assertEqual(actual.keys(), expected.keys())
            for name in actual:
                torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
        for actual, expected in zip(policy.parameters(), direct_policy.parameters()):
            torch.testing.assert_close(actual, expected)
        self.assertTrue(all(int(state["step"]) == 2 for state in optimizer.state.values()))


if __name__ == "__main__":
    unittest.main()
