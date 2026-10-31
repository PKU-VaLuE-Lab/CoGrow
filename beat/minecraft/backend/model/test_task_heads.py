from __future__ import annotations

from copy import deepcopy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from .policy_backend import (
    JARVIS_LOW_LEVEL_ACTION_PROFILE,
    _BACKEND_ATTR,
    _prepared_condition,
    apply_action_profiles,
    compact_action_profile_logits,
    forward_policy,
)
from .task_heads import attach_task_heads, task_head_bank
from .vpt_actor import (
    load_vpt_state_from_checkpoint,
    save_checkpoint,
    set_vpt_train_scope,
    vpt_trainable_parameters,
)
from ..training.ppo import (
    _attach_tbptt_ppo_targets,
    _gae_returns,
    _normalize_sequence_advantages,
    _post_update_prefix_diagnostic,
    _target_group_diagnostic,
    _tbptt_ppo_chunk_loss,
    _train_ppo_tbptt_policy,
    concat_ppo_trajectories,
    train_ppo_policy,
)
from ..training.policy import (
    _build_policy_optimizers,
    _optimizer_hparam_metrics,
    _prepare_optimizer_hparams_after_resume,
    clone_policy_head,
    load_optimizer_checkpoint,
    save_optimizer_checkpoint,
)
from .policy_backend import policy_input_from_images


class _ActionHead(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.buttons = torch.nn.Linear(hidden_size, 4)
        self.camera = torch.nn.Linear(hidden_size, 3)

    def forward(self, latent):
        return {
            "buttons": torch.log_softmax(self.buttons(latent).unsqueeze(-2), dim=-1),
            "camera": torch.log_softmax(self.camera(latent).unsqueeze(-2), dim=-1),
        }

    def sample(self, logits, deterministic=False):
        return {key: value.argmax(dim=-1) for key, value in logits.items()}

    def logprob(self, actions, logits):
        terms = []
        for key in ("buttons", "camera"):
            action = actions[key].long()
            while action.ndim >= logits[key].ndim:
                action = action.squeeze(-1)
            terms.append(logits[key].gather(-1, action.unsqueeze(-1)).squeeze(-1))
        return terms[0].sum(dim=-1) + terms[1].sum(dim=-1)

    def entropy(self, logits):
        return sum(
            -(value.exp() * value).sum(dim=-1)
            for value in logits.values()
        )

    def kl_divergence(self, logits, reference_logits):
        return sum(
            (logits[key].exp() * (logits[key] - reference_logits[key])).sum(dim=-1)
            for key in logits
        )


class _ValueHead(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(hidden_size, 1)
        self.normalizer = torch.nn.Linear(1, 1, bias=False)

    def forward(self, latent):
        return self.linear(latent)

    def normalize(self, value):
        return value

    def denormalize(self, value):
        return value


class _SteveNet(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.projection = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        self.final_ln = torch.nn.LayerNorm(hidden_size)
        with torch.no_grad():
            self.projection.weight.copy_(torch.eye(hidden_size))

    def output_latent_size(self):
        return self.projection.out_features

    def initial_state(self, batch_size):
        return [torch.zeros(batch_size, 1)]

    def forward(self, ob, state_in, context):
        latent = self.projection(ob["mineclip_embed"]) + self.final_ln.bias
        steps = latent.shape[1]
        latent = latent + state_in[0][:, None] + torch.arange(steps, device=latent.device)[None, :, None] * 0.001
        return (latent, latent), [state_in[0] + float(steps) * 0.001]


class _StevePolicy(torch.nn.Module):
    def __init__(self, hidden_size: int = 3) -> None:
        super().__init__()
        self.net = _SteveNet(hidden_size)
        self.pi_head = _ActionHead(hidden_size)
        self.value_head = _ValueHead(hidden_size)
        setattr(self, _BACKEND_ATTR, "steve1")

    @property
    def device(self):
        return next(self.parameters()).device

    def initial_state(self, batch_size=None, condition=None):
        state = self.net.initial_state(batch_size)
        if condition is not None and float(condition["cond_scale"]) != 0.0:
            return [torch.stack([item, item], dim=-1) for item in state]
        return state

    def prepare_condition(self, condition, deterministic):
        embeddings = {"oak": [1.0, 0.5, 0.25], "birch": [0.25, 1.0, 0.5]}
        return {
            "mineclip_embeds": torch.tensor([embeddings[text] for text in condition["text"]], device=self.device),
            "cond_scale": condition["cond_scale"],
        }

    def split_state(self, state, batch_size):
        return [[tensor[index : index + 1] for tensor in state] for index in range(batch_size)]

    def merge_state(self, states):
        return [torch.cat(items, dim=0) for items in zip(*states)]


class TaskHeadsTest(unittest.TestCase):
    def test_quantity_condition_rejects_zero_before_gpu_forward(self):
        policy = _StevePolicy()
        attach_task_heads(policy, num_tasks=1, button_actions=4, camera_actions=3, target_count_dim=4)
        condition = {"text": "oak", "cond_scale": 6, "target_count": 0}
        with self.assertRaisesRegex(ValueError, "target_count must be in 1..4"):
            _prepared_condition(policy, [condition])
        condition["target_count"] = 1
        self.assertEqual(_prepared_condition(policy, [condition])["target_count"].item(), 1)

    @staticmethod
    def _trajectory_result(task_index, episode_index, rewards):
        steps = len(rewards)
        return {
            "episode_score": float(sum(rewards)),
            "episode_index": episode_index,
            "trajectory": {
                "latent": np.zeros((steps, 3), dtype=np.float32),
                "aux": np.zeros((steps, 1), dtype=np.float32),
                "base_buttons": np.zeros((steps, 1, 4), dtype=np.float32),
                "base_camera": np.zeros((steps, 1, 3), dtype=np.float32),
                "buttons": np.zeros((steps, 1), dtype=np.int64),
                "camera": np.zeros((steps, 1), dtype=np.int64),
                "old_logprob": np.zeros(steps, dtype=np.float32),
                "reward": np.asarray(rewards, dtype=np.float32),
                "task_index": task_index,
                "head_index": 0,
            },
        }

    def test_root_count_weights_are_length_independent_and_phase_split_invariant(self):
        args = SimpleNamespace(policy_train_scope="task_heads")
        short = self._trajectory_result(0, 0, [1.0])
        long = self._trajectory_result(0, 1, [0.0] * 10)
        single_task, _ = concat_ppo_trajectories([short, long], args)
        np.testing.assert_array_equal(single_task["loss_weight"], np.ones(11, dtype=np.float32))

        other_task = self._trajectory_result(1, 2, [0.0] * 4)
        mixed, _ = concat_ppo_trajectories([short, long, other_task], args)
        # Raw weights are 1/(2*2) and 1/(2*1), normalized by a single batch mean.
        expected = np.asarray([15.0 / 19.0] * 11 + [30.0 / 19.0] * 4, dtype=np.float32)
        np.testing.assert_array_equal(mixed["loss_weight"], expected)
        self.assertAlmostEqual(float(mixed["loss_weight"].mean()), 1.0, places=6)
        split, _ = concat_ppo_trajectories([
            short,
            self._trajectory_result(0, 1, [0.0] * 2),
            self._trajectory_result(0, 1, [0.0] * 8),
            other_task,
        ], args)
        np.testing.assert_array_equal(split["loss_weight"], mixed["loss_weight"])
        np.testing.assert_array_equal(
            np.concatenate([sequence["loss_weight"] for sequence in split["sequences"]]),
            mixed["loss_weight"],
        )

    def test_action_dependent_length_no_longer_reverses_policy_gradient(self):
        def decision_gradient(success_reward, legacy_length_weighting=False):
            results = [
                self._trajectory_result(0, index, [success_reward] if index < 16 else [0.0] * 10)
                for index in range(32)
            ]
            data, _ = concat_ppo_trajectories(results, SimpleNamespace(policy_train_scope="task_heads"))
            total_items = len(data["reward"])
            for sequence in data["sequences"]:
                steps = len(sequence["reward"])
                values = np.full(steps, 0.7, dtype=np.float32)
                values[0] = 2.57
                sequence["advantage"], _ = _gae_returns(sequence["reward"], values, 0.999, 1.0)
                if legacy_length_weighting:
                    sequence["loss_weight"] = np.full(steps, total_items / (32 * steps), dtype=np.float32)
            _normalize_sequence_advantages(data["sequences"])
            logit = torch.tensor(0.0, requires_grad=True)
            loss = torch.zeros(())
            for index, sequence in enumerate(data["sequences"]):
                # Only the first action chooses the short-success or long-failure branch.
                logprob = torch.nn.functional.logsigmoid(logit if index < 16 else -logit)
                ratio = torch.cat([
                    torch.exp(logprob + np.log(2.0)).reshape(1),
                    torch.ones(len(sequence["reward"]) - 1),
                ])
                advantage = torch.as_tensor(sequence["advantage"])
                surrogate = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(0.9, 1.1))
                loss = loss + (surrogate * torch.as_tensor(sequence["loss_weight"])).sum() / total_items
            return float(torch.autograd.grad(loss, logit)[0])

        # Gradient descent must increase the probability of the rewarding action.
        self.assertLess(decision_gradient(1.0), 0.0)
        self.assertGreater(decision_gradient(1.0, legacy_length_weighting=True), 0.0)
        # A state-dependent baseline alone must not prefer either zero-reward branch.
        self.assertAlmostEqual(decision_gradient(0.0), 0.0, places=6)
        self.assertGreater(decision_gradient(0.0, legacy_length_weighting=True), 0.0)

    def test_target_group_diagnostic_counts_weights_and_preserves_arrays(self):
        rows = [
            (0, 0, "acquire", "oak", [0, 2], [1, 1], [2, -1], 0.7),
            (0, 0, "finish", "oak", [1], [3], [3], 0.7),
            (0, 1, "acquire", "oak", [3], [2], [-2], 0.7),
            (1, 0, "acquire", "oak", [2, 0], [0, 1], [-3, 1], 1.4),
            (2, 2, "acquire", "birch", [1], [1], [0], 1.4),
        ]
        sequences, raw_advantages = [], []
        for task, root, phase, text, values, returns, advantages, weight in rows:
            values = np.asarray(values, dtype=np.float32)
            returns = np.asarray(returns, dtype=np.float32)
            sequences.append({
                "task_id": f"task_{task}", "task_index": np.full(len(values), task),
                "episode_index": root, "phase": phase, "policy_condition": {"text": text},
                "reward": np.zeros(len(values), dtype=np.float32),
                "old_value": values, "return": returns,
                "advantage": np.asarray(advantages, dtype=np.float32),
                "loss_weight": np.full(len(values), weight, dtype=np.float32),
            })
            raw_advantages.append(returns - values)
        originals = [
            (array, array.copy())
            for sequence, raw in zip(sequences, raw_advantages)
            for array in [raw, *(v for v in sequence.values() if isinstance(v, np.ndarray))]
        ]
        diagnostic = _target_group_diagnostic(sequences, raw_advantages, task_episode_weights=True)
        task = diagnostic["by_task"]["task_0"]
        self.assertEqual((task["root_count"], task["sequence_count"], task["transition_count"]), (2, 3, 4))
        self.assertEqual(task["phases"], ["acquire", "finish"])
        for key, expected in {
            "old_value_mean": 1.5, "return_mean": 1.75, "value_minus_return_mean": -0.25,
            "raw_advantage_mean": 0.25, "raw_advantage_positive_fraction": 0.5,
            "raw_advantage_negative_fraction": 0.5, "normalized_advantage_mean": 0.5,
            "normalized_advantage_positive_fraction": 0.5, "normalized_advantage_negative_fraction": 0.5,
            "task_episode_loss_weight_sum": 2.8, "task_episode_loss_weight_share": 0.4,
            "task_episode_positive_advantage_mass": 0.5, "task_episode_negative_advantage_mass": -0.3,
        }.items():
            self.assertAlmostEqual(task[key], expected, places=6, msg=key)
        oak = diagnostic["by_condition_text"]["oak"]
        # Two tasks use root index 0; only repeated segments of the same task/root merge.
        self.assertEqual((oak["root_count"], oak["sequence_count"], oak["transition_count"]), (3, 4, 6))
        self.assertAlmostEqual(oak["old_value_mean"], 8 / 6)
        self.assertAlmostEqual(oak["return_mean"], 8 / 6)
        self.assertAlmostEqual(oak["raw_advantage_mean"], 0.0)
        self.assertAlmostEqual(oak["normalized_advantage_mean"], 0.0)
        self.assertAlmostEqual(oak["task_episode_loss_weight_share"], 0.8, places=6)
        self.assertAlmostEqual(oak["task_episode_positive_advantage_mass"], 0.7, places=6)
        self.assertAlmostEqual(oak["task_episode_negative_advantage_mass"], -0.9, places=6)
        birch = diagnostic["by_condition_text"]["birch"]
        self.assertEqual((birch["root_count"], birch["sequence_count"], birch["transition_count"]), (1, 1, 1))
        self.assertEqual(birch["raw_advantage_positive_fraction"], 0.0)
        self.assertEqual(birch["raw_advantage_negative_fraction"], 0.0)
        self.assertAlmostEqual(birch["task_episode_loss_weight_share"], 0.2, places=6)
        unweighted = _target_group_diagnostic(sequences, raw_advantages, task_episode_weights=False)
        self.assertFalse(unweighted["task_episode_weights_reported"])
        self.assertFalse(any(key.startswith("task_episode_") for key in unweighted["by_task"]["task_0"]))
        for array, original in originals:
            np.testing.assert_array_equal(array, original)

    def test_target_group_diagnostic_does_not_change_target_generation(self):
        policy = _StevePolicy()
        args = SimpleNamespace(
            policy_train_scope="full_vpt", ppo_gamma=0.99, ppo_gae_lambda=1.0,
            no_ppo_advantage_norm=False, tbptt_loss_normalization="task_episode",
        )
        results = []
        for task, rewards, values in ((0, [0, 1], [0.1, 0.2]), (1, [0, 0, 0], [0.4, 0.5, 0.6])):
            result = self._trajectory_result(task, task, rewards)
            result.update(task_id=f"task_{task}", phase="acquire")
            result["trajectory"].update(
                value_latent=np.asarray([[value, 0, 0] for value in values], dtype=np.float32),
                vpt_image=np.zeros((len(rewards), 2, 2, 3), dtype=np.uint8),
                policy_condition={"text": "oak" if task == 0 else "birch"},
            )
            results.append(result)
        raw_references = []

        def normalize(sequences):
            raw_references[:] = [sequence["advantage"] for sequence in sequences]
            return _normalize_sequence_advantages(sequences)

        module = "beat.minecraft.backend.training.ppo"
        for normalization in ("task_episode", "sequence", "transition"):
            with self.subTest(normalization=normalization):
                args.tbptt_loss_normalization = normalization
                baseline, _ = concat_ppo_trajectories(results, args)
                actual, _ = concat_ppo_trajectories(results, args)
                with patch(module + ".policy_value_norm_from_latent", side_effect=lambda policy, latent, heads, counts: latent[:, 0]) as value:
                    with patch(module + "._target_group_diagnostic", return_value={}):
                        _attach_tbptt_ppo_targets(policy, baseline, args, "cpu")
                    calls_without_diagnostic = value.call_count
                    with patch(module + "._normalize_sequence_advantages", side_effect=normalize), patch(
                        module + "._target_group_diagnostic", wraps=_target_group_diagnostic,
                    ) as diagnostic:
                        metrics = _attach_tbptt_ppo_targets(policy, actual, args, "cpu")
                    self.assertEqual(value.call_count - calls_without_diagnostic, calls_without_diagnostic)
                for raw, reference in zip(diagnostic.call_args.args[1], raw_references):
                    self.assertIs(raw, reference)
                for key in ("old_value", "old_value_norm", "return", "advantage", "loss_weight", "reward"):
                    np.testing.assert_array_equal(actual[key], baseline[key])
                    for observed, expected in zip(actual["sequences"], baseline["sequences"]):
                        np.testing.assert_array_equal(observed[key], expected[key])
                self.assertEqual(actual["sequences"][0]["task_id"], "task_0")
                self.assertEqual(actual["sequences"][0]["phase"], "acquire")
                self.assertEqual(
                    metrics["target_group_diagnostic"]["task_episode_weights_reported"],
                    normalization == "task_episode",
                )

    def test_zero_epoch_tbptt_returns_targets_without_policy_or_adam_update(self):
        policy = torch.nn.Linear(2, 1)
        optimizer = torch.optim.Adam(policy.parameters(), lr=1.0e-6)
        policy(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        policy_before = deepcopy(policy.state_dict())
        optimizer_before = deepcopy(optimizer.state_dict())
        targets = {"target_group_diagnostic": {"by_task": {"wood/birch_log": {"root_count": 1}}}}
        advantage = np.asarray([0.5, -0.5], dtype=np.float32)
        returns = np.asarray([0.2, 0.3], dtype=np.float32)
        data = {"advantage": advantage, "return": returns, "sequences": [{"advantage": advantage}]}
        args = SimpleNamespace(
            policy_train_scope="full_vpt", ppo_epochs=0, ppo_mini_batch_size=4096,
            tbptt_t=64, tbptt_b=1, tbptt_optimizer_b=64,
            tbptt_loss_normalization="task_episode", ppo_post_update_prefix_diagnostic=False,
        )
        module = "beat.minecraft.backend.training.ppo"
        with patch(module + "._attach_tbptt_ppo_targets", return_value=targets) as attach, patch(
            module + ".set_vpt_train_scope",
        ), patch(module + ".vpt_trainable_parameters", return_value=list(policy.parameters())), patch(
            module + "._tbptt_ppo_chunk_loss",
        ) as chunk, patch(module + "._post_update_prefix_diagnostic") as prefix, patch.object(
            optimizer, "step", wraps=optimizer.step,
        ) as step:
            metrics = _train_ppo_tbptt_policy(policy, "multitask", data, args, "cpu", optimizer)
        attach.assert_called_once_with(policy, data, args, "cpu")
        chunk.assert_not_called()
        prefix.assert_not_called()
        step.assert_not_called()
        self.assertEqual(metrics["target_group_diagnostic"], targets["target_group_diagnostic"])
        self.assertEqual(metrics["optimizer_steps"], 0)
        self.assertEqual(metrics["gradient_accumulation_steps"], 0)
        for key, value in policy.state_dict().items():
            torch.testing.assert_close(value, policy_before[key], rtol=0, atol=0)
        optimizer_after = optimizer.state_dict()
        self.assertEqual(optimizer_after["param_groups"], optimizer_before["param_groups"])
        self.assertEqual(optimizer_after["state"].keys(), optimizer_before["state"].keys())
        for index, state in optimizer_after["state"].items():
            for key, value in state.items():
                torch.testing.assert_close(value, optimizer_before["state"][index][key], rtol=0, atol=0)
        self.assertTrue(all(parameter.grad is None for parameter in policy.parameters()))

    def test_detached_critic_preserves_values_and_actor_backbone_gradients(self):
        torch.manual_seed(13)
        policy = _StevePolicy()
        bank = attach_task_heads(policy, num_tasks=1, rank=2, button_actions=4, camera_actions=3)
        with torch.no_grad():
            bank.heads[0].value.bias.fill_(2.0)
        args = SimpleNamespace(
            policy_train_scope="full_vpt", ppo_gamma=0.999, ppo_gae_lambda=1.0,
            no_ppo_advantage_norm=False, ppo_clip_ratio=0.1, value_clip_ratio=0.2,
            value_loss_coef=0.5, kl_coef=0.0, pretrained_kl_coef=0.0,
            entropy_coef=0.0, tbptt_loss_normalization="task_episode",
            ppo_detach_value_backbone=False,
        )
        result = self._trajectory_result(0, 0, [0.0, 0.0, 0.0, 1.0])
        trajectory = result["trajectory"]
        images = np.zeros((4, 2, 2, 3), dtype=np.uint8)
        condition = {"text": "oak", "cond_scale": 2.0}
        with torch.no_grad():
            output = forward_policy(
                policy, policy_input_from_images(policy, torch.as_tensor(images[None]), [condition]),
                head_indices=[0],
            )
        trajectory.update(
            latent=output.pi_latent[0].numpy(), value_latent=output.value_latent[0].numpy(),
            base_buttons=output.logits["buttons"][0].numpy(), base_camera=output.logits["camera"][0].numpy(),
            old_logprob=(output.logits["buttons"][0, :, 0, 0] + output.logits["camera"][0, :, 0, 0]).numpy(),
            vpt_image=images, policy_condition=condition,
        )
        data, _ = concat_ppo_trajectories([result], args)
        _attach_tbptt_ppo_targets(policy, data, args, "cpu")
        chunk_args = (policy, data["sequences"], [0], 0, 4, [None], None, [None], [4], 4, 1, 1.0, args, "cpu")
        attached_loss, attached_metrics, *_ = _tbptt_ppo_chunk_loss(*chunk_args, record_gradient_diagnostic=True)
        self.assertNotIn("first_chunk_gradient_diagnostic", attached_metrics)
        args.ppo_detach_value_backbone = True
        with patch.object(policy.value_head, "normalize", wraps=policy.value_head.normalize) as normalize:
            detached_loss, detached_metrics, *_ = _tbptt_ppo_chunk_loss(*chunk_args, record_gradient_diagnostic=True)
        self.assertEqual(normalize.call_count, 1)
        torch.testing.assert_close(detached_loss, attached_loss)
        self.assertEqual(detached_metrics["value_pred_sum"], attached_metrics["value_pred_sum"])
        diagnostic = detached_metrics["first_chunk_gradient_diagnostic"]
        self.assertEqual(diagnostic["critic_actual_grad_norm"], 0.0)
        self.assertGreater(diagnostic["critic_virtual_grad_norm"], 0.0)
        self.assertGreater(diagnostic["actor_grad_norm"], 0.0)
        self.assertEqual(diagnostic["kl_grad_norm"], 0.0)
        detached_loss.backward()
        self.assertGreater(float(bank.heads[0].value.weight.grad.norm()), 0.0)
        self.assertGreater(float(policy.net.projection.weight.grad.norm()), 0.0)
        self.assertGreater(float(policy.pi_head.buttons.weight.grad.norm()), 0.0)

    def test_post_update_prefix_diagnostic_is_read_only_and_detects_policy_movement(self):
        torch.manual_seed(17)
        policy = _StevePolicy()
        policy.pi_head.buttons = torch.nn.Linear(3, 8641)
        attach_task_heads(policy, num_tasks=1, rank=2, button_actions=864, camera_actions=3)
        args = SimpleNamespace(policy_train_scope="full_vpt", ppo_clip_ratio=0.1)
        results = []
        for index, steps in enumerate([70, 3, 9, 66, 4, 12, 1, 8]):
            result = self._trajectory_result(0, index, [0.0] * steps)
            condition = {"text": "oak" if index % 2 == 0 else "birch", "cond_scale": 2.0}
            images = np.zeros((steps, 2, 2, 3), dtype=np.uint8)
            boundaries = [0, 32, steps] if steps > 32 else [0, steps]
            parts = []
            with torch.no_grad():
                for start, end in zip(boundaries[:-1], boundaries[1:]):
                    output = forward_policy(
                        policy, policy_input_from_images(policy, torch.as_tensor(images[start:end][None]), [condition]),
                        head_indices=[0],
                    )
                    parts.append(apply_action_profiles(output.logits, JARVIS_LOW_LEVEL_ACTION_PROFILE))
            logits = {key: torch.cat([part[key] for part in parts], dim=1)[0] for key in parts[0]}
            result["trajectory"].update(
                old_buttons=compact_action_profile_logits(logits["buttons"], JARVIS_LOW_LEVEL_ACTION_PROFILE).numpy(),
                old_camera=logits["camera"].numpy(),
                old_logprob=(logits["buttons"][:, 0, 0] + logits["camera"][:, 0, 0]).numpy(),
                vpt_image=images, policy_condition=condition, action_profile=JARVIS_LOW_LEVEL_ACTION_PROFILE,
                recurrent_reset_steps=boundaries[1:-1],
            )
            results.append(result)
        data, _ = concat_ppo_trajectories([results[index] for index in [7, 4, 0, 0, 5, 1, 6, 3, 2]], args)
        for sequence in data["sequences"]:
            sequence["advantage"] = np.linspace(-1.0, 1.0, len(sequence["reward"]), dtype=np.float32)
        policy.train()
        policy.value_head.eval()
        policy.net.projection.weight.grad = torch.full_like(policy.net.projection.weight, 0.125)
        modes = [module.training for module in policy.modules()]
        state_before = {key: value.clone() for key, value in policy.state_dict().items()}
        gradients = {key: None if parameter.grad is None else parameter.grad.clone() for key, parameter in policy.named_parameters()}
        rng = torch.random.get_rng_state().clone()
        original_forward = policy.net.forward

        def diagnostic_forward(*values, **kwargs):
            self.assertFalse(torch.is_grad_enabled())
            torch.rand(1)  # Even an RNG-consuming forward must not advance training's RNG.
            return original_forward(*values, **kwargs)

        with patch.object(policy.value_head, "normalize", side_effect=AssertionError("diagnostic normalized values")), patch.object(policy.net, "forward", side_effect=diagnostic_forward):
            identity = _post_update_prefix_diagnostic(policy, data["sequences"], args, "cpu")
            self.assertEqual([row["episode_index"] for row in identity["by_root"]], [0, 2, 4, 6])
            self.assertEqual(identity["transition_count"], 78)
            self.assertAlmostEqual(identity["kl_old_new_mean"], 0.0, places=6)
            self.assertEqual(identity["sample_ratio_clipfrac"], 0.0)
            self.assertLess(identity["stored_logprob_reconstruction_abs_error_max"], 2.0e-6)
            self.assertAlmostEqual(identity["clipped_surrogate_before_mean"], identity["clipped_surrogate_after_mean"], places=6)
            args.ppo_post_update_prefix_roots = 32
            all_roots = _post_update_prefix_diagnostic(policy, data["sequences"], args, "cpu")
            self.assertEqual([row["episode_index"] for row in all_roots["by_root"]], list(range(8)))
            self.assertEqual(all_roots["root_count"], 8)
            self.assertEqual(all_roots["transition_count"], 165)
            self.assertEqual(all_roots["scope"], "first RL-phase prefixes of 8 roots; not full-episode evaluation")
            args.ppo_post_update_prefix_roots = 4
            for key, value in policy.state_dict().items():
                torch.testing.assert_close(value, state_before[key], rtol=0.0, atol=0.0)
            with torch.no_grad():
                policy.pi_head.buttons.bias[0].add_(2.0)
            moved = _post_update_prefix_diagnostic(policy, data["sequences"], args, "cpu")
            self.assertGreater(moved["kl_old_new_mean"], 0.0)
            self.assertGreater(moved["sample_ratio_clipfrac"], 0.0)
        self.assertEqual([module.training for module in policy.modules()], modes)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        for key, parameter in policy.named_parameters():
            if gradients[key] is None:
                self.assertIsNone(parameter.grad)
            else:
                torch.testing.assert_close(parameter.grad, gradients[key], rtol=0.0, atol=0.0)

    def test_guided_latent_and_task_routing(self):
        policy = _StevePolicy()
        bank = attach_task_heads(
            policy,
            num_tasks=2,
            rank=1,
            button_actions=4,
            camera_actions=3,
        )
        embeddings = torch.tensor([[1.0, 2.0, 3.0], [2.0, 1.0, 0.5]])
        policy_input = {
            "image": torch.zeros(2, 1, 2, 2, 3, dtype=torch.uint8),
            "condition": {"mineclip_embeds": embeddings, "cond_scale": 2.0},
        }
        output = forward_policy(
            policy,
            policy_input,
            head_indices=torch.tensor([0, 1]),
        )
        torch.testing.assert_close(output.pi_latent[:, 0], embeddings * 3.0)
        conditioned = policy.pi_head(embeddings)
        unconditioned = policy.pi_head(torch.zeros_like(embeddings))
        expected_buttons = torch.log_softmax(
            3.0 * conditioned["buttons"] - 2.0 * unconditioned["buttons"],
            dim=-1,
        ).unsqueeze(1)
        torch.testing.assert_close(output.base_logits["buttons"], expected_buttons)
        torch.testing.assert_close(output.logits["buttons"], output.base_logits["buttons"])

        with torch.no_grad():
            bank.heads[1].down.weight.copy_(torch.tensor([[1.0, 0.0, 0.0]]))
            bank.heads[1].buttons_up.weight[0, 0] = 1.0
        routed = forward_policy(
            policy,
            policy_input,
            head_indices=torch.tensor([0, 1]),
        )
        torch.testing.assert_close(routed.logits["buttons"][0], routed.base_logits["buttons"][0])
        self.assertFalse(torch.allclose(routed.logits["buttons"][1], routed.base_logits["buttons"][1]))

    def test_scope_freezes_shared_steve_and_checkpoint_rebuilds_bank(self):
        policy = _StevePolicy()
        bank = attach_task_heads(
            policy,
            num_tasks=3,
            rank=2,
            button_actions=4,
            camera_actions=3,
        )
        names = set(set_vpt_train_scope(policy, "task_heads", include_value_head=True))
        self.assertTrue(names)
        self.assertTrue(all(name.startswith("task_heads.") for name in names))
        for name, parameter in policy.named_parameters():
            self.assertEqual(parameter.requires_grad, name.startswith("task_heads."))

        with torch.no_grad():
            bank.heads[2].buttons_up.weight.fill_(0.25)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "heads.pt"
            save_checkpoint(
                path,
                vpt_policy=policy,
                vpt_train_scope="task_heads",
                metadata={},
            )
            restored = _StevePolicy()
            load_vpt_state_from_checkpoint(restored, path)
        restored_bank = task_head_bank(restored)
        self.assertEqual(restored_bank.config(), bank.config())
        torch.testing.assert_close(
            restored_bank.heads[2].buttons_up.weight,
            bank.heads[2].buttons_up.weight,
        )

    def test_mixed_head_ppo_uses_cached_base_and_leaves_unseen_head_untouched(self):
        policy = _StevePolicy()
        bank = attach_task_heads(
            policy,
            num_tasks=3,
            rank=2,
            button_actions=4,
            camera_actions=3,
        )
        args = SimpleNamespace(
            policy_train_scope="task_heads",
            ppo_gamma=0.99,
            ppo_gae_lambda=0.95,
            no_ppo_advantage_norm=False,
            ppo_mini_batch_size=4,
            ppo_micro_batch_size=2,
            ppo_epochs=2,
            ppo_clip_ratio=0.2,
            value_clip_ratio=0.2,
            value_loss_coef=0.5,
            kl_coef=0.01,
            pretrained_kl_coef=0.1,
            entropy_coef=0.0,
            grad_clip=1.0,
        )
        results = []
        generator = torch.Generator().manual_seed(3)
        for task_index in (0, 1):
            latent = torch.randn(2, 3, generator=generator)
            with torch.no_grad():
                base = policy.pi_head(latent)
            buttons = np.zeros((2, 1), dtype=np.int64)
            camera = np.zeros((2, 1), dtype=np.int64)
            old_logprob = (
                base["buttons"][:, 0, 0] + base["camera"][:, 0, 0]
            ).numpy().astype(np.float32)
            results.append(
                {
                    "episode_score": 1.0,
                            "benchmark_case": {"task_index": task_index},
                    "trajectory": {
                        "latent": latent.numpy().astype(np.float16),
                        "aux": np.zeros((2, 1), dtype=np.float32),
                        "base_buttons": base["buttons"].numpy().astype(np.float16),
                        "base_camera": base["camera"].numpy().astype(np.float16),
                        "old_buttons": base["buttons"].numpy().astype(np.float16),
                        "old_camera": base["camera"].numpy().astype(np.float16),
                        "buttons": buttons,
                        "camera": camera,
                        "old_logprob": old_logprob,
                        "reward": np.asarray([1.0, 0.5], dtype=np.float32),
                        "task_index": task_index,
                    },
                }
            )
        data, _metrics = concat_ppo_trajectories(results, args)
        np.testing.assert_array_equal(data["task_index"], np.asarray([0, 0, 1, 1]))
        shared_before = policy.net.projection.weight.detach().clone()
        unseen_before = {
            key: value.detach().clone()
            for key, value in bank.heads[2].state_dict().items()
        }
        optimizer = torch.optim.AdamW(
            vpt_trainable_parameters(policy, "task_heads", include_value_head=True),
            lr=1.0e-2,
        )
        metrics = train_ppo_policy(
            policy,
            "mixed_tasks",
            data,
            args,
            "cpu",
            optimizer,
        )
        torch.testing.assert_close(policy.net.projection.weight, shared_before)
        for key, value in bank.heads[2].state_dict().items():
            torch.testing.assert_close(value, unseen_before[key])
        self.assertGreater(metrics["pretrained_kl"], 0.0)

    def test_full_ppo_replays_condition_shared_head_and_memory_reset(self):
        torch.manual_seed(7)
        policy = _StevePolicy()
        attach_task_heads(policy, num_tasks=2, rank=2, button_actions=4, camera_actions=3)
        args = SimpleNamespace(
            policy_train_scope="full_vpt", rl_algorithm="ppo", vpt_lr=1.0e-5,
            task_head_lr=1.0e-4, vpt_weight_decay=0.0,
            ppo_gamma=0.99, ppo_gae_lambda=1.0, no_ppo_advantage_norm=False,
            ppo_mini_batch_size=4096, ppo_epochs=1, ppo_clip_ratio=0.1,
            value_clip_ratio=0.2, value_loss_coef=0.5, kl_coef=0.01,
            pretrained_kl_coef=0.0, entropy_coef=0.0, grad_clip=1.0,
            tbptt_t=64, tbptt_b=1, tbptt_optimizer_b=32,
            tbptt_loss_normalization="task_episode",
        )
        results = []
        for task_index, text, steps in [(30, "oak", 603), (71, "birch", 5)]:
            condition = {"text": text, "cond_scale": 2.0}
            images = np.zeros((steps, 2, 2, 3), dtype=np.uint8)
            trajectory = {key: [] for key in ("latent", "value_latent", "base_buttons", "base_camera", "old_buttons", "old_camera", "old_logprob")}
            state = None
            with torch.no_grad():
                for step in range(steps):
                    if step == 600:
                        state = None
                    output = forward_policy(
                        policy,
                        policy_input_from_images(policy, torch.as_tensor(images[step : step + 1][None]), [condition]),
                        state,
                        head_indices=[0],
                    )
                    state = output.state_out
                    for key, value in (
                        ("latent", output.pi_latent), ("value_latent", output.value_latent),
                        ("base_buttons", output.base_logits["buttons"]), ("base_camera", output.base_logits["camera"]),
                        ("old_buttons", output.logits["buttons"]), ("old_camera", output.logits["camera"]),
                    ):
                        trajectory[key].append(value[0].numpy())
                    trajectory["old_logprob"].append((output.logits["buttons"][0, 0, 0, 0] + output.logits["camera"][0, 0, 0, 0]).numpy().reshape(1))
            trajectory = {key: np.concatenate(values) for key, values in trajectory.items()}
            trajectory.update(
                aux=np.zeros((steps, 1), dtype=np.float32), vpt_image=images,
                buttons=np.zeros((steps, 1), dtype=np.int64), camera=np.zeros((steps, 1), dtype=np.int64),
                reward=np.asarray([0.0] * (steps - 1) + [1.0], dtype=np.float32),
                task_index=task_index, head_index=0, policy_condition=condition,
                recurrent_reset_steps=[600] if steps > 600 else [],
            )
            results.append({"episode_score": 1.0, "episode_index": task_index, "trajectory": trajectory})
        data, _ = concat_ppo_trajectories(results, args)
        self.assertEqual(set(data["task_index"].tolist()), {30, 71})
        self.assertEqual(set(data["head_index"].tolist()), {0})
        np.testing.assert_array_equal(data["loss_weight"], np.ones(608, dtype=np.float32))
        _attach_tbptt_ppo_targets(policy, data, args, "cpu")
        conditional = torch.as_tensor(data["value_latent"])
        expected = policy.task_heads.value_norm(conditional, torch.zeros(len(conditional), dtype=torch.long)).detach().numpy().reshape(-1)
        np.testing.assert_allclose(data["old_value_norm"], expected, rtol=1.0e-6, atol=1.0e-6)
        # Resetting policy memory at 600 must not erase reward at step 602.
        self.assertGreater(data["sequences"][0]["return"][599], 0.0)
        before = policy.net.projection.weight.detach().clone()
        optimizer = _build_policy_optimizers(policy, args)["policy"]
        metrics = train_ppo_policy(policy, "shared", data, args, "cpu", optimizer)
        self.assertLess(metrics["behavior_logprob_abs_error_before_max"], 1.0e-5)
        self.assertAlmostEqual(metrics["behavior_ratio_before_mean"], 1.0, places=5)
        self.assertGreater(metrics["backbone_grad_norm"], 0.0)
        self.assertFalse(torch.equal(before, policy.net.projection.weight))

    def test_separate_critic_lr_covers_parameters_clone_and_optimizer_resume(self):
        policy = _StevePolicy()
        bank = attach_task_heads(policy, num_tasks=1, rank=2, button_actions=4, camera_actions=3)
        set_vpt_train_scope(policy, "full_vpt", include_value_head=True)
        args = SimpleNamespace(
            rl_algorithm="ppo", policy_train_scope="full_vpt", vpt_lr=2.0e-6,
            task_head_lr=2.0e-6, critic_lr=2.0e-5, vpt_weight_decay=0.04,
            override_optimizer_hparams=False,
        )
        optimizers = _build_policy_optimizers(policy, args)
        optimizer = optimizers["policy"]
        groups = {group["name"]: group for group in optimizer.param_groups}
        self.assertEqual(list(groups), ["backbone", "heads", "critic"])
        self.assertEqual([group["lr"] for group in groups.values()], [2.0e-6, 2.0e-6, 2.0e-5])
        parameter_ids = [id(param) for group in groups.values() for param in group["params"]]
        self.assertEqual(len(parameter_ids), len(set(parameter_ids)))
        self.assertEqual(set(parameter_ids), {id(param) for param in vpt_trainable_parameters(policy, "full_vpt", include_value_head=True)})
        for name, param in policy.named_parameters():
            if not param.requires_grad:
                self.assertNotIn(id(param), parameter_ids)
                continue
            expected = (
                "critic" if name.startswith("value_head.") or (name.startswith("task_heads.") and ".value." in name)
                else "heads" if name.startswith("task_heads.") else "backbone"
            )
            self.assertIn(id(param), {id(item) for item in groups[expected]["params"]})
        sum(param.sum() for param in policy.parameters() if param.requires_grad).backward()
        optimizer.step()
        parent = bank.heads[0].down.weight
        moment = optimizer.state[parent]["exp_avg"].clone()
        index = clone_policy_head(policy, optimizer, 0)
        torch.testing.assert_close(optimizer.state[parent]["exp_avg"], moment)
        for name, param in bank.heads[index].named_parameters():
            group = groups["critic" if name.startswith("value.") else "heads"]
            self.assertIn(id(param), {id(item) for item in group["params"]})
            self.assertNotIn(param, optimizer.state)
        optimizer.zero_grad(set_to_none=True)
        sum(param.sum() for param in policy.parameters() if param.requires_grad).backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as directory:
            save_optimizer_checkpoint(Path(directory) / "optimizer_latest.pt", optimizers, {"global_epoch": 1})
            restored = deepcopy(policy)
            changed_args = SimpleNamespace(**vars(args))
            changed_args.vpt_lr, changed_args.task_head_lr, changed_args.critic_lr = 4.0e-6, 5.0e-6, 3.0e-5
            restored_optimizers = _build_policy_optimizers(restored, changed_args)
            resume = load_optimizer_checkpoint(Path(directory) / "latest.pt", restored_optimizers, device="cpu")
            metadata = _prepare_optimizer_hparams_after_resume(restored_optimizers, changed_args, resume)
            restored_optimizer = restored_optimizers["policy"]
            self.assertEqual(metadata["optimizer_hparams_source"], "optimizer_checkpoint")
            self.assertEqual([group["lr"] for group in restored_optimizer.param_groups], [2.0e-6, 2.0e-6, 2.0e-5])
            for original_group, restored_group in zip(optimizer.param_groups, restored_optimizer.param_groups):
                self.assertEqual(len(original_group["params"]), len(restored_group["params"]))
                for original_param, restored_param in zip(original_group["params"], restored_group["params"]):
                    for key, value in optimizer.state[original_param].items():
                        torch.testing.assert_close(restored_optimizer.state[restored_param][key], value)
            changed_args.override_optimizer_hparams = True
            _prepare_optimizer_hparams_after_resume(restored_optimizers, changed_args, resume)
            metrics = _optimizer_hparam_metrics(restored_optimizer)
            self.assertEqual(metrics["learning_rate_backbone"], 4.0e-6)
            self.assertEqual(metrics["learning_rate_heads"], 5.0e-6)
            self.assertEqual(metrics["learning_rate_critic"], 3.0e-5)

    def test_clone_preserves_existing_optimizer_state_and_checkpoint_routes(self):
        policy = _StevePolicy()
        bank = attach_task_heads(policy, num_tasks=2, rank=2, button_actions=4, camera_actions=3)
        set_vpt_train_scope(policy, "full_vpt", include_value_head=True)
        args = SimpleNamespace(rl_algorithm="ppo", policy_train_scope="full_vpt", vpt_lr=1.0e-5, task_head_lr=1.0e-4, vpt_weight_decay=0.0)
        optimizer = _build_policy_optimizers(policy, args)["policy"]
        sum(parameter.sum() for parameter in policy.parameters() if parameter.requires_grad).backward()
        optimizer.step()
        parent = bank.heads[0].down.weight
        moment = optimizer.state[parent]["exp_avg"].clone()
        index = clone_policy_head(policy, optimizer, 0)
        self.assertEqual(index, 2)
        torch.testing.assert_close(bank.heads[2].down.weight, parent)
        torch.testing.assert_close(optimizer.state[parent]["exp_avg"], moment)
        self.assertNotIn(bank.heads[2].down.weight, optimizer.state)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1.0e-5, 1.0e-4])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "full.pt"
            save_checkpoint(checkpoint, vpt_policy=policy, vpt_train_scope="full_vpt", include_value_head=True, metadata={})
            restored = _StevePolicy()
            attach_task_heads(restored, num_tasks=1, rank=2, button_actions=4, camera_actions=3)
            load_vpt_state_from_checkpoint(restored, checkpoint)
            self.assertEqual(len(restored.task_heads.heads), 3)
            torch.testing.assert_close(restored.net.projection.weight, policy.net.projection.weight)


if __name__ == "__main__":
    unittest.main()
