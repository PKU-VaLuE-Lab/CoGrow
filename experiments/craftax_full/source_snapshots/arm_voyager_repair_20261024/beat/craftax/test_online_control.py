"""Checks for budgeted online experiments and lossless learner recovery."""
import json
from pathlib import Path
import tempfile
import unittest

from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from beat.craftax.model import PhaseActorCritic, apply_policy, initial_memory
from beat.craftax.online import CONTROL_KEYS, RECOVERY_MAGIC, read_recovery, restore_recovery, save_recovery, transfer_compatible_parameters
from beat.craftax.online_control import progress_summary, review_delay, validate_controls
from beat.craftax.train import RunnerState


class OnlineControlTest(unittest.TestCase):
    def test_adding_memory_preserves_learned_policy_outputs(self):
        old = PhaseActorCritic(3, 2, layer_width=8)
        new = PhaseActorCritic(3, 2, layer_width=8, architecture="gru_memory")
        observations = jax.random.normal(jax.random.PRNGKey(1), (4, 5))
        ids = jnp.asarray([0, 1, 0, 1])
        params = old.init(jax.random.PRNGKey(2), observations, ids)
        target = new.init(jax.random.PRNGKey(3), observations, ids)
        migrated = transfer_compatible_parameters(params, target)
        memory = tuple(jnp.ones_like(m) for m in initial_memory(new, 4))
        expected = old.apply(params, observations, ids)
        actual = apply_policy(new, migrated, observations, ids, memory)
        for a, b in zip(expected, actual[:2], strict=True):
            np.testing.assert_allclose(a, b, atol=1e-7, rtol=1e-6)

    def test_rejects_invalid_controls_before_learner_mutation(self):
        for changes in ({"gamma": 1}, {"gamma": float("nan")},
                        {"learning_rate": 0}, {"add_native_reward": 1},
                        {"frontier_reset_probability": 1.1},
                        {"health_penalty_scale": -1}, {"entropy_coef": True},
                        {"total_frames": 900_000_000}, {"env_id": "other"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_controls(changes, CONTROL_KEYS)
        validate_controls({"gamma": .999, "add_native_reward": False,
                           "gae_lambda": 1, "health_penalty_scale": 0}, CONTROL_KEYS)

    def test_review_budget_and_progress_use_frame_exposure(self):
        self.assertEqual(review_delay({}, 50, 30, 100), 50)
        self.assertEqual(review_delay({"review_after_frames": 1}, 50, 30, 100), 30)
        self.assertEqual(review_delay({"review_after_frames": 1000}, 50, 30, 100), 100)
        for value in (0, True, 30.5, "30"):
            with self.assertRaises(ValueError):
                review_delay({"review_after_frames": value}, 50, 30, 100)
        rows = [dict(total_frames=i*10, success_rate=p)
                for i, p in enumerate((.1, .2, .3, .4, .5, .6), 1)]
        summary = progress_summary(rows, 30)
        self.assertEqual(summary["evaluations_since"], 3)
        self.assertAlmostEqual(summary["change"], .3)
        self.assertIsNone(progress_summary(rows, 0)["baseline_mean"])

    def test_recovery_preserves_next_optimizer_step_and_rng(self):
        params = {"weights": jnp.arange(6, dtype=jnp.float32).reshape(2, 3)}
        tx = optax.adam(optax.linear_schedule(.01, 0., 100))
        state = TrainState.create(apply_fn=lambda *args: None, params=params, tx=tx)
        state = state.apply_gradients(grads=jax.tree.map(jnp.ones_like, params))
        simulator = {"position": jnp.arange(4), "health": jnp.full(4, 7.)}
        runner = RunnerState(simulator, jnp.ones((4, 5)), jnp.zeros(4, dtype=jnp.int32),
                             simulator, jnp.asarray([1, 0, 1, 0], dtype=bool),
                             jax.random.PRNGKey(71), (jnp.ones((4, 8)),), ())
        window = {"counts": np.asarray([2**33], dtype=np.float64)}
        metadata = dict(total_frames=32, focus_frames=16, config_values={"gamma": .99})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"recovery.msgpack"
            save_recovery(path, state, runner, window, metadata)
            self.assertTrue(path.read_bytes().startswith(RECOVERY_MAGIC))
            payload = read_recovery(path)
            legacy = Path(tmp)/"legacy.msgpack"
            legacy.write_bytes(serialization.msgpack_serialize(payload))
            self.assertEqual(read_recovery(legacy)["metadata"], payload["metadata"])
            restored, resumed, restored_window = restore_recovery(payload, state, runner)
        self.assertEqual(json.loads(payload["metadata"]), metadata)
        np.testing.assert_array_equal(restored_window["counts"], window["counts"])
        for expected, actual in zip(jax.tree.leaves(runner), jax.tree.leaves(resumed), strict=True):
            np.testing.assert_array_equal(actual, expected)
        gradients = lambda key: {"weights": jax.random.normal(key, (2, 3))}
        next_state = state.apply_gradients(grads=gradients(runner.rng))
        next_restored = restored.apply_gradients(grads=gradients(resumed.rng))
        for expected, actual in zip(jax.tree.leaves(next_state), jax.tree.leaves(next_restored), strict=True):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
