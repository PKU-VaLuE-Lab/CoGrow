"""PQN with local metrics and complete inference checkpoints, including BatchRenorm state."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from cogrow import ROOT

PARAMETERS = dict(
    TOTAL_TIMESTEPS=800_000_000, TOTAL_TIMESTEPS_DECAY=800_000_000,
    NUM_ENVS=1024, NUM_STEPS=1, EPS_START=0.1, EPS_FINISH=0.005, EPS_DECAY=0.2,
    NUM_MINIBATCHES=1, NUM_EPOCHS=1, NORM_INPUT=True, NORM_TYPE="layer_norm",
    HIDDEN_SIZE=1024, NUM_LAYERS=4, LR=1e-4, MAX_GRAD_NORM=1.0,
    LR_LINEAR_DECAY=True, REW_SCALE=1.0, GAMMA=0.99, Q_LAMBDA=False, LAMBDA=0,
    ENV_NAME="Craftax-Symbolic-v1", USE_OPTIMISTIC_RESETS=True,
    OPTIMISTIC_RESET_RATIO=16, LOG_ACHIEVEMENTS=True, WANDB_LOG_INTERVAL=100,
    TEST_DURING_TRAINING=False, TEST_NUM_ENVS=256, WANDB_MODE="offline",
)


def source():
    import importlib.util
    directory = ROOT / "third_party/craftax_baselines"
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location("cogrow_pqn_learner", directory / "pqn.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run(seed: int, output: Path):
    import jax
    import numpy as np
    from flax import serialization
    learner = source()
    output.mkdir(parents=True, exist_ok=True)
    config = dict(PARAMETERS, SEED=seed)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def log(metrics, **unused):
        row = {k: np.asarray(v).tolist() for k, v in metrics.items()}
        with (output / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")

    def checkpoint(params, batch_stats, steps):
        payload = dict(params=params, batch_stats=batch_stats, config=config, steps=int(steps))
        path = output / "checkpoints" / f"{int(steps):012d}.msgpack"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(serialization.msgpack_serialize(serialization.to_state_dict(payload)))

    learner.wandb.log = log
    train = learner.make_train(config, checkpoint_callback=checkpoint)
    result = jax.block_until_ready(jax.jit(train)(jax.random.PRNGKey(seed)))
    state = result["runner_state"][0]
    checkpoint(jax.device_get(state.params), jax.device_get(state.batch_stats), state.timesteps)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.seed, args.output.resolve())
