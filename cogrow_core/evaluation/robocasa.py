"""Evaluate saved RoboCasa kitchen policies on fresh task episodes."""
import json
from pathlib import Path
import sys

from cogrow_core.evaluation import checkpoint_args, save_result
from cogrow_core.routing import ROOT
from cogrow_core.routing.robocasa import METHODS, TASKS
from experiments.robocasa_paper import paper_runtime


def evaluate(model, env, curriculum, config, episodes, seed, *, deterministic=False):
    """Fixed fresh-start seeds, stochastic actions, independent learner RNG."""
    import random
    import numpy as np
    import torch

    if hasattr(env, "evaluate_parallel"):
        return env.evaluate_parallel(model, curriculum, config, episodes, seed)
    states = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.set_curriculum(curriculum, config)
    successes, lengths, phase_frames = [], [], np.zeros(3, dtype=int)
    metric_sums = {key: 0.0 for key in env._metrics}
    executed = 0
    try:
        for index in range(episodes):
            # A declared per-episode seed makes serial/parallel evaluation identical.
            random.seed(seed + index)
            np.random.seed(seed + index)
            torch.manual_seed(seed + index)
            obs, _ = env.reset(seed=seed + index)
            success = False
            for steps in range(1, env.horizon + 1):
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, _, terminated, truncated, info = env.step(action)
                phase_frames[info["phase_id"]] += 1
                for key in metric_sums:
                    metric_sums[key] += float(info["metrics"][key])
                executed += 1
                success |= bool(info["is_success"])
                if success or terminated or truncated:
                    break
            successes.append(success)
            lengths.append(steps)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.random.set_rng_state(states[2])
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)
    return dict(
        episodes=episodes,
        successes=sum(successes),
        success_rate=float(np.mean(successes)),
        mean_episode_length=float(np.mean(lengths)),
        phase_frames=phase_frames.tolist(),
        mean_metrics={k: v / max(1, executed) for k, v in metric_sums.items()},
        environment_steps=executed,
        seed_start=seed,
    )


def checkpoint_settings(checkpoint, task, method, cfg):
    directory = checkpoint.parent
    resume = directory / "resume.json"
    aliases = {"fixed": "ppo-prior", "prior": "ppo-prior", "vlm": "ppo-prior", "pqn": "pqn-ac"}
    for filename in ("job.json", "resume.json", "settings.json"):
        record = directory / filename
        if record.is_file():
            meta = json.loads(record.read_text())
            if meta["task"] != task:
                raise ValueError(f"{record} records task {meta['task']}")
            saved_method = aliases.get(meta.get("method"), meta.get("method"))
            if saved_method and saved_method != method:
                raise ValueError(f"{record} records method {saved_method}")
            break
    special = (directory / "protocol.json").is_file()
    if special and (task, method) not in paper_runtime.FRESH:
        raise ValueError(f"Unexpected special training protocol for {task} with {method}")
    protocol = json.loads((directory / "protocol.json").read_text()) if special else None
    horizon = protocol["environment_config"]["horizon"] if special else cfg["horizon"]

    paths = [directory / f"{checkpoint.stem}_settings.json"]
    if checkpoint.stem == "initial_step0" and special:
        paths.append(directory / "initial_settings.json")
    if method != "cogrow":
        paths.append(directory / "policy_settings.json")
        if resume.is_file():
            paths.append(directory.parent / "initial/last_settings.json")
            parent = json.loads(resume.read_text()).get("parent_checkpoint")
            if parent:
                paths.append(Path(parent).with_name("last_settings.json"))
    for path in paths:
        if path.is_file():
            state = json.loads(path.read_text())
            break
    else:
        if method not in ("pqn-ac", "ppo"):
            raise FileNotFoundError(f"Missing settings paired with {checkpoint}")
        state = dict(curriculum=cfg["initial_curriculum"], config=cfg["initial_config"])
    if state["curriculum"]["task"] != task:
        raise ValueError("Task differs from the policy's saved curriculum")
    return state["curriculum"], state["config"], horizon, special


def main():
    args = checkpoint_args(__doc__, TASKS, METHODS)
    checkpoint = args.checkpoint
    if checkpoint.is_dir():
        if (checkpoint / "final").is_dir():
            checkpoint /= "final"
        checkpoint /= "last.pt" if args.method == "pqn-ac" else "last.zip"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing policy checkpoint: {checkpoint}")
    cfg = paper_runtime.settings(args.task)
    curriculum, config, horizon, special = checkpoint_settings(checkpoint, args.task, args.method, cfg)
    paper_runtime.activate(args.task)
    cls = paper_runtime.environment_class(args.task)
    shaped = args.method in ("cogrow", "ppo-prior")
    variants = ROOT / "experiments/robocasa_paper/variants"
    if special and args.task == "TurnOffStove":
        variant, _ = paper_runtime.FRESH[args.task, args.method]
        sys.path.insert(0, str(variants / variant))
        from reachable_stove import ReachableStoveOff
        cls = ReachableStoveOff
    elif "Stove" in args.task and shaped and (checkpoint.parent / "resume.json").is_file():
        from experiments.robocasa_paper.variants.support import native_stove
        cls = native_stove(cls)

    if args.method == "pqn-ac":
        from experiments.robocasa_paper.study_pqn import PQNAC
        model = PQNAC.load(checkpoint, device="cpu")
    else:
        from stable_baselines3 import PPO
        model = PPO.load(checkpoint, device="cpu")
    # The study uses disjoint seed blocks for the original tasks. This evaluation
    # reserves additional blocks for users who request an independent repeat.
    seed = 73_100_000 + 10_000 * paper_runtime.TEST_SEED_INDEX[args.task] + 1_000_000 * args.seed
    env = cls(args.task, curriculum, config, reward_mode="curriculum" if shaped else "sparse",
              horizon=horizon, training=False, seed=seed)
    try:
        scores = evaluate(model, env, curriculum, config, args.episodes, seed,
                          deterministic=args.method == "pqn-ac")
    finally:
        env.close()
    save_result(args.output / "evaluation.json", env="robocasa", task=args.task,
                method=args.method, seed=args.seed, checkpoint=checkpoint, **scores)


if __name__ == "__main__":
    main()
