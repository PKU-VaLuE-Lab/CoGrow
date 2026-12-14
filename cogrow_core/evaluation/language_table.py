"""Evaluate saved Language Table policies on fresh task episodes."""
import json
import sys

from cogrow_core.evaluation import checkpoint_args, save_result
from cogrow_core.routing import ROOT
from cogrow_core.routing.language_table import METHODS, TASKS


def evaluate(model, env, curriculum, *, episodes, seed):
    """Evaluate exact reset seeds; ignore auto-reset episodes after first done."""
    import numpy as np

    env.env_method("set_curriculum", curriculum)
    successes = []
    lengths = []
    goal_distances = []
    phase_frames = np.zeros(3, dtype=np.int64)
    phase_completions = np.zeros(3, dtype=np.int64)
    phase_attempts = np.zeros(3, dtype=np.int64)
    actual_steps = 0
    for offset in range(0, episodes, env.num_envs):
        env.seed(seed + offset)
        obs = env.reset()
        active = np.arange(env.num_envs) < min(env.num_envs, episodes - offset)
        seen = np.zeros((env.num_envs, 3), dtype=bool)
        for step in range(1, 201):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, infos = env.step(action)
            actual_steps += env.num_envs
            for index in np.flatnonzero(active):
                info = infos[index]
                phase = int(info["phase_id"])
                seen[index, phase] = True
                phase_frames[phase] += 1
                phase_completions[phase] += int(info["phase_completed"])
                if done[index]:
                    successes.append(bool(info["is_success"]))
                    lengths.append(step)
                    goal_distances.append(float(info["goal_distance"]))
                    phase_attempts += seen[index]
                    active[index] = False
            if not active.any():
                break
    return {
        "episodes": len(successes), "successes": sum(successes),
        "success_rate": float(np.mean(successes)),
        "mean_episode_length": float(np.mean(lengths)),
        "mean_final_goal_distance": float(np.mean(goal_distances)),
        "phase_frames": phase_frames.tolist(),
        "phase_completions": phase_completions.tolist(),
        "phase_attempts": phase_attempts.tolist(),
        "evaluation_environment_steps": actual_steps,
        "reset_seed_start": seed,
    }


def main():
    args = checkpoint_args(__doc__, TASKS, METHODS)
    checkpoint = args.checkpoint / "final.zip" if args.checkpoint.is_dir() else args.checkpoint
    syllabus = checkpoint.with_name(f"{checkpoint.stem}_curriculum.json")
    if not checkpoint.is_file() or not syllabus.is_file():
        raise FileNotFoundError(f"Expected a policy and its saved curriculum: {checkpoint}, {syllabus}")
    curriculum = json.loads(syllabus.read_text())
    if curriculum["task"] != args.task:
        raise ValueError(f"Checkpoint belongs to task {curriculum['task']}")
    config = checkpoint.parent / "config.json"
    if config.is_file() and json.loads(config.read_text())["method"] != args.method:
        raise ValueError("Requested method differs from the training configuration")

    sys.path.insert(0, str(ROOT / "language_table"))
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv
    from cogrow.language_table.train import TEST_SEED, make_env

    learner = SAC if args.method == "sac" else PPO
    model = learner.load(checkpoint, device="cpu")
    env = DummyVecEnv([make_env(args.task, curriculum)])
    try:
        scores = evaluate(model, env, curriculum, episodes=args.episodes, seed=TEST_SEED + 10_000 * args.seed)
    finally:
        env.close()
    save_result(args.output / "evaluation.json", env="language_table", task=args.task,
                method=args.method, seed=args.seed, checkpoint=checkpoint, **scores)


if __name__ == "__main__":
    main()
