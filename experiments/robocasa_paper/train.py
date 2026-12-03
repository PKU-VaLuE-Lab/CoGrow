"""Launch the nine-task study's initial training phase on a Linux host."""
import argparse
import csv
import json
from pathlib import Path

from paper_runtime import TASKS, TEST_SEED_INDEX, activate, environment_class, set_prior, settings


def recorder(filename):
    import numpy as np
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnvWrapper

    class EpisodeRecorder(VecEnvWrapper):
        def __init__(self, factories):
            self.stream = filename.open("x", newline="", buffering=1)
            self.rows = csv.writer(self.stream)
            self.rows.writerow(("steps", "worker", "native", "objective", "length"))
            try:
                super().__init__(SubprocVecEnv(factories, start_method="fork"))
            except BaseException:
                self.stream.close()
                raise
            self.steps = 0
            self.values = np.zeros((self.num_envs, 3))

        def reset(self):
            self.values.fill(0)
            return self.venv.reset()

        def step_wait(self):
            obs, rewards, dones, infos = self.venv.step_wait()
            self.steps += self.num_envs
            for worker, info in enumerate(infos):
                native = info.get("native_reward", float(info["is_success"]))
                self.values[worker] += (native, float(rewards[worker]), 1)
                if dones[worker]:
                    self.rows.writerow((self.steps, worker, *self.values[worker]))
                    self.values[worker] = 0
            return obs, rewards, dones, infos

        def close(self):
            try:
                self.venv.close()
            finally:
                self.stream.close()

    def make(factories, **_kwargs):
        return EpisodeRecorder(factories)
    return make


def train_ppo(args, cfg, workers, evaluation_seed):
    from cogrow.robocasa import informed_planner
    from cogrow.robotics import paper_train

    experiment = cfg["experiment"]
    experiment["learner"]["n_steps"] *= cfg["num_envs"] // workers
    if args.method in ("ppo-prior", "cogrow"):
        set_prior(args.task, experiment)
    original_call = informed_planner.run_codex_json
    def call_planner(prompt, **kwargs):
        schedule = (
            "\nStudy schedule: development rollouts are disabled. Use training-only progress, contacts, "
            "phase transitions and completed-episode counts. You may revise at the first review "
            "when training evidence identifies a bottleneck; no development checkpoints are required. "
            "Continuing training is valid when evidence is weak or progress is improving."
        )
        return original_call(prompt + schedule, **kwargs)
    informed_planner.run_codex_json = call_planner
    paper_train.SubprocVecEnv = recorder(args.output / "native_episodes.csv")
    method = {"ppo": "ppo", "ppo-prior": "fixed", "cogrow": "cogrow"}[args.method]
    argv = ["--benchmark", "robocasa", "--task", args.task, "--method", method,
            "--robocasa-interface", cfg["robocasa_interface"], "--output", str(args.output),
            "--device", "cpu", "--total-steps", str(args.steps), "--seed", "0",
            "--num-envs", str(workers), "--horizon", str(cfg["horizon"]),
            "--eval-interval", str(args.steps + 1), "--dev-episodes", "0",
            "--dev-seed-base", str(evaluation_seed - 500000), "--final-episodes", "64",
            "--final-seed-base", str(evaluation_seed), "--eval-workers", "1",
            "--planner-max-calls", "3", "--planner-review-trigger", "rollout", "--model", args.model]
    paper_train.main(argv, experiment=experiment)


def train_pqn(args, cfg, workers, evaluation_seed):
    import torch
    from stable_baselines3.common.logger import configure
    from cogrow.robotics import paper_train
    from study_pqn import PQNAC

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cls = environment_class(args.task)
    def make(index, training=True):
        return cls(args.task, cfg["initial_curriculum"], cfg["initial_config"], reward_mode="sparse",
                   horizon=cfg["horizon"], training=training, seed=index)
    class Observer:
        def observe(self, infos, dones, learner):
            pass
        def maybe_development(self, learner):
            pass
    args.output.mkdir(parents=True, exist_ok=False)
    env = recorder(args.output / "native_episodes.csv")([lambda i=i: make(i) for i in range(workers)])
    try:
        model = PQNAC(env, seed=0, total_steps=args.steps, device="cpu", raw_features=False)
        model.logger = configure(str(args.output / "training"), ["csv"])
        model.learn(args.steps, Observer())
        model.save(args.output / "last")
        evaluation = make(99123, False)
        try:
            score = paper_train.evaluate(model, evaluation, cfg["initial_curriculum"],
                                         cfg["initial_config"], 64, evaluation_seed)
        finally:
            evaluation.close()
        result = {"episodes": 64, "success_rate": score["success_rate"], "selected_frame": model.num_timesteps}
        (args.output / "final_test.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--method", required=True, choices=("ppo", "ppo-prior", "pqn-ac", "cogrow"))
    p.add_argument("--steps", type=int, default=196608, help="initial phase interaction budget")
    p.add_argument("--output", required=True, type=Path, help="new run directory")
    p.add_argument("--model", default="gpt-6-astra", help="planner model for CoGrow")
    args = p.parse_args()
    if args.steps <= 0:
        p.error("--steps must be positive")
    if args.output.exists():
        p.error("--output already exists")
    cfg = settings(args.task)
    workers = min(4, cfg["num_envs"])
    rollout = 256 * workers
    if args.method == "pqn-ac" and args.steps % rollout:
        p.error(f"PQN-AC needs whole rollouts of {rollout} environment steps")
    activate(args.task)
    evaluation_seed = 7610100 + 10000 * TEST_SEED_INDEX[args.task]
    run = train_pqn if args.method == "pqn-ac" else train_ppo
    run(args, cfg, workers, evaluation_seed)


if __name__ == "__main__":
    main()
