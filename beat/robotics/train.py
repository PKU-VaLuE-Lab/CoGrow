"""Small continuous-control transfer of weak-start online BEAT.

Three PPO arms share initialization and architecture. Only online BEAT receives
training/development feedback; final test episodes never enter its evidence.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from beat.language_table.policy import HeadActorCriticPolicy
from .environment import RoboticsEnv
from . import planner as robotics_planner


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def evaluate(model, env, curriculum, config, episodes, seed):
    """Fixed fresh-start seeds, stochastic actions, independent learner RNG."""
    states = random.getstate(), np.random.get_state(), torch.random.get_rng_state()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.set_curriculum(curriculum, config)
    successes, lengths, phase_frames = [], [], np.zeros(3, dtype=int)
    metric_sums = {key: 0.0 for key in ("reach", "grasp", "goal")}
    executed = 0
    try:
        for index in range(episodes):
            obs, _ = env.reset(seed=seed + index)
            success = False
            for steps in range(1, env.horizon + 1):
                action, _ = model.predict(obs, deterministic=False)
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
    return dict(episodes=episodes, successes=sum(successes),
                success_rate=float(np.mean(successes)), mean_episode_length=float(np.mean(lengths)),
                phase_frames=phase_frames.tolist(), mean_metrics={k: v / max(1, executed)
                    for k, v in metric_sums.items()}, environment_steps=executed, seed_start=seed)


class OnlineControl(BaseCallback):
    def __init__(self, args, curriculum, config, eval_env, planner=robotics_planner):
        super().__init__()
        self.args, self.curriculum, self.config, self.eval_env = args, curriculum, config, eval_env
        self.planner = planner
        self.output = args.output
        self.started = time.monotonic()
        self.history, self.decisions = [], []
        self.best_success, self.best_frame = -1.0, None
        self.next_eval = args.eval_interval
        self.next_review = args.total_steps // 16
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1) if args.method == "beat" else None
        self.calls, self.memory = 0, ""
        self.phase_frames = np.zeros(3, dtype=int)
        self.phase_completions = np.zeros(3, dtype=int)
        self.metric_sums = {key: 0.0 for key in ("reach", "grasp", "goal")}
        self.metric_maxima = {key: 0.0 for key in self.metric_sums}
        self.episodes, self.training_successes = 0, 0
        self.focus_episodes = self.focus_successes = 0
        self.focus_queue, self.focus_index, self.focus_start = ["root"], 0, 0
        self.last_progress = 0

    def emit(self, event, **data):
        row = {"event":event, "frames":int(self.model.num_timesteps),
               "seconds":round(time.monotonic() - self.started, 2), **data}
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        return row

    def manifest(self, status="running", **extra):
        write(self.output / "manifest.json", dict(status=status, task=self.args.task,
            method=self.args.method, seed=self.args.seed, frames=int(self.model.num_timesteps),
            total_budget=self.args.total_steps, seconds=time.monotonic() - self.started,
            best_development_success=self.best_success, best_frame=self.best_frame,
            planner_calls=self.calls, curriculum=self.curriculum, config=self.config,
            focus_queue=self.focus_queue, focus_index=self.focus_index,
            development_history=self.history, decisions=self.decisions, **extra))

    def save(self, label):
        self.model.save(self.output / label)
        write(self.output / f"{label}_settings.json", dict(curriculum=self.curriculum,
                                                         config=self.config))

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            phase = info["phase_id"]
            self.phase_frames[phase] += 1
            for completed_phase in info.get("completed_phase_ids", [phase] if info["phase_completed"] else []):
                self.phase_completions[completed_phase] += 1
            for key in self.metric_sums:
                self.metric_sums[key] += float(info["metrics"][key])
                self.metric_maxima[key] = max(self.metric_maxima[key], float(info["metrics"][key]))
            if done:
                self.episodes += 1
                self.training_successes += int(info.get("episode_success", info["is_success"]))
                self.focus_episodes += 1
                self.focus_successes += int(info.get("focus_success", False))
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps - self.last_progress >= 8192:
            self.emit("training_progress", phase_frames=self.phase_frames.tolist())
            self.manifest()
            self.last_progress = self.model.num_timesteps
        self.advance_focus()
        self.apply_ready()
        if self.model.num_timesteps >= self.next_eval:
            self.development()
            self.next_eval = (self.model.num_timesteps // self.args.eval_interval + 1) * self.args.eval_interval
            self.maybe_review()

    def context(self):
        return self.curriculum["revision"], tuple(self.focus_queue), self.focus_index

    def advance_focus(self):
        if self.focus_index == len(self.focus_queue) - 1:
            return
        graduated = self.focus_episodes >= 8 and self.focus_successes / self.focus_episodes >= .3
        expired = self.model.num_timesteps - self.focus_start >= self.args.total_steps // 8
        if not (graduated or expired):
            return
        self.emit("focus_finished", focus=self.focus_queue[self.focus_index],
                  episodes=self.focus_episodes, successes=self.focus_successes,
                  reason="training_success_threshold" if graduated else "focus_budget")
        self.focus_index += 1
        self.focus_start = int(self.model.num_timesteps)
        self.focus_episodes = self.focus_successes = 0
        self.training_env.env_method("set_focus", self.focus_queue[self.focus_index])
        self.model._last_obs = self.training_env.reset()
        self.model._last_episode_starts = np.ones(self.training_env.num_envs, dtype=bool)
        self.next_review = min(self.next_review, int(self.model.num_timesteps))

    def development(self):
        result = evaluate(self.model, self.eval_env, self.curriculum, self.config,
                          self.args.dev_episodes, self.args.dev_seed_base + 10_000 * self.args.seed)
        result.update(frames=int(self.model.num_timesteps), revision=self.curriculum["revision"])
        self.history.append(result)
        self.emit("development_evaluation", **result)
        if result["success_rate"] > self.best_success:
            self.best_success = result["success_rate"]
            self.best_frame = int(self.model.num_timesteps)
            self.save("best")
        self.save("latest")
        self.manifest()

    def maybe_review(self):
        frames = int(self.model.num_timesteps)
        if (self.pool is None or self.future is not None or self.calls >= 12
                or frames < self.next_review or frames > self.args.total_steps * 7 // 8):
            return
        evidence = dict(environment_prior=self.eval_env.get_prior(),
            native_reward_source=self.eval_env.native_reward_source(),
            frames=frames, remaining_frames=self.args.total_steps - frames,
            development_evaluations=self.history[-5:],
            training_phase_frames=self.phase_frames.tolist(),
            training_phase_completions=self.phase_completions.tolist(),
            training_episodes=self.episodes, training_successes=self.training_successes,
            training_focus=dict(queue=self.focus_queue, index=self.focus_index,
                start_frame=self.focus_start, episodes=self.focus_episodes,
                successes=self.focus_successes,
                definition="training focus completion; not independent development/test success"),
            training_mean_metrics={k: v / max(1, sum(self.phase_frames)) for k, v in self.metric_sums.items()},
            training_max_metrics=dict(self.metric_maxima),
            previous_decisions=self.decisions[-3:],
            review_schedule=dict(call_cap=12, calls_used=self.calls,
                default_review_after_frames=self.args.total_steps // 16,
                minimum_review_after_frames=int(self.args.total_steps * .0375),
                maximum_review_after_frames=self.args.total_steps // 8,
                last_call_start_frame=self.args.total_steps * 7 // 8,
                total_frames=self.args.total_steps))
        self.pending_revision, self.pending_frame = self.curriculum["revision"], frames
        self.pending_context = self.context()
        self.calls += 1
        directory = self.output / "planner" / f"call_{self.calls:02d}"
        self.future = self.pool.submit(self.planner.ask_decision, deepcopy(self.curriculum), deepcopy(self.config),
            evidence, self.memory, directory, model=self.args.model, reasoning_effort="max", proxy=self.args.proxy)
        self.emit("planner_started", call=self.calls, evidence_frame=frames,
                  revision=self.pending_revision)
        self.manifest()

    def apply_ready(self):
        if self.future is None or not self.future.done():
            return
        try:
            decision = self.future.result()
            if self.pending_context != self.context():
                raise ValueError("reply refers to an obsolete curriculum or training focus")
            curriculum, sources, changes = self.planner.apply_decision(self.curriculum, decision,
                replay_supported=self.config["frontier_replay_supported"])
            if decision["action"] == "revise_curriculum":
                self.model.policy.remap_heads(sources)
                old_lr = self.config["learning_rate"]
                self.config.update(changes)
                self.model.gamma = self.model.rollout_buffer.gamma = self.config["gamma"]
                self.model.gae_lambda = self.model.rollout_buffer.gae_lambda = self.config["gae_lambda"]
                self.model.ent_coef = self.config["entropy_coef"]
                if self.config["learning_rate"] != old_lr:
                    lr = self.config["learning_rate"]
                    self.model.learning_rate = lr
                    self.model.lr_schedule = lambda _: lr
                    self.model.policy.optimizer = self.model.policy.optimizer_class(
                        self.model.policy.parameters(), lr=lr, **self.model.policy.optimizer_kwargs)
                self.curriculum = curriculum
                self.focus_queue = curriculum.get("focus_names", ["root"])
                self.focus_index, self.focus_start = 0, int(self.model.num_timesteps)
                self.focus_episodes = self.focus_successes = 0
                self.training_env.env_method("set_curriculum", self.curriculum, self.config)
                self.training_env.env_method("set_focus", self.focus_queue[0])
                self.model._last_obs = self.training_env.reset()
                self.model._last_episode_starts = np.ones(self.training_env.num_envs, dtype=bool)
                self.phase_frames[:] = 0
                self.phase_completions[:] = 0
                self.metric_sums = {k: 0.0 for k in self.metric_sums}
                self.metric_maxima = {k: 0.0 for k in self.metric_sums}
                self.episodes = self.training_successes = 0
                self.save(f"revision_{curriculum['revision']}")
            self.memory = decision.get("memory", "")
            interval = int(decision.get("review_after_frames", self.args.total_steps // 16))
            interval = max(int(.0375 * self.args.total_steps), min(self.args.total_steps // 8, interval))
            self.next_review = int(self.model.num_timesteps) + interval
            self.decisions.append(self.emit("planner_applied", call=self.calls,
                evidence_frame=self.pending_frame, decision=decision,
                revision=self.curriculum["revision"], next_review=self.next_review))
        except Exception as exc:
            self.decisions.append(self.emit("planner_not_applied", call=self.calls,
                evidence_frame=self.pending_frame, error=f"{type(exc).__name__}: {exc}"))
            self.next_review = int(self.model.num_timesteps) + self.args.total_steps // 16
        self.future = None
        self.manifest()

    def finish(self):
        if not self.history or self.history[-1]["frames"] != self.model.num_timesteps:
            self.development()
        self.save("last")
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            if self.future is not None:
                self.emit("planner_reply_unused_at_budget", call=self.calls)
                self.future = None
        saved = json.loads((self.output / "best_settings.json").read_text())
        cls = SAC if self.args.method == "sac" else PPO
        selected = cls.load(self.output / "best", device="cpu")
        final = evaluate(selected, self.eval_env, saved["curriculum"], saved["config"],
                         self.args.final_episodes, self.args.final_seed_base + 10_000 * self.args.seed)
        final.update(selected_frame=self.best_frame, selected_development_success=self.best_success,
                     selection="max raw development success; earliest on ties")
        write(self.output / "final_test.json", final)
        self.emit("final_test", **final)
        self.manifest("complete", final_test=final)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", choices=["robosuite", "robocasa"], default="robosuite")
    p.add_argument("--task", required=True)
    p.add_argument("--method", choices=["beat", "fixed", "ppo", "sac"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--total-steps", type=int, default=524288)
    p.add_argument("--num-envs", type=int, default=4)
    p.add_argument("--horizon", type=int)
    p.add_argument("--eval-interval", type=int, default=32768)
    p.add_argument("--dev-episodes", type=int, default=32)
    p.add_argument("--final-episodes", type=int, default=256)
    p.add_argument("--dev-seed-base", type=int, default=70_000_000)
    p.add_argument("--final-seed-base", type=int, default=120_000_000)
    p.add_argument("--model", default="gpt-6-luna")
    p.add_argument("--proxy", default="http://127.0.0.1:7891")
    args = p.parse_args()
    from .selection import CANCELLED_EXIT_CODE, cancel_unselected
    if cancel_unselected(args):
        raise SystemExit(CANCELLED_EXIT_CODE)
    env_class, planner = RoboticsEnv, robotics_planner
    if args.benchmark == "robocasa":
        from beat.robocasa.environment import RobocasaEnv
        from beat.robocasa import planner as robocasa_planner
        env_class, planner = RobocasaEnv, robocasa_planner
    if args.task not in planner.TASKS:
        p.error(f"{args.task} is not a supported {args.benchmark} task")
    if args.horizon is None:
        if args.benchmark == "robocasa":
            from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS
            args.horizon = ATOMIC_TASK_DATASETS[args.task]["horizon"]
        else:
            args.horizon = 300
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    curriculum = planner.initial_curriculum(args.task)
    config = dict(learning_rate=2e-4, gamma=.99, gae_lambda=.8, entropy_coef=.01,
                  dense_reward_scale=.01, frontier_reset_probability=.9,
                  frontier_replay_supported=env_class.frontier_replay_supported)
    if args.benchmark == "robocasa":
        config.update(dense_reward_scale=1.0, frontier_reset_probability=0.0)
    write(args.output / "settings.json", {**vars(args), "output":str(args.output),
         "initial_curriculum":curriculum, "initial_config":config})
    reward_mode = "sparse" if args.method == "ppo" else "dense" if args.method == "sac" else "curriculum"
    if args.benchmark == "robocasa" and args.method == "sac":
        reward_mode = "curriculum"  # Same fixed generic prior as the PPO control arm.
    def make():
        return env_class(args.task, curriculum, config, reward_mode=reward_mode,
                           horizon=args.horizon, training=True)
    env = SubprocVecEnv([make for _ in range(args.num_envs)], start_method="spawn")
    eval_env = callback = None
    try:
        eval_env = env_class(args.task, curriculum, config, reward_mode=reward_mode,
                               horizon=args.horizon, training=False)
        write(args.output / "environment_prior.json", eval_env.get_prior())
        if args.method == "sac":
            model = SAC("MultiInputPolicy", env, learning_rate=3e-4, gamma=.99,
                        buffer_size=100000, learning_starts=10000, batch_size=256,
                        train_freq=1, gradient_steps=-1, seed=args.seed, device="cpu",
                        policy_kwargs=dict(net_arch=[128,128]), verbose=0)
        else:
            model = PPO(HeadActorCriticPolicy, env, learning_rate=2e-4, n_steps=256,
                        batch_size=256, n_epochs=4, gamma=.99, gae_lambda=.8,
                        clip_range=.2, ent_coef=.01, vf_coef=.5, max_grad_norm=1.,
                        seed=args.seed, device="cpu", policy_kwargs=dict(log_std_init=-.5), verbose=0)
        model.set_logger(configure(str(args.output / "sb3"), ["csv"]))
        callback = OnlineControl(args, curriculum, config, eval_env, planner=planner)
        model.learn(args.total_steps, callback=callback)
        callback.finish()
    finally:
        if callback is not None and callback.pool is not None:
            callback.pool.shutdown(wait=True)
        env.close()
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    main()
