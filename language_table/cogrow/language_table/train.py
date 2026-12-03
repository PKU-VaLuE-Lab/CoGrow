"""Train one preregistered Language Table state-input pilot run."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from cogrow.language_table.environment import LanguageTableStateEnv
from cogrow.language_table.planner import apply_split, run_decision, validate_curriculum
from cogrow.language_table.policy import HeadActorCriticPolicy, StateOnlyExtractor


from cogrow import ROOT as REPO_ROOT
EXPERIMENT = REPO_ROOT / "assets/language_table"
TOTAL_STEPS = 9_961_472
EVAL_INTERVAL = 65_536
CODEX_INTERVAL = 131_072
DEV_SEED = 70_000_000
TEST_SEED = 71_000_000
METRICS = ("goal_distance", "effector_source_distance", "effector_push_distance")


def make_env(task, curriculum):
    return lambda: Monitor(LanguageTableStateEnv(task, curriculum, max_episode_steps=200))


def evaluate(model, env, curriculum, *, episodes, seed):
    """Evaluate exact reset seeds; ignore auto-reset episodes after first done."""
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


class PilotCallback(BaseCallback):
    def __init__(self, args, curriculum, eval_env, source_manifest=None, resume_info=None):
        super().__init__()
        self.args, self.curriculum, self.eval_env = args, curriculum, eval_env
        self.output = args.output_dir
        self.started = time.monotonic()
        self.next_eval = 0
        self.next_codex = args.codex_interval
        source_manifest = source_manifest or {}
        self.history = deepcopy(source_manifest.get("root_goal_history", []))
        self.events = deepcopy(source_manifest.get("codex_events", []))
        self.resume_info = resume_info
        self.ppo_minibatch_updates = (resume_info or {}).get("ppo_minibatch_updates", 0)
        self.optimizer_hook = None
        self.start_frames = 0
        self.phase_frames = np.zeros(3, dtype=np.int64)
        self.phase_completions = np.zeros(3, dtype=np.int64)
        self.completed_episodes = 0
        self.training_successes = 0
        self.distance_sums = np.zeros(3)
        self.executor = ThreadPoolExecutor(max_workers=1) if args.method == "cogrow" else None
        self.future = None
        self.pending_revision = None
        self.pending_boundary = None
        self.logged_first_update = False

    def optimization_counts(self):
        if self.args.method == "sac":
            return {"sac_gradient_iterations": self.model._n_updates}
        return {"ppo_epochs": self.model._n_updates,
                "ppo_minibatch_updates": self.ppo_minibatch_updates}

    def _count_minibatch(self, optimizer, args, kwargs):
        self.ppo_minibatch_updates += 1

    def _on_training_start(self):
        self.start_frames = self.model.num_timesteps
        self.start_updates = self.model._n_updates
        if self.args.resume_from is not None:
            self.next_eval = (self.start_frames // self.args.eval_interval + 1) * self.args.eval_interval
            self.next_codex = (self.start_frames // self.args.codex_interval + 1) * self.args.codex_interval
        if self.args.method != "sac":
            self.optimizer_hook = self.model.policy.optimizer.register_step_post_hook(self._count_minibatch)
        self.next_progress = (self.start_frames // 32_768 + 1) * 32_768
        self.last_progress_frames = self.start_frames
        self.last_progress_time = time.monotonic()
        self.emit("training_started", resume=self.resume_info,
                  total_budget=self.args.total_steps, num_envs=self.args.num_envs,
                  eval_num_envs=self.args.eval_num_envs, batch_size=self.args.batch_size,
                  n_steps=self.args.n_steps, n_epochs=self.args.n_epochs,
                  sac_train_freq=self.args.sac_train_freq,
                  sac_gradient_steps=self.args.sac_gradient_steps,
                  torch_num_threads=self.args.torch_num_threads)
        self.save_manifest()

    def _on_training_end(self):
        if self.optimizer_hook is not None:
            self.optimizer_hook.remove()

    def emit(self, event, **data):
        row = {"event": event, "frames": self.model.num_timesteps,
               "frames_this_run": self.model.num_timesteps - self.start_frames,
               "elapsed_seconds": round(time.monotonic() - self.started, 2),
               **self.optimization_counts(), **data}
        with (self.output / "events.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        return row

    def save_manifest(self, status="running", final_test=None):
        data = {
            "task": self.args.task, "method": self.args.method, "seed": self.args.seed,
            "status": status, "total_frames": self.model.num_timesteps,
            "frames_this_run": self.model.num_timesteps - self.start_frames,
            "total_budget": self.args.total_steps, "elapsed_seconds": time.monotonic() - self.started,
            "resume": self.resume_info, **self.optimization_counts(),
            "run_settings": {
                "num_envs": self.args.num_envs,
                "eval_num_envs": self.args.eval_num_envs,
                "batch_size": self.args.batch_size,
                "sac_train_freq": self.args.sac_train_freq if self.args.method == "sac" else None,
                "sac_gradient_steps": self.args.sac_gradient_steps if self.args.method == "sac" else None,
            },
            "curriculum": self.curriculum, "root_goal_history": self.history,
            "codex_events": self.events, "final_test": final_test,
            "training_phase_frames": self.phase_frames.tolist(),
            "training_phase_completions": self.phase_completions.tolist(),
        }
        (self.output / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")

    def save_model(self, name):
        self.model.save(self.output / name)
        if self.args.method == "sac":
            self.model.save_replay_buffer(self.output / f"{name}_replay_buffer.pkl")
        (self.output / f"{name}_curriculum.json").write_text(
            json.dumps(self.curriculum, indent=2) + "\n")

    def development_evaluation(self):
        result = evaluate(self.model, self.eval_env, self.curriculum,
                          episodes=self.args.eval_episodes, seed=DEV_SEED)
        result.update(total_frames=self.model.num_timesteps, revision=self.curriculum["revision"])
        self.history.append(result)
        self.emit("development_evaluation", **result)
        self.save_model("latest")
        self.save_manifest()

    def _on_step(self):
        for info, done in zip(self.locals["infos"], self.locals["dones"]):
            phase = int(info["phase_id"])
            self.phase_frames[phase] += 1
            self.phase_completions[phase] += int(info["phase_completed"])
            self.distance_sums += [float(info[key]) for key in METRICS]
            if done:
                self.completed_episodes += 1
                self.training_successes += int(info["is_success"])
        return True

    def _on_rollout_start(self):
        # SB3 has already trained on the previous buffer at this point.
        if self.model._n_updates > self.start_updates and not self.logged_first_update:
            self.emit("optimizer_updates_started", updates=self.model._n_updates)
            self.logged_first_update = True
        if self.model.num_timesteps >= self.next_progress:
            now = time.monotonic()
            self.emit("training_progress", interval_environment_steps_per_second=(
                (self.model.num_timesteps - self.last_progress_frames) / (now - self.last_progress_time)))
            self.last_progress_frames = self.model.num_timesteps
            self.last_progress_time = now
            self.next_progress = (self.model.num_timesteps // 32_768 + 1) * 32_768
            self.save_manifest()
        if self.future is not None and self.future.done():
            try:
                decision = self.future.result()
                if self.pending_revision != self.curriculum["revision"]:
                    raise ValueError("Decision refers to an old curriculum")
                if decision["action"] == "split_phase":
                    new_curriculum, sources = apply_split(self.curriculum, decision)
            except Exception as error:
                self.events.append(self.emit("codex_not_applied", boundary=self.pending_boundary,
                                             error=f"{type(error).__name__}: {error}"))
            else:
                if decision["action"] == "split_phase":
                    self.save_model(f"before_split_{new_curriculum['revision']}")
                    self.model.policy.remap_heads(sources)
                    self.curriculum = new_curriculum
                    self.training_env.env_method("set_curriculum", self.curriculum)
                    self.model._last_obs = self.training_env.reset()
                    self.model._last_episode_starts = np.ones(self.training_env.num_envs, dtype=bool)
                    self.phase_frames[:] = 0
                    self.phase_completions[:] = 0
                    self.completed_episodes = self.training_successes = 0
                    self.distance_sums[:] = 0
                    self.save_model(f"after_split_{new_curriculum['revision']}")
                    event = "split_applied"
                else:
                    event = "kept_training"
                self.events.append(self.emit(event, boundary=self.pending_boundary,
                                             decision=decision, revision=self.curriculum["revision"]))
            self.future = None
            self.save_manifest()

        if self.model.num_timesteps >= self.next_eval:
            self.development_evaluation()
            self.next_eval = (self.model.num_timesteps // self.args.eval_interval + 1) * self.args.eval_interval

        if self.executor is not None and self.model.num_timesteps >= self.next_codex:
            boundary = self.next_codex
            self.next_codex = (self.model.num_timesteps // self.args.codex_interval + 1) * self.args.codex_interval
            if self.future is None and len(self.curriculum["leaves"]) < 3:
                evidence = {
                    "phase_statistics_definition": (
                        "Counts refer to phases that executed actions, not a complete arrival funnel. "
                        "Leaves already satisfied on reset or skipped within one step are excluded; "
                        "do not interpret those missing counts as failures."
                    ),
                    "development_evaluations": self.history[-4:],
                    "training_phase_frames": self.phase_frames.tolist(),
                    "training_phase_completions": self.phase_completions.tolist(),
                    "training_completed_episodes": self.completed_episodes,
                    "training_successes": self.training_successes,
                    "training_mean_distances": dict(zip(METRICS, (
                        self.distance_sums / max(1, self.phase_frames.sum())).tolist())),
                    "previous_decisions": self.events[-3:],
                }
                self.pending_revision = self.curriculum["revision"]
                self.pending_boundary = boundary
                self.future = self.executor.submit(
                    run_decision, deepcopy(self.curriculum), evidence,
                    self.output / "codex" / f"call_{boundary:09d}",
                )
                self.emit("codex_started", boundary=boundary, revision=self.pending_revision)

    def finish(self):
        if not self.history or self.history[-1]["total_frames"] != self.model.num_timesteps:
            self.development_evaluation()
        # Held-out outcomes are never passed to the planner or its reviewer.
        final = evaluate(self.model, self.eval_env, self.curriculum,
                         episodes=self.args.final_episodes, seed=TEST_SEED)
        self.save_model("final")
        self.emit("final_test", **final)
        self.save_manifest("total_budget_exhausted", final)
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("block_to_absolute", "block_to_block",
                                          "block_to_reloc", "separate_blocks"), required=True)
    parser.add_argument("--method", choices=("cogrow", "ppo", "sac"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--resume-from", type=Path, help="Source PPO/CoGrow run directory")
    parser.add_argument("--resume-checkpoint", choices=("final", "latest"), default="final",
                        help="Checkpoint and matching curriculum to restore from --resume-from")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.set_defaults(torch_num_threads=1)
    parser.set_defaults(total_steps=9961472)
    parser.set_defaults(num_envs=32)
    parser.add_argument("--eval-num-envs", type=int, default=8)
    parser.set_defaults(batch_size=4096)
    parser.set_defaults(sac_train_freq=1)
    parser.set_defaults(sac_gradient_steps=-1)
    parser.set_defaults(n_steps=256)
    parser.set_defaults(n_epochs=10)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--codex-interval", type=int, default=CODEX_INTERVAL)
    parser.set_defaults(eval_episodes=64)
    parser.set_defaults(final_episodes=64)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    source_manifest = None
    source_config = None
    if args.resume_from is not None:
        args.resume_from = args.resume_from.resolve()
        if args.method == "sac":
            parser.error("SAC resume is not supported: pilot checkpoints have no replay snapshot")
        if args.output_dir == args.resume_from:
            parser.error("Resume output must differ from its source run")
        source_config = json.loads((args.resume_from / "config.json").read_text())
        for name in ("task", "method", "seed"):
            if source_config[name] != getattr(args, name):
                parser.error(f"Resume source {name} does not match --{name}")
        source_manifest = json.loads((args.resume_from / "manifest.json").read_text())
    if (args.output_dir / "manifest.json").exists():
        parser.error("Output already contains a run; select a new directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    spec_path = (args.resume_from / f"{args.resume_checkpoint}_curriculum.json" if args.resume_from is not None
                 else args.spec or EXPERIMENT / f"{args.task}.json")
    curriculum = json.loads(spec_path.read_text())
    validate_curriculum(curriculum, initial=args.resume_from is None)
    if curriculum["task"] != args.task:
        parser.error("Spec task does not match --task")
    torch.set_num_threads(args.torch_num_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    env = SubprocVecEnv([make_env(args.task, curriculum) for _ in range(args.num_envs)],
                       start_method="forkserver")
    eval_env = SubprocVecEnv([make_env(args.task, curriculum) for _ in range(args.eval_num_envs)],
                            start_method="forkserver")
    common = dict(env=env, learning_rate=3e-4, gamma=0.99,
                  seed=args.seed, device=args.device, verbose=0)
    resume_info = None
    if args.resume_from is not None:
        checkpoint_path = args.resume_from / f"{args.resume_checkpoint}.zip"
        model = PPO.load(checkpoint_path, env=env, device=args.device,
                         n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.n_epochs)
        # Episodes and random streams restart; checkpoint policy/Adam and clocks do not.
        model.ep_info_buffer = None
        model.ep_success_buffer = None
        # The live manifest may be ahead of latest.zip. Adam records the exact
        # minibatch clock, including earlier resumes with different batch sizes.
        initial_minibatches = int(model.policy.optimizer.state[
            model.policy.actor_shared[0].weight]["step"])
        source_manifest["root_goal_history"] = [
            row for row in source_manifest.get("root_goal_history", [])
            if row["total_frames"] <= model.num_timesteps
        ]
        source_manifest["codex_events"] = [
            event for event in source_manifest.get("codex_events", [])
            if event["frames"] <= model.num_timesteps
        ]
        resume_info = {
            "mode": "warm_resume", "source_run": str(args.resume_from),
            "checkpoint": str(checkpoint_path),
            "source_frames": model.num_timesteps, "source_ppo_epochs": model._n_updates,
            "ppo_minibatch_updates": initial_minibatches,
            "policy_and_optimizer_restored": True,
            "simulator_and_rng_restored": False,
            "restart_seed": args.seed,
            "episodes_and_rolling_statistics_reset": True,
        }
    elif args.method == "sac":
        model = SAC("MultiInputPolicy", buffer_size=200_000, learning_starts=10_000,
                    batch_size=args.batch_size, tau=0.005, ent_coef="auto",
                    train_freq=args.sac_train_freq, gradient_steps=args.sac_gradient_steps,
                    policy_kwargs=dict(net_arch=[128, 128],
                        features_extractor_class=StateOnlyExtractor), **common)
    else:
        model = PPO(HeadActorCriticPolicy, n_steps=args.n_steps, batch_size=args.batch_size,
                    n_epochs=args.n_epochs, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    vf_coef=0.5, max_grad_norm=0.5, **common)
    remaining_steps = args.total_steps - model.num_timesteps
    if remaining_steps <= 0:
        env.close()
        eval_env.close()
        parser.error("--total-steps must exceed the checkpoint's cumulative steps")
    model.set_logger(configure(str(args.output_dir / "sb3"), ["csv"]))
    configuration = {key: str(value) if isinstance(value, Path) else value
                     for key, value in vars(args).items()}
    configuration.update(observation_protocol="privileged geometric state, no pixels/language encoder",
                         native_reward_scale=0.01, distance_scale_m=0.5,
                         training_episode_cap=200, initial_curriculum=curriculum,
                         resume=resume_info,
                         sb3_version="2.3.2", torch_version=torch.__version__)
    (args.output_dir / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    callback = PilotCallback(args, curriculum, eval_env, source_manifest, resume_info)
    try:
        model.learn(total_timesteps=remaining_steps, reset_num_timesteps=args.resume_from is None,
                    callback=callback, log_interval=16)
        callback.finish()
    except Exception as error:
        callback.save_manifest("failed")
        callback.emit("training_failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
