"""Restore the original optimizer and continue training using the selected run's seeds."""

import json
import random
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv

from cogrow.robocasa.optimization import CompactGeometryHeadPolicy
from paper_runtime import TEST_SEED_INDEX, environment_class, settings
from support import Record, native_stove, read, write

# The original jobs used eight workers for these four tasks' PPO and CoGrow arms.
EIGHT_WORKERS = {"CloseMicrowave", "CloseDrawer", "StartCoffeeMachine", "TurnOnMicrowave"}


def restore_random_state(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_baseline(model, environment, method, seed):
    wins = 0
    for episode in range(64):
        restore_random_state(seed + episode)
        obs, _ = environment.reset(seed=seed + episode)
        while True:
            action, _ = model.predict(obs, deterministic=method == "pqn-ac")
            obs, _, done, truncated, info = environment.step(action)
            if done or truncated or info["is_success"]:
                wins += int(info["is_success"])
                break
    return dict(
        episodes=64,
        successes=wins,
        success_rate=wins / 64,
        selected_frame=model.num_timesteps,
        seed_start=seed,
    )


def online_control(
    args, environment, development, curriculum, config, record, first_stage, start, target, test_seed
):
    from cogrow.planner import run_codex_json
    from cogrow.robocasa import informed_planner, optimization_planner
    from cogrow.robotics import paper_train

    old = args.previous or args.parent
    manifest = read(old / "manifest.json")
    events = [json.loads(line) for line in (old / "events.jsonl").read_text().splitlines()]
    applied = [event for event in events if event["event"] == "planner_applied"]
    record.update(
        parent_last_revision_census=manifest["training_episode_census"],
        parent_latest_proposals=[event["decision"].get("reason", "") for event in applied[-2:]],
    )
    if not first_stage:
        record["parent_census_at"] = manifest["frames"]
    if "Stove" in args.task:
        if first_stage:
            record["correction"] = (
                "Linear range-normalized knob reward was replaced by shortest distance to the native "
                "modulo-angle threshold, preserving old state inputs and native success."
            )
        else:
            record["stove_shaping"] = (
                "Shortest distance to the native modulo-angle threshold with original policy "
                "state inputs. This metric remains the same across the 393216-step boundary."
            )

    def plan(prompt, **kwargs):
        prompt += (
            "\nCONTINUATION PROTOCOL. This budget extension uses training episode outcomes only. "
            "Use the chronological evidence across the boundary below, and post-resume complete episodes. "
            "Rules requiring new development checkpoints or candidate-vs-parent evaluations do not apply. "
            "Prefer continued training for improving interaction; if native progress is persistently absent, "
            "correct the earliest measured failed transition. Rising proximity alone is not task progress. "
            "A known shaping or diagnostic change at resume is not a learned improvement. No test outcomes. "
            "Use only keys declared by this specific task interface.\nPARENT TRAINING AND EXTENSION FACTS\n"
        )
        return run_codex_json(prompt + json.dumps(record), **kwargs)

    informed_planner.run_codex_json = plan

    class Control(paper_train.OnlineControl):
        def _on_rollout_start(self):
            super()._on_rollout_start()
            frame = self.model.num_timesteps
            if frame > start and (frame - start) % 32768 == 0:
                self.save(f"step_{frame}")

    cfg = SimpleNamespace(**read(args.parent / "settings.json"))
    cfg.output = args.output
    cfg.total_steps = target
    cfg.eval_interval = target + 1
    cfg.method = "cogrow"
    cfg.cogrow_learner = "ppo"
    cfg.model = args.model
    cfg.proxy = ""
    cfg.planner_review_trigger = "rollout"
    cfg.planner_max_calls = 3 if first_stage else (target - start + 65535) // 65536
    cfg.final_seed_base, cfg.final_episodes = test_seed, 64
    cb = Control(cfg, curriculum, config, development, optimization_planner)
    cb.last_progress = start
    cb.next_review = start + (32768 if args.task == "OpenDrawer" else 8192)
    if not first_stage:
        requested = [e["frames"] for e in events if e["event"] == "planner_started"]
        if requested:
            cb.next_review = max(cb.next_review, max(requested) + 65536)
        if applied:
            cb.memory = applied[-1]["decision"].get("memory", "")
            cb.next_review = max(cb.next_review, applied[-1].get("next_review", 0))
        cb.focus_queue = manifest["focus_queue"]
        cb.focus_index = manifest["focus_index"]
        cb.focus_start = start
        environment.env_method("set_focus", cb.focus_queue[cb.focus_index])
    return cb


def extend(args, two_stage):
    old = args.previous or args.parent
    first_stage = two_stage and args.previous is None
    start = 393216 if args.previous else 196608
    target = 393216 if first_stage else 1000448
    workers = 8 if args.task in EIGHT_WORKERS and args.method != "pqn-ac" else 4
    index = TEST_SEED_INDEX[args.task]
    seed = (63100000 if args.previous else 43100000) + 10000 * index
    test_seed = (53100000 if first_stage else 73100000) + 10000 * index
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = settings(args.task)
    state = old / "last_settings.json"
    if state.is_file():
        latest = read(state)
        curriculum, config = latest["curriculum"], latest["config"]
    elif args.method in ("pqn-ac", "ppo"):
        curriculum, config = cfg["initial_curriculum"], cfg["initial_config"]
    else:
        raise FileNotFoundError(state)
    cls = environment_class(args.task)
    shaped = args.method in ("cogrow", "ppo-prior")
    if "Stove" in args.task and shaped:
        cls = native_stove(cls)

    def make(s, training):
        return cls(
            args.task,
            curriculum,
            config,
            reward_mode="curriculum" if shaped else "sparse",
            horizon=cfg["horizon"],
            training=training,
            seed=s,
        )

    args.output.mkdir(parents=True, exist_ok=False)

    def worker(i):
        return Record(make(seed + i, True), args.output / f"episodes_{i}.csv", start, workers)

    env = SubprocVecEnv([lambda i=i: worker(i) for i in range(workers)], start_method="fork")
    evaluation = control = None
    try:
        if args.method == "pqn-ac":
            from study_pqn import PQNAC

            model = PQNAC.load(old / "last.pt", device="cpu")
            model.env = env
            model.config.update(seed=seed, total_steps=target, n_steps=1024 // workers)
            model.logger = configure(str(args.output / "training"), ["csv"])
        else:
            model = PPO.load(
                old / "last.zip",
                env=env,
                device="cpu",
                force_reset=True,
                n_steps=1024 // workers,
                custom_objects={"policy_class": CompactGeometryHeadPolicy},
            )
            model.set_logger(configure(str(args.output / "training"), ["csv"]))
        if model.num_timesteps != start:
            raise ValueError(f"Expected {start} parent timesteps, received {model.num_timesteps}")
        if args.method != "cogrow" or args.previous:
            restore_random_state(seed)
        env.seed(seed)
        record = dict(
            parent_steps=start,
            continuation_budget=target - start,
            first_new_reset_seed=seed,
            task=args.task,
            method=args.method,
            envs=workers,
            planned_total=target,
        )
        evaluation = make(seed + 5000 if args.method == "cogrow" else test_seed, False)
        if args.method == "cogrow":
            record["updates"] = model._n_updates
            record["optimizer_tensors"] = len(model.policy.optimizer.state)
            control = online_control(
                args, env, evaluation, curriculum, config, record, first_stage, start, target, test_seed
            )
            write(args.output / "resume.json", record)
            model.learn(target - start, callback=control, reset_num_timesteps=False)
            control.finish()
        else:
            # Fixed-prior and sparse baseline checkpoints retain these settings at every step.
            write(args.output / "policy_settings.json", dict(curriculum=curriculum, config=config))

            def checkpoint():
                frame = model.num_timesteps
                if frame > start and (frame - start) % 131072 == 0:
                    model.save(args.output / f"step_{frame}")

            write(args.output / "resume.json", record)
            if args.method == "pqn-ac":

                class Observer:
                    def observe(self, infos, dones, learner):
                        pass

                    def maybe_development(self, learner):
                        checkpoint()

                model.learn(target, Observer())
            else:

                class Save(BaseCallback):
                    def _on_step(self):
                        return True

                    def _on_rollout_start(self):
                        checkpoint()

                model.learn(target - start, callback=Save(), reset_num_timesteps=False)
            model.save(args.output / "last")
            write(
                args.output / "final_test.json", evaluate_baseline(model, evaluation, args.method, test_seed)
            )
    finally:
        if control is not None and control.pool is not None:
            control.pool.shutdown()
        if evaluation is not None:
            evaluation.close()
        env.close()
