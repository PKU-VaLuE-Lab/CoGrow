"""OpenMicrowave CoGrow with the matched historical sampler boundary."""

import concurrent.futures, csv, fcntl, hashlib, json, os, time, zipfile
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
from support import Record, write as atomic
import fresh_control as trainer
from fresh_control import digest_model
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv
from threading import Event
from task_guidance import guidance
from conversion import GATES, gate_report
from historical_sampler import HistoricalSampler, FRAME as HISTORICAL_FRAME, SEED as HISTORICAL_SEED


class DurableRecord(Record):
    def __init__(self, env, file, start, workers):
        super().__init__(env, file, start, workers)
        self.revisions = file.with_name("revisions_" + file.name).open("x", buffering=1)
        self.gates_writer = csv.writer(self.revisions)
        self.gates_writer.writerow(["steps", "revision", "focus", "length", "native", *GATES])

    def _observe_gates(self, metrics):
        for name, (key, threshold, relative) in GATES.items():
            current = metrics[key] - self.start[key] if relative else metrics[key]
            if self.first[name] is None and current >= threshold:
                self.first[name] = self.length

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.first = dict.fromkeys(GATES)
        self.focus = self.env.unwrapped._focus_name
        self._observe_gates(info["metrics"])
        return obs, info

    def step(self, action):
        result = super().step(action)
        info = result[4]
        self._observe_gates(info["metrics"])
        if result[2] or result[3]:
            self.gates_writer.writerow(
                [
                    self.steps,
                    self.env.unwrapped.curriculum["revision"],
                    self.focus,
                    self.length,
                    int(info["is_success"]),
                    *self.first.values(),
                ]
            )
            self.revisions.flush()
            self.stream.flush()
            os.fsync(self.stream.fileno())
        return result

    def close(self):
        self.revisions.close()
        super().close()


def main(dest, stop_at, planner_model, recovery=None):
    from recovery import FRAME, ALIGNED_FRAME, DESCRIPTION

    start = FRAME if recovery else 0
    task, arm = "OpenMicrowave", "cogrow"
    p = json.loads((ROOT / "protocol.json").read_text())
    dest.mkdir(parents=True, exist_ok=False)
    lock = (dest / "writer.lock").open("x")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from cogrow.robocasa.optimization import CompactGeometryHeadPolicy
    from cogrow.robocasa.informed_policy import apply_exploration_controls
    import staged_planner as planner
    import cogrow.robocasa.informed_planner as informed_planner
    from cogrow.robocasa.door_environment import MicrowaveDoorEnv as factory

    settings = recovery.settings if recovery else deepcopy(p["initial_settings"])
    curriculum = settings["curriculum"]
    config = settings["config"]
    horizon = p["environment_config"]["horizon"]

    def make(seed, training):
        return factory(
            task, curriculum, config, reward_mode="curriculum", horizon=horizon, training=training, seed=seed
        )

    job = dict(
        task=task,
        run_id=arm,
        method=arm,
        pid=os.getpid(),
        state="initializing",
        steps=start,
        parent_steps=start,
        parent_checkpoint="interrupted_model.zip" if recovery else None,
        target_steps=p["total_steps"],
        online_planner=arm == "cogrow",
        policy_seed=p["policy_seed"],
        seed=p["train_seed"],
        dev_seed=p["dev_seed"],
        started_unix=time.time(),
        from_random_initialization=(recovery is None),
        checkpoint_loaded=(recovery is not None),
        heldout_used=False,
        stop_at=stop_at,
    )
    atomic(dest / "job.json", job)
    atomic(dest / "protocol.json", p)
    workers = p["workers"]
    env = None
    evaluation = None
    control = None
    cancel = None
    try:
        if recovery:
            recovery.stage_history(dest)

        def worker(index):
            return DurableRecord(
                make(start + p["train_seed"] + index, True),
                dest / f"episodes_{start}_{index}.csv",
                start,
                workers,
            )

        env = HistoricalSampler(
            SubprocVecEnv([lambda i=i: worker(i) for i in range(workers)], start_method="fork")
        )
        evaluation = make(p["dev_seed"], False)
        from cogrow.robotics.vector_evaluation import ParallelNativeEvaluation

        evaluation = ParallelNativeEvaluation(
            evaluation, factory, task, curriculum, config, "curriculum", horizon, 4, dest
        )
        if recovery:
            model = recovery.load(env, CompactGeometryHeadPolicy)
        else:
            # No checkpoint/policy/Adam load exists on this initialization path.
            model = PPO(
                CompactGeometryHeadPolicy,
                env,
                learning_rate=config["learning_rate"],
                n_steps=p["n_steps"],
                batch_size=p["batch_size"],
                n_epochs=p["n_epochs"],
                gamma=config["gamma"],
                gae_lambda=config["gae_lambda"],
                clip_range=0.2,
                ent_coef=config["entropy_coef"],
                vf_coef=0.5,
                max_grad_norm=1.0,
                seed=p["policy_seed"],
                device="cpu",
                policy_kwargs=dict(log_std_init=-0.5),
                verbose=0,
            )
            apply_exploration_controls(model.policy, curriculum, p["experiment"]["initial_exploration"])
            assert model.num_timesteps == model._n_updates == 0 and len(model.policy.optimizer.state) == 0
            audit = dict(
                num_timesteps=0,
                n_updates=0,
                adam_state_entries=0,
                checkpoint_loaded=False,
                policy_class=type(model.policy).__name__,
                parameters=sum(v.numel() for v in model.policy.parameters()),
                initial_parameters_sha256=digest_model(model),
                initial_stds=model.policy.log_std.detach().exp().cpu().tolist(),
                observation_space=str(env.observation_space),
                action_space=str(env.action_space),
                native_diagnostic_actions=0,
            )
            atomic(dest / "initialization_audit.json", audit)
            atomic(dest / "initial_settings.json", settings)
            model.save(dest / "initial_step0.zip")
            assert json.loads(zipfile.ZipFile(dest / "initial_step0.zip").read("data"))["num_timesteps"] == 0
            # Use the archived prior's step-zero convention: PPO seeds the workers and
            # sampler, then initializes the policy. Preserve the sampler's resulting state.
            assert p["train_seed"] == p["policy_seed"] == 0
            sampling_digest = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
            atomic(
                dest / "initial_sampler.json",
                dict(torch_state_sha256=sampling_digest, env_seed=p["train_seed"]),
            )
        model.set_logger(configure(str(dest / f"training_{start}"), ["csv"]))
        from cogrow.planner import run_codex_json as raw_bridge

        cancel = Event()

        def bridge(prompt, **kwargs):
            prompt = prompt.replace(
                "changing learning_rate rebuilds Adam.",
                "changing learning_rate preserves Adam moments and counters; strictly LR-only revisions with unchanged rewards/heads/root focus preserve ongoing native episodes.",
            )
            prompt = prompt.replace(
                "Lower movement noise near contact;",
                "Change movement noise only when its causal role is supported;",
            )
            contract = (
                "This is from_zero_conditional_v7, a NEW RANDOM INITIALIZATION at step0. Only initial settings and diagnostic lessons transfer; no trained weights or optimizer state transfer. "
                "Historical learned competence, counts and checkpoint outcomes are NOT observations of this run. Do not assume a skill is mastered at initialization. "
                "Initial reward/exploration/LR settings are hypotheses from earlier development, not guaranteed optimal from scratch. "
                "Only current-run evidence is supplied. Review fresh suffixes and development frames, and retain useful approach guidance. "
                "Native task/actions/observations and total budget stay fixed; no scripted action, demonstration or oracle reset. "
                "A flat zero-success early window alone does not justify removing the goal prior or repeated arbitrary splits. "
                "Use the supplied ABSOLUTE review bounds rather than a fraction of the10M budget. A failed planner call is not a KEEP decision. "
                "OpenMicrowave objective is earlier sustained near95-100% native success; TurnOffStove needs native knob-off competence, not proximity alone."
            )
            return raw_bridge(prompt + "\n" + guidance(task) + "\n" + contract, **kwargs)

        informed_planner.run_codex_json = bridge
        args = SimpleNamespace(**p["environment_config"])
        args.output = dest
        args.method = "cogrow" if arm == "cogrow" else "fixed"
        args.seed = 0
        args.total_steps = p["total_steps"]
        args.session_start = 0
        args.num_envs = workers
        args.eval_interval = p["eval_interval"]
        args.dev_episodes = p["dev_episodes"]
        args.dev_seed_base = p["dev_seed"]
        args.planner_review_trigger = "rollout"
        args.planner_focus_handoff = "review"
        args.planner_max_calls = p["review_cap"]
        args.planner_min_review_frames = p["review_min"]
        args.review_default_frames = p["review_default"]
        args.review_max_frames = p["review_max"]
        args.model = planner_model
        args.proxy = ""
        args.experiment = p["experiment"]
        args.eval_workers = 1

        class Control(trainer.OnlineControl):
            statistics_note = "Cumulative census and physical summaries start at the last physical reset of the whole training vector. Pure root metric-weight and dense shaping coefficient updates take effect in each worker at its next natural reset. For reward-specific evidence use by_active_revision in completed_episode_hinge_windows. Each recorded episode used a consistent reward throughout."

            def _on_training_start(self):
                super()._on_training_start()
                if recovery:
                    recovery.align(self, env)

            def _add_learner_evidence(self, evidence):
                if recovery:
                    evidence["sampler_failure_recovery"] = dict(
                        frame=FRAME, first_full_new_rollout=ALIGNED_FRAME, source=DESCRIPTION
                    )
                super()._add_learner_evidence(evidence)
                from task_guidance import hinge_windows

                frame = int(self.model.num_timesteps)
                evidence["completed_episode_hinge_windows"] = hinge_windows(dest, frame)
                self.conversion_first_frame = planner.attach(
                    evidence, gate_report(dest, frame), self.ppo_history, frame, self.conversion_first_frame
                )

            def _on_rollout_start(self):
                if (dest / "stop_requested.json").exists():
                    self.save("last")
                    raise RuntimeError("Explicit supervisor stop requested")
                frame = int(self.model.num_timesteps)
                if frame:
                    keys = ("approx_kl", "clip_fraction", "explained_variance", "learning_rate", "std")
                    stats = self.model.logger.name_to_value
                    if all("train/" + k in stats for k in keys):
                        row = {k: float(stats["train/" + k]) for k in keys}
                        self.ppo_history.append(
                            dict(frame=frame, n_updates=int(self.model._n_updates), **row)
                        )
                super()._on_rollout_start()
                if self.future is not None:
                    self.save("last")
                    while not self.future.done():
                        job.update(
                            state="waiting_planner",
                            steps=int(self.model.num_timesteps),
                            planner_calls=self.calls,
                            heartbeat_unix=time.time(),
                        )
                        atomic(dest / "job.json", job)
                        if (dest / "stop_requested.json").exists():
                            cancel.set()
                            raise RuntimeError("Explicit supervisor stop requested")
                        try:
                            self.future.result(timeout=15)
                        except concurrent.futures.TimeoutError:
                            pass
                    self.apply_ready()
                    if self.planner_failures:
                        raise RuntimeError(
                            "Planner decision validation failed; training paused for diagnosis"
                        )
                frame = int(self.model.num_timesteps)
                if frame == HISTORICAL_FRAME:

                    def restarted_worker(index):
                        native = factory(
                            task,
                            self.curriculum,
                            self.config,
                            reward_mode="curriculum",
                            horizon=horizon,
                            training=True,
                            seed=HISTORICAL_SEED + index,
                        )
                        return DurableRecord(native, dest / f"episodes_{frame}_{index}.csv", frame, workers)

                    focus = self.focus_queue[self.focus_index]
                    receipt = env.historical_restart(
                        self.model, [lambda i=i: restarted_worker(i) for i in range(workers)], focus
                    )
                    self._stage_training_resets(reason="historical_fixed_prior_sampler_boundary")
                    self.emit("historical_sampler_restart", **receipt)
                    atomic(dest / "historical_sampler_boundary.json", receipt)
                if frame and (frame % p["checkpoint_interval"] == 0 or frame == p["first_review"]):
                    self.save(f"step_{frame}")
                job.update(
                    state="training", steps=frame, planner_calls=self.calls, heartbeat_unix=time.time()
                )
                atomic(dest / "job.json", job)

        control = Control(args, curriculum, config, evaluation, planner)
        control.next_review = p["first_review"]
        control.ppo_history = []
        control.conversion_first_frame = None
        if recovery:
            recovery.restore_controller(control, p)
        atomic(dest / "environment_prior.json", evaluation.get_prior())
        model.learn(stop_at - start, callback=control, reset_num_timesteps=(recovery is None))
        control.save("last")
        job.update(state="final_development", steps=int(model.num_timesteps))
        atomic(dest / "job.json", job)
        result = trainer.evaluate(model, evaluation, control.curriculum, control.config, 32, p["dev_seed"])
        atomic(dest / "development.json", result)
        job.update(
            state="complete_development",
            steps=int(model.num_timesteps),
            planner_calls=control.calls,
            completed_unix=time.time(),
        )
        atomic(dest / "job.json", job)
    except Exception as exc:
        if control is not None:
            try:
                control.save("last")
            except Exception:
                pass
        job.update(state="paused_error", error=f"{type(exc).__name__}: {exc}", heartbeat_unix=time.time())
        atomic(dest / "job.json", job)
        raise
    finally:
        if cancel is not None:
            cancel.set()
        if control is not None and control.pool is not None:
            control.pool.shutdown(wait=True)
        if evaluation is not None:
            evaluation.close()
        if env is not None:
            env.close()
        lock.close()
