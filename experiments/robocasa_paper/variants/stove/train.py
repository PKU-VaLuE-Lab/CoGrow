"""TurnOffStove CoGrow with action-credit feedback from native knob turns."""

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
from task_guidance import GATES, gate_report, guidance
from turn_credit import TurningCredit, transition, GUIDANCE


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
        native = self.env.unwrapped
        before = native._metrics.copy()
        revision = native.curriculum["revision"]
        phase = native._phase_id
        initial = self.start["goal"]
        result = super().step(action)
        result[4]["turn_credit_trace"] = transition(initial, before, result[4]["metrics"], revision, phase)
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


def main(dest, stop_at, planner_model):
    task, arm = "TurnOffStove", "cogrow"
    p = json.loads((ROOT / "protocol.json").read_text())
    dest.mkdir(parents=True, exist_ok=False)
    lock = (dest / "writer.lock").open("x")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    from cogrow.robocasa.optimization import CompactGeometryHeadPolicy
    from cogrow.robocasa.informed_policy import apply_exploration_controls
    from cogrow.robocasa import informed_planner, reward_arithmetic_feedback

    for module in (informed_planner, reward_arithmetic_feedback):
        if "hand_contact" not in module.METRICS:
            module.METRICS = (*module.METRICS, "hand_contact")
    import full_stove_planner as planner
    import cogrow.robocasa.informed_planner as informed_planner
    from reachable_stove import ReachableStoveOff as factory

    settings = deepcopy(p["initial_settings"])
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
        steps=0,
        parent_steps=0,
        parent_checkpoint=None,
        target_steps=p["total_steps"],
        online_planner=arm == "cogrow",
        policy_seed=p["policy_seed"],
        seed=p["train_seed"],
        dev_seed=p["dev_seed"],
        started_unix=time.time(),
        from_random_initialization=True,
        checkpoint_loaded=False,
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

        def worker(index):
            return DurableRecord(
                make(p["train_seed"] + index, True), dest / f"episodes_0_{index}.csv", 0, workers
            )

        env = SubprocVecEnv([lambda i=i: worker(i) for i in range(workers)], start_method="fork")
        evaluation = make(p["dev_seed"], False)
        from cogrow.robotics.vector_evaluation import ParallelNativeEvaluation

        evaluation = ParallelNativeEvaluation(
            evaluation, factory, task, curriculum, config, "curriculum", horizon, 4, dest
        )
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
            dest / "initial_sampler.json", dict(torch_state_sha256=sampling_digest, env_seed=p["train_seed"])
        )
        model.set_logger(configure(str(dest / "training_0"), ["csv"]))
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
                "This is a new from-zero stove run initialized randomly at step 0. Only initial settings and diagnostic lessons transfer; no trained weights or optimizer state transfer. "
                "Historical learned competence, counts and checkpoint outcomes are NOT observations of this run. Do not assume a skill is mastered at initialization. "
                "Initial reward/exploration/LR settings are hypotheses from earlier development, not guaranteed optimal from scratch. "
                "Only current-run evidence is supplied. Review fresh suffixes and development frames, and retain useful approach guidance. "
                "Native task/actions/observations and total budget stay fixed; no scripted action, demonstration or oracle reset. "
                "A flat zero-success early window alone does not justify removing the goal prior or repeated arbitrary splits. "
                "Use the supplied ABSOLUTE review bounds rather than a fraction of the10M budget. A failed planner call is not a KEEP decision. "
                "OpenMicrowave objective is earlier sustained near95-100% native success; TurnOffStove needs native knob-off competence, not proximity alone."
            )
            return raw_bridge(prompt + "\n" + guidance(task) + "\n" + GUIDANCE + "\n" + contract, **kwargs)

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
        credit = TurningCredit()

        class Control(trainer.OnlineControl):
            statistics_note = "Cumulative census and physical summaries start at the last physical reset of the training vector. Pure root metric-weight and dense shaping coefficient updates take effect at each worker natural reset. Use the by-revision knob and gate summaries to evaluate an effective reward."

            def _on_step(self):
                credit.observe(self.locals["infos"], self.model._last_episode_starts)
                return super()._on_step()

            def _on_rollout_end(self):
                credit.finish(self.model.rollout_buffer, int(self.model.num_timesteps))
                return super()._on_rollout_end()

            def _add_learner_evidence(self, evidence):
                super()._add_learner_evidence(evidence)
                evidence["native_turning_action_credit"] = credit.report(int(self.model.num_timesteps))
                from task_guidance import angle_windows

                evidence["completed_knob_progress"] = angle_windows(dest, int(self.model.num_timesteps))
                evidence["fresh_root_gate_exposure"] = gate_report(dest, int(self.model.num_timesteps))

            def _on_rollout_start(self):
                credit.record_update(self.model, int(self.model.num_timesteps))
                if (dest / "stop_requested.json").exists():
                    self.save("last")
                    raise RuntimeError("Explicit supervisor stop requested")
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
                if frame and (frame % p["checkpoint_interval"] == 0 or frame == p["first_review"]):
                    self.save(f"step_{frame}")
                job.update(
                    state="training", steps=frame, planner_calls=self.calls, heartbeat_unix=time.time()
                )
                atomic(dest / "job.json", job)

        control = Control(args, curriculum, config, evaluation, planner)
        control.next_review = p["first_review"]
        atomic(dest / "environment_prior.json", evaluation.get_prior())
        model.learn(stop_at, callback=control, reset_num_timesteps=True)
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
