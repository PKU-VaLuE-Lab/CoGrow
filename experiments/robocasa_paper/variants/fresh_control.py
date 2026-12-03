"""Controller and review schedule shared by the three task-specific PPO runs."""

from __future__ import annotations

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import random
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback

from cogrow.robotics import planner as robotics_planner


from support import write


def digest_model(model):
    h = hashlib.sha256()
    for k, v in sorted(model.policy.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def schedule_next_review(
    frame,
    interval,
    *,
    minimum_interval,
    total_steps,
    eval_interval,
    rollout_stride,
    trigger,
    calls_remaining,
    session_start=0,
):
    """Keep a final feasible review without violating exposure/call bounds."""
    requested = frame + interval
    cutoff = session_start + (total_steps - session_start) * 7 // 8
    last = cutoff // rollout_stride * rollout_stride
    if trigger == "development":
        boundary = last // eval_interval * eval_interval
        last = (boundary + rollout_stride - 1) // rollout_stride * rollout_stride if boundary else 0
    feasible = calls_remaining > 0 and frame + minimum_interval <= last
    scheduled = min(requested, last) if feasible else requested
    return scheduled, dict(
        requested_frame=requested,
        last_eligible_frame=last,
        minimum_interval=minimum_interval,
        calls_remaining=calls_remaining,
        deadline_clamped=scheduled != requested,
        further_review_possible=bool(feasible and scheduled <= last),
    )


def evaluate(model, env, curriculum, config, episodes, seed):
    """Fixed fresh-start seeds, stochastic actions, independent learner RNG."""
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
        self.next_review = 8192
        self.future = None
        self.pool = ThreadPoolExecutor(max_workers=1) if args.method == "cogrow" else None
        self.calls, self.memory = 0, ""
        self.attempts = self.planner_failures = 0
        self.planner_disabled = False
        self.last_valid_review = None
        self.session_start = int(getattr(args, "session_start", 0))
        self.session_budget = args.total_steps - self.session_start
        if self.session_budget <= 0:
            raise ValueError("Session target must exceed checkpoint step")
        self.phase_frames = np.zeros(3, dtype=int)
        self.phase_completions = np.zeros(3, dtype=int)
        self.phase_native_successes = np.zeros(3, dtype=int)
        self.native_success_records = []
        self.metric_sums = {key: 0.0 for key in planner.METRICS}
        self.metric_maxima = {key: 0.0 for key in self.metric_sums}
        self.phase_metric_sums = [{key: 0.0 for key in self.metric_sums} for _ in range(3)]
        self.phase_diagnostic_sums = [{} for _ in range(3)]
        self.phase_diagnostic_minima = [{} for _ in range(3)]
        self.diagnostic_sums, self.diagnostic_squares = {}, {}
        self.diagnostic_minima, self.diagnostic_maxima = {}, {}
        self.diagnostic_count = 0
        self.episodes, self.training_successes = 0, 0
        self.focus_episodes = self.focus_successes = 0
        self.focus_queue, self.focus_index, self.focus_start = ["root"], 0, 0
        self.deferred_focus_call = None
        self.last_progress = 0
        self.reset_statistics = {}
        self._pending_episode_starts = {}
        self.statistics_context_revision = curriculum["revision"]
        self.learner_only_updates = []
        self.reward_update_history = []

    def _stage_training_resets(self, indices=None, *, reason):
        """Retain VecEnv reset telemetry, without resetting or sampling anything.

        Commit only on the next real action. Explicit focus/curriculum resets
        may otherwise count an automatically reset world that was never used.
        """
        getter = getattr(self.model, "get_env", None)
        infos = getattr(getter() if getter else None, "reset_infos", ())
        if indices is None:
            self._pending_episode_starts.clear()
            indices = range(len(infos))
        for index in indices:
            if index >= len(infos) or not isinstance(infos[index], dict):
                continue
            info = infos[index]
            self._pending_episode_starts[index] = dict(
                kind="replayed" if info.get("frontier_replayed", False) else "fresh",
                reason=reason,
                metrics=deepcopy(info.get("metrics", {})),
                geometry={
                    key: float(value)
                    for key, value in info.get("diagnostics", {}).items()
                    if key in ("distance_m", "front_distance_m", "native_eef_button_distance_m")
                },
            )

    def _commit_training_start(self, index):
        start = self._pending_episode_starts.pop(index, None)
        if start is None:
            return
        group = self.reset_statistics.setdefault(
            start["kind"], dict(starts=0, reasons={}, metrics={}, geometry={})
        )
        group["starts"] += 1
        group["reasons"][start["reason"]] = group["reasons"].get(start["reason"], 0) + 1
        for section in ("metrics", "geometry"):
            for key, value in start[section].items():
                value = float(value)
                if not np.isfinite(value):
                    continue
                aggregate = group[section].setdefault(
                    key, dict(count=0, total=0.0, minimum=value, maximum=value)
                )
                aggregate["count"] += 1
                aggregate["total"] += value
                aggregate["minimum"] = min(aggregate["minimum"], value)
                aggregate["maximum"] = max(aggregate["maximum"], value)

    def training_start_evidence(self):
        groups = {}
        for name, group in self.reset_statistics.items():
            groups[name] = dict(starts=group["starts"], reasons=dict(group["reasons"]))
            for section in ("metrics", "geometry"):
                groups[name][section] = {
                    key: dict(
                        count=row["count"],
                        mean=row["total"] / row["count"],
                        minimum=row["minimum"],
                        maximum=row["maximum"],
                    )
                    for key, row in group[section].items()
                }
        return dict(
            since_revision=self.statistics_context_revision,
            groups=groups,
            definition="Training episode starts with at least one executed native action, since the latest curriculum application. Fresh native resets and own-entry replay starts are separate. Unused resets replaced by a focus/curriculum change are excluded. This is training-only telemetry, not development/test outcomes. Compare start geometry with phase geometry to distinguish initial difficulty from subsequent drift; aggregate differences alone do not prove causation.",
        )

    def _on_training_start(self):
        self._stage_training_resets(reason="training_start")
        self._on_learner_context_changed("training_start")

    def _on_learner_context_changed(self, reason):
        """Learner-specific state management after the existing native reset."""
        self.statistics_context_revision = self.curriculum["revision"]
        self.command_count = 0
        self.command_abs = np.zeros(12)
        self.command_latent_abs = np.zeros(12)
        self.command_saturated = np.zeros(12)
        if (getattr(self.args, "experiment", None) or {}).get("episode_census", False):
            from cogrow.robotics.episode_census import EpisodeCensus

            self.episode_census = EpisodeCensus(
                self.curriculum["revision"], self.focus_queue[self.focus_index]
            )

    def _observe_learner_step(self):
        """Optional distribution telemetry; the default learner needs none."""
        if hasattr(self, "episode_census"):
            for index, (start, info, done) in enumerate(
                zip(self.model._last_episode_starts, self.locals["infos"], self.locals["dones"])
            ):
                self.episode_census.observe(index, bool(start), info, bool(done))
        if not getattr(self.args, "experiment", None) or self.n_calls % 16:
            return
        with torch.no_grad():
            obs, _ = self.model.policy.obs_to_tensor(self.model._last_obs)
            means = self.model.policy.get_distribution(obs).distribution.mean.cpu().numpy()
        self.command_count += len(means)
        self.command_latent_abs += np.abs(means).sum(0)
        self.command_abs += np.abs(np.clip(means, -1, 1)).sum(0)
        self.command_saturated += (np.abs(means) >= 0.95).sum(0)

    def _add_learner_evidence(self, evidence):
        evidence["learner_only_update_history"] = deepcopy(self.learner_only_updates)
        evidence["reward_updates_at_natural_resets"] = deepcopy(self.reward_update_history)
        evidence["continuous_episode_statistics_scope"] = dict(
            statistics_context_revision=self.statistics_context_revision,
            current_control_revision=self.curriculum["revision"],
            note=self.statistics_note,
        )
        evidence["policy_action_standard_deviations"] = (
            self.model.policy.log_std.detach().exp().cpu().tolist()
        )
        if hasattr(self, "episode_census"):
            evidence["training_episode_census"] = self.episode_census.evidence()
        if getattr(self, "command_count", 0):
            n = self.command_count
            evidence["deterministic_command_feedback"] = dict(
                observations=n,
                mean_absolute_latent_mean=(self.command_latent_abs / n).tolist(),
                mean_absolute_clipped_command=(self.command_abs / n).tolist(),
                fraction_absolute_command_at_least_095=(self.command_saturated / n).tolist(),
                definition="Deterministic Gaussian means on every 16th existing training observation batch since context change; no new environment interactions, random draws or policy changes. Clipped means are deterministic native commands, not expectations of clipped stochastic actions. Distinguish learned means from exploration standard deviations.",
            )

    def _control_stride(self):
        return max(1, int(getattr(self.model, "n_steps", 1)) * int(getattr(self.model, "n_envs", 1)))

    def _saved_model_class(self):
        return SAC if self.args.method == "sac" else PPO

    def emit(self, event, **data):
        row = {
            "event": event,
            "frames": int(self.model.num_timesteps),
            "seconds": round(time.monotonic() - self.started, 2),
            **data,
        }
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        return row

    def manifest(self, status="running", **extra):
        if hasattr(self, "episode_census"):
            extra["training_episode_census"] = self.episode_census.evidence()
        write(
            self.output / "manifest.json",
            dict(
                status=status,
                task=self.args.task,
                method=self.args.method,
                seed=self.args.seed,
                frames=int(self.model.num_timesteps),
                total_budget=self.args.total_steps,
                seconds=time.monotonic() - self.started,
                best_development_success=self.best_success,
                best_frame=self.best_frame,
                planner_calls=self.calls,
                planner_attempts=self.attempts,
                planner_service_disabled=self.planner_disabled,
                session_start=self.session_start,
                session_budget=self.session_budget,
                curriculum=self.curriculum,
                config=self.config,
                focus_queue=self.focus_queue,
                focus_index=self.focus_index,
                development_history=self.history,
                decisions=self.decisions,
                **extra,
            ),
        )

    def save(self, label):
        staging = self.output / (label + ".writing.zip")
        self.model.save(staging)
        with zipfile.ZipFile(staging) as archive:
            assert archive.testzip() is None
            assert json.loads(archive.read("data"))["num_timesteps"] == int(self.model.num_timesteps)
        with staging.open("rb") as stream:
            os.fsync(stream.fileno())
        staging.replace(self.output / (label + ".zip"))
        write(self.output / (label + "_settings.json"), dict(curriculum=self.curriculum, config=self.config))

    def _on_step(self):
        self._observe_learner_step()
        for index, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            self._commit_training_start(index)
            phase = info["phase_id"]
            self.phase_frames[phase] += 1
            for completed_phase in info.get(
                "completed_phase_ids", [phase] if info["phase_completed"] else []
            ):
                self.phase_completions[completed_phase] += 1
            for key in self.metric_sums:
                self.metric_sums[key] += float(info["metrics"][key])
                self.phase_metric_sums[phase][key] += float(info["metrics"][key])
                self.metric_maxima[key] = max(self.metric_maxima[key], float(info["metrics"][key]))
            diagnostics = info.get("diagnostics", {})
            if diagnostics:
                self.diagnostic_count += 1
                for key, value in diagnostics.items():
                    value = float(value)
                    self.diagnostic_sums[key] = self.diagnostic_sums.get(key, 0.0) + value
                    self.diagnostic_squares[key] = self.diagnostic_squares.get(key, 0.0) + value * value
                    self.diagnostic_minima[key] = min(self.diagnostic_minima.get(key, value), value)
                    self.diagnostic_maxima[key] = max(self.diagnostic_maxima.get(key, value), value)
                    self.phase_diagnostic_sums[phase][key] = (
                        self.phase_diagnostic_sums[phase].get(key, 0.0) + value
                    )
                    self.phase_diagnostic_minima[phase][key] = min(
                        self.phase_diagnostic_minima[phase].get(key, value), value
                    )
            if done:
                self.episodes += 1
                native_success = bool(info.get("episode_success", info["is_success"]))
                self.training_successes += int(native_success)
                self.phase_native_successes[phase] += int(native_success)
                if native_success:
                    record = self.emit(
                        "training_native_success",
                        revision=self.curriculum["revision"],
                        phase_id=int(phase),
                        phase_name=self.curriculum["leaves"][phase]["name"],
                        focus=self.focus_queue[self.focus_index],
                        replayed=bool(info.get("frontier_replayed", False)),
                        episode_steps=int(info.get("episode_steps", 0)),
                        completed_phase_ids=list(info.get("completed_phase_ids", [])),
                        metrics=dict(info["metrics"]),
                        native_reward=float(info.get("native_reward", 0.0)),
                        native_success_credit=float(info.get("native_success_credit", 0.0)),
                    )
                    self.native_success_records.append(record)
                    self.native_success_records = self.native_success_records[-8:]
                self.focus_episodes += 1
                self.focus_successes += int(info.get("focus_success", False))
                self._stage_training_resets([index], reason="automatic_episode_reset")
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps - self.last_progress >= 8192:
            self.emit("training_progress", phase_frames=self.phase_frames.tolist())
            self.manifest()
            self.last_progress = self.model.num_timesteps
        if getattr(self.args, "planner_focus_handoff", "immediate") == "review":
            self.apply_ready()
            self.advance_focus()
        else:
            self.advance_focus()
            self.apply_ready()
        evaluated = False
        if self.model.num_timesteps >= self.next_eval:
            self.development()
            self.next_eval = (
                self.model.num_timesteps // self.args.eval_interval + 1
            ) * self.args.eval_interval
            evaluated = True
        if evaluated or getattr(self.args, "planner_review_trigger", "development") == "rollout":
            self.maybe_review()

    def context(self):
        return self.curriculum["revision"], tuple(self.focus_queue), self.focus_index

    def advance_focus(self):
        if self.focus_index == len(self.focus_queue) - 1:
            return
        graduated = self.focus_episodes >= 8 and self.focus_successes / self.focus_episodes >= 0.3
        expired = self.model.num_timesteps - self.focus_start >= self.args.review_max_frames
        if not (graduated or expired):
            return
        if (
            getattr(self.args, "planner_focus_handoff", "immediate") == "review"
            and graduated
            and not expired
            and self.future is not None
            and self.pending_context == self.context()
        ):
            if self.deferred_focus_call != self.calls:
                self.emit(
                    "focus_handoff_deferred",
                    call=self.calls,
                    focus=self.focus_queue[self.focus_index],
                    focus_deadline=self.focus_start + self.session_budget // 8,
                    reason="Pending same-context review; existing focus time limit still applies",
                )
                self.deferred_focus_call = self.calls
            return
        self.emit(
            "focus_finished",
            focus=self.focus_queue[self.focus_index],
            episodes=self.focus_episodes,
            successes=self.focus_successes,
            focus_budget_expired=bool(expired),
            threshold_reached=bool(graduated),
            reason="training_success_threshold" if graduated else "focus_budget",
        )
        self.focus_index += 1
        self.deferred_focus_call = None
        self.focus_start = int(self.model.num_timesteps)
        self.focus_episodes = self.focus_successes = 0
        self.training_env.env_method("set_focus", self.focus_queue[self.focus_index])
        self.model._last_obs = self.training_env.reset()
        self.model._last_episode_starts = np.ones(self.training_env.num_envs, dtype=bool)
        self._stage_training_resets(reason="focus_change")
        self._on_learner_context_changed("focus_change")
        if getattr(self.args, "planner_review_trigger", "development") == "development":
            self.next_review = min(self.next_review, int(self.model.num_timesteps))

    def development(self):
        result = evaluate(
            self.model,
            self.eval_env,
            self.curriculum,
            self.config,
            self.args.dev_episodes,
            self.args.dev_seed_base + 10_000 * self.args.seed,
        )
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
        if (
            self.pool is None
            or self.planner_disabled
            or self.future is not None
            or self.calls >= self.args.planner_max_calls
            or (self.calls == 0 and self.episodes < 8)
            or (
                self.last_valid_review is not None
                and frames < self.last_valid_review + getattr(self.args, "planner_min_review_frames", 65536)
            )
            or frames < self.next_review
            or frames > self.session_start + self.session_budget * 7 // 8
        ):
            return
        evidence = dict(
            environment_prior=self.eval_env.get_prior(),
            native_reward_source=self.eval_env.native_reward_source(),
            frames=frames,
            remaining_frames=self.args.total_steps - frames,
            development_evaluations=self.history[-5:],
            training_phase_frames=self.phase_frames.tolist(),
            training_phase_completions=self.phase_completions.tolist(),
            training_episodes=self.episodes,
            training_successes=self.training_successes,
            training_native_outcomes=dict(
                since_revision=self.statistics_context_revision,
                native_successes=self.training_successes,
                completed_episodes=self.episodes,
                native_successes_by_active_leaf={
                    leaf["name"]: int(self.phase_native_successes[i])
                    for i, leaf in enumerate(self.curriculum["leaves"])
                },
                recent_success_events=deepcopy(self.native_success_records),
                definition="Native task outcomes, separate from auxiliary phase completion. Counts are since the latest curriculum application; at most eight recent successful episode events retain their own revision/focus/replay provenance. These are training outcomes, not development/test estimates.",
            ),
            training_focus=dict(
                queue=self.focus_queue,
                index=self.focus_index,
                start_frame=self.focus_start,
                episodes=self.focus_episodes,
                successes=self.focus_successes,
                definition="training focus completion; not independent development/test success",
            ),
            training_mean_metrics={
                k: v / max(1, sum(self.phase_frames)) for k, v in self.metric_sums.items()
            },
            training_max_metrics=dict(self.metric_maxima),
            previous_decisions=self.decisions[-3:],
            review_schedule=dict(
                call_cap=self.args.planner_max_calls,
                calls_used=self.calls,
                trigger=getattr(self.args, "planner_review_trigger", "development"),
                focus_handoff=getattr(self.args, "planner_focus_handoff", "immediate"),
                focus_handoff_definition="Review mode applies ready replies before handoffs and defers early graduation only while a same-context reply is pending and the existing focus time budget has not expired. Stale-context rejection and the total budget remain unchanged.",
                development_evidence="Current run development checkpoints are listed above; use their frame/revision and fresh training suffixes. Historical runs are not this random-initialization trajectory.",
                first_review_minimum_episodes=8,
                review_cooldown_frames=getattr(self.args, "planner_min_review_frames", 65536),
                default_review_after_frames=self.args.review_default_frames,
                minimum_review_after_frames=self.args.planner_min_review_frames,
                maximum_review_after_frames=self.args.review_max_frames,
                last_call_start_frame=self.session_start + self.session_budget * 7 // 8,
                total_frames=self.args.total_steps,
            ),
        )
        if getattr(self.args, "experiment", None):
            from cogrow.robocasa.optimization import enrich_prior

            evidence["environment_prior"] = enrich_prior(evidence["environment_prior"], self.args.experiment)
        if self.diagnostic_count:
            n = self.diagnostic_count
            evidence["training_diagnostics"] = {
                "transitions": n,
                "mean": {k: v / n for k, v in self.diagnostic_sums.items()},
                "std": {
                    k: float(np.sqrt(max(0.0, self.diagnostic_squares[k] / n - (v / n) ** 2)))
                    for k, v in self.diagnostic_sums.items()
                },
                "minimum": dict(self.diagnostic_minima),
                "maximum": dict(self.diagnostic_maxima),
                "window": "since last curriculum application; action statistics are actual clipped native actions",
            }
            self._add_learner_evidence(evidence)
        if getattr(self.args, "robocasa_interface", "legacy") in (
            "informed",
            "mechanics",
            "frontier",
            "adaptive",
        ):
            if self.reset_statistics:
                evidence["training_episode_starts"] = self.training_start_evidence()
            evidence["training_phase_statistics"] = [
                dict(
                    name=leaf["name"],
                    transitions=int(self.phase_frames[index]),
                    completions=int(self.phase_completions[index]),
                    mean_metrics={
                        k: v / max(1, self.phase_frames[index])
                        for k, v in self.phase_metric_sums[index].items()
                    },
                    mean_diagnostics={
                        k: v / max(1, self.phase_frames[index])
                        for k, v in self.phase_diagnostic_sums[index].items()
                    },
                    minimum_diagnostics=dict(self.phase_diagnostic_minima[index]),
                    window="since last physical-context reset; learner-only LR changes retain counters; a zero transition count means no exposure",
                )
                for index, leaf in enumerate(self.curriculum["leaves"])
            ]
        if getattr(self.args, "robocasa_interface", "legacy") in ("frontier", "adaptive"):
            evidence["training_frontier_banks"] = self.training_env.env_method("frontier_status")
        self.pending_revision, self.pending_frame = self.curriculum["revision"], frames
        self.pending_context = self.context()
        self.calls += 1
        self.attempts += 1
        directory = self.output / "planner" / f"attempt_{self.attempts:02d}"
        self.future = self.pool.submit(
            self.planner.ask_decision,
            deepcopy(self.curriculum),
            deepcopy(self.config),
            evidence,
            self.memory,
            directory,
            model=self.args.model,
            reasoning_effort="max",
            proxy=self.args.proxy,
        )
        self.emit(
            "planner_started",
            call=self.calls,
            attempt=self.attempts,
            evidence_frame=frames,
            revision=self.pending_revision,
        )
        self.manifest()

    def _can_keep_native_episodes(self, curriculum, sources, changes):
        # Conservative whitelist: only learning_rate, with identical native
        # reward/routing/head/focus and no frontier replay. Other revisions use
        # the existing reset path, including actual structural/reward changes.
        semantics = lambda value: {key: item for key, item in value.items() if key != "revision"}
        return (
            bool(changes)
            and set(changes) <= {"learning_rate"}
            and (
                semantics(curriculum) == semantics(self.curriculum)
                and sources == list(range(len(self.curriculum["leaves"])))
                and self.focus_queue == curriculum.get("focus_names", ["root"]) == ["root"]
                and self.focus_index == 0
                and not self.config.get("frontier_replay_supported", False)
                and self.config.get("frontier_reset_probability", 0.0) == 0.0
            )
        )

    def _can_defer_root_reward(self, curriculum, sources, changes):
        if (
            set(changes) - {"dense_metric_weight", "dense_reward_scale"}
            or sources != [0]
            or self.focus_queue != ["root"]
            or self.focus_index != 0
            or len(self.curriculum["leaves"]) != 1
            or len(curriculum["leaves"]) != 1
            or self.config.get("frontier_replay_supported")
            or self.config.get("frontier_reset_probability", 0)
        ):
            return False
        old = self.curriculum["leaves"][0]["reward"]
        new = curriculum["leaves"][0]["reward"]
        if old.keys() != new.keys():
            return False
        changed = {k for k in old if old[k] != new[k]}
        coefficient_changed = any(value != self.config[key] for key, value in changes.items())
        if not (changed or coefficient_changed) or not changed <= set(self.planner.METRICS) - {
            "native",
            "phase_bonus",
        }:
            return False
        normalized = deepcopy(curriculum)
        normalized["revision"] = self.curriculum["revision"]
        normalized["leaves"][0]["reward"] = old
        return normalized == self.curriculum

    def _apply_learner_update(self, curriculum, sources, changes, preserve_identity=False):
        """Original PPO controls, kept separate from off-policy learner controls."""
        if not preserve_identity:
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
            # Preserve learned Adam moments/counters when changing only the rate.
            for parameter_group in self.model.policy.optimizer.param_groups:
                parameter_group["lr"] = lr
        if getattr(self.args, "robocasa_interface", "legacy") in (
            "informed",
            "mechanics",
            "frontier",
            "adaptive",
        ):
            from cogrow.robocasa.informed_policy import apply_exploration_controls

            apply_exploration_controls(self.model.policy, curriculum, changes)
            if "phase_action_stds" in self.config:
                active_names = {leaf["name"] for leaf in curriculum["leaves"]}
                self.config["phase_action_stds"] = {
                    k: v for k, v in self.config["phase_action_stds"].items() if k in active_names
                }

    def apply_ready(self):
        if self.future is None or not self.future.done():
            return
        try:
            decision = self.future.result()
            # Operational failures are not model decisions, even if a legacy daemon writes keep.
            if decision.get("operational_error") or "Planner unavailable" in decision.get("reason", ""):
                raise RuntimeError("Planner service unavailable; refusing synthetic keep")
            if self.pending_context != self.context():
                raise ValueError("reply refers to an obsolete curriculum or training focus")
            curriculum, sources, changes = self.planner.apply_decision(
                self.curriculum, decision, replay_supported=self.config["frontier_replay_supported"]
            )
            if decision["action"] == "revise_curriculum":
                preserve_native = self._can_keep_native_episodes(curriculum, sources, changes)
                if self._can_defer_root_reward(curriculum, sources, changes):
                    next_config = dict(self.config, **changes)
                    self.training_env.env_method("set_curriculum", curriculum, next_config)
                    event = dict(
                        frame=int(self.model.num_timesteps),
                        before_revision=self.curriculum["revision"],
                        revision=curriculum["revision"],
                        old_reward=deepcopy(self.curriculum["leaves"][0]["reward"]),
                        new_reward=deepcopy(curriculum["leaves"][0]["reward"]),
                        previous_coefficients={key: self.config[key] for key in changes},
                        changed_coefficients=dict(changes),
                        completed_episodes=self.episodes,
                        native_successes=self.training_successes,
                    )
                    self.curriculum = curriculum
                    self.config = next_config
                    self.reward_update_history.append(event)
                    self.emit("root_reward_queued_at_natural_resets", **event)
                elif preserve_native:
                    before_revision = self.curriculum["revision"]
                    self._apply_learner_update(curriculum, sources, changes, preserve_identity=True)
                    self.curriculum = curriculum
                    # FreshControlMixin queues this identical task specification
                    # for the next natural hard reset; it does not reset now.
                    self.training_env.env_method("set_curriculum", self.curriculum, self.config)
                    self.learner_only_updates.append(
                        dict(
                            frame=int(self.model.num_timesteps),
                            before_revision=before_revision,
                            revision=curriculum["revision"],
                            config_changes=deepcopy(changes),
                            completed_episode_count=self.episodes,
                            native_success_count=self.training_successes,
                            phase_frames=self.phase_frames.tolist(),
                            native_episodes_preserved=True,
                            statistics_context_revision=self.statistics_context_revision,
                        )
                    )
                    self.emit("learner_only_update_without_native_reset", **self.learner_only_updates[-1])
                else:
                    self._apply_learner_update(curriculum, sources, changes)
                    self.curriculum = curriculum
                    self.focus_queue = curriculum.get("focus_names", ["root"])
                    self.focus_index, self.focus_start = 0, int(self.model.num_timesteps)
                    self.deferred_focus_call = None
                    self.focus_episodes = self.focus_successes = 0
                    self.training_env.env_method("set_curriculum", self.curriculum, self.config)
                    self.training_env.env_method("set_focus", self.focus_queue[0])
                    self.model._last_obs = self.training_env.reset()
                    self.model._last_episode_starts = np.ones(self.training_env.num_envs, dtype=bool)
                    self.phase_frames[:] = 0
                    self.phase_completions[:] = 0
                    self.phase_native_successes[:] = 0
                    self.metric_sums = {k: 0.0 for k in self.metric_sums}
                    self.metric_maxima = {k: 0.0 for k in self.metric_sums}
                    self.phase_metric_sums = [{k: 0.0 for k in self.metric_sums} for _ in range(3)]
                    self.phase_diagnostic_sums = [{} for _ in range(3)]
                    self.phase_diagnostic_minima = [{} for _ in range(3)]
                    self.diagnostic_sums, self.diagnostic_squares = {}, {}
                    self.diagnostic_minima, self.diagnostic_maxima = {}, {}
                    self.diagnostic_count = 0
                    self.episodes = self.training_successes = 0
                    self.reset_statistics.clear()
                    self._stage_training_resets(reason="curriculum_change")
                    self._on_learner_context_changed("curriculum_change")
                self.save(f"revision_{curriculum['revision']}")
            self.memory = decision.get("memory", self.memory)
            interval = int(decision.get("review_after_frames", self.args.review_default_frames))
            minimum_interval = self.args.planner_min_review_frames
            interval = max(minimum_interval, min(self.args.review_max_frames, interval))
            self.next_review, review_timing = schedule_next_review(
                int(self.model.num_timesteps),
                interval,
                minimum_interval=minimum_interval,
                total_steps=self.args.total_steps,
                eval_interval=self.args.eval_interval,
                rollout_stride=self._control_stride(),
                trigger=getattr(self.args, "planner_review_trigger", "development"),
                calls_remaining=self.args.planner_max_calls - self.calls,
                session_start=self.session_start,
            )
            self.planner_failures = 0
            self.last_valid_review = int(self.model.num_timesteps)
            self.decisions.append(
                self.emit(
                    "planner_applied",
                    call=self.calls,
                    attempt=self.attempts,
                    evidence_frame=self.pending_frame,
                    decision=decision,
                    revision=self.curriculum["revision"],
                    next_review=self.next_review,
                    review_timing=review_timing,
                )
            )
        except Exception as exc:
            self.decisions.append(
                self.emit(
                    "planner_not_applied",
                    call=self.calls,
                    evidence_frame=self.pending_frame,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            self.calls -= 1  # invalid/service replies do not spend a successful-review slot
            self.planner_failures += 1
            delay = min(32768, 8192 * 2 ** (self.planner_failures - 1))
            self.next_review = int(self.model.num_timesteps) + delay
            if self.planner_failures >= 3:
                self.planner_disabled = True
                self.emit(
                    "planner_service_disabled",
                    failures=self.planner_failures,
                    reason="Three failed attempts; training continues with last valid specification",
                )
        self.future = None
        self.manifest()

    def finish(self):
        self.save("last")
        frame = int(self.model.num_timesteps)
        final = evaluate(
            self.model,
            self.eval_env,
            self.curriculum,
            self.config,
            self.args.final_episodes,
            self.args.final_seed_base + 10_000 * self.args.seed,
        )
        final.update(selected_frame=frame, selection="final training checkpoint")
        write(self.output / "final_test.json", final)
        self.emit("final_test", **final)
        self.manifest("complete", final_test=final)
