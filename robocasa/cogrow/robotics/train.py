"""Small continuous-control transfer of weak-start online CoGrow.

Three PPO arms share initialization and architecture. Only online CoGrow receives
training/development feedback; final test episodes never enter its evidence.
An explicitly selected CoGrow-SAC variant uses a separate shared-trunk policy and
objective-consistent off-policy replay; the default PPO path is unchanged.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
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

from cogrow.language_table.policy import HeadActorCriticPolicy
from .environment import RoboticsEnv
from . import planner as robotics_planner


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def schedule_next_review(frame, interval, *, minimum_interval, total_steps,
                         eval_interval, rollout_stride, trigger, calls_remaining):
    """Keep a final feasible review without violating exposure/call bounds."""
    requested = frame + interval
    cutoff = total_steps * 7 // 8
    last = cutoff // rollout_stride * rollout_stride
    if trigger == 'development':
        boundary = last // eval_interval * eval_interval
        last = ((boundary + rollout_stride - 1) // rollout_stride * rollout_stride
                if boundary else 0)
    feasible = calls_remaining > 0 and frame + minimum_interval <= last
    scheduled = min(requested, last) if feasible else requested
    return scheduled, dict(requested_frame=requested, last_eligible_frame=last,
        minimum_interval=minimum_interval, calls_remaining=calls_remaining,
        deadline_clamped=scheduled != requested,
        further_review_possible=bool(feasible and scheduled <= last))


def evaluate(model, env, curriculum, config, episodes, seed):
    """Fixed fresh-start seeds, stochastic actions, independent learner RNG."""
    if hasattr(env, 'evaluate_parallel'):
        return env.evaluate_parallel(model,curriculum,config,episodes,seed)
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
            random.seed(seed+index);np.random.seed(seed+index);torch.manual_seed(seed+index)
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
        self.pool = ThreadPoolExecutor(max_workers=1) if args.method == "cogrow" else None
        self.calls, self.memory = 0, ""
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
        self.episode_returns = np.zeros(args.num_envs)
        self.episode_native_returns = np.zeros(args.num_envs)
        self.reset_statistics = {}
        self._pending_episode_starts = {}

    def _stage_training_resets(self, indices=None, *, reason):
        """Retain VecEnv reset telemetry, without resetting or sampling anything.

        Commit only on the next real action. Explicit focus/curriculum resets
        may otherwise count an automatically reset world that was never used.
        """
        getter = getattr(self.model, 'get_env', None)
        infos = getattr(getter() if getter else None, 'reset_infos', ())
        if indices is None:
            self.episode_returns.fill(0)
            self.episode_native_returns.fill(0)
            self._pending_episode_starts.clear()
            indices = range(len(infos))
        for index in indices:
            if index >= len(infos) or not isinstance(infos[index], dict):
                continue
            info = infos[index]
            self._pending_episode_starts[index] = dict(
                kind='replayed' if info.get('frontier_replayed', False) else 'fresh',
                reason=reason, metrics=deepcopy(info.get('metrics', {})),
                geometry={key:float(value) for key,value in info.get('diagnostics', {}).items()
                          if key in ('distance_m', 'front_distance_m', 'native_eef_button_distance_m')})

    def _commit_training_start(self, index):
        start = self._pending_episode_starts.pop(index, None)
        if start is None:
            return
        group = self.reset_statistics.setdefault(start['kind'], dict(
            starts=0, reasons={}, metrics={}, geometry={}))
        group['starts'] += 1
        group['reasons'][start['reason']] = group['reasons'].get(start['reason'], 0) + 1
        for section in ('metrics', 'geometry'):
            for key, value in start[section].items():
                value = float(value)
                if not np.isfinite(value):
                    continue
                aggregate = group[section].setdefault(key, dict(count=0, total=0.,
                                                                minimum=value, maximum=value))
                aggregate['count'] += 1
                aggregate['total'] += value
                aggregate['minimum'] = min(aggregate['minimum'], value)
                aggregate['maximum'] = max(aggregate['maximum'], value)

    def training_start_evidence(self):
        groups = {}
        for name, group in self.reset_statistics.items():
            groups[name] = dict(starts=group['starts'], reasons=dict(group['reasons']))
            for section in ('metrics', 'geometry'):
                groups[name][section] = {key:dict(count=row['count'],
                    mean=row['total']/row['count'], minimum=row['minimum'], maximum=row['maximum'])
                    for key,row in group[section].items()}
        return dict(since_revision=self.curriculum['revision'], groups=groups,
            definition='Training episode starts with at least one executed native action, since the latest curriculum application. Fresh native resets and own-entry replay starts are separate. Unused resets replaced by a focus/curriculum change are excluded. This is training-only telemetry, not development/test outcomes. Compare start geometry with phase geometry to distinguish initial difficulty from subsequent drift; aggregate differences alone do not prove causation.')

    def _on_training_start(self):
        self._stage_training_resets(reason='training_start')
        self._on_learner_context_changed('training_start')

    def _on_learner_context_changed(self, reason):
        """Learner-specific state management after the existing native reset."""
        self.command_count=0
        self.command_abs=np.zeros(12)
        self.command_latent_abs=np.zeros(12)
        self.command_saturated=np.zeros(12)
        if (getattr(self.args,'experiment',None) or {}).get('episode_census',False):
            from .episode_census import EpisodeCensus
            self.episode_census=EpisodeCensus(self.curriculum['revision'],self.focus_queue[self.focus_index])

    def _observe_learner_step(self):
        """Optional distribution telemetry; the default learner needs none."""
        if hasattr(self,'episode_census'):
            for index,(start,info,done) in enumerate(zip(self.model._last_episode_starts,
                    self.locals['infos'],self.locals['dones'])):
                self.episode_census.observe(index,bool(start),info,bool(done))
        if not getattr(self.args,'experiment',None) or self.n_calls%16:
            return
        with torch.no_grad():
            obs,_=self.model.policy.obs_to_tensor(self.model._last_obs)
            means=self.model.policy.get_distribution(obs).distribution.mean.cpu().numpy()
        self.command_count+=len(means)
        self.command_latent_abs+=np.abs(means).sum(0)
        self.command_abs+=np.abs(np.clip(means,-1,1)).sum(0)
        self.command_saturated+=(np.abs(means)>=.95).sum(0)

    def _add_learner_evidence(self, evidence):
        evidence['policy_action_standard_deviations'] = self.model.policy.log_std.detach().exp().cpu().tolist()
        if hasattr(self,'episode_census'):
            evidence['training_episode_census']=self.episode_census.evidence()
        if getattr(self,'command_count',0):
            n=self.command_count
            evidence['deterministic_command_feedback']=dict(observations=n,
                mean_absolute_latent_mean=(self.command_latent_abs/n).tolist(),
                mean_absolute_clipped_command=(self.command_abs/n).tolist(),
                fraction_absolute_command_at_least_095=(self.command_saturated/n).tolist(),
                definition='Deterministic Gaussian means on every 16th existing training observation batch since context change; no new environment interactions, random draws or policy changes. Clipped means are deterministic native commands, not expectations of clipped stochastic actions. Distinguish learned means from exploration standard deviations.')

    def _control_stride(self):
        return max(1, int(getattr(self.model, 'n_steps', 1))
                   * int(getattr(self.model, 'n_envs', 1)))

    def _saved_model_class(self):
        return SAC if self.args.method == 'sac' else PPO

    def emit(self, event, **data):
        row = {"event":event, "frames":int(self.model.num_timesteps),
               "seconds":round(time.monotonic() - self.started, 2), **data}
        with (self.output / "events.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        return row

    def manifest(self, status="running", **extra):
        if hasattr(self,'episode_census'):
            extra['training_episode_census']=self.episode_census.evidence()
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
        self._observe_learner_step()
        self.episode_returns += self.locals["rewards"]
        for index, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            self.episode_native_returns[index] += info["native_reward"]
            self._commit_training_start(index)
            phase = info["phase_id"]
            self.phase_frames[phase] += 1
            for completed_phase in info.get("completed_phase_ids", [phase] if info["phase_completed"] else []):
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
                    self.diagnostic_sums[key] = self.diagnostic_sums.get(key, 0.) + value
                    self.diagnostic_squares[key] = self.diagnostic_squares.get(key, 0.) + value * value
                    self.diagnostic_minima[key] = min(self.diagnostic_minima.get(key, value), value)
                    self.diagnostic_maxima[key] = max(self.diagnostic_maxima.get(key, value), value)
                    self.phase_diagnostic_sums[phase][key] = self.phase_diagnostic_sums[phase].get(key, 0.) + value
                    self.phase_diagnostic_minima[phase][key] = min(self.phase_diagnostic_minima[phase].get(key, value), value)
            if done:
                self.emit("training_episode_return", worker=index, revision=self.curriculum["revision"],
                          objective_return=float(self.episode_returns[index]),
                          native_return=float(self.episode_native_returns[index]))
                self.episode_returns[index] = self.episode_native_returns[index] = 0.
                self.episodes += 1
                native_success = bool(info.get("episode_success", info["is_success"]))
                self.training_successes += int(native_success)
                self.phase_native_successes[phase] += int(native_success)
                if native_success:
                    record = self.emit('training_native_success',
                        revision=self.curriculum['revision'], phase_id=int(phase),
                        phase_name=self.curriculum['leaves'][phase]['name'],
                        focus=self.focus_queue[self.focus_index],
                        replayed=bool(info.get('frontier_replayed', False)),
                        episode_steps=int(info.get('episode_steps', 0)),
                        completed_phase_ids=list(info.get('completed_phase_ids', [])),
                        metrics=dict(info['metrics']),
                        native_reward=float(info.get('native_reward', 0.)),
                        native_success_credit=float(info.get('native_success_credit', 0.)))
                    self.native_success_records.append(record)
                    self.native_success_records = self.native_success_records[-8:]
                self.focus_episodes += 1
                self.focus_successes += int(info.get("focus_success", False))
                self._stage_training_resets([index], reason='automatic_episode_reset')
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps - self.last_progress >= 8192:
            self.emit("training_progress", phase_frames=self.phase_frames.tolist())
            self.manifest()
            self.last_progress = self.model.num_timesteps
        if getattr(self.args, 'planner_focus_handoff', 'immediate') == 'review':
            self.apply_ready()
            self.advance_focus()
        else:
            self.advance_focus()
            self.apply_ready()
        evaluated = False
        if self.model.num_timesteps >= self.next_eval:
            self.development()
            self.next_eval = (self.model.num_timesteps // self.args.eval_interval + 1) * self.args.eval_interval
            evaluated = True
        if evaluated or getattr(self.args, 'planner_review_trigger', 'development') == 'rollout':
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
        if (getattr(self.args, 'planner_focus_handoff', 'immediate') == 'review'
                and graduated and not expired and self.future is not None
                and self.pending_context == self.context()):
            if self.deferred_focus_call != self.calls:
                self.emit('focus_handoff_deferred', call=self.calls,
                    focus=self.focus_queue[self.focus_index],
                    focus_deadline=self.focus_start+self.args.total_steps//8,
                    reason='Pending same-context review; existing focus time limit still applies')
                self.deferred_focus_call = self.calls
            return
        self.emit("focus_finished", focus=self.focus_queue[self.focus_index],
                  episodes=self.focus_episodes, successes=self.focus_successes,
                  focus_budget_expired=bool(expired), threshold_reached=bool(graduated),
                  reason="training_success_threshold" if graduated else "focus_budget")
        self.focus_index += 1
        self.deferred_focus_call = None
        self.focus_start = int(self.model.num_timesteps)
        self.focus_episodes = self.focus_successes = 0
        self.training_env.env_method("set_focus", self.focus_queue[self.focus_index])
        self.model._last_obs = self.training_env.reset()
        self.model._last_episode_starts = np.ones(self.training_env.num_envs, dtype=bool)
        self._stage_training_resets(reason='focus_change')
        self._on_learner_context_changed('focus_change')
        if getattr(self.args, 'planner_review_trigger', 'development') == 'development':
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
        if (self.pool is None or self.future is not None or not self.history or self.calls >= self.args.planner_max_calls
                or frames < self.next_review or frames > self.args.total_steps * 7 // 8):
            return
        evidence = dict(environment_prior=self.eval_env.get_prior(),
            native_reward_source=self.eval_env.native_reward_source(),
            frames=frames, remaining_frames=self.args.total_steps - frames,
            development_evaluations=self.history[-5:],
            training_phase_frames=self.phase_frames.tolist(),
            training_phase_completions=self.phase_completions.tolist(),
            training_episodes=self.episodes, training_successes=self.training_successes,
            training_native_outcomes=dict(
                since_revision=self.curriculum['revision'],
                native_successes=self.training_successes,
                completed_episodes=self.episodes,
                native_successes_by_active_leaf={leaf['name']:int(self.phase_native_successes[i])
                    for i,leaf in enumerate(self.curriculum['leaves'])},
                recent_success_events=deepcopy(self.native_success_records),
                definition='Native task outcomes, separate from auxiliary phase completion. Counts are since the latest curriculum application; at most eight recent successful episode events retain their own revision/focus/replay provenance. These are training outcomes, not development/test estimates.'),
            training_focus=dict(queue=self.focus_queue, index=self.focus_index,
                start_frame=self.focus_start, episodes=self.focus_episodes,
                successes=self.focus_successes,
                definition="training focus completion; not independent development/test success"),
            training_mean_metrics={k: v / max(1, sum(self.phase_frames)) for k, v in self.metric_sums.items()},
            training_max_metrics=dict(self.metric_maxima),
            previous_decisions=self.decisions[-3:],
            review_schedule=dict(call_cap=self.args.planner_max_calls, calls_used=self.calls,
                trigger=getattr(self.args, 'planner_review_trigger', 'development'),
                focus_handoff=getattr(self.args, 'planner_focus_handoff', 'immediate'),
                focus_handoff_definition='Review mode applies ready replies before handoffs and defers early graduation only while a same-context reply is pending and the existing focus time budget has not expired. Stale-context rejection and the total budget remain unchanged.',
                development_evidence='latest completed fixed-cadence root evaluations; frame and revision are explicit',
                default_review_after_frames=self.args.total_steps // 16,
                minimum_review_after_frames=int(self.args.total_steps * .0375),
                maximum_review_after_frames=self.args.total_steps // 8,
                last_call_start_frame=self.args.total_steps * 7 // 8,
                total_frames=self.args.total_steps))
        if getattr(self.args, 'experiment', None):
            from cogrow.robocasa.optimization import enrich_prior
            evidence['environment_prior'] = enrich_prior(evidence['environment_prior'], self.args.experiment)
        if self.diagnostic_count:
            n = self.diagnostic_count
            evidence['training_diagnostics'] = {
                'transitions': n,
                'mean': {k:v/n for k,v in self.diagnostic_sums.items()},
                'std': {k:float(np.sqrt(max(0.,self.diagnostic_squares[k]/n-(v/n)**2)))
                        for k,v in self.diagnostic_sums.items()},
                'minimum': dict(self.diagnostic_minima), 'maximum': dict(self.diagnostic_maxima),
                'window': 'since last curriculum application; action statistics are actual clipped native actions',
            }
            self._add_learner_evidence(evidence)
        if getattr(self.args, 'robocasa_interface', 'legacy') in ('informed', 'mechanics', 'frontier', 'adaptive'):
            if self.reset_statistics:
                evidence['training_episode_starts'] = self.training_start_evidence()
            evidence['training_phase_statistics'] = [dict(
                name=leaf['name'], transitions=int(self.phase_frames[index]),
                completions=int(self.phase_completions[index]),
                mean_metrics={k:v/max(1, self.phase_frames[index]) for k,v in self.phase_metric_sums[index].items()},
                mean_diagnostics={k:v/max(1, self.phase_frames[index]) for k,v in self.phase_diagnostic_sums[index].items()},
                minimum_diagnostics=dict(self.phase_diagnostic_minima[index]),
                window='since last curriculum application; a zero transition count means no exposure',
            ) for index, leaf in enumerate(self.curriculum['leaves'])]
        if getattr(self.args, 'robocasa_interface', 'legacy') in ('frontier', 'adaptive'):
            evidence['training_frontier_banks'] = self.training_env.env_method('frontier_status')
        self.pending_revision, self.pending_frame = self.curriculum["revision"], frames
        self.pending_context = self.context()
        self.calls += 1
        directory = self.output / "planner" / f"call_{self.calls:02d}"
        self.future = self.pool.submit(self.planner.ask_decision, deepcopy(self.curriculum), deepcopy(self.config),
            evidence, self.memory, directory, model=self.args.model, reasoning_effort="max", proxy=self.args.proxy)
        self.emit("planner_started", call=self.calls, evidence_frame=frames,
                  revision=self.pending_revision)
        self.manifest()

    def _apply_learner_update(self, curriculum, sources, changes):
        """Original PPO controls, kept separate from off-policy learner controls."""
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
        if getattr(self.args, 'robocasa_interface', 'legacy') in ('informed', 'mechanics', 'frontier', 'adaptive'):
            from cogrow.robocasa.informed_policy import apply_exploration_controls
            apply_exploration_controls(self.model.policy, curriculum, changes)
            if 'phase_action_stds' in self.config:
                active_names = {leaf['name'] for leaf in curriculum['leaves']}
                self.config['phase_action_stds'] = {k:v for k,v in self.config['phase_action_stds'].items()
                                                    if k in active_names}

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
                self._stage_training_resets(reason='curriculum_change')
                self._on_learner_context_changed('curriculum_change')
                self.save(f"revision_{curriculum['revision']}")
            self.memory = decision.get("memory", "")
            interval = int(decision.get("review_after_frames", self.args.total_steps // 16))
            minimum_interval = int(.0375 * self.args.total_steps)
            interval = max(minimum_interval, min(self.args.total_steps // 8, interval))
            self.next_review, review_timing = schedule_next_review(
                int(self.model.num_timesteps), interval,
                minimum_interval=minimum_interval, total_steps=self.args.total_steps,
                eval_interval=self.args.eval_interval,
                rollout_stride=self._control_stride(),
                trigger=getattr(self.args, 'planner_review_trigger', 'development'),
                calls_remaining=self.args.planner_max_calls-self.calls)
            self.decisions.append(self.emit("planner_applied", call=self.calls,
                evidence_frame=self.pending_frame, decision=decision,
                revision=self.curriculum["revision"], next_review=self.next_review,
                review_timing=review_timing))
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
        if self.args.skip_final_test:
            self.manifest('development_complete', final_test_omitted=True)
            return
        saved = json.loads((self.output / "best_settings.json").read_text())
        cls = self._saved_model_class()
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
    p.add_argument("--method", choices=["cogrow", "fixed", "ai_prior", "ppo", "sac"], required=True)
    p.add_argument("--prior-scene", help="Initial native scene PNG for VLM reward generation")
    p.add_argument("--initial-ai-reward", help="Reuse a saved initial_ai_reward.json with ai_prior or cogrow")
    p.add_argument('--cogrow-learner', choices=['ppo','sac'], default='ppo',
                   help='Explicit CoGrow learner variant; SAC currently supports only the microwave own-entry interface')
    p.add_argument('--sac-value-feedback', action='store_true',
                   help='Explicit optional CoGrow-SAC variant: executed-action value feedback and one-shot critic-output controls')
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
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
    p.add_argument("--robocasa-interface", choices=['legacy', 'informed', 'mechanics', 'frontier', 'adaptive'], default='legacy')
    p.add_argument('--native-action-likelihood', action='store_true',
                   help='RoboCasa PPO: marginal sign probabilities for native gripper/mode controls')
    p.add_argument('--native-clipped-action-likelihood', action='store_true',
                   help='Experimental: additionally marginalize continuous-action clipping; requires --native-action-likelihood')
    p.add_argument('--native-success-credit', action='store_true',
                   help='RoboCasa informed curriculum: retain full native task reward in every phase')
    p.add_argument('--planner-review-trigger', choices=['development', 'rollout'], default='development',
                   help='Rollout mode honors review delays between fixed development evaluations')
    p.add_argument('--planner-focus-handoff', choices=['immediate', 'review'], default='immediate',
                   help='Review mode waits for a pending reply before early focus graduation, within the original focus budget')
    p.add_argument("--planner-max-calls", type=int, choices=range(1,13), default=12)
    p.add_argument("--skip-final-test", action='store_true', help='Development pilot only; no final success result')
    p.add_argument('--experiment-config', default=None,
                   help='Explicit versioned common PPO prior/observation/learner candidate JSON')
    p.add_argument('--eval-workers',type=int,default=1)
    args = p.parse_args()
    if (args.method == 'ai_prior' or args.initial_ai_reward) and (
            args.benchmark != 'robocasa' or args.method not in ('ai_prior','cogrow') or args.cogrow_learner != 'ppo'):
        p.error('The AI reward prior is for RoboCasa PPO (ai_prior or cogrow)')
    args.experiment = json.loads(Path(args.experiment_config).read_text()) if args.experiment_config else None
    if args.sac_value_feedback and args.cogrow_learner != 'sac':
        p.error('SAC value feedback requires the explicit CoGrow-SAC learner')
    if args.cogrow_learner == 'sac' and (args.method != 'cogrow' or args.benchmark != 'robocasa'
            or args.task != 'TurnOnMicrowave' or args.robocasa_interface != 'adaptive'
            or args.num_envs != 2):
        p.error('CoGrow-SAC requires TurnOnMicrowave, the adaptive interface and two training environments')
    if args.task == 'TurnOnMicrowave' and (args.benchmark != 'robocasa'
            or args.robocasa_interface not in ('informed', 'adaptive') or args.native_action_likelihood
            or args.native_success_credit or args.native_clipped_action_likelihood):
        p.error('TurnOnMicrowave requires its informed or own-entry adapter without native-action or credit overrides')
    if args.native_action_likelihood and (args.benchmark != 'robocasa'
            or args.robocasa_interface == 'legacy' or args.method == 'sac'):
        p.error('Native action likelihood requires an informed/mechanics/frontier RoboCasa PPO method')
    if args.native_clipped_action_likelihood and not args.native_action_likelihood:
        p.error('Clipped action likelihood requires --native-action-likelihood')
    if args.native_success_credit and (args.benchmark != 'robocasa' or args.robocasa_interface == 'legacy'):
        p.error('Native success credit requires a non-legacy RoboCasa interface')
    from .selection import CANCELLED_EXIT_CODE, cancel_unselected
    if cancel_unselected(args):
        raise SystemExit(CANCELLED_EXIT_CODE)
    env_class, planner = RoboticsEnv, robotics_planner
    if args.benchmark == "robocasa":
        from cogrow.robocasa.environment import RobocasaEnv
        from cogrow.robocasa import planner as robocasa_planner
        env_class, planner = RobocasaEnv, robocasa_planner
        if args.robocasa_interface == 'informed':
            from cogrow.robocasa.informed_environment import InformedRobocasaEnv
            from cogrow.robocasa import informed_planner
            env_class, planner = InformedRobocasaEnv, informed_planner
            if args.task == 'TurnOnMicrowave':
                from cogrow.robocasa.microwave_environment import MicrowaveRobocasaEnv
                from cogrow.robocasa import microwave_planner
                env_class, planner = MicrowaveRobocasaEnv, microwave_planner
        elif args.robocasa_interface == 'mechanics':
            from cogrow.robocasa.mechanics_environment import MechanicsRobocasaEnv
            from cogrow.robocasa import mechanics_planner
            env_class, planner = MechanicsRobocasaEnv, mechanics_planner
        elif args.robocasa_interface == 'frontier':
            from cogrow.robocasa.frontier_environment import FrontierRobocasaEnv
            from cogrow.robocasa import frontier_planner
            env_class, planner = FrontierRobocasaEnv, frontier_planner
        elif args.robocasa_interface == 'adaptive':
            from cogrow.robocasa.adaptive_environment import AdaptiveRobocasaEnv
            from cogrow.robocasa import adaptive_planner
            env_class, planner = AdaptiveRobocasaEnv, adaptive_planner
            if args.task == 'TurnOnMicrowave':
                from cogrow.robocasa.microwave_frontier_environment import MicrowaveFrontierRobocasaEnv
                from cogrow.robocasa import microwave_frontier_planner
                env_class, planner = MicrowaveFrontierRobocasaEnv, microwave_frontier_planner
                if args.cogrow_learner == 'sac':
                    from cogrow.robocasa.microwave_sac_environment import MicrowaveSACRobocasaEnv
                    from cogrow.robocasa import microwave_sac_planner
                    env_class, planner = MicrowaveSACRobocasaEnv, microwave_sac_planner
                    if args.sac_value_feedback:
                        from cogrow.robocasa import microwave_sac_value_planner
                        planner = microwave_sac_value_planner
        if args.task in ('TurnOffMicrowave', 'StartCoffeeMachine'):
            if args.robocasa_interface not in ('informed', 'adaptive'):
                p.error('Button tasks require informed or adaptive interface')
            if args.native_action_likelihood or args.native_success_credit or args.native_clipped_action_likelihood:
                p.error('Button tasks retain the original Gaussian policy and native reward credit')
            from cogrow.robocasa.button_environment import ButtonRobocasaEnv, ButtonFrontierRobocasaEnv
            from cogrow.robocasa import button_planner
            env_class = ButtonFrontierRobocasaEnv if args.robocasa_interface == 'adaptive' else ButtonRobocasaEnv
            planner = button_planner
    elif args.robocasa_interface != 'legacy':
        p.error('The informed interface is specific to RoboCasa')
    if args.experiment:
        if args.benchmark != 'robocasa' or args.method == 'sac' or args.cogrow_learner != 'ppo':
            p.error('The November 11 candidates are matched RoboCasa PPO arms')
        from cogrow.robocasa import optimization_planner
        planner = optimization_planner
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
        if args.robocasa_interface in ('informed', 'mechanics', 'frontier', 'adaptive'):
            config.update(distance_scale=.5, front_offset=.12, dense_metric_weight=0.)
        if args.native_action_likelihood:
            config['native_action_likelihood'] = True
        if args.native_clipped_action_likelihood:
            config['native_clipped_action_likelihood'] = True
        if args.native_success_credit:
            config['native_success_credit'] = True
    if args.cogrow_learner == 'sac':
        config.pop('gae_lambda')
        config.pop('entropy_coef')
        config.update(learning_rate=3e-4,sac_target_entropy=-12.)
    if args.experiment:
        config.update(args.experiment['config'])
        reward = curriculum['leaves'][0]['reward']
        reward.update({k:0. for k in planner.METRICS})
        reward.update(args.experiment['initial_weights'])
        reward['native'] = 1.
        planner.validate_curriculum(curriculum)
        planner.validate_controls({k:v for k,v in config.items() if k in planner.CONTROL_KEYS},
                                  replay_supported=env_class.frontier_replay_supported)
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
        prior = eval_env.get_prior()
        if args.experiment:
            from cogrow.robocasa.optimization import enrich_prior
            prior = enrich_prior(prior, args.experiment)
        if args.method == 'ai_prior' or args.initial_ai_reward:
            from cogrow.robocasa.initial_reward import initial_weights
            reward = curriculum['leaves'][0]['reward']
            facts = {k:v for k,v in prior.items() if k not in ('optimization_protocol','native_source_file')}
            rule = {k:config[k] for k in ('shaping_rule','gamma','dense_reward_scale',
                    'dense_metric_weight','distance_scale','front_offset') if k in config}
            rule.setdefault('shaping_rule', 'potential')
            rule['formula'] = ('native + scale*(Phi_next-Phi) + dense_metric_weight*Phi_next'
                               if rule['shaping_rule']=='progress' else
                               'native + scale*(gamma*Phi_next-Phi) + dense_metric_weight*Phi_next; '
                               'discounted potential uses zero next potential on termination')
            weights = initial_weights(args.task, facts, set(reward)-{'phase_bonus','native'}, rule,
                                      args.output, args.model, args.proxy, args.initial_ai_reward, args.prior_scene)
            reward.update(weights, native=1., phase_bonus=0.)
            planner.validate_curriculum(curriculum)
            env.env_method('set_curriculum', curriculum, config)
            eval_env.set_curriculum(curriculum, config)
            if 'optimization_protocol' in prior:
                prior['optimization_protocol'] = {**prior['optimization_protocol'], 'initial_weights':weights}
        write(args.output / "settings.json", {**vars(args), "output":str(args.output),
             "initial_curriculum":curriculum, "initial_config":config})
        write(args.output / "environment_prior.json", prior)
        if args.eval_workers>1:
            if args.method=='sac' or args.cogrow_learner!='ppo':
                raise ValueError('Parallel evaluator currently supports the matched PPO arms')
            from .vector_evaluation import ParallelNativeEvaluation
            eval_env=ParallelNativeEvaluation(eval_env,env_class,args.task,curriculum,config,reward_mode,
                args.horizon,args.eval_workers,args.output)
        if args.method == "sac" or args.cogrow_learner == 'sac':
            policy_kwargs = dict(net_arch=[128,128])
            if args.robocasa_interface in ('informed', 'mechanics', 'frontier', 'adaptive'):
                from cogrow.robocasa.informed_policy import InformedExtractor
                policy_kwargs['features_extractor_class'] = InformedExtractor
            learner_class, policy_class = SAC, 'MultiInputPolicy'
            if args.cogrow_learner == 'sac':
                from cogrow.robocasa.sac_policy import SharedRoutedSACPolicy
                from .sac_control import ObjectiveAwareSAC
                learner_class, policy_class = ObjectiveAwareSAC, SharedRoutedSACPolicy
            model = learner_class(policy_class, env, learning_rate=3e-4, gamma=.99,
                        buffer_size=100000, learning_starts=10000, batch_size=256,
                        train_freq=1, gradient_steps=-1, seed=args.seed, device=args.device,
                        policy_kwargs=policy_kwargs, verbose=0)
        else:
            policy_class = HeadActorCriticPolicy
            if args.robocasa_interface in ('informed', 'mechanics', 'frontier', 'adaptive'):
                from cogrow.robocasa.informed_policy import InformedHeadPolicy
                policy_class = InformedHeadPolicy
            if args.native_action_likelihood:
                from cogrow.robocasa.native_action_policy import NativeActionHeadPolicy
                policy_class = NativeActionHeadPolicy
            if args.native_clipped_action_likelihood:
                from cogrow.robocasa.clipped_action_policy import NativeClippedActionHeadPolicy
                policy_class = NativeClippedActionHeadPolicy
            learner = (args.experiment or {}).get('learner', {})
            if args.experiment and args.experiment.get('observation') == 'compact_geometry':
                from cogrow.robocasa.optimization import CompactGeometryHeadPolicy
                policy_class = CompactGeometryHeadPolicy
            model = PPO(policy_class, env, learning_rate=config['learning_rate'], n_steps=learner.get('n_steps',256),
                        batch_size=learner.get('batch_size',256), n_epochs=learner.get('n_epochs',4),
                        gamma=config['gamma'], gae_lambda=config['gae_lambda'],
                        clip_range=.2, ent_coef=config['entropy_coef'], vf_coef=.5, max_grad_norm=1.,
                        seed=args.seed, device=args.device, policy_kwargs=dict(log_std_init=-.5), verbose=0)
            if args.experiment:
                from cogrow.robocasa.informed_policy import apply_exploration_controls
                apply_exploration_controls(model.policy, curriculum, args.experiment.get('initial_exploration', {}))
                initial_hash=hashlib.sha256()
                for key,value in sorted(model.policy.state_dict().items()):
                    initial_hash.update(key.encode());initial_hash.update(value.detach().cpu().numpy().tobytes())
                write(args.output/'learner_runtime.json', dict(
                    n_envs=args.num_envs,n_steps=model.n_steps,batch_size=model.batch_size,n_epochs=model.n_epochs,
                    policy_class=type(model.policy).__name__,
                    initial_stds=model.policy.log_std.detach().exp().cpu().tolist(),
                    parameter_count=sum(p.numel() for p in model.policy.parameters()),
                    initial_parameters_sha256=initial_hash.hexdigest()))
        model.set_logger(configure(str(args.output / "sb3"), ["csv"]))
        if args.cogrow_learner == 'sac':
            runtime = dict(
                learner=('shared_trunk_SAC_value_feedback_v1' if args.sac_value_feedback else 'shared_trunk_SAC_v1'),model_class=type(model).__name__,
                policy_class=type(model.policy).__name__,
                parameter_count_including_targets=sum(parameter.numel() for parameter in model.policy.parameters()),
                entropy_temperature_parameters=int(model.log_ent_coef.numel()),
                hidden_sizes=[128,128],phase_head_capacity=model.policy.capacity,
                learning_rate=model.learning_rate,gamma=model.gamma,
                initial_entropy_temperature=float(model.log_ent_coef.detach().exp().cpu()),
                target_entropy=float(model.target_entropy),learning_starts=model.learning_starts,
                replay_capacity_transitions=model.replay_buffer.buffer_size*model.n_envs,
                batch_size=model.batch_size,train_frequency=model.train_freq.frequency,
                train_frequency_unit=model.train_freq.unit.value,gradient_steps=model.gradient_steps,
                revision_warmup_transitions=model.revision_warmup_transitions,
                control_stride=512,initial_replay_probability=config['frontier_reset_probability'])
            if args.sac_value_feedback:
                runtime['critic_value_feedback'] = dict(window_transitions=1024,
                    initial_resets=0, reset_requires_planner_command=True,
                    data_source='Executed policy-driven training transitions; no extra draws or environment interactions',
                    reset_scope='Selected critic and target outputs and their Adam states; actor/shared trunks/entropy retained')
            write(args.output/'learner_runtime.json', runtime)
        callback_class = OnlineControl
        if args.cogrow_learner == 'sac':
            from .sac_control import SACOnlineControl
            callback_class = SACOnlineControl
            if args.sac_value_feedback:
                from .sac_value_control import SACValueOnlineControl
                callback_class = SACValueOnlineControl
        callback = callback_class(args, curriculum, config, eval_env, planner=planner)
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
