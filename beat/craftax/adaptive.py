"""BEAT training with one asynchronous planner decision every 50M frames."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time
from typing import Any, Mapping, NamedTuple, Sequence

from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from beat.craftax.tree import (
    AdaptiveTarget,
    CompiledTreeRuntime,
    apply_split,
    compile_tree_runtime,
    index_tree,
    make_initial_curriculum,
    remap_phase_heads,
)
from beat.craftax.model import PhaseActorCritic, apply_policy, initial_memory, initialize_phase_params
from beat.craftax.train import (
    RunnerState,
    initial_visited,
    make_observer,
    make_train_step,
    save_model,
    tree_select,
)


from beat import ROOT as REPO_ROOT

from beat.planner import run_codex_json  # noqa: E402


class TreeEvaluation(NamedTuple):
    success: Any
    phase_ids: Any
    steps: Any
    entry_satisfied: Any
    phase_attempts: Any
    phase_successes: Any


class TreeEvaluationWithEndpoints(NamedTuple):
    evaluation: TreeEvaluation
    terminal_state_values: Any
    active_at_limit: Any


class RollbackSnapshot(NamedTuple):
    """In-memory pre-split state for one automatic rollback probation window.

    PPO parameters, Adam state, the compiled tree and the runner are immutable
    JAX/Flax values at capture time.  Keeping a single candidate at a time
    makes restoring the exact pre-split learner transactional, without
    retaining an unbounded GPU-resident history.
    """

    curriculum: dict[str, Any]
    runtime: CompiledTreeRuntime
    network: PhaseActorCritic
    train_state: TrainState
    train_step: Any
    evaluator: Any
    runner: RunnerState
    planner_memory: str
    metadata: dict[str, Any]


def make_tree_evaluator(
    *,
    environment: Any,
    environment_params: Any,
    network: PhaseActorCritic,
    observe: Any,
    runtime: CompiledTreeRuntime,
    max_steps: int,
    deterministic: bool,
    record_endpoints: bool = False,
) -> Any:
    """Evaluate one tree target, optionally returning compact endpoint values."""

    step_environment = jax.vmap(
        environment.step,
        in_axes=(0, 0, 0, None),
    )
    observe_batch = jax.vmap(observe)
    phase_count = len(runtime.skills)

    def evaluate(
        parameters: Any,
        rng: Any,
        initial_states: Any,
        initial_phase_ids: Any,
        target: AdaptiveTarget,
    ) -> TreeEvaluation | TreeEvaluationWithEndpoints:
        observation = observe_batch(initial_states)
        (
            initial_phase_ids,
            phase_attempts,
            phase_successes,
        ) = runtime.advance_with_events(
            initial_states,
            initial_phase_ids,
            target.end,
        )
        final_target = target.end == phase_count - 1
        entry_satisfied = jnp.where(
            final_target,
            runtime.goal_complete(initial_states),
            initial_phase_ids > target.end,
        )
        active = jnp.logical_not(entry_satisfied)
        success = entry_satisfied
        steps = jnp.zeros(initial_phase_ids.shape, dtype=jnp.int32)

        def environment_step(carry: tuple[Any, ...]) -> tuple[Any, ...]:
            (
                state,
                current_observation,
                phase_ids,
                active,
                success,
                steps,
                attempts,
                successes,
                key,
                iteration,
                memory,
            ) = carry
            phase_ids, before_attempts, before_successes = (
                runtime.advance_with_events(state, phase_ids, target.end)
            )
            attempts = jnp.logical_or(
                attempts,
                before_attempts & active[..., None],
            )
            successes = jnp.logical_or(
                successes,
                before_successes & active[..., None],
            )
            active_phase_ids = jnp.minimum(phase_ids, target.end)
            logits, _value, next_memory = apply_policy(
                network, parameters,
                current_observation,
                active_phase_ids,
                memory,
            )
            key, action_key, environment_key = jax.random.split(key, 3)
            action = (
                jnp.argmax(logits, axis=-1)
                if deterministic
                else jax.random.categorical(action_key, logits)
            )
            (
                _base_observation,
                stepped_state,
                _native_reward,
                done,
                _info,
            ) = step_environment(
                jax.random.split(environment_key, active.shape[0]),
                state,
                action,
                environment_params,
            )
            (
                stepped_phase_ids,
                step_attempts,
                step_successes,
            ) = runtime.advance_with_events(
                stepped_state,
                phase_ids,
                target.end,
            )
            attempts = jnp.logical_or(
                attempts,
                step_attempts & active[..., None],
            )
            successes = jnp.logical_or(
                successes,
                step_successes & active[..., None],
            )
            newly_successful = jnp.logical_and(
                active,
                jnp.where(
                    final_target,
                    runtime.goal_complete(stepped_state),
                    stepped_phase_ids > target.end,
                ),
            )
            next_active = jnp.logical_and(
                active,
                jnp.logical_not(jnp.logical_or(done, newly_successful)),
            )
            next_state = tree_select(active, stepped_state, state)
            return (
                next_state,
                observe_batch(next_state),
                jnp.where(active, stepped_phase_ids, phase_ids),
                next_active,
                jnp.logical_or(success, newly_successful),
                steps + active.astype(jnp.int32),
                attempts,
                successes,
                key,
                iteration + 1,
                jax.tree.map(lambda value: jnp.where(next_active[..., None], value, 0.0), next_memory),
            )

        result = jax.lax.while_loop(
            lambda carry: jnp.logical_and(
                jnp.any(carry[3]),
                carry[9] < max_steps,
            ),
            environment_step,
            (
                initial_states,
                observation,
                initial_phase_ids,
                active,
                success,
                steps,
                phase_attempts,
                phase_successes,
                rng,
                jnp.asarray(0, dtype=jnp.int32),
                initial_memory(network, initial_phase_ids.shape[0]),
            ),
        )
        evaluation = TreeEvaluation(
            result[4],
            result[2],
            result[5],
            entry_satisfied,
            result[6],
            result[7],
        )
        if record_endpoints:
            from beat.craftax.diagnostics import state_values
            return TreeEvaluationWithEndpoints(
                evaluation, state_values(result[0]), result[3])
        return evaluation

    return jax.jit(evaluate)


def build_codex_prompt(
    *,
    curriculum: Mapping[str, Any],
    active_stage_node_id: str,
    evidence: Mapping[str, Any],
    planner_prior: str,
    planner_memory: str,
    max_skills: int | None,
    add_native_reward: bool = False,
    config: Mapping[str, Any] | None = None,
) -> str:
    config = config or {}
    dense_scale = float(config.get("dense_reward_scale", 0.01))
    radius = int(config.get("nearest_offset_radius", 30))
    health_scale = float(config.get("health_penalty_scale", 0.1))
    kill_scale = float(config.get("kill_progress_scale", 1.0))
    energy_scale = float(config.get("energy_potential_scale", 0.0))
    reward_clip = config.get("reward_clip", 1.0)
    clipping = (
        "disabled"
        if reward_clip is None
        else f"[-{float(reward_clip):g}, {float(reward_clip):g}]"
    )
    frontier_after_split = (
        "retained and routed through the revised stage entry"
        if config.get("retain_frontier_on_split", False)
        else "cleared"
    )
    internal_replay = (
        "\nIn the joint final stage only, replay also stores real forward handoffs "
        "between its leaves, excluding environment termination, final-goal success, and already "
        "completed episodes. These states share the existing stage-entry buffer; "
        "valid slots are sampled uniformly with the same replay probability and "
        "no per-leaf quota. Reset routing skips leaves already satisfied in the "
        "sampled state. Earlier stages keep their original entry-only replay."
        if config.get("replay_internal_skill_entries", False)
        else ""
    )
    index = index_tree(curriculum["tree"])
    active_phases = index.descendant_phases(active_stage_node_id)
    phase_limit = (
        "unbounded (no configured leaf cap; use measured rollback evidence)"
        if max_skills is None
        else str(max_skills)
    )
    memory_training = (
        "\nThe fixed GRU128 actor/critic memories use the unchanged observation. PPO shuffles "
        "whole environment sequences and backpropagates through each rollout; hidden state "
        "is detached between rollouts. Memory persists across internal phase handoffs but "
        "starts at zero after fresh/frontier resets, stage changes and split resets. "
        "Splits preserve shared encoder/GRU parameters and Adam state."
        if config.get("model_architecture") == "gru_memory" else ""
    )
    prompt = f"""You are revising an adaptive BEAT curriculum for full Craftax.

The PPO implementation is fixed. It uses one global {int(config.get('num_envs', 1024))}x{int(config.get('rollout_steps', 64))} rollout, one mixed
cross-phase GAE batch, {config.get('model_architecture', 'first_layer_shared')} phase-conditioned heads, and one global Adam update.{memory_training}
You may only keep training or split one active leaf into two children.

Current reward settings: dense_reward_scale={dense_scale:g},
health_penalty_scale={health_scale:g}, kill_progress_scale={kill_scale:g},
child-spec total reward clipping={clipping}. The health term is
health_penalty_scale * min(0, next_health - previous_health).
Any native reward is added after child-spec clipping without re-clipping.
At a split, active environments reset to fresh roots; stage-entry replay
buffers are {frontier_after_split}.{internal_replay}

Durable domain prior:
{planner_prior}

Planner memory from the previous decision:
{planner_memory or '(none yet)'}

Current phase count: {len(index.leaf_order)} / {phase_limit}
Current active subtree: {active_stage_node_id}
Leaves eligible for splitting: {json.dumps(active_phases)}

Current curriculum:
{json.dumps(curriculum, indent=2, sort_keys=True)}

Recent measured information:
{json.dumps(evidence, indent=2, sort_keys=True)}

Return exactly one JSON object without Markdown. Choose one schema:

{{
  "action": "keep_training",
  "reason": "short evidence-based explanation",
  "memory": "concise durable conclusion for the next decision"
}}

or

{{
  "action": "split_phase",
  "target_phase": "one eligible active leaf",
  "composition": "seqand or xor",
  "selector": {{"type": "..."}},
  "children": [
    {{"name": "...", "success_condition": {{...}}, "reward": {{...}}}},
    {{"name": "...", "success_condition": {{...}}, "reward": {{...}}}}
  ],
  "reason": "why this boundary solves the measured bottleneck",
  "memory": "concise durable conclusion for the next decision"
}}

For seqand omit selector. For xor, selector true routes to children[0] and
false routes to children[1]. XOR selectors and success conditions may use only:
inventory_at_least(field,target), tool_tier_at_least(tool,tier),
player_level_at_least(level), player_level_equals(level),
player_health_at_least(health), player_food_at_least(value),
player_drink_at_least(value), player_energy_at_least(value),
player_dexterity_at_least(value), player_strength_at_least(value),
current_floor_has_diamond, current_level_kills_at_least(kills),
down_ladder_within(distance), down_ladder_unlocked, and nested all/any.
Use {{"type":"down_ladder_within","distance":N}} for Manhattan distance <= N
to an actual down-ladder on the current floor; distance 0 means standing on it.
This predicate does not imply the ladder is unlocked.
{{"type":"down_ladder_unlocked"}} requires an actual current-floor down-ladder
and at least eight current-floor kills. Combine ladder facts with
player_level_equals inside all when a boundary belongs to a particular floor.
These predicates can distinguish approaching a ladder from executing DESCEND.

Rewards must use BEAT's existing schema: progress with type
inventory/tool/player_level/current_level_kills/player_dexterity/player_strength, optional field and target;
dense_blocks as Craftax BlockType names; achievements as Craftax Achievement
names; optional dense_items with the supported item LADDER_DOWN.
For player_level progress, target is the absolute destination floor (default 1):
only crossing from below that floor to at least it pays +1. Use target 2 for
Mines entry; repeatedly entering floor 1 must not reward the floor-2 objective.
player_dexterity and player_strength progress use min(next attribute, target)
minus min(previous attribute, target); target 2 rewards the first upgrade of
the specified attribute.
current_level_kills progress uses positive same-floor increments after capping
both counts at target, multiplied by {kill_scale:g} and divided by target. Surface starts at 10, so targets up to
8 cannot reward surface combat; transitions and kills beyond target pay nothing.
For every child that approaches an open down-ladder or descends into the dungeon
or Gnomish Mines, declare "dense_items": ["LADDER_DOWN"]. This uses the configured
{dense_scale:g} dense scale and Manhattan distance capped at radius {radius}; approach shaping
applies only when both states have an unlocked ladder on the same floor.
It adds no policy observation or coordinate feature. Retain this shaping when
splitting a descent phase into approach and descent children. Copy an existing
reward when no better supported shaping is justified.

Do not alter the immutable final_goal_condition, environment, PPO settings, observation,
existing leaves outside the selected leaf, or create code/generated functions.
Do not split merely because the option exists. Prefer keep_training unless the
evidence identifies two genuinely distinct control problems or a materially
shorter credit horizon. Respect the configured phase limit: {phase_limit}.
"""
    if add_native_reward:
        energy_term = " + energy potential shaping" if energy_scale else ""
        prompt += f"""
Training total reward = unchanged native environment reward + child spec reward{energy_term}.
Native reward already rewards achievements and includes positive and negative
health changes. The child spec reward is additive, not a replacement for native
reward. The immutable final_goal_condition and supported DSL remain unchanged.
"""
    if energy_scale:
        prompt += f"""
Energy shaping applies in every phase after child-spec clipping, without re-clipping:
Phi(s)={energy_scale:g}*min(player_energy,3), reward addition =
{float(config['gamma']):g}*Phi(next)-Phi(previous). Next potential is zero on environment
termination, current training-target success, or an already completed target, before reset.
Internal leaf handoffs within the joint final stage, including eight kills before descent,
are not terminals and retain their energy potential. Energy and sleeping/resting flags
are already in the original observation; no action is forced or masked by this shaping.
"""
    return prompt


def _host_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: (
            np.asarray(jax.device_get(value)).tolist()
            if name == "skill_frames"
            else float(jax.device_get(value))
        )
        for name, value in metrics.items()
    }


def _phase_evidence(result: TreeEvaluation, names: Sequence[str]) -> dict[str, Any]:
    attempts = np.asarray(jax.device_get(result.phase_attempts), dtype=bool).sum(axis=0)
    successes = np.asarray(jax.device_get(result.phase_successes), dtype=bool).sum(axis=0)
    return {
        name: {
            "attempts": int(attempts[index]),
            "successes": int(successes[index]),
            "success_rate": (
                float(successes[index] / attempts[index])
                if attempts[index]
                else 0.0
            ),
        }
        for index, name in enumerate(names)
    }


def _stage_completion_rates(
    result: TreeEvaluation,
    runtime: CompiledTreeRuntime,
    curriculum: Mapping[str, Any],
) -> dict[str, float]:
    final_ids = np.asarray(jax.device_get(result.phase_ids), dtype=np.int32)
    rates: dict[str, float] = {}
    for name, node_id in zip(
        curriculum["stage_names"],
        curriculum["stage_node_ids"],
        strict=True,
    ):
        target = runtime.target(curriculum, node_id)
        rates[str(name)] = float((final_ids > int(target.end)).mean())
    return rates


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _read_split_review(path: Path) -> Mapping[str, Any] | None:
    if not path.exists():
        return None
    try:
        review = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(review, Mapping):
        return None
    if review.get("approved") is False:
        return review
    reason = review.get("reason")
    if review.get("approved") is True and isinstance(reason, str) and reason.strip():
        return review
    return None


def _make_optimizer(
    config: Mapping[str, Any],
    *,
    remaining_frames: int,
    batch_size: int,
) -> Any:
    total_updates = max(1, remaining_frames // batch_size)
    optimizer_steps = (
        total_updates
        * int(config["update_epochs"])
        * int(config["num_minibatches"])
    )
    learning_rate = optax.linear_schedule(
        init_value=float(config["learning_rate"])
        * remaining_frames
        / int(config["total_frames"]),
        end_value=0.0,
        transition_steps=max(1, optimizer_steps),
    )
    return optax.chain(
        optax.clip_by_global_norm(float(config["max_grad_norm"])),
        optax.adam(learning_rate, eps=1e-5),
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    if args.max_skills < 0:
        raise ValueError("--max-skills must be nonnegative; 0 disables the cap")
    if args.rollback_window_frames <= 0:
        raise ValueError("--rollback-window-frames must be positive")
    if args.rollback_patience_evaluations <= 0:
        raise ValueError("--rollback-patience-evaluations must be positive")
    if not 0.0 <= args.rollback_min_drop <= 1.0:
        raise ValueError("--rollback-min-drop must be in [0, 1]")
    max_skills: int | None = None if args.max_skills == 0 else int(args.max_skills)
    config_path = Path(args.config).resolve()
    skills_path = Path(args.skills).resolve()
    output_directory = Path(args.output_dir).resolve()
    output_directory.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    from beat.craftax.frame_budget import training_frame_limit
    execution_limit = training_frame_limit(config)
    planner_stop_frames = config.get("planner_stop_frames")
    adaptive_frontier_replay = bool(config.get("adaptive_frontier_replay", False))
    base_frontier_probability = float(config["frontier_reset_probability"])
    initial_spec = json.loads(skills_path.read_text(encoding="utf-8"))
    planner_prior = (
        Path(args.planner_prior).resolve().read_text(encoding="utf-8")
        if args.planner_prior
        else ""
    )
    resume_manifest_path = (
        Path(args.resume_manifest).resolve() if args.resume_manifest else None
    )
    resume_manifest = (
        json.loads(resume_manifest_path.read_text(encoding="utf-8"))
        if resume_manifest_path
        else None
    )
    resume_checkpoint = (
        serialization.msgpack_restore(
            Path(resume_manifest["latest_checkpoint"]).read_bytes()
        )
        if resume_manifest
        else None
    )
    curriculum = (
        deepcopy(resume_manifest["curriculum"])
        if resume_manifest
        else (
            deepcopy(initial_spec)
            if "tree" in initial_spec
            else make_initial_curriculum(initial_spec["skills"])
        )
    )
    total_frames = int(resume_manifest["total_frames"]) if resume_manifest else 0

    environment = make_craftax_env_from_name(
        str(config["env_id"]),
        auto_reset=False,
    )
    environment_params = environment.default_params.replace(
        max_timesteps=int(config["max_episode_steps"]),
        always_diamond=bool(config["always_diamond"]),
    )
    observe = make_observer(
        environment,
        radius=int(config["nearest_offset_radius"]),
        block_names=config["nearest_offset_blocks"],
        entity_names=config["nearest_offset_entities"],
    )
    seed = int(config["seed"])
    rng = jax.random.PRNGKey(seed)
    rng, reset_key, initialization_key = jax.random.split(rng, 3)
    reset_environment = jax.vmap(environment.reset, in_axes=(0, None))
    _base_observation, initial_states = reset_environment(
        jax.random.split(reset_key, int(config["num_envs"])),
        environment_params,
    )
    initial_observation = jax.vmap(observe)(initial_states)
    observation_size = int(initial_observation.shape[-1])
    action_dim = int(environment.action_space(environment_params).n)
    runtime = compile_tree_runtime(
        curriculum,
        radius=int(config["nearest_offset_radius"]),
        dense_reward_scale=float(config["dense_reward_scale"]),
        health_penalty_scale=float(config["health_penalty_scale"]),
        reward_clip=config.get("reward_clip", 1.0),
        kill_progress_scale=float(config.get("kill_progress_scale", 1.0)),
    )
    network = PhaseActorCritic(
        action_dim=action_dim,
        skill_count=len(runtime.skills),
        layer_width=int(config["layer_width"]),
        architecture=str(config["model_architecture"]),
    )
    initial_checkpoint = (
        serialization.msgpack_restore(
            Path(config["initial_checkpoint"]).read_bytes()
        )
        if config["initial_checkpoint"]
        else None
    )
    parameters = (
        resume_checkpoint["params"]
        if resume_checkpoint
        else initialize_phase_params(
            network,
            initialization_key,
            observation_size,
            initial_checkpoint["params"] if initial_checkpoint else None,
        )
    )
    batch_size = int(config["num_envs"]) * int(config["rollout_steps"])
    optimizer = _make_optimizer(
        config,
        remaining_frames=int(config["total_frames"]) - total_frames,
        batch_size=batch_size,
    )
    train_state = TrainState.create(
        apply_fn=network.apply,
        params=parameters,
        tx=optimizer,
    )

    def compile_program() -> tuple[Any, Any]:
        return (
            make_train_step(
                environment=environment,
                environment_params=environment_params,
                network=network,
                observe=observe,
                advance_satisfied=runtime.advance,
                skill_reward=runtime.skill_runtime.reward,
                goal_complete=runtime.goal_complete,
                config=config,
                combat_skill_mask=[
                    skill.get("reward", {}).get("progress", {}).get("type")
                    == "current_level_kills" for skill in runtime.skills
                ],
                tree_routing=(
                    runtime.root_skill,
                    runtime.target_entry_skill,
                    runtime.crossed_target_entry,
                ),
            ),
            make_tree_evaluator(
                environment=environment,
                environment_params=environment_params,
                network=network,
                observe=observe,
                runtime=runtime,
                max_steps=int(config["max_episode_steps"]),
                deterministic=bool(config["deterministic_evaluation"]),
            ),
        )

    train_step, evaluator = compile_program()
    evaluation_count = int(config["evaluation_episodes"])
    evaluation_keys = jax.random.split(
        jax.random.PRNGKey(int(config["evaluation_seed"])),
        evaluation_count,
    )
    _evaluation_observation, evaluation_states = reset_environment(
        evaluation_keys,
        environment_params,
    )
    updates_per_evaluation = max(
        1,
        int(config["evaluation_interval_frames"]) // batch_size,
    )
    history = list(resume_manifest.get("history", ())) if resume_manifest else []
    root_goal_history = (
        list(resume_manifest.get("root_goal_history", ()))
        if resume_manifest
        else []
    )
    codex_events = (
        list(resume_manifest.get("codex_events", ()))
        if resume_manifest
        else []
    )
    planner_memory = str(resume_manifest.get("planner_memory", "")) if resume_manifest else ""
    completed_stages = (
        list(resume_manifest.get("completed_stages", ()))
        if resume_manifest
        else []
    )
    exhausted_stages: list[str] = []
    start_stage = (
        int(resume_checkpoint["metadata"]["target_stage_index"])
        if resume_checkpoint
        else 0
    )
    if (
        resume_checkpoint
        and str(curriculum["stage_names"][start_stage]) in completed_stages
    ):
        start_stage += 1
    if resume_manifest:
        rng = jax.random.fold_in(rng, total_frames // batch_size)

    latest_checkpoint = str(
        Path(resume_manifest["latest_checkpoint"]).resolve()
    ) if resume_manifest else ""
    status = "running"
    current_stage_index = min(start_stage, len(curriculum["stage_node_ids"]) - 1)
    current_stage_frames = 0
    latest_metrics: dict[str, Any] = {}
    # Only one proposed split is on probation at a time.  The heavyweight
    # pre-split objects stay in memory for an exact within-process rollback;
    # an audit snapshot of model/tree/Adam is also written before every split.
    rollback_snapshot: RollbackSnapshot | None = None
    rollback_active: dict[str, Any] | None = None
    rollback_events = (
        list(resume_manifest.get("rollback_events", ()))
        if resume_manifest
        else []
    )

    if resume_manifest and resume_manifest.get("rollback", {}).get("active"):
        rollback_events.append({
            "event": "rollback_snapshot_not_resumed",
            "total_frames": total_frames,
            "reason": "rollback snapshots are deliberately process-local; no split is active after resume",
        })

    def model_config() -> dict[str, Any]:
        return {
            "action_dim": action_dim,
            "skill_count": len(runtime.skills),
            "layer_width": int(config["layer_width"]),
            "architecture": str(config["model_architecture"]),
            "observation_size": observation_size,
            "nearest_offset_radius": int(config["nearest_offset_radius"]),
            "nearest_offset_blocks": ",".join(config["nearest_offset_blocks"]),
            "nearest_offset_entities": ",".join(config["nearest_offset_entities"]),
        }

    def manifest_payload() -> dict[str, Any]:
        return {
            "format": "beat_tree_run",
            "format_version": 1,
            "config": str(config_path),
            "skills": str(skills_path),
            "planner_prior": str(Path(args.planner_prior).resolve())
            if args.planner_prior
            else "",
            "require_split_review": bool(args.require_split_review),
            "max_skills": max_skills,
            "rollback": {
                "enabled": bool(args.enable_rollback),
                "window_frames": int(args.rollback_window_frames),
                "patience_evaluations": int(args.rollback_patience_evaluations),
                "min_drop": float(args.rollback_min_drop),
                "active": rollback_active,
            },
            "rollback_events": rollback_events,
            "status": status,
            "completed_stages": completed_stages,
            "exhausted_stages": exhausted_stages,
            "current_stage_index": current_stage_index,
            "current_stage": str(curriculum["stage_names"][current_stage_index]),
            "initial_checkpoint": str(config["initial_checkpoint"]),
            "resume_manifest": str(resume_manifest_path)
            if resume_manifest_path
            else None,
            "total_frames": total_frames,
            "latest_checkpoint": latest_checkpoint,
            "curriculum": curriculum,
            "planner_memory": planner_memory,
            "history": history,
            "root_goal_history": root_goal_history,
            "codex_events": codex_events,
            "elapsed_seconds": time.monotonic() - started,
        }

    best_rate = max((row["success_rate"] for row in root_goal_history), default=-1.0)

    def save_best(row):
        nonlocal best_rate
        if row["success_rate"] <= best_rate:
            return
        best_rate = row["success_rate"]
        checkpoint = save_model(output_directory / "checkpoints" / "best.msgpack",
            parameters=train_state.params, model_config=model_config(),
            metadata={"total_frames": total_frames})
        manifest = manifest_payload()
        manifest["latest_checkpoint"] = checkpoint
        manifest["selection_success_rate"] = best_rate
        _write_manifest(output_directory / "best_manifest.json", manifest)

    def save_latest() -> None:
        nonlocal latest_checkpoint
        latest_checkpoint = save_model(
            output_directory / "checkpoints" / "latest.msgpack",
            parameters=train_state.params,
            model_config=model_config(),
            metadata={
                "target_stage": str(curriculum["stage_names"][current_stage_index]),
                "target_stage_index": current_stage_index,
                "total_frames": total_frames,
                "curriculum_revision": int(curriculum["revision"]),
            },
        )
        _write_manifest(output_directory / "manifest.json", manifest_payload())

    def capture_rollback_snapshot(
        *,
        runner: RunnerState,
        stage_node_id: str,
        decision: Mapping[str, Any],
    ) -> RollbackSnapshot:
        """Persist an auditable pre-split checkpoint and retain exact state.

        The persisted model/tree/Adam snapshot makes every intervention
        inspectable.  The in-memory copy additionally retains the environment
        frontier and JAX runner, so an automatic rollback restores the exact
        pre-split learner rather than merely reloading a policy without Adam.
        """

        matching_stage_rows = [
            row for row in history
            if str(row.get("target_node_id", "")) == stage_node_id
        ]
        stage_row = matching_stage_rows[-1] if matching_stage_rows else {}
        root_row = root_goal_history[-1] if root_goal_history else {}
        baseline = {
            "root_success_rate": float(root_row.get("success_rate", 0.0)),
            "root_successes": int(root_row.get("successes", 0)),
            "stage_success_rate": float(
                stage_row.get("root_through_target_success_rate", 0.0)
            ),
            "stage_node_id": stage_node_id,
        }
        snapshot_dir = (
            output_directory / "rollback_snapshots"
            / f"revision_{int(curriculum['revision']):03d}_before_{total_frames}"
        )
        snapshot_dir.mkdir(parents=True, exist_ok=False)
        save_model(
            snapshot_dir / "model_before_split.msgpack",
            parameters=train_state.params,
            model_config=model_config(),
            metadata={
                "total_frames": total_frames,
                "curriculum_revision": int(curriculum["revision"]),
                "stage_node_id": stage_node_id,
                "kind": "pre_split_rollback_snapshot",
            },
        )
        # Parameters alone are not a rollback: retain the actual Adam state as
        # a durable artifact as well.  The exact typed state is held in memory
        # for automatic restoration in this process.
        (snapshot_dir / "adam_before_split.msgpack").write_bytes(
            serialization.to_bytes(jax.device_get(train_state.opt_state))
        )
        metadata = {
            "snapshot_dir": str(snapshot_dir),
            "created_at_total_frames": total_frames,
            "curriculum_revision": int(curriculum["revision"]),
            "stage_node_id": stage_node_id,
            "baseline": baseline,
            "decision": dict(decision),
            "rollback_window_frames": int(args.rollback_window_frames),
            "rollback_patience_evaluations": int(
                args.rollback_patience_evaluations
            ),
            "rollback_min_drop": float(args.rollback_min_drop),
            "runner_restore": "exact within-process runner/frontier state",
        }
        _write_manifest(snapshot_dir / "snapshot.json", {
            **metadata,
            "curriculum": curriculum,
            "planner_memory": planner_memory,
        })
        return RollbackSnapshot(
            curriculum=deepcopy(curriculum),
            runtime=runtime,
            network=network,
            train_state=train_state,
            train_step=train_step,
            evaluator=evaluator,
            runner=runner,
            planner_memory=planner_memory,
            metadata=metadata,
        )

    def apply_rollback_probe(
        *,
        runner: RunnerState,
        goal_row: Mapping[str, Any],
        stage_row: Mapping[str, Any],
    ) -> RunnerState:
        """Keep or restore the single split candidate from fresh-root evidence."""

        nonlocal rollback_snapshot, rollback_active
        nonlocal curriculum, runtime, network, train_state, train_step, evaluator
        nonlocal planner_memory
        if not args.enable_rollback or rollback_snapshot is None or rollback_active is None:
            return runner

        baseline = rollback_active["baseline"]
        # Prefer the benchmark root metric whenever it is nonzero.  Before the
        # first root success, the active stage's root-through-target rate is the
        # comparable observable; neither can be negative, so a zero baseline
        # intentionally cannot spuriously trigger a rollback.
        if float(baseline["root_success_rate"]) > 0.0:
            metric_name = "fresh_root_success_rate"
            baseline_value = float(baseline["root_success_rate"])
            current_value = float(goal_row["success_rate"])
        elif float(baseline["stage_success_rate"]) > 0.0:
            metric_name = "active_stage_root_through_target_success_rate"
            baseline_value = float(baseline["stage_success_rate"])
            current_value = float(stage_row["root_through_target_success_rate"])
        else:
            metric_name = "no_positive_pre_split_metric"
            baseline_value = 0.0
            current_value = 0.0

        rollback_active["evaluations"] = int(rollback_active["evaluations"]) + 1
        bad = (
            metric_name != "no_positive_pre_split_metric"
            and current_value < baseline_value - float(args.rollback_min_drop)
        )
        rollback_active["bad_streak"] = (
            int(rollback_active["bad_streak"]) + 1 if bad else 0
        )
        rollback_events.append({
            "event": "rollback_probe",
            "total_frames": total_frames,
            "snapshot_dir": rollback_active["snapshot_dir"],
            "metric": metric_name,
            "baseline": baseline_value,
            "current": current_value,
            "bad": bad,
            "bad_streak": int(rollback_active["bad_streak"]),
        })

        should_restore = (
            bad
            and int(rollback_active["bad_streak"])
            >= int(args.rollback_patience_evaluations)
        )
        if should_restore:
            snapshot = rollback_snapshot
            curriculum = snapshot.curriculum
            runtime = snapshot.runtime
            network = snapshot.network
            train_state = snapshot.train_state
            train_step = snapshot.train_step
            evaluator = snapshot.evaluator
            planner_memory = snapshot.planner_memory
            restored_runner = snapshot.runner
            rollback_events.append({
                "event": "rollback_applied",
                "total_frames": total_frames,
                "snapshot_dir": snapshot.metadata["snapshot_dir"],
                "metric": metric_name,
                "baseline": baseline_value,
                "current": current_value,
                "bad_streak": int(rollback_active["bad_streak"]),
            })
            rollback_snapshot = None
            rollback_active = None
            save_latest()
            return restored_runner

        if total_frames >= int(rollback_active["deadline_frames"]):
            rollback_events.append({
                "event": "rollback_candidate_promoted",
                "total_frames": total_frames,
                "snapshot_dir": rollback_active["snapshot_dir"],
                "evaluations": int(rollback_active["evaluations"]),
            })
            rollback_snapshot = None
            rollback_active = None
            save_latest()
        return runner

    def evaluate_target(
        parameters: Any,
        key: Any,
        states: Any,
        initial_ids: Any,
        target: AdaptiveTarget,
    ) -> tuple[TreeEvaluation, np.ndarray, np.ndarray]:
        result = evaluator(parameters, key, states, initial_ids, target)
        success = np.asarray(jax.device_get(result.success), dtype=bool)
        entry = np.asarray(jax.device_get(result.entry_satisfied), dtype=bool)
        return result, success, entry

    def root_evaluation(key: Any) -> tuple[dict[str, Any], TreeEvaluation]:
        goal_target = runtime.target(
            curriculum,
            curriculum["stage_node_ids"][-1],
        )
        result, success, entry = evaluate_target(
            train_state.params,
            key,
            evaluation_states,
            runtime.root_skill(evaluation_states),
            goal_target,
        )
        row = {
            "total_frames": total_frames,
            "successes": int(success.sum()),
            "episodes": evaluation_count,
            "success_rate": float(success.mean()),
            "entry_satisfied": int(entry.sum()),
            "mean_steps": float(
                np.asarray(jax.device_get(result.steps)).mean()
            ),
            "completion_rates": _stage_completion_rates(
                result,
                runtime,
                curriculum,
            ),
            "phase_evidence": _phase_evidence(
                result,
                [str(skill["name"]) for skill in runtime.skills],
            ),
        }
        return row, result

    rng, initial_goal_key = jax.random.split(rng)
    initial_goal_row, _ = root_evaluation(initial_goal_key)
    save_best(initial_goal_row)
    root_goal_history.append(initial_goal_row)
    print(
        json.dumps({"event": "beat_root_evaluation", **initial_goal_row}),
        flush=True,
    )

    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="codex-decision")
    codex_future: Future[dict[str, Any]] | None = None
    codex_context: dict[str, Any] | None = None
    codex_interval = int(args.codex_interval_frames)
    next_codex_frame = (total_frames // codex_interval + 1) * codex_interval

    def start_codex(boundary: int, stage_node_id: str) -> None:
        nonlocal codex_future, codex_context
        evidence = {
            "boundary_frames": boundary,
            "actual_total_frames": total_frames,
            "latest_training_metrics": latest_metrics,
            "recent_stage_evaluations": history[-5:],
            "recent_root_evaluations": root_goal_history[-5:],
        }
        prompt = build_codex_prompt(
            curriculum=curriculum,
            active_stage_node_id=stage_node_id,
            evidence=evidence,
            planner_prior=planner_prior,
            planner_memory=planner_memory,
            max_skills=max_skills,
            add_native_reward=bool(config.get("add_native_reward", False)),
            config=config,
        )
        call_index = sum(
            event.get("event") == "codex_started" for event in codex_events
        )
        call_dir = output_directory / "codex" / f"call_{call_index:03d}_{boundary}"
        codex_context = {
            "call_dir": str(call_dir),
            "boundary_frames": boundary,
            "curriculum_revision": int(curriculum["revision"]),
            "active_stage_node_id": stage_node_id,
            "started_at_total_frames": total_frames,
            "started_at": time.time(),
        }
        event = {"event": "codex_started", **codex_context}
        codex_events.append(event)
        print(json.dumps(event), flush=True)
        codex_future = executor.submit(
            run_codex_json,
            prompt,
            repo_root=REPO_ROOT,
            output_dir=call_dir,
            model=str(args.codex_model),
            reasoning_effort=str(args.codex_reasoning_effort),
            proxy=str(args.codex_proxy),
            timeout_seconds=int(args.codex_timeout_seconds),
            session_dir=output_directory / (
                f"codex_session_{boundary}" if config.get("planner_fresh_context", False)
                else "codex_session"
            ),
        )

    def poll_codex(stage_node_id: str, runner: RunnerState) -> RunnerState:
        nonlocal codex_future, codex_context, curriculum, runtime, network
        nonlocal train_state, train_step, evaluator, planner_memory
        nonlocal rollback_snapshot, rollback_active
        if codex_future is None or not codex_future.done():
            return runner
        context = dict(codex_context or {})
        try:
            decision = codex_future.result()
            if not isinstance(decision, Mapping):
                raise ValueError("Codex result is not an object")
            action = str(decision.get("action", ""))
            if action not in {"keep_training", "split_phase"}:
                raise ValueError(f"unsupported Codex action: {action}")
            planner_stopped = (
                planner_stop_frames is not None
                and total_frames >= int(planner_stop_frames)
            )
            if planner_stopped:
                action = "keep_training"
            if (
                int(context["curriculum_revision"])
                != int(curriculum["revision"])
                or str(context["active_stage_node_id"]) != stage_node_id
            ):
                raise ValueError("stale Codex result")
            review = None
            if args.require_split_review and action == "split_phase":
                call_dir = Path(context["call_dir"])
                proposal_path = call_dir / "split_proposal.json"
                if not proposal_path.exists():
                    _write_manifest(proposal_path, {
                        **context,
                        "proposed_at_total_frames": total_frames,
                        "decision": dict(decision),
                    })
                    event = {
                        "event": "split_review_requested",
                        **context,
                        "actual_total_frames": total_frames,
                        "proposal_path": str(proposal_path),
                        "review_path": str(call_dir / "review.json"),
                    }
                    codex_events.append(event)
                    print(json.dumps(event), flush=True)
                review = _read_split_review(call_dir / "review.json")
                if review is None:
                    return runner
                context["review"] = dict(review)
                if not review["approved"]:
                    action = "keep_training"
            rollback_window_busy = (
                args.enable_rollback and rollback_snapshot is not None
            )
            if action == "split_phase" and rollback_window_busy:
                action = "keep_training"
            if action == "split_phase":
                active_phases = set(
                    index_tree(curriculum["tree"]).descendant_phases(stage_node_id)
                )
                if str(decision.get("target_phase", "")) not in active_phases:
                    raise ValueError("split target is outside the active subtree")
                candidate, source_indices = apply_split(curriculum, decision)
                if max_skills is not None and len(candidate["skills"]) > max_skills:
                    raise ValueError("split exceeds max phase count")
                candidate_runtime = compile_tree_runtime(
                    candidate,
                    radius=int(config["nearest_offset_radius"]),
                    dense_reward_scale=float(config["dense_reward_scale"]),
                    health_penalty_scale=float(config["health_penalty_scale"]),
                    reward_clip=config.get("reward_clip", 1.0),
                    kill_progress_scale=float(config.get("kill_progress_scale", 1.0)),
                )
                if args.enable_rollback:
                    rollback_snapshot = capture_rollback_snapshot(
                        runner=runner,
                        stage_node_id=stage_node_id,
                        decision=decision,
                    )
                    rollback_active = {
                        **rollback_snapshot.metadata,
                        "applied_frames": total_frames,
                        "deadline_frames": total_frames + int(
                            args.rollback_window_frames
                        ),
                        "evaluations": 0,
                        "bad_streak": 0,
                    }
                    rollback_events.append({
                        "event": "rollback_snapshot_created",
                        "total_frames": total_frames,
                        "snapshot_dir": rollback_active["snapshot_dir"],
                        "baseline": rollback_active["baseline"],
                    })
                old_count = len(runtime.skills)
                new_network = PhaseActorCritic(
                    action_dim=action_dim,
                    skill_count=len(candidate_runtime.skills),
                    layer_width=int(config["layer_width"]),
                    architecture=str(config["model_architecture"]),
                )
                train_state = train_state.replace(
                    apply_fn=new_network.apply,
                    params=remap_phase_heads(
                        train_state.params,
                        old_count,
                        source_indices,
                    ),
                    opt_state=remap_phase_heads(
                        train_state.opt_state,
                        old_count,
                        source_indices,
                    ),
                )
                curriculum = candidate
                runtime = candidate_runtime
                network = new_network
                train_step, evaluator = compile_program()
                rng_after_split, reset_after_split = jax.random.split(runner.rng)
                _obs, states = reset_environment(
                    jax.random.split(reset_after_split, int(config["num_envs"])),
                    environment_params,
                )
                # Only descendants of the active stage can change, so its
                # entry states remain valid. Replay recomputes their entry
                # leaf with the new runtime's target_entry_skill routes.
                if config.get("retain_frontier_on_split", False):
                    frontier_states = runner.frontier_states
                    frontier_valid = runner.frontier_valid
                else:
                    frontier_states = states
                    frontier_valid = jnp.zeros((int(config["num_envs"]),), dtype=bool)
                runner = RunnerState(
                    states,
                    jax.vmap(observe)(states),
                    runtime.root_skill(states),
                    frontier_states,
                    frontier_valid,
                    rng_after_split,
                    initial_memory(network, int(config["num_envs"])),
                    initial_visited(states, bool(config.get("first_visit_reward_scale", 0.0))),
                )
                outcome = "split_applied"
                save_latest()
            else:
                outcome = (
                    "kept_training_after_planner_stop"
                    if planner_stopped
                    else "kept_training_after_review_rejection"
                    if review is not None and not review["approved"]
                    else (
                        "kept_training_rollback_window_active"
                        if rollback_window_busy
                        else "kept_training"
                    )
                )
            if decision.get("memory") and (review is None or review["approved"]):
                planner_memory = str(decision["memory"])
            event = {
                "event": "codex_finished",
                **context,
                "finished_at_total_frames": total_frames,
                "outcome": outcome,
                "decision": dict(decision),
            }
        except Exception as error:
            event = {
                "event": "codex_finished",
                **context,
                "finished_at_total_frames": total_frames,
                "outcome": "kept_training_after_error",
                "error": f"{type(error).__name__}: {error}",
            }
        codex_events.append(event)
        print(json.dumps(event), flush=True)
        codex_future = None
        codex_context = None
        return runner

    for stage_index in range(start_stage, len(curriculum["stage_node_ids"])):
        current_stage_index = stage_index
        stage_node_id = str(curriculum["stage_node_ids"][stage_index])
        stage_name = str(curriculum["stage_names"][stage_index])
        if total_frames + batch_size > execution_limit:
            status = "total_budget_exhausted"
            break
        rng, stage_reset_key = jax.random.split(rng)
        _stage_observation, stage_states = reset_environment(
            jax.random.split(stage_reset_key, int(config["num_envs"])),
            environment_params,
        )
        runner = RunnerState(
            stage_states,
            jax.vmap(observe)(stage_states),
            runtime.root_skill(stage_states),
            stage_states,
            jnp.zeros((int(config["num_envs"]),), dtype=bool),
            rng,
            initial_memory(network, int(config["num_envs"])),
            initial_visited(stage_states, bool(config.get("first_visit_reward_scale", 0.0))),
        )
        remaining_frames = execution_limit - total_frames
        stage_budget = (
            remaining_frames
            if stage_index == len(curriculum["stage_node_ids"]) - 1
            and bool(config["goal_uses_remaining_budget"])
            else min(remaining_frames, int(config["max_non_goal_skill_frames"]))
        )
        stage_updates = stage_budget // batch_size
        current_stage_frames = 0
        graduated = False
        frontier_probability = (
            jnp.asarray(base_frontier_probability, dtype=jnp.float32)
            if adaptive_frontier_replay
            else None
        )

        for update in range(1, stage_updates + 1):
            target = runtime.target(curriculum, stage_node_id)
            train_state, runner, metrics = train_step(
                train_state,
                runner,
                target,
                frontier_probability,
                global_frames=jnp.asarray(total_frames, dtype=jnp.int32),
            )
            jax.block_until_ready(train_state.params)
            total_frames += batch_size
            current_stage_frames += batch_size
            latest_metrics = _host_metrics(metrics)
            runner = poll_codex(stage_node_id, runner)

            while total_frames >= next_codex_frame:
                boundary = next_codex_frame
                next_codex_frame += codex_interval
                if not args.codex_model or (
                    planner_stop_frames is not None
                    and total_frames >= int(planner_stop_frames)
                ):
                    continue
                if codex_future is None:
                    start_codex(boundary, stage_node_id)
                else:
                    event = {
                        "event": "codex_skipped_busy",
                        "boundary_frames": boundary,
                        "actual_total_frames": total_frames,
                    }
                    codex_events.append(event)
                    print(json.dumps(event), flush=True)

            if update % updates_per_evaluation and update != stage_updates:
                continue

            target = runtime.target(curriculum, stage_node_id)
            frontier_valid = np.asarray(
                jax.device_get(runner.frontier_valid),
                dtype=bool,
            )
            if int(target.start) and frontier_valid.any():
                valid_indices = np.flatnonzero(frontier_valid)
                sampled_indices = np.random.default_rng(
                    seed + 100_000 * stage_index + update
                ).choice(valid_indices, size=evaluation_count, replace=True)
                conditional_states = jax.tree.map(
                    lambda value: value[sampled_indices],
                    runner.frontier_states,
                )
                conditional_ids = runtime.target_entry_skill(
                    conditional_states,
                    target.entry_routes,
                )
            else:
                conditional_states = evaluation_states
                conditional_ids = runtime.root_skill(evaluation_states)
            rng, conditional_key, root_key, goal_key = jax.random.split(rng, 4)
            conditional_result, conditional_success, conditional_entry = (
                evaluate_target(
                    train_state.params,
                    conditional_key,
                    conditional_states,
                    conditional_ids,
                    target,
                )
            )
            root_result, root_success, root_entry = evaluate_target(
                train_state.params,
                root_key,
                evaluation_states,
                runtime.root_skill(evaluation_states),
                target,
            )
            if stage_index == len(curriculum["stage_node_ids"]) - 1:
                goal_row_result = root_result
                goal_success = root_success
                goal_entry = root_entry
            else:
                goal_target = runtime.target(
                    curriculum,
                    curriculum["stage_node_ids"][-1],
                )
                goal_row_result, goal_success, goal_entry = evaluate_target(
                    train_state.params,
                    goal_key,
                    evaluation_states,
                    runtime.root_skill(evaluation_states),
                    goal_target,
                )
            goal_row = {
                "total_frames": total_frames,
                "successes": int(goal_success.sum()),
                "episodes": evaluation_count,
                "success_rate": float(goal_success.mean()),
                "entry_satisfied": int(goal_entry.sum()),
                "mean_steps": float(
                    np.asarray(jax.device_get(goal_row_result.steps)).mean()
                ),
                "completion_rates": _stage_completion_rates(
                    goal_row_result,
                    runtime,
                    curriculum,
                ),
                "phase_evidence": _phase_evidence(
                    goal_row_result,
                    [str(skill["name"]) for skill in runtime.skills],
                ),
            }
            save_best(goal_row)
            root_goal_history.append(goal_row)
            conditional_action_required = np.logical_not(conditional_entry)
            root_action_required = np.logical_not(root_entry)
            conditional_action_required_rate = (
                float(conditional_success[conditional_action_required].mean())
                if conditional_action_required.any()
                else 1.0
            )
            if adaptive_frontier_replay:
                frontier_probability = jnp.asarray(
                    base_frontier_probability * (1.0 - conditional_action_required_rate),
                    dtype=jnp.float32,
                )
            root_action_required_rate = (
                float(root_success[root_action_required].mean())
                if root_action_required.any()
                else 1.0
            )
            row = {
                "target_stage": stage_name,
                "target_stage_index": stage_index,
                "target_node_id": stage_node_id,
                "active_phases": list(
                    index_tree(curriculum["tree"]).descendant_phases(stage_node_id)
                ),
                "update": update,
                "stage_frames": current_stage_frames,
                "total_frames": total_frames,
                "conditional_success_rate": float(conditional_success.mean()),
                "conditional_entry_satisfied_rate": float(
                    conditional_entry.mean()
                ),
                "conditional_action_required_episodes": int(
                    conditional_action_required.sum()
                ),
                "conditional_action_required_success_rate": (
                    conditional_action_required_rate
                ),
                "root_through_target_success_rate": float(root_success.mean()),
                "root_entry_satisfied_rate": float(root_entry.mean()),
                "root_action_required_success_rate": root_action_required_rate,
                "mean_conditional_steps": float(
                    np.asarray(jax.device_get(conditional_result.steps)).mean()
                ),
                "mean_root_steps": float(
                    np.asarray(jax.device_get(root_result.steps)).mean()
                ),
                "phase_evidence": _phase_evidence(
                    root_result,
                    [str(skill["name"]) for skill in runtime.skills],
                ),
                "training_metrics": latest_metrics,
                "curriculum_revision": int(curriculum["revision"]),
                "elapsed_seconds": time.monotonic() - started,
            }
            history.append(row)
            runner = apply_rollback_probe(
                runner=runner,
                goal_row=goal_row,
                stage_row=row,
            )
            save_latest()
            print(
                json.dumps({"event": "beat_evaluation", **row}),
                flush=True,
            )
            print(
                json.dumps({"event": "beat_root_evaluation", **goal_row}),
                flush=True,
            )

            threshold = (
                float(config["goal_success_rate"])
                if stage_index == len(curriculum["stage_node_ids"]) - 1
                else float(config["graduation_success_rate"])
            )
            graduation_rate = (
                goal_row["success_rate"]
                if stage_index == len(curriculum["stage_node_ids"]) - 1
                else conditional_action_required_rate
            )
            if graduation_rate >= threshold:
                graduated = True
                completed_stages.append(stage_name)
                break

        rng = runner.rng
        if not graduated:
            exhausted_stages.append(stage_name)
            if stage_index == len(curriculum["stage_node_ids"]) - 1:
                status = "total_budget_exhausted"
                break
        if stage_index == len(curriculum["stage_node_ids"]) - 1:
            status = "goal_reached"

    if status == "running":
        status = "total_budget_exhausted"
    save_latest()
    final_manifest = manifest_payload()
    _write_manifest(output_directory / "manifest.json", final_manifest)
    print(
        json.dumps({"event": "beat_run_complete", **final_manifest}),
        flush=True,
    )
    executor.shutdown(wait=False, cancel_futures=True)
    return final_manifest


def build_parser() -> argparse.ArgumentParser:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--skills",
        required=True,
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume-manifest")
    parser.add_argument("--planner-prior", default="")
    parser.add_argument(
        "--require-split-review",
        action="store_true",
        help="Keep training while split proposals await call_dir/review.json approval.",
    )
    parser.set_defaults(codex_interval_frames=50000000)
    parser.set_defaults(max_skills=21)
    parser.add_argument(
        "--enable-rollback", action="store_true",
        help=(
            "Snapshot model, Adam, tree and runner before each split; restore "
            "the candidate if held-out success regresses during probation."
        ),
    )
    parser.set_defaults(rollback_window_frames=100000000)
    parser.set_defaults(rollback_patience_evaluations=3)
    parser.set_defaults(rollback_min_drop=0.05)
    parser.add_argument("--codex-model", default="gpt-5.6-sol")
    parser.add_argument("--codex-reasoning-effort", default="high")
    parser.add_argument("--codex-proxy", default="")
    parser.set_defaults(codex_timeout_seconds=3600)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    run(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
