"""Evidence-driven CoGrow from the released single-leaf initialization."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import shutil
import time
import zlib

from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
from flax.core import FrozenDict, freeze, unfreeze
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np

from cogrow.planner import run_codex_json
from cogrow.craftax.adaptive import _make_optimizer, _phase_evidence, make_tree_evaluator
from cogrow.craftax.model import PhaseActorCritic, initial_memory, initialize_phase_params
from cogrow.craftax.online_control import (
    apply_current_review, previous_decision_summary, progress_summary,
    recover_review_context, review_delay, validate_controls,
)
from cogrow.craftax.train import RunnerState, initial_visited, make_observer, make_train_step, save_model
from cogrow.craftax.tree import apply_revision, compile_tree_runtime, index_tree, make_initial_curriculum, remap_phase_heads

ROOT = Path(__file__).resolve().parents[2]
# These are generic control mechanisms. Their initial values are the released
# settings, except for the common unclipped-reward correction.
CONTROL_KEYS = (
    "learning_rate", "gamma", "gae_lambda", "entropy_coef", "dense_reward_scale",
    "health_penalty_scale", "kill_progress_scale", "goal_completion_bonus",
    "add_native_reward", "frontier_reset_probability", "replay_internal_skill_entries",
)
RECOVERY_MAGIC = b"COGROWZ1\x00"


def host(value):
    return jax.tree.map(lambda x: np.asarray(jax.device_get(x)).tolist(), value)


def transfer_compatible_parameters(source, target):
    """Warm-start matching arrays; a newly added memory path starts at zero gain."""
    target_frozen = isinstance(target, FrozenDict)
    source_tree = unfreeze(source)
    target_tree = unfreeze(target)

    def transfer(old, new, path=()):
        if isinstance(old, dict) and isinstance(new, dict):
            return {key: transfer(old[key], value, (*path, key)) if key in old else value
                    for key, value in new.items()}
        if hasattr(old, "shape") and hasattr(new, "shape") and old.ndim == new.ndim:
            slices = tuple(slice(0, min(old_dim, new_dim))
                           for old_dim, new_dim in zip(old.shape, new.shape))
            if (path[-2:] in (("actor_expert_0", "kernel"), ("critic_expert_0", "kernel"))
                    and old.ndim == 3 and new.shape[1] > old.shape[1]):
                # Adding GRU inputs must not randomize the already learned policy.
                # Gradients learn these new connections, then reach the GRU.
                new = jnp.zeros_like(new)
            return new.at[slices].set(old[slices])
        return new

    result = transfer(source_tree, target_tree)
    return freeze(result) if target_frozen else result


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def save_recovery(path, train_state, runner, window, metadata):
    """Commit the complete learner and its metadata together, without torn pairs."""
    state = serialization.to_state_dict(jax.device_get(dict(
        train_state=train_state, runner=runner, window=window)))
    payload = dict(state=state, metadata=json.dumps(metadata), format_version=1)
    temporary = path.with_suffix(path.suffix + ".tmp")
    encoded = serialization.msgpack_serialize(payload)
    temporary.write_bytes(RECOVERY_MAGIC + zlib.compress(encoded, level=1))
    temporary.replace(path)


def read_recovery(path):
    """Read compressed snapshots and the original uncompressed format."""
    encoded = path.read_bytes()
    for prefix in (RECOVERY_MAGIC, b"BEATZ1\x00"):
        if encoded.startswith(prefix):
            encoded = zlib.decompress(encoded[len(prefix):])
            break
    return serialization.msgpack_restore(encoded)


def restore_recovery(payload, train_state, runner):
    template = dict(train_state=train_state, runner=runner, window=payload["state"]["window"])
    restored = serialization.from_state_dict(template, payload["state"])
    return (jax.device_put(restored["train_state"]), jax.device_put(restored["runner"]),
            restored["window"])


def planner_prompt(prior, curriculum, config, evidence, memory, *,
                   allow_architecture_change=False, performance_target=None,
                   review_policy="legacy"):
    control_keys = CONTROL_KEYS + (("model_architecture",)
        if allow_architecture_change else ())
    method_text = ("""Method: unchanged observations, 1024x64 mixed PPO rollout,
phase-conditioned 512-wide policy heads and cross-phase GAE. Architecture may
switch only as described below.
The policy may keep first_layer_shared or switch to gru_memory. gru_memory adds
separate 128-unit recurrent state for actor and critic while retaining the
shared feed-forward encoders and phase heads. On a switch, compatible weights
are warm-started (new GRU parameters keep their initialization; new recurrent
inputs to old heads initially have zero weight, preserving MLP outputs), Adam state is
reset, and recurrent state starts at zero. Treat this as a substantial change
and justify it with evidence; do not change architecture speculatively.
Curriculum changes copy heads AND Adam moments from explicitly named old heads;
shared parameters are retained when architecture stays fixed."""
        if allow_architecture_change else """Method: unchanged observations, 1024x64 mixed PPO rollout, phase-conditioned
MLP512 heads and cross-phase GAE. Curriculum changes copy heads AND Adam
moments from explicitly named old heads; shared parameters are retained.""")
    method_text += "\nWhen learning_rate changes, policy weights are preserved, Adam state resets, and its schedule is rebuilt for remaining frames. When both architecture and learning_rate stay fixed, curriculum revisions remap Adam moments with their source heads."
    constraints = ("The environment, initial world distribution, final goal, evaluation protocol, "
        "training budget, and observation cannot be changed."
        if allow_architecture_change else
        "The environment, initial world distribution, final goal, evaluation protocol,\n"
        "architecture, training budget, and observation cannot be changed.")
    target_text = ("Previous two-seed benchmark comparisons and published references put "
        f"the current task's best known rate at {performance_target:.2%}. Aim to exceed "
        "that rate on fresh-root development evaluations; it is a target, not a guarantee, "
        "and the final claim will use independent holdout worlds.\n\n"
        if performance_target is not None else "")
    adaptive_text = ""
    if review_policy == "adaptive":
        adaptive_text = """
Online experiment protocol (domain-independent):
Your job is to solve the final task within the remaining interaction budget.
Treat every review as a measured experiment. Identify the largest observed
obstacle, explain why the current training signal or organization fails to
resolve it, and choose a coherent intervention with a falsifiable prediction.
Compare your previous prediction to the new evidence. Small incidental gains
do not by themselves justify spending hundreds of millions more frames on the
same failing approach. Conversely, retain a productive approach while its
learning curve is improving. When present, previous_decision gives the evidence
frame, actual application frame, elapsed training frames and root progress for
the latest accepted decision, including keep_training. Do not count planning
time before application as exposure to changed settings. intervention_progress
separately tracks the latest curriculum/configuration revision.
Consider both fresh-root and conditional success:
high conditional success with low root success can indicate a bad handoff or
poor upstream coverage; neither conditional samples nor training rewards are
the final objective. Reward magnitudes and discounted credit horizon are
measurable properties of the training system, not proof of environment causes.
You may change several coupled controls when a single causal hypothesis needs
them; explain the coupling. There is no preset task-specific recipe. Inspect
the environment source when mechanics are uncertain rather than assuming the
original suggested route is necessary or optimal. Original final goals stay
immutable; factual mistakes in a suggested route may be corrected from source.
Return an optional review_after_frames integer for both actions, between
30,000,000 and 100,000,000 additional transitions, counted from when your reply
is applied. The next review can start at a scheduled evaluation at or after
that point, even if a small gain occurred. Measured evidence's review_schedule
gives last_call_start_frame and evaluation_interval_frames. No new
call starts after that cutoff or once call_cap is exhausted; calls_used counts
earlier calls and excludes this call. Training continues while you deliberate,
so remaining_frames is measured at the evidence snapshot, not reply application.
The cutoff limits call starts, not reply application, and a requested review
interval does not extend the training budget or guarantee another review.
Also return an experiment object with hypothesis, evidence, predicted_effect,
and failure_signal strings. These fields are recorded for the next review.
Architecture changes cost relearning; justify their expected benefit against
remaining budget. Choosing an intervention is your decision, not the launcher.
"""
    return f"""You control CoGrow during a full Craftax PPO training run. Improve the
immutable final objective using the measured training and development evidence.
You start with the released single-leaf task and original domain prior. There
are no previous experiment recipes or results available. You may inspect the
original environment source in evidence/environment to resolve a concrete
mechanics question. Do not access other directories, the internet, other
agents, or external tools. Do not run training or edit files. Return a JSON
decision; the learner will apply it. Each call is independent except for the
explicit decision memory and measured evidence below.

Original prior (its environment facts remain authoritative; its restrictions
on the old planner's method are superseded by the control interface below):
{prior}

{method_text}
{constraints} You cannot
create policy rules, action masks, expert demonstrations, or new code.

{target_text}You can rewrite/merge/split/reward-edit the curriculum and set the ordered
training focus queue. A focus is any node ID in the new tree. Conditional
training replays actual entry states at the configured probability, with
fresh-root episodes mixed in. After conditional success >= 0.3 or 100M frames,
training advances to the next focus; the last focus gets the remaining budget.
A last focus ending at the final leaf uses the immutable final goal. Otherwise
the root is appended. Changing focus clears its entry buffer. A curriculum
rewrite resets active episodes and the buffer to avoid mixing different entry
distributions. Subsequent keep decisions leave training uninterrupted.
Training continues during each planner call. If its curriculum revision or
focus queue changes before the reply arrives, the reply is recorded but not
applied, and a fresh review is requested under the same total call budget.
replay_internal_skill_entries additionally records live internal forward
handoffs in a final focus; replay requires focus.start > 0. State samples are
real training states, never generated successful states. A focus starting at
the first leaf, including the root focus, always uses fresh training resets.
Root development evaluations use fixed initial world states and never the
training entry buffer. Conditional focus evaluations sample valid training
entry states when focus.start > 0; if none are valid or focus.start == 0, they
use the fixed initial world states. Conditional success excludes states that
already satisfy the target at entry. Repeated development worlds and training
entry samples are correlated, not independent final-test evidence.

Allowed configuration changes: {json.dumps(control_keys)}.
Current config: {json.dumps(config, sort_keys=True)}
Reward: bounded inventory/tool/attribute differences + floor crossing or
same-floor positive kill increments divided by target and multiplied by
kill_progress_scale; dense scale times capped distance improvement and new
listed achievements; health scale times min(0, health change). No clipping.
Native environment reward is optionally added. goal_completion_bonus is paid
only on first crossing of the immutable objective, in any focus.

{adaptive_text}
DSL reference is in evidence/interface.txt. The fixed policy observation
implementation is in evidence/observation_contract.txt; it describes existing
inputs and does not add a control. Use only these references and the literal
original environment source. Availability of a predicate or control
does not imply that using it is beneficial. Cite actual measured bottlenecks;
distinguish hypotheses from observed failures. Prefer a causally
interpretable intervention over speculative changes. When a
previous intervention has enough exposure, compare its predicted and observed
effects, retain useful changes and revise failed hypotheses. Avoid excessive
fragmentation that gives late heads few samples. Never change final success.

Current curriculum: {json.dumps(curriculum)}
Previous decision memory: {memory or '(none)'}
Measured evidence: {json.dumps(evidence)}

Return exactly one JSON object, without markdown:
{{"action":"keep_training", "reason":"evidence-based explanation",
  "memory":"what future reviews need to remember"}}
or
{{"action":"revise_curriculum", "tree":{{"type":"seqand|xor|phase",
   "node_id":"unique_id", "children":[], "selector":{{...}}, "phase":"leaf_name"}},
 "skills":[{{"name":"leaf_name","success_condition":{{...}},"reward":{{...}}}}],
 "head_sources":{{"each_new_leaf_name":"an_existing_leaf_name"}},
 "focus_node_ids":["node IDs in training order"],
 "config_changes":{{"allowed_key":0.0}},
 "reason":"observations, hypothesis, intervention and predicted measurable effect",
 "memory":"durable conclusions; next review should check..."}}
Phase nodes have phase and no children/selector. Seqand nodes have ordered
children; xor nodes have exactly two and a selector (true chooses child 0).
Every new leaf must specify an old head source, even when keeping its name.
At most 21 leaves. To change only config, copy the existing tree/skills and
identity head_sources, and use the current focus queue. Do not include a new
final_goal_condition. Configuration keys outside the allowed list are errors.
"""


def run(args):
    started = time.monotonic()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Hold the kernel lock for this process; a stale pathname is not a live job.
    run_lock = (output / "learner.lock").open("a")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    recovery = None
    resumed = None
    if args.resume:
        if (output / "recovery.msgpack").exists():
            recovery = read_recovery(output / "recovery.msgpack")
            resumed = json.loads(recovery["metadata"])
        elif args.allow_policy_resume:
            resumed = json.loads((output / "manifest.json").read_text())
        else:
            raise ValueError("No full recovery snapshot; legacy weight-only continuation requires --allow-policy-resume")
    elif (output / "manifest.json").exists() or (output / "recovery.msgpack").exists():
        raise FileExistsError("Existing run: use --resume or a new output directory")
    control_keys = CONTROL_KEYS + (("model_architecture",)
        if args.allow_architecture_change else ())
    config = json.loads(Path(args.config).read_text())
    original_config = deepcopy(config)
    curriculum = make_initial_curriculum(json.loads(Path(args.skills).read_text())["skills"])
    if resumed:
        config = resumed.get("config_values") or json.loads(Path(resumed["config"]).read_text())
        original_config = resumed["initial_config"]
        curriculum = resumed["curriculum"]
        if recovery and resumed["controller"] != vars(args):
            ignored = {"resume", "allow_policy_resume", "stop_after_frames"}
            differences = {k for k in set(resumed["controller"]) | set(vars(args))
                           if k not in ignored and resumed["controller"].get(k) != vars(args).get(k)}
            if differences:
                raise ValueError(f"Exact continuation cannot change controller settings: {sorted(differences)}")
    prior = Path(args.prior).read_text()
    environment = make_craftax_env_from_name(config["env_id"], auto_reset=False)
    env_params = environment.default_params.replace(
        max_timesteps=config["max_episode_steps"], always_diamond=config["always_diamond"])
    observe = make_observer(environment, radius=config["nearest_offset_radius"],
                            block_names=config["nearest_offset_blocks"],
                            entity_names=config["nearest_offset_entities"])
    reset = jax.jit(jax.vmap(environment.reset, in_axes=(0, None)))
    observe_batch = jax.jit(jax.vmap(observe))
    rng = jax.random.PRNGKey(config["seed"])
    rng, reset_key, init_key = jax.random.split(rng, 3)
    _, states = reset(jax.random.split(reset_key, config["num_envs"]), env_params)
    observations = observe_batch(states)
    observation_size = observations.shape[-1]
    action_dim = environment.action_space(env_params).n
    batch = config["num_envs"] * config["rollout_steps"]
    total = resumed["total_frames"] if resumed else 0
    focus_frames = resumed.get("focus_frames", resumed.get("history", [{}])[-1].get("focus_frames", 0)) if resumed else 0
    focus_queue = resumed["focus_node_ids"] if resumed else [curriculum["tree"]["node_id"]]
    history = resumed["history"] if resumed else []
    root_history = resumed["root_goal_history"] if resumed else []
    events = resumed["codex_events"] if resumed else []
    memory = resumed["planner_memory"] if resumed else ""
    window = None
    window_start = resumed.get("window_start", total) if resumed else 0
    best_rate = resumed["selection_success_rate"] if resumed else -1.0
    status = "running"
    future = None
    pending = resumed.get("pending_review") if resumed else None
    past_calls = [e for e in events if e["event"] == "planner_started"]
    calls = len(past_calls)
    last_call_frame = past_calls[-1]["total_frames"] if past_calls else -args.review_interval
    next_review_frame = resumed.get("next_review_frame", max(args.first_review, last_call_frame+args.review_interval)) if resumed else args.first_review
    last_intervention_frame = resumed.get("last_intervention_frame", last_call_frame) if resumed else 0
    last_experiment = resumed.get("last_experiment", {}) if resumed else {}
    optimizer_start_frame = resumed.get("optimizer_start_frame", total) if resumed else 0
    elapsed_offset = resumed.get("elapsed_seconds", 0) if resumed else 0
    continuation_is_exact = resumed.get("continuation_is_exact", True) if recovery else not bool(resumed)
    executor = ThreadPoolExecutor(max_workers=1)

    def emit(event, **fields):
        row = dict(event=event, total_frames=total, **fields)
        events.append(row)
        print(json.dumps(row), flush=True)

    def compile_program(program=None, settings=None):
        program = curriculum if program is None else program
        settings = config if settings is None else settings
        runtime = compile_tree_runtime(program, radius=settings["nearest_offset_radius"],
            dense_reward_scale=settings["dense_reward_scale"],
            health_penalty_scale=settings["health_penalty_scale"], reward_clip=None,
            kill_progress_scale=settings.get("kill_progress_scale", 1.0))
        network = PhaseActorCritic(action_dim=action_dim, skill_count=len(runtime.skills),
            layer_width=settings["layer_width"], architecture=settings["model_architecture"])
        train = make_train_step(environment=environment, environment_params=env_params,
            network=network, observe=observe, advance_satisfied=runtime.advance,
            skill_reward=runtime.skill_runtime.reward, goal_complete=runtime.goal_complete,
            config=settings, tree_routing=(runtime.root_skill, runtime.target_entry_skill,
                                        runtime.crossed_target_entry))
        evaluate = make_tree_evaluator(environment=environment, environment_params=env_params,
            network=network, observe=observe, runtime=runtime,
            max_steps=settings["max_episode_steps"], deterministic=settings["deterministic_evaluation"],
            record_endpoints=True)
        return runtime, network, train, evaluate

    runtime, network, train_step, evaluate = compile_program()
    params = initialize_phase_params(network, init_key, observation_size)
    train_state = TrainState.create(apply_fn=network.apply, params=params,
        tx=_make_optimizer(config, remaining_frames=config["total_frames"]-optimizer_start_frame, batch_size=batch))

    def fresh_runner(key):
        key, reset_key = jax.random.split(key)
        _, new_states = reset(jax.random.split(reset_key, config["num_envs"]), env_params)
        return RunnerState(new_states, observe_batch(new_states), runtime.root_skill(new_states),
            new_states, jnp.zeros(config["num_envs"], dtype=bool), key,
            initial_memory(network, config["num_envs"]), initial_visited(new_states, False))

    runner = RunnerState(states, observations, runtime.root_skill(states), states,
        jnp.zeros(config["num_envs"], dtype=bool), rng,
        initial_memory(network, config["num_envs"]), initial_visited(states, False))
    if recovery:
        train_state, runner, window = restore_recovery(recovery, train_state, runner)
        del recovery
        emit("learner_resumed", kind="full_state", continuation_is_exact=continuation_is_exact)
    elif resumed:
        payload = serialization.msgpack_restore(Path(resumed["latest_checkpoint"]).read_bytes())
        if payload["metadata"]["total_frames"] != total:
            raise ValueError("Legacy checkpoint and manifest frame mismatch")
        train_state = train_state.replace(params=jax.device_put(payload["params"]))
        runner = fresh_runner(jax.random.fold_in(rng, total))
        emit("learner_resumed", kind="policy_only", continuation_is_exact=False,
             note="Legacy run did not save optimizer/simulator/RNG; excluded from uninterrupted confirmation claims.")
    _, eval_states = reset(jax.random.split(jax.random.PRNGKey(config["evaluation_seed"]),
        config["evaluation_episodes"]), env_params)
    eval_key = jax.random.PRNGKey(config["evaluation_seed"] + 1)

    def save(kind):
        config_path = output / f"{kind}_config.json"
        write_json(config_path, config)
        model_config = dict(action_dim=action_dim, skill_count=len(runtime.skills),
            layer_width=config["layer_width"], architecture=config["model_architecture"],
            observation_size=observation_size, nearest_offset_radius=config["nearest_offset_radius"],
            nearest_offset_blocks=",".join(config["nearest_offset_blocks"]),
            nearest_offset_entities=",".join(config["nearest_offset_entities"]))
        checkpoint = save_model(output / "checkpoints" / f"{kind}.msgpack",
            parameters=train_state.params, model_config=model_config,
            metadata=dict(total_frames=total, curriculum_revision=curriculum["revision"]))
        manifest = dict(format="cogrow_tree_run", config=str(config_path),
            skills=str(Path(args.skills).resolve()), planner_prior=str(Path(args.prior).resolve()),
            latest_checkpoint=checkpoint, total_frames=total, status=status,
            curriculum=curriculum, root_goal_history=root_history, history=history,
            codex_events=events, planner_memory=memory, focus_node_ids=focus_queue,
            selection_success_rate=best_rate, elapsed_seconds=elapsed_offset+time.monotonic()-started,
            controller=vars(args), initial_config=original_config, config_values=config,
            focus_frames=focus_frames, window_start=window_start, pending_review=pending,
            next_review_frame=next_review_frame, last_intervention_frame=last_intervention_frame,
            last_experiment=last_experiment, optimizer_start_frame=optimizer_start_frame,
            continuation_is_exact=continuation_is_exact)
        if kind == "latest":
            save_recovery(output / "recovery.msgpack", train_state, runner, window, manifest)
        write_json(output / ("best_manifest.json" if kind == "best" else "manifest.json"), manifest)

    def evidence_payload():
        from cogrow.craftax.diagnostics import summarize_diagnostics
        return dict(total_frames=total, remaining_frames=config["total_frames"]-total,
            calls_used=calls, call_cap=args.max_calls, focus_node_ids=focus_queue,
            review_schedule=dict(last_call_start_frame=config["total_frames"]-args.minimum_post_review,
                                 evaluation_interval_frames=eval_every*batch),
            focus_frames=focus_frames, root_evaluations=root_history[-8:],
            focus_evaluations=history[-5:], review_window_start=window_start,
            training_diagnostics=summarize_diagnostics(window, [s["name"] for s in runtime.skills]),
            previous_experiment=last_experiment,
            previous_decision=previous_decision_summary(events, root_history, total),
            stale_reviews=[e for e in events if e["event"] == "planner_stale"][-3:],
            intervention_progress=progress_summary(root_history, last_intervention_frame),
            warning="Training samples are correlated and affected by replay/focus. Root development evaluations use repeated fixed worlds and are not independent trials.")

    def start_review():
        nonlocal future, pending, calls, last_call_frame, window, window_start
        evidence = evidence_payload()
        call_dir = output / "planner" / f"call_{calls:02d}_{total}"
        evidence_dir = call_dir / "evidence"
        evidence_dir.mkdir(parents=True)
        write_json(evidence_dir / "statistics.json", evidence)
        write_json(evidence_dir / "curriculum.json", curriculum)
        (evidence_dir / "original_prior.md").write_text(prior)
        shutil.copyfile(ROOT / "assets/craftax/online_interface.txt", evidence_dir / "interface.txt")
        shutil.copyfile(ROOT / "assets/craftax/observation_contract.txt", evidence_dir / "observation_contract.txt")
        # Literal installed environment code, with no learner recipes or results.
        import craftax.craftax
        source = Path(craftax.craftax.__file__).parent
        env_copy = evidence_dir / "environment"
        env_copy.mkdir()
        for filename in ("game_logic.py", "constants.py", "craftax_state.py"):
            shutil.copyfile(source / filename, env_copy / filename)
        prompt = planner_prompt(prior, curriculum, config, evidence, memory,
            allow_architecture_change=args.allow_architecture_change,
            performance_target=args.performance_target, review_policy=args.review_policy)
        (call_dir / "prompt.txt").write_text(prompt)
        pending = dict(frame=total, revision=curriculum["revision"], directory=str(call_dir),
                       focus_node_ids=list(focus_queue))
        calls += 1
        last_call_frame = total
        emit("planner_started", call=calls, **pending)
        future = executor.submit(run_codex_json, prompt, repo_root=ROOT, output_dir=call_dir,
            model=args.model, reasoning_effort=args.reasoning_effort, proxy=args.proxy, timeout_seconds=1800,
            isolated_evidence_only=True)
        window = None
        window_start = total

    def apply_decision(decision):
        nonlocal curriculum, config, runtime, network, train_step, evaluate, train_state
        nonlocal runner, focus_queue, focus_frames, memory, window, window_start
        nonlocal next_review_frame, last_experiment, last_intervention_frame, optimizer_start_frame
        delay = (review_delay(decision, args.review_interval, 30_000_000, 100_000_000)
                 if args.review_policy == "adaptive" else args.review_interval)
        if decision["action"] == "keep_training":
            memory = str(decision.get("memory", ""))
            next_review_frame = total+delay
            last_experiment = decision.get("experiment", {})
            emit("planner_kept_training", decision=decision)
            return
        if decision["action"] != "revise_curriculum":
            raise ValueError("unknown planner action")
        changes = decision.get("config_changes", {})
        validate_controls(changes, control_keys)
        updated, source_indices = apply_revision(curriculum, decision)
        if len(updated["skills"]) > 21:
            raise ValueError("leaf cap exceeded")
        new_config = {**config, **changes}
        architecture_changed = new_config["model_architecture"] != config["model_architecture"]
        if architecture_changed and not args.allow_architecture_change:
            raise ValueError("architecture change requires --allow-architecture-change")
        if new_config["model_architecture"] not in ("first_layer_shared", "gru_memory"):
            raise ValueError("online architecture changes support first_layer_shared and gru_memory")
        old_config = config
        new_runtime, new_network, new_train, new_eval = compile_program(updated, new_config)
        new_focus = list(decision["focus_node_ids"])
        if not new_focus or int(new_runtime.target(updated, new_focus[-1]).end) != len(new_runtime.skills)-1:
            new_focus.append(updated["tree"]["node_id"])
        old_count = len(runtime.skills)
        optimizer_changed = new_config["learning_rate"] != old_config["learning_rate"]
        source_params = remap_phase_heads(train_state.params, old_count, source_indices)
        if architecture_changed:
            init_key = jax.random.fold_in(runner.rng, total)
            initialized = initialize_phase_params(new_network, init_key, observation_size)
            params = transfer_compatible_parameters(source_params, initialized)
        else:
            params = source_params
        if architecture_changed or optimizer_changed:
            new_state = TrainState.create(apply_fn=new_network.apply, params=params,
                tx=_make_optimizer(new_config,
                    remaining_frames=new_config["total_frames"]-total, batch_size=batch))
        else:
            new_state = train_state.replace(apply_fn=new_network.apply,
                params=params,
                opt_state=remap_phase_heads(train_state.opt_state, old_count, source_indices))
        curriculum, config = updated, new_config
        train_state = new_state
        if architecture_changed or optimizer_changed:
            optimizer_start_frame = total
        runtime, network, train_step, evaluate = new_runtime, new_network, new_train, new_eval
        focus_queue = new_focus
        focus_frames = 0
        runner = fresh_runner(runner.rng)
        window = None
        window_start = total
        memory = str(decision.get("memory", ""))
        next_review_frame = total+delay
        last_intervention_frame = total
        last_experiment = decision.get("experiment", {})
        emit("planner_revision_applied", decision=decision, revision=curriculum["revision"])

    def receive_decision(decision):
        nonlocal next_review_frame
        context = recover_review_context(pending)
        stale = apply_current_review(decision, context, curriculum["revision"],
                                     focus_queue, apply_decision)
        if stale:
            emit("planner_stale", call=calls, review_frame=context["frame"], **stale)
            # Requery at the next evaluation. The stale call still consumes its
            # original slot, and the ordinary budget/deadline gates still apply.
            next_review_frame = total

    if pending:
        # The raw response can have finished after the last learner checkpoint.
        # Reuse it exactly once; never repeat a planner call with the same budget.
        call_dir = Path(pending["directory"])
        response_path = call_dir / "decision.json"
        if not response_path.exists():
            response_path = call_dir / "codex_stdout.log"
        try:
            receive_decision(json.loads(response_path.read_text()))
        except Exception as error:
            emit("planner_error", error=repr(error), call=calls, interrupted=True)
            next_review_frame = total+30_000_000
        pending = None

    updates = config["total_frames"] // batch
    eval_every = max(1, config["evaluation_interval_frames"] // batch)
    for update in range(total//batch+1, updates+1):
        target = runtime.target(curriculum, focus_queue[0])
        train_state, runner, metrics = train_step(train_state, runner, target,
            jnp.asarray(config["frontier_reset_probability"]), jnp.asarray(total))
        diagnostics = jax.device_get(metrics["online_diagnostics"])
        window = (jax.tree.map(lambda x: np.asarray(x, dtype=np.float64), diagnostics)
                  if window is None else jax.tree.map(lambda a,b:a+b, window, diagnostics))
        total += batch
        focus_frames += batch
        if future is not None and future.done():
            try:
                decision = future.result()
                write_json(Path(pending["directory"]) / "decision.json", decision)
                receive_decision(decision)
            except Exception as error:
                emit("planner_error", error=repr(error), call=calls)
                next_review_frame = total+30_000_000
            future = None
            pending = None
        stop_requested = args.stop_after_frames is not None and total >= args.stop_after_frames
        if update % eval_every and update != updates and not stop_requested:
            continue
        goal_target = runtime.target(curriculum, curriculum["tree"]["node_id"])
        from cogrow.craftax.diagnostics import summarize_evaluation_endpoints
        root_run = evaluate(train_state.params, eval_key, eval_states,
            runtime.root_skill(eval_states), goal_target)
        result = root_run.evaluation
        phase_names = [s["name"] for s in runtime.skills]
        success = np.asarray(jax.device_get(result.success))
        row = dict(total_frames=total, successes=int(success.sum()), episodes=len(success),
            success_rate=float(success.mean()), mean_steps=float(jnp.mean(result.steps)),
            phase_evidence=_phase_evidence(result, phase_names),
            terminal_diagnostics=summarize_evaluation_endpoints(root_run, phase_names),
            curriculum_revision=curriculum["revision"])
        root_history.append(row)
        target = runtime.target(curriculum, focus_queue[0])
        valid = np.flatnonzero(np.asarray(jax.device_get(runner.frontier_valid)))
        if int(target.start) > 0 and len(valid):
            selected = np.random.default_rng(config["seed"]+update).choice(valid, len(success))
            conditional_states = jax.tree.map(lambda x:x[selected], runner.frontier_states)
            conditional_ids = runtime.target_entry_skill(conditional_states, target.entry_routes)
        else:
            conditional_states = eval_states
            conditional_ids = runtime.root_skill(eval_states)
        conditional_run = (root_run if focus_queue[0] == curriculum["tree"]["node_id"] else
            evaluate(train_state.params, eval_key, conditional_states, conditional_ids, target))
        conditional = conditional_run.evaluation
        required = ~np.asarray(jax.device_get(conditional.entry_satisfied))
        cond_success = np.asarray(jax.device_get(conditional.success))
        cond_rate = float(cond_success[required].mean()) if required.any() else 1.0
        metrics_host = host({k:v for k,v in metrics.items() if k != "online_diagnostics"})
        focus_row = dict(total_frames=total, target_node_id=focus_queue[0],
            conditional_success_rate=cond_rate, conditional_action_required_episodes=int(required.sum()),
            frontier_count=len(valid), focus_frames=focus_frames,
            terminal_diagnostics=summarize_evaluation_endpoints(conditional_run, phase_names),
            training_metrics=metrics_host, curriculum_revision=curriculum["revision"])
        history.append(focus_row)
        print(json.dumps(dict(event="cogrow_root_evaluation", **row)), flush=True)
        print(json.dumps(dict(event="cogrow_focus_evaluation", **focus_row)), flush=True)
        if row["success_rate"] > best_rate:
            best_rate = row["success_rate"]
            save("best")
        if len(focus_queue)>1 and (cond_rate >= config["graduation_success_rate"] or
                                  focus_frames >= config["max_non_goal_skill_frames"]):
            completed = focus_queue.pop(0)
            focus_frames = 0
            runner = fresh_runner(runner.rng)
            emit("focus_advanced", previous=completed, current=focus_queue[0], conditional_rate=cond_rate)
        recent = [r["success_rate"] for r in root_history[-4:]]
        plateau = len(recent)>=4 and max(recent)-recent[0] < 0.03
        legacy_due = (total-last_call_frame >= args.review_interval and
                      (args.fixed_review_schedule or calls == 0 or plateau))
        due = (args.model and calls < args.max_calls and future is None and
               total >= args.first_review and
               total <= config["total_frames"]-args.minimum_post_review and
               (total >= next_review_frame if args.review_policy == "adaptive" else legacy_due))
        if due:
            start_review()
        save("latest")
        if stop_requested and update < updates:
            status = "checkpointed_stop"
            save("latest")
            executor.shutdown(wait=False, cancel_futures=True)
            return
    status = "total_budget_exhausted"
    emit("cogrow_run_complete", best_development_success_rate=best_rate, planner_calls=calls)
    save("latest")
    executor.shutdown(wait=False, cancel_futures=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--skills", required=True)
    parser.add_argument("--prior", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--proxy", default="http://127.0.0.1:7891")
    parser.add_argument("--max-calls", type=int, default=3)
    parser.add_argument("--allow-architecture-change", action="store_true")
    parser.add_argument("--performance-target", type=float)
    parser.add_argument("--fixed-review-schedule", action="store_true")
    parser.add_argument("--first-review", type=int, default=50_000_000)
    parser.add_argument("--review-interval", type=int, default=250_000_000)
    parser.add_argument("--minimum-post-review", type=int, default=100_000_000)
    parser.add_argument("--review-policy", choices=("legacy", "adaptive"), default="legacy")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-policy-resume", action="store_true")
    parser.add_argument("--stop-after-frames", type=int, help="Checkpointed stop for continuation validation")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
