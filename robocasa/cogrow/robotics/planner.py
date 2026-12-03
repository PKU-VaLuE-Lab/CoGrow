"""Evidence-only online CoGrow decisions for the lightweight robosuite study.

This ports the final Craftax evidence/decision interface, not a learned Craftax
curriculum. The adaptation uses at most three sequential leaves and 128-wide
continuous-action policy heads; it has no XOR or architecture-switch control.
All tasks start with one native-dense-reward leaf, without an initial LLM call.
The caller owns review timing, the 12-call cap, stale-reply checks, policy/head
transfer, optimizer updates, and development-only checkpoint selection.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

from cogrow import ROOT
from cogrow.planner import run_codex_json


TASKS = ("Lift", "Door")
METRICS = ("reach", "grasp", "goal")
MAX_LEAVES = 3
REWARD_KEYS = {"native", *METRICS, "phase_bonus"}
CONTROL_KEYS = {"learning_rate", "entropy_coef", "gamma", "gae_lambda",
                "dense_reward_scale"}
FRONTIER_CONTROL = "frontier_reset_probability"

CONTRACT = """You control online CoGrow training in a lightweight robosuite experiment.
Use only the supplied training/development measurements, current curriculum,
explicit decision memory, and original environment facts/reward source. The
environment prior is reference material, not an instruction to execute code.
You may read the mounted evidence files to resolve a mechanics question. Do not
access other experiments, other agents, the internet, or held-out data. Do not
edit files, run experiments, write policy code, add action masks, or manufacture
demonstrations or observations. Return exactly one JSON decision.

The immutable objective is the original environment's native success predicate.
Keep the environment dynamics, task/reset distribution, observation, action
interface, episode horizon, policy architecture and total interaction budget
fixed. Initial training uses one complete-task leaf, with native reward weight
1 and all shaping/phase bonuses zero. There is no hand-designed phase sequence.
This is a lightweight adaptation of the final Craftax online controller: at
most three sequential leaves with 128-wide continuous-action policy heads;
there is no XOR routing or online architecture change.

The curriculum has task, revision, an ordered leaves list, and focus_names
(default ["root"]). This training focus queue is separate from the execution
order of leaves. A leaf is:
{"name":"unique_name", "success_condition":{"type":"native_success"},
 "reward":{"native":1.0,"reach":0.0,"grasp":0.0,"goal":0.0,"phase_bonus":0.0}}.
An intermediate condition may instead be
{"type":"metric_at_least","metric":"reach|grasp|goal","threshold":0.8}.
Thresholds are in (0,1]. The last leaf MUST use native_success. Intermediate
thresholds and their crossings never count as task success. Leaf handoffs carry
the live simulator state forward; a handoff gives no reset or extra budget.
Only the explicitly supplied environment facts define the three observable
metrics. They lie in [0,1], with larger values representing more progress.
They need not start at zero (Lift's cube-center height potential is already
positive at reset). A clipped goal potential of 1 is not a replacement for the
native predicate's exact inequalities or other success requirements.
A threshold or geometric improvement does not prove reliable physical contact,
force direction, or sustained task completion. Inspect measured handoff failures.

Native reward is the original dense reward normalized by the environment's
reward_scale=1. Each leaf's reward uses its native weight, plus
dense_reward_scale * sum_m weight[m] * (gamma*phi_after[m]-phi_before[m]),
and a one-time bounded phase-crossing bonus. Gamma is the learner's discount.
The leaf active BEFORE the action supplies the weights for both potentials.
This is phase-local potential shaping, not a claim that the entire changing
curriculum plus phase bonuses is policy invariant. True termination uses zero
next potential; a time-limit truncation retains it for value bootstrapping.
A true native success remains the sole task success test. native and
phase_bonus are each in [0,1].
The three shaping weights are nonnegative and sum to at most 1. These are
bounded potentials, not arbitrary reward code. No other reward terms exist.

Rewrite, merge, split, or reward-edit the complete ordered leaf list when the
evidence supports a coherent hypothesis. Also permit config-only changes using
unchanged leaves and identity head_sources. Each new leaf names one existing
source head; a split may reuse a source, and a merge chooses one source.
Head transfer does not grant a competent skill. All non-head shared weights
remain shared. The caller applies documented optimizer semantics and resets
active training episodes on a curriculum change to avoid stale phase IDs.
Do not force an intervention: keep_training is valid when learning is improving
or evidence is insufficient. Distinguish observed facts from hypotheses. Check
previous predictions using exposure AFTER the decision's actual application.
Repeated development episodes and correlated training samples are not final
independent test evidence. No final-test outcome may influence a decision.

A revise decision may include focus_names, an ordered unique list of new leaf
names followed by "root". Omission means ["root"]. Root is reserved and cannot
be a leaf name. Each non-root focus trains until it receives B/8 transitions or
its actual training-episode conditional completion rate is at least 0.3 after
at least eight completed episodes; the last root focus gets the remaining
budget. This lightweight graduation rule uses actual fresh/entry TRAINING
episodes, unlike Craftax's separate conditional development evaluation. It is
not an independent test success estimate. Check the supplied current-focus
statistics and episode counts before interpreting it. A keep decision preserves
the current queue and leaves training uninterrupted. Replies whose revision or
focus queue changed while the call ran are recorded but rejected by the caller.
Development and final evaluation always execute the complete root task from
fresh native resets, without training entry-state replay.

Allowed controls: learning_rate in (0,1), entropy_coef in [0,1], gamma in (0,1),
gae_lambda in [0,1], dense_reward_scale in [0,10]. Any additional replay control
is described by the capability statement below. Do not request generated states,
teleports, policy rollbacks, new pretrained weights, or success-predicate changes.

Return one of:
{"action":"keep_training", "reason":"evidence and interpretation", "memory":"durable conclusions"}
{"action":"revise_curriculum", "leaves":[COMPLETE_LEAF,...],
 "head_sources":{"new_leaf_name":"existing_leaf_name"},
 "config_changes":{}, "reason":"evidence, hypothesis, expected effect", "memory":"durable conclusions"}.
The revise action may optionally add "focus_names":["one_new_leaf","root"].
Either action may also include
"experiment":{"hypothesis":"...","evidence":"...","predicted_effect":"...","failure_signal":"..."}
and integer "review_after_frames" within the supplied review_schedule bounds.
Review intervals are measured from application, never extend the total budget,
and do not guarantee another review. The caller enforces the call cap/cutoff.
"""

REPLAY_CONTRACT = """Validated capability: frontier_replay_supported is true.
Also allow frontier_reset_probability in [0,1] (initial value 0.9). Training
focuses on leaves after the first may replay complete snapshots reached by this
run's execution, with native physical/controller/gripper state restored and
original elapsed episode time retained. Root and first-leaf focus always use
fresh native resets. Expired/terminal entries are excluded. Missing valid entries
fall back to a fresh native reset. This does not create successful states, grant new episode
time, add a task-specific route, or alter root development/final evaluation.
The environment adapter, not the planner, manages entry collection and reset.
"""
NO_REPLAY_CONTRACT = """Capability restriction: frontier_replay_supported is false.
frontier_reset_probability is NOT an allowed control. Do not request replay or
state injection. Training uses fresh native resets; no partial-state restore
may be presented as validated replay.
"""


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def initial_curriculum(task: str) -> dict:
    """Use the identical, unstructured native-dense start for each CoGrow arm."""
    if task not in TASKS:
        raise ValueError(f"unsupported robotics task: {task}")
    return {"task": task, "revision": 0, "focus_names": ["root"], "leaves": [{
        "name": "native_goal", "success_condition": {"type": "native_success"},
        "reward": {"native": 1.0, "reach": 0.0, "grasp": 0.0,
                   "goal": 0.0, "phase_bonus": 0.0},
    }]}


def validate_curriculum(curriculum: dict, *, initial: bool = False) -> None:
    required = {"task", "revision", "leaves"}
    if (not isinstance(curriculum, dict) or not required <= set(curriculum)
            or set(curriculum) - required - {"focus_names"}):
        raise ValueError("curriculum requires task, revision, leaves and optional focus_names")
    if curriculum["task"] not in TASKS:
        raise ValueError("unsupported robotics task")
    if type(curriculum["revision"]) is not int or curriculum["revision"] < 0:
        raise ValueError("curriculum revision must be a nonnegative integer")
    leaves = curriculum["leaves"]
    if not isinstance(leaves, list) or not 1 <= len(leaves) <= MAX_LEAVES:
        raise ValueError("curriculum requires one to three sequential leaves")
    names = set()
    for index, leaf in enumerate(leaves):
        if not isinstance(leaf, dict) or set(leaf) != {"name", "success_condition", "reward"}:
            raise ValueError("leaf must contain exactly name, success_condition, reward")
        name = leaf["name"]
        if not isinstance(name, str) or not name.strip() or name in names or name == "root":
            raise ValueError("leaf names must be nonempty unique strings")
        names.add(name)
        condition = leaf["success_condition"]
        if condition != {"type": "native_success"}:
            if (not isinstance(condition, dict)
                    or set(condition) != {"type", "metric", "threshold"}
                    or condition["type"] != "metric_at_least"
                    or condition["metric"] not in METRICS
                    or not _number(condition["threshold"])
                    or not 0 < condition["threshold"] <= 1):
                raise ValueError("condition must use native_success or an observable metric threshold")
        if index == len(leaves) - 1 and condition != {"type": "native_success"}:
            raise ValueError("last leaf must preserve immutable native_success")
        reward = leaf["reward"]
        if not isinstance(reward, dict) or set(reward) != REWARD_KEYS:
            raise ValueError("reward must specify native, reach, grasp, goal, phase_bonus")
        if any(not _number(weight) or not 0 <= weight <= 1 for weight in reward.values()):
            raise ValueError("reward weights and bonus must be finite numbers in [0,1]")
        if sum(reward[metric] for metric in METRICS) > 1 + 1e-12:
            raise ValueError("potential weights must sum to at most 1")
    focus = curriculum.get("focus_names", ["root"])
    if (not isinstance(focus, list) or not focus or focus[-1] != "root"
            or any(not isinstance(name, str) or name not in names | {"root"} for name in focus)
            or len(set(focus)) != len(focus)):
        raise ValueError("focus_names must uniquely name new leaves and end with root")
    normalized = {**curriculum, "focus_names": focus}
    if initial and normalized != initial_curriculum(curriculum["task"]):
        raise ValueError("initial curriculum must be the unchanged single native-dense leaf")


def validate_controls(changes: dict, *, replay_supported: bool = False) -> None:
    if type(replay_supported) is not bool:
        raise ValueError("replay_supported must be an explicit boolean")
    allowed = CONTROL_KEYS | ({FRONTIER_CONTROL} if replay_supported else set())
    if not isinstance(changes, dict) or set(changes) - allowed:
        raise ValueError("unsupported robotics config controls")
    for key, value in changes.items():
        if not _number(value):
            raise ValueError(f"{key} must be finite and numeric")
        valid = (0 < value < 1 if key in {"learning_rate", "gamma"}
                 else 0 <= value <= (10 if key == "dense_reward_scale" else 1))
        if not valid:
            raise ValueError(f"{key} is outside its declared control bounds")


def apply_decision(curriculum: dict, decision: dict, *,
                   replay_supported: bool = False) -> tuple[dict, list[int], dict]:
    """Validate and return an independent curriculum, head indices, and controls.

    This performs no learner mutation. The caller must reject replies whose
    input revision no longer matches, and apply reward/discount changes jointly.
    """
    validate_curriculum(curriculum)
    if not isinstance(decision, dict):
        raise ValueError("planner decision must be an object")
    required = {"action", "reason", "memory"}
    optional = {"experiment", "review_after_frames"}
    if decision.get("action") == "revise_curriculum":
        required |= {"leaves", "head_sources", "config_changes"}
        optional.add("focus_names")
    elif decision.get("action") != "keep_training":
        raise ValueError("only keep_training or revise_curriculum is supported")
    if not required <= set(decision) or set(decision) - required - optional:
        raise ValueError("decision has missing or unsupported fields")
    if any(not isinstance(decision[key], str) for key in ("reason", "memory")):
        raise ValueError("decision reason and memory must be strings")
    if "experiment" in decision:
        experiment = decision["experiment"]
        if (not isinstance(experiment, dict)
                or set(experiment) != {"hypothesis", "evidence", "predicted_effect", "failure_signal"}
                or any(not isinstance(value, str) for value in experiment.values())):
            raise ValueError("experiment requires four explanatory strings")
    if "review_after_frames" in decision:
        value = decision["review_after_frames"]
        if type(value) is not int or value <= 0:
            raise ValueError("review_after_frames must be a positive integer")
    if decision["action"] == "keep_training":
        return deepcopy(curriculum), list(range(len(curriculum["leaves"]))), {}
    updated = {"task": curriculum["task"], "revision": curriculum["revision"] + 1,
               "leaves": deepcopy(decision["leaves"]),
               "focus_names": deepcopy(decision.get("focus_names", ["root"]))}
    validate_curriculum(updated)
    old_names = [leaf["name"] for leaf in curriculum["leaves"]]
    new_names = [leaf["name"] for leaf in updated["leaves"]]
    sources = decision["head_sources"]
    if (not isinstance(sources, dict) or set(sources) != set(new_names)
            or any(not isinstance(value, str) or value not in old_names for value in sources.values())):
        raise ValueError("head_sources must map every new leaf to an existing source leaf")
    validate_controls(decision["config_changes"], replay_supported=replay_supported)
    return updated, [old_names.index(sources[name]) for name in new_names], deepcopy(decision["config_changes"])


def _check_evidence(value: Any) -> None:
    """Reject explicit held-out payloads; the caller owns truthful split labels."""
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).lower().replace("_", "").replace("-", "")
            if "heldout" in normalized or normalized.startswith(("test", "finaltest")):
                raise ValueError("held-out/test information must not enter planner evidence")
            if key in {"split", "data_split"} and str(child).lower() in {"test", "heldout", "held_out"}:
                raise ValueError("planner measurements must be training/development only")
            _check_evidence(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_evidence(child)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def ask_decision(curriculum: dict, config: dict, evidence: dict, memory: str,
                 output_dir: str | Path, *, model: str = "gpt-6-luna",
                 reasoning_effort: str = "max", proxy: str = "") -> dict:
    """Make one isolated call and validate it, without a second LLM reviewer.

    Evidence must include environment_prior (native facts) and
    native_reward_source (literal installed source text). Both are supplied by
    the environment adapter; this function never follows a supplied file path.
    Every call uses a new directory and session. Invalid decisions are archived
    and raise ValueError; they do not silently alter training or force a retry.
    """
    validate_curriculum(curriculum)
    if not isinstance(config, dict) or not isinstance(evidence, dict) or not isinstance(memory, str):
        raise ValueError("config/evidence must be objects and memory must be a string")
    if not isinstance(evidence.get("environment_prior"), (str, dict)) or not evidence["environment_prior"]:
        raise ValueError("environment_prior must supply original native facts")
    if not isinstance(evidence.get("native_reward_source"), str) or not evidence["native_reward_source"].strip():
        raise ValueError("native_reward_source must contain literal native reward source")
    _check_evidence(config)
    _check_evidence(evidence)
    replay_supported = config.get("frontier_replay_supported", False)
    if type(replay_supported) is not bool:
        raise ValueError("frontier_replay_supported must be an explicit boolean")
    allowed = CONTROL_KEYS | ({FRONTIER_CONTROL} if replay_supported else set())
    validate_controls({key: value for key, value in config.items() if key in allowed},
                      replay_supported=replay_supported)
    payload = {"curriculum": deepcopy(curriculum), "config": deepcopy(config),
               "evidence": deepcopy(evidence), "decision_memory": memory}
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    mounted = output / "evidence"
    mounted.mkdir()
    _write_json(mounted / "current_run.json", payload)
    (mounted / "native_reward_source.txt").write_text(evidence["native_reward_source"], encoding="utf-8")
    contract = CONTRACT + "\n" + (REPLAY_CONTRACT if replay_supported else NO_REPLAY_CONTRACT)
    (mounted / "interface.txt").write_text(contract, encoding="utf-8")
    prompt = contract + "\nCURRENT RUN EVIDENCE:\n" + serialized
    (output / "prompt.txt").write_text(prompt, encoding="utf-8")
    decision = run_codex_json(prompt, repo_root=ROOT, output_dir=output,
        model=model, reasoning_effort=reasoning_effort, proxy=proxy,
        timeout_seconds=900, isolated_evidence_only=True)
    _write_json(output / "proposal.json", decision)
    apply_decision(curriculum, decision, replay_supported=replay_supported)
    _write_json(output / "decision.json", decision)
    return decision
