"""Online CoGrow decisions for native RoboCasa drawer tasks.

The small declarative schema is local: no old robotics task allowlist or
initialization is mutated. Only task-independent numeric/control/evidence
helpers are reused. This is the final Craftax online-control protocol adapted
to three sequential 128-wide heads, original native sparse reward, and a shared
generic geometry potential. It does not import a learned phase order or permit
entry replay. Review timing, call caps and learner mutations belong to train.py.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from cogrow import ROOT
from cogrow_core.planning.prompts import read_prompt
from .planner_tasks import TASKS
from cogrow.planner import run_codex_json
from cogrow.robotics.planner import (
    CONTROL_KEYS as _BASE_CONTROL_KEYS,
    _check_evidence,
    _number,
    _write_json,
    validate_controls as _validate_controls,
)


METRICS = ("reach", "grasp", "goal")
MAX_LEAVES = 3
CONTROL_KEYS = frozenset(_BASE_CONTROL_KEYS)
REWARD_KEYS = {"native", *METRICS, "phase_bonus"}

CONTRACT = read_prompt("robocasa/kitchen.txt")


def initial_curriculum(task: str) -> dict:
    """One unchanged native-goal leaf with the shared generic geometry prior."""
    if task not in TASKS:
        raise ValueError(f"unsupported RoboCasa task: {task}")
    return {"task": task, "revision": 0, "focus_names": ["root"], "leaves": [{
        "name": "native_goal", "success_condition": {"type": "native_success"},
        "reward": {"native": 1.0, "reach": 0.5, "grasp": 0.0,
                   "goal": 0.5, "phase_bonus": 0.0},
    }]}


def validate_curriculum(curriculum: dict, *, initial: bool = False) -> None:
    required = {"task", "revision", "leaves"}
    if (not isinstance(curriculum, dict) or not required <= set(curriculum)
            or set(curriculum) - required - {"focus_names"}):
        raise ValueError("curriculum requires task, revision, leaves and optional focus_names")
    if curriculum["task"] not in TASKS:
        raise ValueError("unsupported RoboCasa task")
    if type(curriculum["revision"]) is not int or curriculum["revision"] < 0:
        raise ValueError("revision must be a nonnegative integer")
    leaves = curriculum["leaves"]
    if not isinstance(leaves, list) or not 1 <= len(leaves) <= MAX_LEAVES:
        raise ValueError("curriculum requires one to three sequential leaves")
    names = set()
    for index, leaf in enumerate(leaves):
        if not isinstance(leaf, dict) or set(leaf) != {"name", "success_condition", "reward"}:
            raise ValueError("leaf requires exactly name, success_condition, reward")
        name = leaf["name"]
        if not isinstance(name, str) or not name.strip() or name in names or name == "root":
            raise ValueError("leaf names must be unique nonempty strings other than root")
        names.add(name)
        condition = leaf["success_condition"]
        if condition != {"type": "native_success"}:
            if (not isinstance(condition, dict)
                    or set(condition) != {"type", "metric", "threshold"}
                    or condition["type"] != "metric_at_least"
                    or condition["metric"] not in METRICS
                    or not _number(condition["threshold"])
                    or not 0 < condition["threshold"] <= 1):
                raise ValueError("condition requires native_success or an observable metric threshold")
        if index == len(leaves) - 1 and condition != {"type": "native_success"}:
            raise ValueError("last leaf must preserve immutable native_success")
        reward = leaf["reward"]
        if not isinstance(reward, dict) or set(reward) != REWARD_KEYS:
            raise ValueError("reward must specify native, reach, grasp, goal, phase_bonus")
        if any(not _number(value) or not 0 <= value <= 1 for value in reward.values()):
            raise ValueError("reward weights and bonus must be finite numbers in [0,1]")
        if sum(reward[key] for key in METRICS) > 1 + 1e-12:
            raise ValueError("potential weights must sum to at most 1")
    focus = curriculum.get("focus_names", ["root"])
    if (not isinstance(focus, list) or not focus or focus[-1] != "root"
            or any(not isinstance(name, str) or name not in names | {"root"} for name in focus)
            or len(set(focus)) != len(focus)):
        raise ValueError("focus_names must uniquely name new leaves and end with root")
    if initial and {**curriculum, "focus_names": focus} != initial_curriculum(curriculum["task"]):
        raise ValueError("initialization must preserve the shared single-leaf generic prior")


def validate_controls(changes: dict, *, replay_supported: bool = False) -> None:
    if replay_supported is not False:
        raise ValueError("RoboCasa entry replay is not validated or supported")
    _validate_controls(changes, replay_supported=False)


def apply_decision(curriculum: dict, decision: dict, *,
                   replay_supported: bool = False) -> tuple[dict, list[int], dict]:
    """Validate a proposal without mutating the curriculum or any learner state."""
    validate_curriculum(curriculum)
    validate_controls({}, replay_supported=replay_supported)
    if not isinstance(decision, dict):
        raise ValueError("decision must be an object")
    required, optional = {"action", "reason", "memory"}, {"experiment", "review_after_frames"}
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
        if type(decision["review_after_frames"]) is not int or decision["review_after_frames"] <= 0:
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
        raise ValueError("head_sources must map every new leaf to an existing source head")
    validate_controls(decision["config_changes"])
    return updated, [old_names.index(sources[name]) for name in new_names], deepcopy(decision["config_changes"])


def ask_decision(curriculum: dict, config: dict, evidence: dict, memory: str,
                 output_dir: str | Path, *, model: str = "gpt-6-luna",
                 reasoning_effort: str = "max", proxy: str = "") -> dict:
    """One isolated call using original adapter facts and own training/dev data.

    The caller supplies environment_prior and literal native_reward_source.
    Source paths are never followed. A new output directory is mandatory; an
    invalid proposal is archived and raises without retrying or changing policy.
    """
    validate_curriculum(curriculum)
    if not isinstance(config, dict) or not isinstance(evidence, dict) or not isinstance(memory, str):
        raise ValueError("config/evidence must be objects and memory must be a string")
    if not isinstance(evidence.get("environment_prior"), (str, dict)) or not evidence["environment_prior"]:
        raise ValueError("environment_prior must supply original native task facts")
    if not isinstance(evidence.get("native_reward_source"), str) or not evidence["native_reward_source"].strip():
        raise ValueError("native_reward_source must contain literal native reward source")
    if config.get("frontier_replay_supported", False) is not False:
        raise ValueError("RoboCasa frontier_replay_supported must be false")
    probability = config.get("frontier_reset_probability", 0.0)
    if not _number(probability) or probability != 0:
        raise ValueError("RoboCasa frontier_reset_probability must remain zero")
    _check_evidence(config)
    _check_evidence(evidence)
    validate_controls({key: value for key, value in config.items() if key in CONTROL_KEYS})
    payload = {"curriculum": deepcopy(curriculum), "config": deepcopy(config),
               "evidence": deepcopy(evidence), "decision_memory": memory}
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    mounted = output / "evidence"
    mounted.mkdir()
    _write_json(mounted / "current_run.json", payload)
    (mounted / "native_reward_source.txt").write_text(evidence["native_reward_source"], encoding="utf-8")
    (mounted / "interface.txt").write_text(CONTRACT, encoding="utf-8")
    prompt = CONTRACT + "\nCURRENT RUN EVIDENCE:\n" + serialized
    (output / "prompt.txt").write_text(prompt, encoding="utf-8")
    decision = run_codex_json(prompt, repo_root=ROOT, output_dir=output,
        model=model, reasoning_effort=reasoning_effort, proxy=proxy,
        timeout_seconds=900, isolated_evidence_only=True)
    _write_json(output / "proposal.json", decision)
    apply_decision(curriculum, decision)
    _write_json(output / "decision.json", decision)
    return decision
