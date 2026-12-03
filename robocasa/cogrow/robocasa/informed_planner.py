"""Versioned richer mechanics interface; online choices remain run-local."""
from copy import deepcopy
import json
from pathlib import Path

from cogrow import ROOT
from cogrow_core.planning.prompts import read_prompt
from cogrow.planner import run_codex_json
from cogrow.robotics.planner import _number, _check_evidence, _write_json
from . import planner as legacy

TASKS = legacy.TASKS
METRICS = (*legacy.METRICS, "reach_long", "front", "align", "contact", "retreat", "task_progress")
REWARD_KEYS = {"native", "phase_bonus", *METRICS}
ACTION_GROUPS = {"translation": (0, 3), "rotation": (3, 6), "gripper": (6, 7),
                 "base": (7, 10), "torso": (10, 11), "mode": (11, 12)}
CONTROL_KEYS = {*legacy.CONTROL_KEYS, "distance_scale", "front_offset", "dense_metric_weight",
                *("std_" + group for group in ACTION_GROUPS)}

CONTRACT = read_prompt("robocasa/geometry.txt")


def initial_curriculum(task):
    result = legacy.initial_curriculum(task)
    result["leaves"][0]["reward"].update({k: 0.0 for k in METRICS if k not in legacy.METRICS})
    return result


def validate_curriculum(curriculum, *, initial=False):
    # Legacy validation covers task, revision, names, focuses, bounds and terminal
    # native leaf. Project only the extended feature names for that validation.
    projected = deepcopy(curriculum)
    for leaf in projected.get("leaves", []):
        reward = leaf.get("reward", {})
        if set(reward) != REWARD_KEYS or any(not _number(v) or not 0 <= v <= 1 for v in reward.values()):
            raise ValueError("Complete bounded reward dictionary required for seven metrics")
        if sum(reward[k] for k in METRICS) > 1 + 1e-12:
            raise ValueError("Metric weights must sum to <=1")
        leaf["reward"] = {k:v for k,v in reward.items() if k in legacy.REWARD_KEYS}
        condition = leaf.get("success_condition", {})
        if condition.get("type") == "metric_at_least":
            if condition.get("metric") not in METRICS:
                raise ValueError("Unknown geometric metric")
            condition["metric"] = "reach"
    legacy.validate_curriculum(projected)
    if initial and curriculum != initial_curriculum(curriculum["task"]):
        raise ValueError("Initial curriculum must be unchanged one-leaf prior")


def validate_controls(changes, *, replay_supported=False):
    if replay_supported or not isinstance(changes,dict) or set(changes) - CONTROL_KEYS:
        raise ValueError("Unsupported informed control or replay")
    legacy.validate_controls({k:v for k,v in changes.items() if k in legacy.CONTROL_KEYS})
    bounds = {"distance_scale":(.03,2.), "front_offset":(0.,.3), "dense_metric_weight":(0.,1.)}
    bounds.update({"std_"+group:(.03,1.5) for group in ACTION_GROUPS})
    for key,(low,high) in bounds.items():
        if key in changes and (not _number(changes[key]) or not low <= changes[key] <= high):
            raise ValueError(f"{key} must lie in [{low},{high}]")


def apply_decision(curriculum, decision, *, replay_supported=False):
    validate_curriculum(curriculum)
    if replay_supported: raise ValueError("No entry replay")
    # Project to legacy to reuse its strict decision shape, explanation and head
    # mapping checks without mutating module globals or another task's validator.
    def project(c):
        v=deepcopy(c)
        for leaf in v["leaves"]:
            leaf["reward"]={k:x for k,x in leaf["reward"].items() if k in legacy.REWARD_KEYS}
            if leaf["success_condition"].get("type")=="metric_at_least":
                leaf["success_condition"]["metric"]="reach"
        return v
    d=normalize_decision(curriculum,decision)
    if d.get("action")=="revise_curriculum":
        updated={"task":curriculum["task"],"revision":curriculum["revision"]+1,
                 "leaves":deepcopy(d["leaves"]),"focus_names":deepcopy(d.get("focus_names",["root"]))}
        validate_curriculum(updated)
        validate_controls(d["config_changes"])
        d["leaves"]=project(updated)["leaves"]
        d["config_changes"]={k:v for k,v in d["config_changes"].items() if k in legacy.CONTROL_KEYS}
    _,sources,_=legacy.apply_decision(project(curriculum),d)
    if d["action"]=="keep_training": return deepcopy(curriculum),sources,{}
    return updated,sources,deepcopy(decision["config_changes"])


def normalize_decision(curriculum,decision):
    """Fill only unambiguous identity transfers; preserve the original proposal."""
    d=deepcopy(decision)
    if d.get('action')=='revise_curriculum' and 'head_sources' not in d:
        # The contract's retained-name default also covers an omitted map.
        # New names stay unmapped and fail the unchanged source validator.
        d['head_sources']={}
    if d.get('action')=='revise_curriculum' and isinstance(d.get('head_sources'),dict):
        old_names={leaf['name'] for leaf in curriculum['leaves']}
        for leaf in d.get('leaves',[]):
            name=leaf.get('name')
            if name in old_names and name not in d['head_sources']:
                d['head_sources'][name]=name
    return d


def ask_decision(curriculum,config,evidence,memory,output_dir,*,model="gpt-6-luna",reasoning_effort="max",proxy="",contract=CONTRACT,
                 control_validator=None, decision_validator=None, control_keys=CONTROL_KEYS):
    validate_curriculum(curriculum)
    (control_validator or validate_controls)({k:v for k,v in config.items() if k in control_keys})
    if not evidence.get("environment_prior") or not evidence.get("native_reward_source"):
        raise ValueError("Original native facts/source required")
    _check_evidence(config); _check_evidence(evidence)
    payload=dict(curriculum=curriculum,config=config,evidence=evidence,decision_memory=memory)
    serialized=json.dumps(payload,indent=2,allow_nan=False)
    output=Path(output_dir).resolve();output.mkdir(parents=True,exist_ok=False)
    mounted=output/'evidence';mounted.mkdir()
    _write_json(mounted/'current_run.json',payload)
    (mounted/'interface.txt').write_text(contract)
    (mounted/'native_reward_source.txt').write_text(evidence['native_reward_source'])
    prompt=contract+'\nCURRENT RUN EVIDENCE:\n'+serialized
    (output/'prompt.txt').write_text(prompt)
    decision=run_codex_json(prompt,repo_root=ROOT,output_dir=output,model=model,
        reasoning_effort=reasoning_effort,proxy=proxy,timeout_seconds=900,isolated_evidence_only=True,
        allow_extra_closing_brace=True)
    _write_json(output/'proposal.json',decision)
    decision=normalize_decision(curriculum,decision)
    (decision_validator or apply_decision)(curriculum,decision)
    _write_json(output/'decision.json',decision)
    return decision
