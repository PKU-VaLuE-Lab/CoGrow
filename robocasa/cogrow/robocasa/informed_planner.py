"""Versioned richer mechanics interface; online choices remain run-local."""
from copy import deepcopy
import json
from pathlib import Path

from cogrow import ROOT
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

CONTRACT = """You control CoGrow online for native RoboCasa OpenDrawer/CloseDrawer.
Use only the supplied CURRENT run's training/development evidence, decision
memory, and native mechanics facts. No external data, other experiments, test
outcomes, demonstrations, code execution, generated policy code or extra agents.
Return one JSON decision. Native success, resets, physical dynamics, 12-D action,
88-D observed state, horizon, neural capacity and total training budget are fixed.

This version adds observable geometric reward features, detailed action/geometry
telemetry, and bounded exploration controls. All PPO/SAC controls in the informed
study receive the same deterministic input preprocessing. CoGrow alone can adapt
its reward/curriculum/exploration from current-run evidence. There is no initial
phase sequence: begin with the original one-leaf 0.5 reach + 0.5 goal potential.
No policy weights or successful entries are supplied. No state replay is allowed.

The immutable success predicate is the native all-joints >=.95 (open) or <=.05
(close) test. Geometric scores, phase completion, and contact are NOT success.
Inspect training_native_outcomes when supplied: an episode can achieve native
success before the chosen intermediate phases complete. Those phases are not
requirements of the native task. Account for actual native successes, their
active leaf and fresh-reset/replay provenance when assessing a failed subgoal;
do not equate zero subgoal completions with zero native successes. Training
success remains distinct from fresh-reset development/test competence.
The environment prior defines all metrics and units. The seven reward metrics
are reach, grasp, goal, reach_long, front, align, contact. All are in [0,1].
The legacy reach has a fixed 0.1-m tanh length scale; reach_long and front use
distance_scale, which you may calibrate to measured distances. Do not interpret
an almost-zero saturated distance score as a zero physical distance. Orientation
alignment alone does not establish contact, and contact alone is not motion.
For exp(-distance/distance_scale), a phase threshold t corresponds to a distance
of -distance_scale*log(t) metres. Recompute that physical handoff distance when
changing scale. A threshold crossing far from the handle cannot grant contact
competence. A following phase rewarded only by binary contact/grasp supplies no
continuous approach signal before its first contact; check the measured distance
and actual downstream exposure before discarding geometric rewards there.
Inspect native reset geometry, action frames and cumulative action noise. Native
arm translation increments are as large as 5 cm and rotation increments 0.5 rad;
mobile-base and torso actions can move the reference frame. The last action
chooses achieved- versus desired-goal updates, not a task phase. Facts about
geometry describe mechanics; they are not a predesigned solution sequence.

Curriculum: task, nonnegative revision, ordered leaves (1..3), focus_names.
Each leaf has exactly name, success_condition, reward. A condition is either
{"type":"native_success"} or
{"type":"metric_at_least","metric":"ONE_OF_SEVEN_METRICS","threshold":0.8}.
The last leaf MUST use native_success. All reward dictionaries explicitly contain
native, phase_bonus, and ALL SEVEN metric keys; metric weights sum to <=1,
all weights/bonuses are in [0,1]. Unused metrics have weight 0.

At each action the active leaf's weights define Phi=sum(weight[m]*metric[m]).
Reward = native_weight*native_reward + dense_reward_scale*(gamma*Phi_after-Phi_before)
       + dense_metric_weight*Phi_after + one-time phase-crossing bonuses.
True termination sets Phi_after=0 for the POTENTIAL term only. Dense occupancy
uses the measured next-state Phi even on termination. dense_metric_weight starts
at zero and may be set in [0,1]. Occupancy shaping is NOT policy invariant and
can reward loitering; judge it using native success and measured phase completion.
distance_scale and front_offset only affect auxiliary reward/phase measurements,
never physics, native success or the original 88-D state observations.
When environment_prior.native_success_credit.enabled is true, a native-success
transition additionally receives (1-native_weight)*native_reward. This preserves
the full native task reward in every leaf, including success before a chosen
intermediate condition. It does not add a second reward when native_weight=1,
and it does not pay for a focus/auxiliary completion without native success.

Focus_names defaults to ["root"]. Optional non-root leaf focuses still start
from fresh native resets and must physically execute their prerequisites; no
teleports or stored successful states. They end when their named leaf completes
and graduate after >=8 training episodes with >=.3 completion or B/8 transitions.
The final root focus gets the remaining budget. If a focus completion has no
native reward or crossing bonus, zero-terminal potential shaping alone does not
give it a positive task payoff. Head cloning is not a competent skill. Root
development and final evaluation always execute the whole task from fresh reset.

Allowed controls: learning_rate (0,1), entropy_coef [0,1], gamma (0,1),
gae_lambda [0,1], dense_reward_scale [0,10], dense_metric_weight [0,1],
distance_scale [.03,2] metres, front_offset [0,.30] metres. Optional std_translation,
std_rotation, std_gripper, std_base, std_torso, std_mode each in [.03,1.5]
reset the corresponding Gaussian standard deviations across all active heads at
application time, then PPO continues learning them. No action is fixed or masked,
no action mean is scripted. Changing entropy also changes their later drift.
Use measured action saturation, physical progress, and recent noise before making
such changes. All means are learned. Learning-rate changes rebuild Adam; head
transfer preserves the corresponding weights/moments. Shared weights are retained.
Before choosing head_sources, compare each source's actual exposure and behavior
in training_phase_statistics (or training_phase_frames). A final-leaf name does
not imply that its head has learned the approach or intermediate skill. Merging
keeps only the selected source's head parameters/moments; the other heads' learned
layers are discarded. Preserve useful observed behavior when choosing a source,
and explain any choice of a source with little recent exposure. A zero count is
only zero exposure in the stated window: inherited weights and shared-trunk
updates mean it does not prove the head is randomly initialized or incompetent.

Return {"action":"keep_training","reason":"...","memory":"..."} or
{"action":"revise_curriculum","leaves":[COMPLETE_LEAF,...],
 "head_sources":{"new_leaf":"existing_leaf"},"config_changes":{},
 "reason":"measured facts, hypothesis, expected effect","memory":"..."}.
Supply sources for every new leaf. An omitted source for a retained, identically
named leaf defaults to itself; new leaf names never receive an inferred source.
Revise may include focus_names ending in root. Keep preserves training/focus.
Either may include experiment with EXACTLY FOUR STRING values under hypothesis,
evidence, predicted_effect, failure_signal; do not put lists/numbers there.
Either may include integer review_after_frames within supplied schedule bounds.
At most 12 calls; application-based review delays and cutoff are enforced. Split,
merge or change rewards only when justified; keep productive learning. A delay
that would miss the last eligible review is shortened to that review only when
the minimum interval and remaining call budget permit it. The applied event
records the actual next review threshold and whether another review can occur.
Replies
with obsolete curriculum/focus context are rejected. Repeated development worlds
are correlated. State failed predictions; never invent improvement or use test data.
"""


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
