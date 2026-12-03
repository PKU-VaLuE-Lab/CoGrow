"""Codex-generated, independently reviewed Language Table curricula."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path


from cogrow import ROOT as REPO_ROOT

from cogrow.planner import run_codex_json


TASKS = ("block_to_absolute", "block_to_block", "block_to_reloc", "separate_blocks")
METRICS = ("goal_distance", "effector_source_distance", "effector_push_distance")
DEFAULT_SPEC_DIR = REPO_ROOT / "assets/language_table"

CONTRACT = """
You are designing a small, state-observed Language Table online-RL experiment.
Use only this prompt and the supplied training/development evidence. Do not use
tools, browse files or the internet, invent measurements, or inspect held-out data.

Tasks:
- block_to_absolute: push the instructed source block to its native absolute
  target region (native radius 0.1 m at center, 0.115 m elsewhere).
- block_to_block: bring the instructed source and target blocks within the
  native 0.05 m success distance. Preserve the native rule: it does not require
  that only the source block moved.
- block_to_reloc: the official BlockToRelativeLocationReward. Push the source
  toward a FIXED target sampled at reset, 0.15 m or 0.25 m from its initial
  position along one of eight directions; native success radius is 0.1 m.
  This is not a location relative to a second block or an absolute named region.
- separate_blocks: the official SeparateBlocksReward. At reset the native
  sampler chooses a source and a fixed set of nearby avoid-block identities.
  Each step let c be their CURRENT centroid and s the CURRENT source position.
  The live target is c + 0.1 * (s-c)/(norm(s-c)+epsilon), in meters. Native
  success is source-to-live-target distance < 0.025 m, approximately a
  0.075-to-0.125 m separation annulus, NOT unbounded separation maximization.
  The target and centroid move with the blocks. Reward progress is decreasing
  residual to this live target, not decreasing distance to the avoid group.
The native success predicate and task/reset distribution are immutable.
The environment's native reward is divided by 100 (native success +100 becomes
+1). Shaping is added to that fixed reward, without phase-completion bonuses.
For each metric d, shaping is w * (clip(d_before,0,0.5) -
clip(d_after,0,0.5)) / 0.5. Distances are in meters, with a FIXED 0.5 m scale;
thresholds never change reward normalization. All three weights are finite,
nonnegative, and sum to at most 1 per leaf. No other rewards are supported.

Available metrics:
- goal_distance: source-block XY distance to the fixed Absolute/Reloc target,
  CURRENT target-block position for BlockToBlock, or the live outward target
  defined above for SeparateBlocks. The same distance residual is used before
  and after each step with the native target updated at each state.
- effector_source_distance: effector XY distance to the source-block center.
- effector_push_distance: effector XY distance to a push waypoint 0.05 m behind
  the source along the current source-to-target direction, clipped to workspace
  bounds. The waypoint moves as either relevant block moves. At coincident
  source/target positions the native task is already successful.
Reaching a distance threshold is geometric evidence, NOT proof of physical
contact, good force direction, obstacle-free motion, or sustained contact.
Distance-based shaping can compete with pushing or be misleading when its
moving waypoint changes; reason about this instead of assuming all terms help.

Curriculum JSON has exactly task, revision, leaves. Each leaf has exactly name,
success_condition, reward. Names are unique nonempty strings. Reward has all
three metric names as keys. success_condition is exactly {"type":"native_success"}
or {"type":"distance_below","metric":METRIC,"threshold":NUMBER}, with
0 < threshold <= 0.5. There are at most three leaves, executed forward-only as
seqand, carrying the exact live simulator state across a handoff. Non-final
leaves use distance_below; the final leaf is always native_success. A true native
success ends the episode; an intermediate milestone must never count as success.
There is no reactive return to earlier leaves, reset, teleport, or new budget at
a phase switch. The final controller must independently reacquire the source,
reposition and push from imperfect handoffs: never assume contact is maintained.

Splits must introduce DISTINCT executable control boundaries, not successive
goal-distance ranges, repeated distance thresholds, or renamed copies of the
same behavior. A repeated metric among intermediate completion predicates is
forbidden. A first child that merely makes some goal-distance progress before
the final child makes more of that same progress is a forbidden staircase.
For a split, the second child's success_condition must exactly equal the removed
parent's condition; all non-target leaves remain byte-for-byte unchanged.
Keep the objective, simulator, total budget, seed, policy observations, optimizer,
evaluation protocol and this reward DSL fixed. Only the selected leaf may change.
Use only training evidence and 64-episode development root evaluations. Never
use the final 256-episode held-out evaluation for planning or model selection.
"""


def _number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def validate_curriculum(curriculum: dict, initial: bool = False) -> None:
    """Check the executable schema; a separate Codex review checks semantics."""
    if not isinstance(curriculum, dict) or set(curriculum) != {"task", "revision", "leaves"}:
        raise ValueError("Curriculum must contain exactly task, revision, leaves")
    if curriculum["task"] not in TASKS:
        raise ValueError("Unsupported Language Table task")
    if type(curriculum["revision"]) is not int or curriculum["revision"] < 0:
        raise ValueError("revision must be a nonnegative integer")
    leaves = curriculum["leaves"]
    if not isinstance(leaves, list) or not 1 <= len(leaves) <= 3:
        raise ValueError("A curriculum must have one to three leaves")
    if initial and (curriculum["revision"] != 0 or len(leaves) != 1):
        raise ValueError("Initial curriculum must be revision 0 with one complete leaf")
    names = set()
    boundary_metrics = set()
    for index, leaf in enumerate(leaves):
        if not isinstance(leaf, dict) or set(leaf) != {"name", "success_condition", "reward"}:
            raise ValueError("Each leaf must contain exactly name, success_condition, reward")
        name = leaf["name"]
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Leaf names must be unique nonempty strings")
        names.add(name)
        reward = leaf["reward"]
        if not isinstance(reward, dict) or set(reward) != set(METRICS):
            raise ValueError("Reward must specify exactly the three supported metrics")
        if any(not _number(w) or w < 0 for w in reward.values()) or sum(reward.values()) > 1:
            raise ValueError("Reward weights must be finite, nonnegative, and sum to <= 1")
        condition = leaf["success_condition"]
        if index == len(leaves) - 1:
            if condition != {"type": "native_success"}:
                raise ValueError("The final leaf must preserve exact native_success")
        else:
            if not isinstance(condition, dict) or set(condition) != {"type", "metric", "threshold"}:
                raise ValueError("Intermediate leaves require a distance_below predicate")
            if condition["type"] != "distance_below" or condition["metric"] not in METRICS:
                raise ValueError("Unsupported completion predicate")
            if not _number(condition["threshold"]) or not 0 < condition["threshold"] <= 0.5:
                raise ValueError("Distance threshold must be finite and in (0, 0.5]")
            if condition["metric"] in boundary_metrics:
                raise ValueError("Repeated-metric distance staircases are forbidden")
            boundary_metrics.add(condition["metric"])


def apply_split(curriculum: dict, decision: dict) -> tuple[dict, list[int]]:
    """Replace one leaf; new heads both inherit that leaf's original head."""
    validate_curriculum(curriculum)
    if decision.get("action") == "keep_training":
        return deepcopy(curriculum), list(range(len(curriculum["leaves"])))
    if decision.get("action") != "split_phase" or decision.get("composition") != "seqand":
        raise ValueError("Only keep_training or a seqand split_phase is supported")
    old_leaves = curriculum["leaves"]
    target = [i for i, leaf in enumerate(old_leaves) if leaf["name"] == decision.get("target_phase")]
    if len(target) != 1:
        raise ValueError("target_phase must name one current leaf")
    children = decision.get("children")
    if not isinstance(children, list) or len(children) != 2:
        raise ValueError("A split must supply exactly two complete child leaves")
    index = target[0]
    updated = deepcopy(curriculum)
    updated["leaves"][index:index + 1] = deepcopy(children)
    updated["revision"] += 1
    validate_curriculum(updated)
    if children[-1]["success_condition"] != old_leaves[index]["success_condition"]:
        raise ValueError("The second child must preserve the removed leaf's exact completion")
    sources = list(range(len(old_leaves)))
    sources[index:index + 1] = [index, index]
    return updated, sources


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _call(prompt: str, output_dir: Path, *, model: str, reasoning_effort: str,
          proxy: str, timeout_seconds: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    return run_codex_json(
        prompt, repo_root=REPO_ROOT, output_dir=output_dir, model=model,
        reasoning_effort=reasoning_effort, proxy=proxy,
        timeout_seconds=timeout_seconds, session_dir=None,
    )


def _review(payload: dict, output_dir: Path, **settings) -> dict:
    prompt = CONTRACT + """
Act as an INDEPENDENT critical reviewer, not the proposal's author. Do not repair
or rewrite the proposal. Check schema, exact completion semantics, reward bounds,
fresh-start solvability, moving-waypoint reward conflicts, distinct control
boundaries, and whether each numeric/trend claim is supported by the supplied
evidence. Initial proposals have no training evidence: assess mechanism only,
never demand invented learning results. They must contain ONE complete native
success leaf and will be shared unchanged by PPO, SAC, and Adaptive initially.
For later decisions, reject unnecessary splits, goal-distance staircases, loss of
the parent's completion semantics, or assumptions of guaranteed contact. A keep
decision can be justified by insufficient evidence; it need not claim improvement.
Return only {"approved":BOOLEAN,"reason":"specific review findings"}.
Review payload:
""" + json.dumps(payload, ensure_ascii=False, indent=2)
    review = _call(prompt, output_dir / "review", **settings)
    _write_json(output_dir / "review.json", review)
    if type(review.get("approved")) is not bool or not isinstance(review.get("reason"), str):
        raise ValueError("Malformed independent review")
    if not review["approved"]:
        raise ValueError("Independent Codex review rejected proposal: " + review["reason"])
    return review


def _check_evidence(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if "heldout" in str(key).lower().replace("_", "").replace("-", ""):
                raise ValueError("Held-out evaluation must not enter planner evidence")
            _check_evidence(child)
    elif isinstance(value, list):
        for child in value:
            _check_evidence(child)


def run_decision(curriculum: dict, evidence: dict, output_dir: str | Path, *,
                 model: str = "gpt-5.6-sol", reasoning_effort: str = "high",
                 proxy: str = "", timeout_seconds: int = 600) -> dict:
    """Generate and independently review; failures propagate without changing a spec."""
    validate_curriculum(curriculum)
    _check_evidence(evidence)
    output_dir = Path(output_dir)
    settings = dict(model=model, reasoning_effort=reasoning_effort,
                    proxy=proxy, timeout_seconds=timeout_seconds)
    payload = {"curriculum": curriculum, "evidence": evidence}
    prompt = CONTRACT + """
Decide whether the supplied development/training evidence supports ONE split.
Return only one JSON object:
{"action":"keep_training","reason":"evidence-based reason","memory":"updated concise context"}
OR
{"action":"split_phase","target_phase":"CURRENT_LEAF_NAME","composition":"seqand",
 "children":[COMPLETE_CHILD_LEAF,COMPLETE_CHILD_LEAF],
 "reason":"measured bottleneck and distinct control hypothesis","memory":"updated concise context"}.
At three leaves, return keep_training. All reasons must distinguish measured
facts from hypotheses. A split will clone the removed policy head into both
children, not provide a newly competent controller or reset training budget.
Current curriculum and permitted evidence:
""" + json.dumps(payload, ensure_ascii=False, indent=2)
    proposal = _call(prompt, output_dir / "generate", **settings)
    _write_json(output_dir / "proposal.json", proposal)
    required = {"action", "reason", "memory"}
    if proposal.get("action") == "split_phase":
        required.update(("target_phase", "composition", "children"))
    if set(proposal) != required:
        raise ValueError("Proposal must contain exactly the supported decision fields")
    if any(not isinstance(proposal.get(key), str) for key in ("reason", "memory")):
        raise ValueError("Decision requires reason and memory strings")
    proposed_curriculum, _ = apply_split(curriculum, proposal)
    review = _review({**payload, "proposal": proposal,
                      "proposed_curriculum": proposed_curriculum}, output_dir, **settings)
    decision = {**proposal, "approval": review,
                "approval_artifact": str(output_dir / "review.json"),
                "proposal_artifact": str(output_dir / "proposal.json")}
    _write_json(output_dir / "decision.json", decision)
    return decision


def generate_initial(task: str, spec_dir: str | Path = DEFAULT_SPEC_DIR, *,
                     model: str = "gpt-5.6-sol", reasoning_effort: str = "high",
                     proxy: str = "", timeout_seconds: int = 600) -> dict:
    if task not in TASKS:
        raise ValueError("Unsupported Language Table task")
    spec_dir = Path(spec_dir)
    destination = spec_dir / f"{task}.json"
    if destination.exists():
        raise FileExistsError(destination)
    output_dir = spec_dir / "codex" / task
    settings = dict(model=model, reasoning_effort=reasoning_effort,
                    proxy=proxy, timeout_seconds=timeout_seconds)
    prompt = CONTRACT + f"""
Generate the initial shared curriculum for task {task}. There is no training
evidence yet. Choose sensible shaping weights using mechanism, not fabricated
performance. It MUST have revision 0 and exactly ONE leaf whose completion is
{{"type":"native_success"}} and which can solve the complete task from reset.
Do not pre-split. No initial checkpoint or demonstrations are available.
Return only {{"curriculum":{{"task":"{task}","revision":0,"leaves":[
{{"name":"CHOOSE_NAME","success_condition":{{"type":"native_success"}},
"reward":{{"goal_distance":NUMBER,"effector_source_distance":NUMBER,
"effector_push_distance":NUMBER}}}}]}},"reason":"mechanism-based weight rationale"}}.
"""
    proposal = _call(prompt, output_dir / "generate", **settings)
    _write_json(output_dir / "proposal.json", proposal)
    curriculum = proposal["curriculum"]
    validate_curriculum(curriculum, initial=True)
    if curriculum["task"] != task or not isinstance(proposal.get("reason"), str):
        raise ValueError("Initial proposal has wrong task or missing rationale")
    review = _review({"initial": True, "task": task, "proposal": proposal}, output_dir, **settings)
    _write_json(output_dir / "approval.json", review)
    _write_json(destination, curriculum)
    return curriculum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate-initial", choices=TASKS, required=True)
    parser.add_argument("--spec-dir", type=Path, default=DEFAULT_SPEC_DIR)
    parser.add_argument("--model", default="gpt-5.6-sol")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--proxy", default="")
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    curriculum = generate_initial(
        args.generate_initial, args.spec_dir, model=args.model,
        reasoning_effort=args.reasoning_effort, proxy=args.proxy,
        timeout_seconds=args.timeout_seconds,
    )
    print(json.dumps(curriculum, indent=2), flush=True)


if __name__ == "__main__":
    main()
