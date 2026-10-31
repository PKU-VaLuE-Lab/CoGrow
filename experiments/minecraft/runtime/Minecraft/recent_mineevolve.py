"""MineEvolve (2026), a frozen-knowledge/shared-STEVE-1 adaptation.

Paper: https://arxiv.org/abs/2603.13131 (v3, formerly Steve-Evolving).
Official implementation: https://github.com/xzw-ustc/MC-MineEvolve
The pure-Python mechanisms below follow monitor/{feedback,progress,failure},
inducer/{induce_skill,induce_remedy}, curator/{validation,merge,retrieval}, and
adaptor/repair.py. This is a local reimplementation, not vendored source.

Actual development attempts produce typed feedback, separate success/remedy
induction, evidence-checked curation, budgeted retrieval, and suffix adaptation.
Evaluation retains the monitor and retrieval but may only apply suffix repairs
compiled from development evidence. It cannot induce new knowledge or call an
LLM. Knowledge is task-local; no original cross-task accumulation is claimed.
Coordinates, when present, are observed at controller frames, not reconstructed
from hidden world state. Missing coordinates contribute zero spatial progress
and cannot justify a navigation-failure diagnosis.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
import re

from .methods import canonical_item
from .offline_agents import SelectorAgent


TIMEOUTS = {"mine": 600, "craft": 240, "smelt": 240, "equip": 240, "inspect_chest": 120}
FAILURES = {"NONE", "NAV_STUCK", "TARGET_UNREACHABLE", "GUI_FAIL", "MISSING_ITEM",
            "RECIPE_FAIL", "SMELT_FAIL", "DEADLOCK", "MOB_KILLED", "TIMEOUT", "UNKNOWN"}
GUARD_FIELDS = {"inventory_min", "inventory_max", "visible_blocks_any", "nearby_mobs_any"}
STEP_CONTRACT = '''Each step is {"id":"unique_subgoal_id", "kind":"mine|craft|smelt|equip|inspect_chest",
"item":"canonical_item", "count":1, "prompt":"short controller instruction", "timeout":600,
"when":{}, "optional":false}. count is an ABSOLUTE inventory target, not recipe calls.
Use integer Minecraft 1.16.5 inventory quantities and recipe yields; e.g. one
log makes four planks, one coal fuels eight smelts. logs/planks are generic wood
aliases, stick is singular, iron_ore is used rather than raw_iron. Timeouts are
at most mine=600, craft/smelt/equip=240, inspect_chest=120 frames.
when may ONLY contain inventory_min/item->integer, inventory_max/item->integer,
visible_blocks_any/list, nearby_mobs_any/list. All conditions are ANDed; each
nonempty visibility list matches ANY observed name. Omit conditions when not
needed. Do not condition on seed, start variant, hidden blocks, or task labels.
optional means continue after failure; use only for optional discovery/routes.
GUI actions acquire/recover the provided station automatically; the executor
automatically equips held pickaxes before mining. Explicit equip is available.
Include all needed intermediate acquisition/crafting steps for all disclosed
starts, with quantities accounting for consumption. Already held inventory
targets are skipped. Keep the plan <=32 steps and the original task target.
Return JSON only; do not use tools or read any files.'''


def _guard(value):
    value = deepcopy(value or {})
    if set(value) - GUARD_FIELDS:
        raise ValueError("MineEvolve guard contains unobservable/unsupported fields")
    for field in ("inventory_min", "inventory_max"):
        if field in value:
            clean = {}
            for item, count in value[field].items():
                if isinstance(count, bool) or not float(count).is_integer() or count < 0:
                    raise ValueError("inventory guard quantities must be nonnegative integers")
                clean[canonical_item(str(item))] = int(count)
            value[field] = clean
    for field in ("visible_blocks_any", "nearby_mobs_any"):
        if field in value:
            if not isinstance(value[field], list):
                raise ValueError("visibility guards must be lists")
            value[field] = [str(x).removeprefix("minecraft:") for x in value[field]]
    return value


def _matches(guard, state):
    inventory = state.get("inventory", {})
    return (all(inventory.get(k, 0) >= n for k, n in guard.get("inventory_min", {}).items())
            and all(inventory.get(k, 0) <= n for k, n in guard.get("inventory_max", {}).items())
            and all(not guard.get(g) or set(guard[g]) & set(state.get(s, []))
                    for g, s in (("visible_blocks_any", "visible_blocks"),
                                 ("nearby_mobs_any", "nearby_mobs"))))


def _steps(rows, prefix="p"):
    if not isinstance(rows, list) or not 1 <= len(rows) <= 32:
        raise ValueError("MineEvolve requires 1--32 executable steps")
    clean = []
    for index, row in enumerate(rows):
        kind = row["kind"]
        if kind not in TIMEOUTS:
            raise ValueError("unsupported MineEvolve action")
        count = float(row.get("count", 1))
        timeout = float(row.get("timeout", TIMEOUTS[kind]))
        if not count.is_integer() or count <= 0 or not timeout.is_integer() or timeout <= 0:
            raise ValueError("action count/timeout must be positive integers")
        clean.append({"id": str(row.get("id") or f"{prefix}{index}"), "kind": kind,
                      "item": canonical_item(str(row["item"])), "count": int(count),
                      "prompt": str(row["prompt"]), "timeout": min(int(timeout), TIMEOUTS[kind]),
                      "when": _guard(row.get("when")), "optional": bool(row.get("optional", False))})
    if len({step["id"] for step in clean}) != len(clean):
        raise ValueError("MineEvolve step IDs must be unique")
    return clean


def initial_mineevolve(task, context, ask, *, goal):
    answer = ask("initial", context + "\nConstruct an initial ordered Minecraft subgoal plan. "
                 "No experience or learned knowledge is yet available. Return "
                 '{"goal":"' + goal + '","steps":[step,...]}.\n' + STEP_CONTRACT)
    if answer.get("goal") != goal:
        raise ValueError("MineEvolve changed the immutable task target")
    steps = _steps(answer["steps"])
    if not any(step["item"] == goal for step in steps):
        raise ValueError("initial plan omits the immutable goal")
    if steps[0]["kind"] != "inspect_chest":
        steps.insert(0, {"id": "common_chest", "kind": "inspect_chest", "item": goal,
                         "count": 1, "prompt": "inspect chest", "timeout": 120,
                         "when": {}, "optional": True})
    if len(steps) > 32 or len({s["id"] for s in steps}) != len(steps):
        raise ValueError("initial plan exceeds budget or duplicates the chest ID")
    steps[0]["optional"] = True
    return {"task": task, "goal": goal, "context": context, "steps": steps,
            "knowledge": [], "repairs": [], "method": "mineevolve_frozen", "online_planner": False,
            "adaptation": "development-only induction; frozen task-local knowledge and suffix repairs",
            "limitations": ["No evaluation-time LLM induction or newly generated repairs",
                            "No cross-task knowledge accumulation", "Shared STEVE-1 and GUI executor"]}


def _position(info):
    position = info.get("position")
    if isinstance(position, dict) and all(k in position for k in ("x", "y", "z")):
        return [float(position[k]) for k in ("x", "y", "z")]
    if isinstance(position, (list, tuple)) and len(position) >= 3:
        return [float(x) for x in position[:3]]
    return None


def typed_feedback(trace, feedback_id):
    """Paper tuple (z,y,delta_s,delta_v,f,p,l), derived only from observations."""
    before, after = trace["before"]["inventory"], trace["after"]["inventory"]
    delta = {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()
             if after.get(k, 0) != before.get(k, 0)}
    coords = trace.get("coords", [])
    variance = sum(sum((c[a] - sum(p[a] for p in coords) / len(coords)) ** 2
                       for c in coords) / len(coords) for a in range(3)) if coords else 0.0
    span = sum(max(c[a] for c in coords) - min(c[a] for c in coords)
               for a in range(3)) if len(coords) > 1 else None
    step = trace["action"]
    success = trace["status"] == "success"
    goal_progress = max(0, delta.get(step["item"], 0)) / max(1, step["count"] - before.get(step["item"], 0))
    inv_l1 = sum(abs(n) for n in delta.values())
    progress = 0.4 * variance / (1 + variance) + 0.4 * inv_l1 / (1 + inv_l1) + 0.2 * min(1, goal_progress)
    error = trace.get("error", {})
    reason = str(error.get("reason", ""))
    if success:
        failure = "NONE"
    elif error.get("missing") or "missing" in reason:
        failure = "MISSING_ITEM"
    elif "died" in reason or "death" in reason:
        failure = "MOB_KILLED"
    elif "gui" in reason or trace["after"].get("gui_open"):
        failure = "GUI_FAIL"
    elif not delta and span is not None and span < 1:
        failure = "NAV_STUCK"
    elif not delta and span is not None and span > 8:
        failure = "TARGET_UNREACHABLE"
    elif reason == "timeout":
        failure = "TIMEOUT"
    elif step["kind"] == "craft":
        failure = "RECIPE_FAIL"
    elif step["kind"] == "smelt":
        failure = "SMELT_FAIL"
    else:
        failure = "UNKNOWN"
    return {"feedback_id": feedback_id, "subgoal_id": step["id"], "z": step["prompt"],
            "y": int(success), "delta_s": {k: {"before": trace["before"].get(k), "after": trace["after"].get(k)}
                  for k in ("visible_blocks", "nearby_mobs", "gui_open")
                  if k in trace["before"] and k in trace["after"]
                  and trace["before"][k] != trace["after"][k]},
            "delta_v": delta, "f": failure, "p": progress, "l": not success and progress < 0.1,
            "action": deepcopy(step), "before": deepcopy(trace["before"]),
            "after": deepcopy(trace["after"]), "error": deepcopy(error),
            "plan_index": trace["plan_index"], "plan": deepcopy(trace["plan"])}


def need_remedy(segment):
    if not segment:
        return False
    repeated = {}
    for row in segment[-8:]:
        if not row["y"]:
            repeated.setdefault(row["f"], []).append(row["subgoal_id"])
    deadlock = any(len(ids) >= 3 and len(set(ids)) >= 2 for ids in repeated.values())
    return bool(deadlock or segment[-1]["l"] or sum(not row["y"] for row in segment) / len(segment) >= 0.5)


def episode_feedback(row, episode_index=0):
    traces = deepcopy(row.get("memory", {}).get("mineevolve_trace", []))
    result = []
    for index, trace in enumerate(traces):
        if "after" not in trace:
            trace["after"] = {"inventory": deepcopy(row["final_inventory"])}
            if "final_gui_open" in row:
                trace["after"]["gui_open"] = bool(row["final_gui_open"])
            if trace["status"] == "action_success":
                trace["status"] = "success"
            elif trace["status"] == "running":
                step = trace["action"]
                trace["status"] = ("success" if step["kind"] not in {"equip", "inspect_chest"}
                                   and row["final_inventory"].get(step["item"], 0) >= step["count"] else "failure")
                trace.setdefault("error", {"reason": "episode_terminated"})
        result.append(typed_feedback(trace, f"e{episode_index}_{index}"))
    return result


def _tokens(value):
    return set(re.findall(r"[a-z0-9]{3,}", json.dumps(value).lower().replace("_", " ")))


def _entry_cost(entry):
    text = json.dumps(entry, sort_keys=True)
    return len(text.split()) + len(text) // 6 + 8


def _payload_signature(steps):
    return json.dumps([{k: v for k, v in step.items() if k != "id"} for step in steps], sort_keys=True)


def retrieve(knowledge, goal, state, current_subgoal="", failures=(), budget_tokens=1800, top_k=16):
    """Official lexical overlap/confidence + failure bonus; greedy token budget."""
    query = _tokens([goal, current_subgoal, list(state.get("inventory", {})), failures])
    scored = []
    for entry in knowledge:
        if not _matches(entry["phi"], state):
            continue
        terms = _tokens([entry["c"], entry["u"]])
        score = len(query & terms) / max(1, len(query | terms)) * (0.5 + 0.5 * entry["rho"])
        score += 0.25 if entry["type"] == "remedy" and entry["failure_type"] in failures else 0
        if score > 0:
            scored.append((score, _entry_cost(entry), entry))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]["knowledge_id"]))
    selected, used = [], 0
    for _, cost, entry in scored[:top_k * 4]:
        if used + cost <= budget_tokens:
            selected.append(entry)
            used += cost
            if len(selected) == top_k:
                break
    return selected


def curate(candidates, feedback, existing=()):
    """Eq. 6 checks and exact-payload deduplication, retaining real evidence IDs."""
    known = {row["feedback_id"]: row for row in feedback}
    store, rejected = deepcopy(list(existing)), []
    for candidate_index, raw in enumerate(candidates):
        try:
            entry = deepcopy(raw)
            if entry["type"] not in {"skill", "remedy"} or not entry["c"] or not entry["E"]:
                raise ValueError("empty/type-invalid entry")
            evidence = [known[e] for e in entry["E"]]
            entry["phi"] = _guard(entry.get("phi"))
            entry["rho"] = float(entry.get("rho", 0.6))
            if not math.isfinite(entry["rho"]) or not 0 <= entry["rho"] <= 1:
                raise ValueError("invalid confidence")
            kind = entry["type"]
            field = "steps" if kind == "skill" else "repair_action"
            entry["u"][field] = _steps(entry["u"][field], f"k{candidate_index}_")
            entry["failure_type"] = entry.get("failure_type", "NONE")
            if kind == "skill":
                if not all(e["y"] for e in evidence) or not any(v > 0 for v in evidence[-1]["delta_v"].values()):
                    raise ValueError("skill lacks successful inventory-positive evidence")
                effect_item = entry["u"][field][-1]["item"]
                if evidence[-1]["delta_v"].get(effect_item, 0) <= 0:
                    raise ValueError("skill final effect was not observed in its evidence")
                entry["failure_type"] = "NONE"
            elif (entry["failure_type"] not in FAILURES - {"NONE"}
                  or not any(e["f"] == entry["failure_type"] and not e["y"] for e in evidence)):
                raise ValueError("remedy failure type lacks observed evidence")
            if kind == "remedy":
                if entry["u"].get("scope") not in {"subgoal_local", "unfinished_plan_suffix", "task_global"}:
                    raise ValueError("invalid remedy scope")
                if entry["u"].get("category") not in {"generic", "missing_prerequisite", "deadlock_pattern", "recovery_strategy"}:
                    raise ValueError("invalid remedy category")
            if not any(_matches(entry["phi"], e["before"] if kind == "skill" else e["after"]) for e in evidence):
                raise ValueError("guard matches no supporting observation")
            if any(bad in step["prompt"].lower() for step in entry["u"][field]
                   for bad in ("try again", "be careful", "think harder", "use common sense")):
                raise ValueError("generic advice is not executable behavioral knowledge")
            signature = _payload_signature(entry["u"][field])
            duplicate = None
            for other in store:
                if other["type"] != kind or other["failure_type"] != entry["failure_type"]:
                    continue
                other_signature = _payload_signature(other["u"][field])
                if signature == other_signature and entry["phi"] == other["phi"]:
                    duplicate = other
                    break
                a, b = set(entry["c"]), set(other["c"])
                if other["rho"] >= 0.8 and len(a & b) / max(1, len(a | b)) >= 0.5 and signature != other_signature:
                    raise ValueError("conflicts with accepted high-confidence knowledge")
            if duplicate is not None:
                n = duplicate["support_count"]
                duplicate["rho"] = (n * duplicate["rho"] + entry["rho"]) / (n + 1)
                duplicate["support_count"] += 1
                duplicate["E"] = list(dict.fromkeys(duplicate["E"] + entry["E"]))
                duplicate["c"] = list(dict.fromkeys(duplicate["c"] + entry["c"]))
            else:
                entry.update(knowledge_id=f"k{len(store)}", support_count=1)
                store.append(entry)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append({"candidate": candidate_index, "reason": str(exc)})
    return store, rejected


def _evidence(segment):
    # The full plan is needed once by Adaptor, not repeated in every feedback.
    return [{k: v for k, v in event.items() if k != "plan"} for event in segment]


def update_mineevolve(artifact, rows, ask):
    """Two batched LLM stages over development feedback, never evaluation rows."""
    candidate = deepcopy(artifact)
    episodes = [episode_feedback(row, index) for index, row in enumerate(rows)]
    feedback = [event for episode in episodes for event in episode]
    success_segments, failure_segments = [], []
    for episode in episodes:
        successes = []
        for index, event in enumerate(episode):
            if event["y"]:
                successes.append(event)
                if any(v > 0 for v in event["delta_v"].values()):
                    success_segments.append(successes[-4:])
            else:
                successes = []
                window = episode[max(0, index - 3):index + 1]
                if not event["action"].get("optional") and need_remedy(window):
                    failure_segments.append(window)
    success_segments = success_segments[-4:]
    # Distinct observed failure locations, keeping earliest per trigger.
    unique_failures = {}
    for segment in failure_segments:
        event = segment[-1]
        unique_failures.setdefault((event["subgoal_id"], event["f"]), segment)
    failure_segments = list(unique_failures.values())[:4]
    candidate["development_feedback"] = feedback
    if not success_segments and not failure_segments:
        candidate["update"] = {"kind": "no_eligible_evidence"}
        return candidate
    answer = ask("induce", candidate["context"] + "\nMineEvolve INDUCER. Independently derive reusable "
        "skills ONLY from successful segments and remedies ONLY from the supplied failed/stagnant segments. "
        "Do not claim a proposed remedy has succeeded. Each evidence ID must occur in its supplied branch. "
        "Return {\"entries\":[{\"type\":\"skill|remedy\",\"c\":[\"observable trigger descriptions\"],"
        "\"u\":{\"steps\":[step],\"repair_action\":[step],\"scope\":\"subgoal_local|unfinished_plan_suffix|task_global\","
        "\"category\":\"generic|missing_prerequisite|deadlock_pattern|recovery_strategy\"},"
        "\"phi\":{},\"rho\":0.6,\"E\":[\"feedback_id\"],\"failure_type\":\"NONE or observed f\"}]}. "
        "For skills u contains steps; for remedies u contains repair_action, scope, category. "
        "phi is an executable observable guard in the same format as step.when; use the fewest necessary "
        "inventory/visibility conditions. Skill effects must be supported by observed inventory increases. "
        "Only concrete executable repair actions, never generic try-again advice.\n" + STEP_CONTRACT +
        "\nSUCCESS SEGMENTS: " + json.dumps([_evidence(s) for s in success_segments]) +
        "\nFAILURE SEGMENTS: " + json.dumps([_evidence(s) for s in failure_segments]))
    # Entries may cite only the bounded segments supplied to the inducer.
    supplied = {e["feedback_id"]: e for segment in success_segments + failure_segments for e in segment}
    candidate["knowledge"], rejected = curate(answer.get("entries", []), list(supplied.values()), artifact["knowledge"])
    requests = []
    for index, segment in enumerate(failure_segments):
        event = segment[-1]
        retrieved = retrieve(candidate["knowledge"], candidate["goal"], event["after"], event["z"],
                             [e["f"] for e in segment if not e["y"]])
        if not any(k["type"] == "remedy" and k["failure_type"] == event["f"] for k in retrieved):
            continue
        requests.append({"request_id": f"r{index}", "trigger_subgoal_id": event["subgoal_id"],
                         "failure_type": event["f"], "state": event["after"], "feedback": _evidence(segment),
                         "prefix_length": event["plan_index"], "frozen_prefix": event["plan"][:event["plan_index"]],
                         "old_suffix": event["plan"][event["plan_index"]:], "retrieved": retrieved})
    candidate["update"] = {"kind": "typed_induction_curate_retrieve_suffix_repair",
                           "rejected_knowledge": rejected, "repair_requests": requests}
    if not requests:
        return candidate
    answer = ask("adapt", candidate["context"] + "\nMineEvolve ADAPTOR. For each request repair ONLY "
        "the unfinished suffix using its retrieved skills/remedies and actual failed state. The completed "
        "prefix will be retained verbatim by Python. The suffix must still achieve immutable goal " +
        candidate["goal"] + ". Never insert a fake success action. Return {\"repairs\":[{\"request_id\":\"r0\","
        "\"when\":{},\"repaired_suffix\":[step,...]}]}. when is an observable guard restricting applicability "
        "of this repair; it must match the supplied failed state. Use the minimum sufficient preconditions, "
        "not an exact snapshot. Do not copy scenario/seed labels. At evaluation no new repair can be generated.\n" +
        STEP_CONTRACT + "\nREQUESTS: " + json.dumps(requests))
    by_id = {request["request_id"]: request for request in requests}
    repairs = []
    for row in answer.get("repairs", []):
        request = by_id[row["request_id"]]
        guard = _guard(row.get("when"))
        if not _matches(guard, request["state"]):
            raise ValueError("suffix repair guard does not match its development evidence")
        suffix = _steps(row["repaired_suffix"], request["request_id"] + "_")
        if len(request["frozen_prefix"]) + len(suffix) > 32:
            raise ValueError("repaired plan exceeds shared decision budget")
        if {s["id"] for s in suffix} & {s["id"] for s in request["frozen_prefix"]}:
            raise ValueError("repaired suffix reuses a frozen prefix step ID")
        if not any(s["item"] == candidate["goal"] for s in suffix):
            raise ValueError("repaired suffix omits the immutable goal")
        repairs.append({"id": request["request_id"], "trigger_subgoal_id": request["trigger_subgoal_id"],
                        "failure_type": request["failure_type"], "when": guard, "suffix": suffix,
                        "knowledge_ids": [k["knowledge_id"] for k in request["retrieved"]]})
    candidate["repairs"] = repairs
    return candidate


class MineEvolveAgent(SelectorAgent):
    """Frozen knowledge, with observed feedback and deterministic local adaptation."""

    def __init__(self, task, artifact, case):
        super().__init__(task, artifact, case)
        self.plan = deepcopy(artifact["steps"])
        self.cursor = 0
        self.pending = None
        self.used_repairs = set()
        self.attempts = {}
        self.memory.update(mineevolve_trace=[], typed_feedback=[], applied_repairs=[])

    def current(self, inventory, frame=None):
        if self.pending is not None:
            position = _position(self.env_info)
            if position is not None:
                self.memory["mineevolve_trace"][self.pending]["coords"].append(position)
        return super().current(inventory, frame)

    def _close_trace(self, state):
        if self.pending is None:
            return
        trace = self.memory["mineevolve_trace"][self.pending]
        trace["after"] = {key: deepcopy(state[key]) for key in
                          ("inventory", "visible_blocks", "nearby_mobs") if key in state}
        if trace["status"] == "action_success":
            trace["status"] = "success"
        feedback = typed_feedback(trace, f"live_{self.pending}")
        self.memory["typed_feedback"].append(feedback)
        self.pending = None
        recent = self.memory["typed_feedback"][-4:]
        if feedback["y"] or trace["action"].get("optional") or not need_remedy(recent):
            return
        retrieved = retrieve(self.artifact["knowledge"], self.target, state, feedback["z"],
                             [e["f"] for e in recent if not e["y"]])
        relevant = {k["knowledge_id"] for k in retrieved if k["type"] == "remedy"
                    and k["failure_type"] == feedback["f"]}
        for repair in self.artifact["repairs"]:
            if (repair["id"] not in self.used_repairs and repair["trigger_subgoal_id"] == feedback["subgoal_id"]
                    and repair["failure_type"] == feedback["f"] and relevant & set(repair["knowledge_ids"])
                    and _matches(repair["when"], state)):
                prefix = deepcopy(self.plan[:self.cursor])
                self.plan = prefix + deepcopy(repair["suffix"])
                for step in repair["suffix"]:
                    self.attempts.pop(step["id"], None)
                self.used_repairs.add(repair["id"])
                self.memory["applied_repairs"].append({"id": repair["id"], "prefix_length": self.cursor,
                                                      "kept_prefix": prefix, "retrieved": sorted(relevant)})
                break

    def select(self, state):
        self._close_trace(state)
        while self.cursor < len(self.plan):
            step = self.plan[self.cursor]
            if (not _matches(step.get("when", {}), state)
                    or step["kind"] not in {"equip", "inspect_chest"} and state["inventory"].get(step["item"], 0) >= step["count"]):
                self.cursor += 1
                continue
            if self.attempts.get(step["id"], 0) >= 2:
                self.failure_reason = "mineevolve_unrepaired_subgoal"
                return None
            self.attempts[step["id"]] = self.attempts.get(step["id"], 0) + 1
            self.pending = len(self.memory["mineevolve_trace"])
            position = _position(self.env_info)
            self.memory["mineevolve_trace"].append({"action": deepcopy(step), "plan_index": self.cursor,
                "plan": deepcopy(self.plan), "before": {k: deepcopy(state[k]) for k in
                 ("inventory", "visible_blocks", "nearby_mobs")}, "coords": [position] if position else [], "status": "running"})
            return {k: step[k] for k in ("kind", "item", "count", "prompt", "timeout")}
        return None

    def succeeded(self, step):
        if self.pending is not None:
            self.memory["mineevolve_trace"][self.pending]["status"] = "action_success"
        self.cursor += 1
        super().succeeded(step)

    def failed(self, step, inventory, frame=None, error=None):
        if self.pending is not None:
            trace = self.memory["mineevolve_trace"][self.pending]
            trace.update(status="failure", error=deepcopy(error or {"reason": "timeout"}))
            if trace["action"].get("optional"):
                self.cursor += 1
        super().failed(step, inventory, frame, error)


def accept_mineevolve(old, candidate, old_rows, new_rows):
    """Same paired-development nonregression rule/budget as the PSN adaptation."""
    if not old_rows or len(old_rows) != len(new_rows):
        raise ValueError("MineEvolve acceptance requires paired development cases")
    for before, after in zip(old_rows, new_rows):
        # Normalize complete persisted cases, including inventory slot key types.
        if json.loads(json.dumps(before.get("case"))) != json.loads(json.dumps(after.get("case"))):
            raise ValueError("MineEvolve development cases differ")
    def score(rows):
        return sum(bool(row["success"]) for row in rows), -sum(row["steps"] for row in rows)
    accepted = score(new_rows) >= score(old_rows)
    result = deepcopy(candidate if accepted else old)
    result["acceptance"] = {"accepted": accepted, "old_score": score(old_rows),
                            "candidate_score": score(new_rows), "paired_development_only": True}
    return result
