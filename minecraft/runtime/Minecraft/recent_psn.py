"""Limited-budget PSN adaptation over the benchmark's shared frozen controller.

This implements an inventory-parameterized skill DSL, not the original
Mineflayer/JavaScript agent. Development performs trace-local repair and
duplicate-skill refactoring; evaluation freezes the network and makes no LLM
calls. Source: https://arxiv.org/html/2601.03509v2, sections 2.1--2.5.
"""

from __future__ import annotations

from copy import deepcopy
import json
import math
import random

from .offline_agents import SelectorAgent
from .methods import canonical_item


CONTRACT = '''Return {"goal":"target_item", "skills":[
{"id":"unique_id", "item":"produced_item", "yield":1,
 "preconditions":{"retained_tool_or_station":1}, "consume":{"ingredient":1}, "when":{},
 "children":[], "action":{"kind":"mine|craft|smelt|inspect_chest",
 "prompt":"short shared-controller instruction", "timeout":600}, "equip":""}],
 "reason":"brief explanation"}.
Each skill has one item postcondition; yield is output units per recipe/batch.
The invocation parameter count is an ABSOLUTE inventory target. consume amounts
are per batch and may be positive fractions for fuel: one coal smelts eight
items, so a yield=1 smelting skill may consume coal=0.125. Required inventory is
ceil(consume * number_of_batches), so three smelts require one coal, not three.
Other ingredient counts and preconditions (retained tools/stations) are integers.
Missing prerequisites
are acquired by backward chaining through other skills. Alternatives producing
the same item are allowed. Children are ordered calls {"skill":"id","count":1}.
A composite has action=null and children; its children must actually achieve
its item postcondition. A child producing the parent's item inherits the parent's
requested count, otherwise its count is an absolute target. Composite wrappers
normally use empty consume/preconditions, leaving recipe accounting to leaves.
Include a reusable composite for the final goal BEFORE its crafting producer;
include actual prerequisite producers and quantities, all disclosed source routes,
and optional chest-inspection producers placed before other goal producers.
Inspection can fail when the item is
absent; search then tries another route. No hidden scenario label or world seed
is visible to the policy. Optional when={"visible_blocks_any":["white_wool"],
"nearby_mobs_any":["sheep"]} constrains applicability using ACTUAL visible block
and nearby mob names: provided lists must each match at least one observation;
omit a list to leave it unconstrained. Use separate producers for alternative
source types, not both constraints when either source suffices. equip
optionally names an already held tool; GUI actions may disturb equipped tools.
Use at most 40 skills and only existing child IDs. No files, external tools, or
episode-time LLM calls. This is a frozen shared-controller PSN adaptation, not
an original PSN reproduction. Return JSON only.'''


def skill_value(stats):
    """Laplace success estimate minus a decreasing uncertainty penalty."""
    n = stats.get("attempts", 0)
    return (stats.get("successes", 0) + 1) / (n + 2) - 1 / math.sqrt(n + 1)


def update_probability(stats):
    return 0.1 + 0.9 / (1 + math.exp(5 * (skill_value(stats) - 0.6)))


def _check_network(artifact):
    nodes = {node["id"]: node for node in artifact["skills"]}
    if len(nodes) != len(artifact["skills"]) or not 1 <= len(nodes) <= 40:
        raise ValueError("PSN needs 1--40 unique skill IDs")
    for node in nodes.values():
        node["item"] = canonical_item(node["item"])
        quantities = {canonical_item(item): float(count)
                      for item, count in node.get("consume", {}).items()}
        if any(not math.isfinite(count) or count <= 0 for count in quantities.values()):
            raise ValueError("consume quantities must be finite and positive")
        node["consume"] = quantities
        quantities = {canonical_item(item): float(count)
                      for item, count in node.get("preconditions", {}).items()}
        if any(not math.isfinite(count) or count <= 0 or not count.is_integer()
               for count in quantities.values()):
            raise ValueError("preconditions must be positive integers")
        node["preconditions"] = {item: int(count) for item, count in quantities.items()}
        if int(node["yield"]) <= 0:
            raise ValueError("nonpositive skill output")
        for child in node.get("children", []):
            if child["skill"] not in nodes or int(child["count"]) <= 0:
                raise ValueError("invalid child invocation")
        action = node.get("action")
        if bool(action) == bool(node.get("children")):
            raise ValueError("skill must be either primitive or composite")
        if action and (action["kind"] not in {"mine", "craft", "smelt", "inspect_chest"}
                       or int(action["timeout"]) <= 0):
            raise ValueError("invalid primitive action")
    return artifact


def initial_psn(task, context, ask):
    answer = ask("initial", context + "\nBuild a compositional Programmatic Skill Network.\n" + CONTRACT)
    return _check_network({**answer, "task": task, "context": context, "method": "psn_frozen",
                           "statistics": {}, "repair_memory": {}, "online_planner": False,
                           "adaptation": "limited-budget frozen shared-controller PSN"})


class PSNAgent(SelectorAgent):
    """Interpret real nested invocations; acquire missing preconditions recursively."""

    def __init__(self, task, artifact, case):
        super().__init__(task, artifact, case)
        self.nodes = {node["id"]: node for node in artifact["skills"]}
        self.inventory = {}
        self.observation = {}
        self.failures = {}
        self.memory["psn_trace"] = []
        self.program = self._ensure(self.target, 1, None, ())
        self.action_ok = False
        self.pending_trace = None
        self.equipped = ""

    def select(self, state):
        self.inventory = state["inventory"]
        self.observation = state
        if self.pending_trace is not None:
            self.memory["psn_trace"][self.pending_trace]["after"] = dict(self.inventory)
            self.pending_trace = None
        return next(self.program, None)

    def _applicable(self, node):
        when = node.get("when", {})
        return all(not when.get(field) or set(when[field]) & set(self.observation.get(observation, []))
                   for field, observation in (("visible_blocks_any", "visible_blocks"),
                                              ("nearby_mobs_any", "nearby_mobs")))

    def _ensure(self, item, count, parent, ancestors):
        if self.inventory.get(item, 0) >= count:
            return True
        choices = [node for node in self.artifact["skills"] if node["item"] == item
                   and node["id"] not in ancestors and self.failures.get(node["id"], 0) < 2
                   and self._applicable(node)]
        choices.sort(key=lambda node: -skill_value(
            self.artifact.get("statistics", {}).get(node["id"], {})))
        for node in choices:
            if (yield from self._invoke(node, count, parent, ancestors)):
                return True
        return False

    def _invoke(self, node, count, parent, ancestors):
        if self.inventory.get(node["item"], 0) >= count:
            return True
        if node["id"] in ancestors or not self._applicable(node):
            return False
        trace = {"skill": node["id"], "parent": parent, "depth": len(ancestors),
                 "item": node["item"], "count": count, "before": dict(self.inventory),
                 "after": None, "status": "running"}
        index = len(self.memory["psn_trace"])
        self.memory["psn_trace"].append(trace)
        ancestors = (*ancestors, node["id"])
        batches = math.ceil((count - self.inventory.get(node["item"], 0)) / node["yield"])
        needs = dict(node.get("preconditions", {}))
        for item, amount in node.get("consume", {}).items():
            needs[item] = max(needs.get(item, 0), math.ceil(amount * batches))
        ok = True
        # Obtaining a later ingredient may consume an earlier one (e.g. planks
        # turned into sticks); re-check the joint prerequisite before execution.
        while not all(self.inventory.get(item, 0) >= amount for item, amount in needs.items()):
            before = dict(self.inventory)
            for item, amount in needs.items():
                if not (yield from self._ensure(item, amount, index, ancestors)):
                    trace["error"] = {"reason": "unmet_precondition", "item": item, "count": amount}
                    ok = False
                    break
            if not ok or before == self.inventory:
                ok = False
                break
        if ok:
            if node.get("children"):
                for child in node["children"]:
                    child_node = self.nodes[child["skill"]]
                    needed = count if child_node["item"] == node["item"] else child["count"]
                    if not (yield from self._invoke(child_node, needed, index, ancestors)):
                        ok = False
                        break
            else:
                tool = node.get("equip", "")
                if tool and self.equipped != tool and self.inventory.get(tool, 0):
                    self.action_ok = False
                    yield {"kind": "equip", "item": tool, "count": 1,
                           "prompt": "equip " + tool, "timeout": 240}
                    ok = self.action_ok
                if ok:
                    self.pending_trace = index
                    self.action_ok = False
                    yield {**node["action"], "item": node["item"], "count": count}
                    ok = self.action_ok
        ok = ok and self.inventory.get(node["item"], 0) >= count
        trace.update(status="success" if ok else "failure", after=dict(self.inventory))
        if not ok:
            self.failures[node["id"]] = self.failures.get(node["id"], 0) + 1
        return ok

    def succeeded(self, step):
        self.action_ok = True
        if step.kind == "equip":
            self.equipped = step.item
        elif step.kind in {"craft", "smelt", "inspect_chest"}:
            self.equipped = ""
        if self.pending_trace is not None:
            self.memory["psn_trace"][self.pending_trace]["status"] = "action_success"
        super().succeeded(step)

    def failed(self, step, inventory, frame=None, error=None):
        self.action_ok = False
        if self.pending_trace is not None:
            self.memory["psn_trace"][self.pending_trace].update(
                status="failure", after=dict(inventory), error=error or {"reason": "timeout"})
        super().failed(step, inventory, frame, error)


def episode_traces(row):
    """Finish traces when the environment terminates before selector re-entry."""
    traces = deepcopy(row.get("memory", {}).get("psn_trace", []))
    final = row.get("final_inventory", {})
    for trace in traces:
        if trace["status"] in {"running", "action_success"}:
            trace["after"] = dict(final)
            trace["status"] = "success" if final.get(trace["item"], 0) >= trace["count"] else "failure"
    return traces


def _duplicate_refactor(artifact, executed):
    """PSN's duplication-removal case: merge equal observed skill bodies."""
    candidate = deepcopy(artifact)
    canonical, aliases = {}, {}
    for node in candidate["skills"]:
        body = {key: node.get(key) for key in
                ("item", "yield", "preconditions", "consume", "when", "children", "action", "equip")}
        key = json.dumps(body, sort_keys=True)
        if key in canonical and node["id"] in executed:
            aliases[node["id"]] = canonical[key]
        else:
            canonical[key] = node["id"]
    candidate["skills"] = [node for node in candidate["skills"] if node["id"] not in aliases]
    for node in candidate["skills"]:
        for child in node.get("children", []):
            child["skill"] = aliases.get(child["skill"], child["skill"])
    candidate["update"] = {"kind": "duplicate_refactor", "aliases": aliases}
    return _check_network(candidate)


def update_psn(artifact, rows, ask, seed=0):
    candidate = deepcopy(artifact)
    traces = [trace for row in rows for trace in episode_traces(row)]
    executed = {trace["skill"] for trace in traces}
    for trace in traces:
        stats = candidate["statistics"].setdefault(trace["skill"], {"attempts": 0, "successes": 0})
        stats["attempts"] += 1
        stats["successes"] += trace["status"] == "success"
    if rows and all(row["success"] for row in rows):
        return _duplicate_refactor(candidate, executed)
    evidence = [{"success": row["success"], "steps": row.get("steps"),
                 "failure_reason": row.get("failure_reason"), "traces": episode_traces(row)} for row in rows]
    reflection = ask("reflect", candidate["context"] +
        "\nPSN REFLECT: assign failure responsibility top-down along the ACTUALLY EXECUTED "
        "parent-child traces. Diagnose skill preconditions, effects, parameters or child composition. "
        "Do not modify skills now. Never attribute an unexecuted skill. Return "
        '{"assignments":[{"skill":"executed_id","reason":"observed cause",'
        '"correction":"localized repair proposal"}]}. Network: ' + json.dumps(candidate["skills"]) +
        "\nObserved development evidence: " + json.dumps(evidence))
    rng = random.Random(seed)
    proposals = {}
    gates = {}
    for assignment in reflection.get("assignments", []):
        name = assignment["skill"]
        if name not in executed or name in gates:
            continue
        history = candidate["repair_memory"].setdefault(name, [])
        history.append(assignment)
        del history[:-5]
        probability = update_probability(candidate["statistics"][name])
        draw = rng.random()
        gates[name] = {"probability": probability, "draw": draw, "accepted": draw < probability}
        if draw < probability:
            proposals[name] = assignment
    depth = {name: max(trace["depth"] for trace in traces if trace["skill"] == name) for name in proposals}
    order = sorted(proposals, key=lambda name: (-depth[name], name))
    patches = []
    if order:
        answer = ask("patch", candidate["context"] +
            "\nApply PSN localized repairs bottom-up in this order: " + json.dumps(order) +
            ". Return {\"patches\":[complete replacement skill objects]}. Preserve IDs and edit ONLY "
            "these eligible executed skills. Other skills remain byte-for-byte unchanged. Reuse existing "
            "child IDs. No new skills in this limited-budget repair. Avoid contradicting recent proposals. "
            + CONTRACT + "\nNetwork: " + json.dumps(candidate["skills"]) +
            "\nProposals: " + json.dumps(proposals) + "\nRecent repair memory: " +
            json.dumps({name: candidate["repair_memory"][name] for name in order}) +
            '\nFor this PATCH request return ONLY {"patches":[complete replacement skill objects]}.')
        replacements = {node["id"]: node for node in answer.get("patches", []) if node["id"] in proposals}
        for name in order:
            if name in replacements:
                candidate["skills"] = [replacements[name] if node["id"] == name else node
                                       for node in candidate["skills"]]
                patches.append(name)
    candidate["update"] = {"kind": "trace_local_repair", "reflection": reflection,
                           "gates": gates, "bottom_up_applied": patches}
    return _check_network(candidate)


def accept_refactor(old, candidate, old_rows, new_rows):
    """Accept only non-regressing paired development evaluation; otherwise rollback.

    Deliberately stricter than the paper's 20% tolerance given just four cases.
    The caller must use the same development cases for old and new evaluation.
    """
    if not old_rows or len(old_rows) != len(new_rows):
        raise ValueError("PSN acceptance requires paired nonempty development batches")
    for before, after in zip(old_rows, new_rows):
        # Fresh Python cases have integer slot keys (and may have tuples),
        # whereas cached result.json cases have string keys and lists. Compare
        # the complete persisted representation, without dropping any fields.
        before_case = json.loads(json.dumps(before.get("case")))
        after_case = json.loads(json.dumps(after.get("case")))
        if before_case != after_case:
            raise ValueError("PSN acceptance requires identical development cases")
    def score(rows):
        return sum(bool(row["success"]) for row in rows), -sum(row["steps"] for row in rows)
    accepted = score(new_rows) >= score(old_rows)
    result = deepcopy(candidate if accepted else old)
    # Observed pre-edit reliability remains useful even when the code is reverted.
    if not accepted:
        result["statistics"] = deepcopy(candidate["statistics"])
        result["repair_memory"] = deepcopy(candidate["repair_memory"])
    result["acceptance"] = {"accepted": accepted, "old_score": score(old_rows),
                            "candidate_score": score(new_rows), "paired_development_only": True}
    return result
