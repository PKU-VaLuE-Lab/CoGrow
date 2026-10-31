"""One task-parameterized tree, without released workflow expansion."""

from __future__ import annotations

from copy import deepcopy
from string import Formatter
from typing import Any, Mapping

from self_evolution.components.spec_modes.tree.model import build_tree_index

from . import JARVIS1_ASSETS, TABLE2_GROUP_ORDER, TABLE2_MANIFEST_PATH, TABLE2_SUITE


TASK_PARAMETER_FIELDS = (
    "task_id", "task_index", "group", "task_name", "instruction",
    "target_item", "target_count", "material",
)
COLLECTION_PARAMETER_FIELDS = ("collection_item", "collection_count", "collection_items", "collection_text")
PARAMETER_FIELDS = TASK_PARAMETER_FIELDS + COLLECTION_PARAMETER_FIELDS


def task_parameters(task: Mapping[str, Any]) -> dict[str, Any]:
    item = str(task["target_item"])
    material = next(
        (name for name in ("dark_oak", "oak", "birch", "spruce", "jungle", "acacia",
                           "wooden", "stone", "iron", "golden", "gold", "diamond")
         if item.startswith(name + "_")),
        item,
    )
    return {
        **{name: task[name] for name in TASK_PARAMETER_FIELDS if name != "material"},
        "material": str(task.get("material") or material),
    }


def bind_parameters(value: Any, parameters: Mapping[str, Any]) -> Any:
    """Substitute only the declared task fields; an entire placeholder keeps its type."""
    if isinstance(value, str):
        fields = [field for _, field, _, _ in Formatter().parse(value) if field is not None]
        if any(field not in PARAMETER_FIELDS for field in fields):
            raise ValueError(f"unsupported task parameter in {value!r}")
        if len(fields) == 1 and value == "{" + fields[0] + "}":
            return deepcopy(parameters[fields[0]])
        return value.format_map(parameters)
    if isinstance(value, Mapping):
        return {key: bind_parameters(item, parameters) for key, item in value.items()}
    if isinstance(value, list):
        return [bind_parameters(item, parameters) for item in value]
    return value


def initial_shared_spec(base_spec: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The manual baseline contains eleven group broad leaves, not eleven plans."""
    spec = deepcopy(dict(base_spec or {}))
    benchmark = {
        "name": "jarvis1", "suite": TABLE2_SUITE,
        "manifest_file": str(TABLE2_MANIFEST_PATH),
        "spawn_file": str(JARVIS1_ASSETS / "spawn.json"),
        "assets_dir": str(JARVIS1_ASSETS),
        "cond_scale": 6.0, "validation_max_steps": 36000,
        "fresh_stream_speed_mode": True, "minimum_phase_attempts": 32,
        **dict(spec.get("benchmark") or {}),
        "shared_task_spec": True,
    }
    phases = []
    children = []
    for head_id, group in enumerate(TABLE2_GROUP_ORDER):
        name = group + "_broad"
        phases.append({
            "name": name, "description": "Complete {instruction}",
            "success_condition": {"type": "task_reward_positive"},
            "timeout_steps": 36000, "policy_init": {"type": "base_model"},
            "head_id": head_id,
            "reward": {"type": "phase_reward", "success_reward": 1.0,
                       "shaping_budget": 0.0, "signals": []},
            "policy_condition": {"text": "{instruction}", "cond_scale": 6.0},
            "action_profile": "jarvis_low_level",
        })
        children.append({"type": "phase", "node_id": name + "_leaf", "phase": name,
                         "executor": {"type": "rl", "head_id": head_id}})
    spec.update({
        "schema_version": 4, "spec_mode": "tree", "adapter": {"name": "dynamic_phase_v2"},
        "curriculum_id": "jarvis1_table2_shared_group_speed_v1",
        "parent_version": None, "created_by": "manual_baseline",
        "change_reason": "Group XOR with task-conditioned broad leaves; no public workflows.",
        "benchmark": benchmark, "head_count": len(TABLE2_GROUP_ORDER),
        "final_goal": {"description": "Complete the assigned JARVIS-1 task.",
                       "immutable": True, "success_condition": {"type": "task_reward_positive"}},
        "phases": phases,
        "tree": {"type": "xor", "node_id": "task_group", "name": "task_group",
                 "description": "Select one shared head by the task's main-table group.",
                 "selector": {"type": "task_field", "field": "group", "reevaluate": "entry",
                              "cases": {group: group + "_broad_leaf" for group in TABLE2_GROUP_ORDER}},
                 "children": children},
        "split_constraints": [],
    })
    return spec


def initial_wood_spec() -> dict[str, Any]:
    """A shared acquisition leaf followed by each Wood task's fixed public crafts."""
    spec = initial_shared_spec()
    spec["curriculum_id"] = "jarvis1_wood_shared_plan_speed_v1"
    spec["change_reason"] = "Shared log acquisition plus the same immutable public crafting suffix in both arms; barrel/composter acquire oak logs to satisfy their fixed oak-slab recipes."
    spec["head_count"] = 1
    spec["benchmark"].update({
        "training_groups": ["wood"], "study_name": "wood_binary_ppo",
        "fixed_public_plan": "wood", "codex_revision_updates": [5, 10],
        "fixed_plan_note": "Barrel and composter retain the public log counts and craft suffix, but acquire oak_log instead of generic logs because the suffix crafts oak_slab.",
        "spec_recovery": {"adaptation_updates": 1, "comparison_updates": 4},
        "validation_max_steps": 12000,
    })
    spec["phases"] = [{
        "name": "wood_acquisition", "description": "Collect {collection_count} {collection_item} for the assigned Wood task.",
        "success_condition": {"type": "inventory_count_at_least", "items": "{collection_items}", "count": "{collection_count}"},
        "timeout_steps": 12000, "policy_init": {"type": "base_model"}, "head_id": 0,
        "policy_condition": {"text": "{collection_text} Collect {collection_count} {collection_item}.", "cond_scale": 6.0,
                             "target_count": "{collection_count}"},
        "action_profile": "jarvis_low_level",
        "reward": {"type": "phase_reward", "success_reward": 0.9, "shaping_budget": 0.1,
                   "signals": [{"type": "inventory_increase", "items": "{collection_items}", "weight": 1.0}]},
    }]
    spec["tree"] = {"type": "phase", "node_id": "wood_acquisition_leaf", "phase": "wood_acquisition", "executor": {"type": "rl", "head_id": 0}}
    return spec


def wood_plan_parameters(task: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    from .plans import _patterns, _prompt, public_plan

    if task["group"] != "wood":
        raise ValueError("the Wood study requires a Wood-group task")
    plan = public_plan(str(task["target_item"]))
    if plan[0]["type"] != "mine" or any(step["type"] != "craft" for step in plan[1:]):
        raise ValueError("Wood public plans must have one acquisition followed only by crafts")
    item, count = next(iter(plan[0]["goal"].items()))
    if task["target_item"] in {"barrel", "composter"}:
        item = "oak_log"
    return {
        "collection_item": str(item), "collection_count": int(count),
        "collection_items": _patterns(str(item)), "collection_text": _prompt(str(item)),
    }, plan[1:]


def compile_task_spec(task: Mapping[str, Any], shared_spec: Mapping[str, Any]) -> dict[str, Any]:
    """Bind one task into the shared structure at the fresh episode boundary."""
    public_release = shared_spec["benchmark"].get("setting_profile") == "public_release"
    if public_release:
        from . import public_release_task_settings

        task = public_release_task_settings(task, assets_dir=shared_spec["benchmark"].get("assets_dir", JARVIS1_ASSETS))
    parameters = task_parameters(task)
    craft_tail = None
    if shared_spec["benchmark"].get("fixed_public_plan") == "wood":
        collection, craft_tail = wood_plan_parameters(task)
        parameters.update(collection)
    spec = bind_parameters(shared_spec, parameters)
    spec["benchmark"].update({"task_id": str(task["task_id"]),
                              "task_index": int(task["task_index"]),
                              "group": str(task["group"]),
                              "validation_max_steps": int(task["max_steps"])})
    spec["final_goal"]["description"] = str(task["instruction"])
    for phase in spec["phases"]:
        phase["timeout_steps"] = min(int(phase["timeout_steps"]), int(task["max_steps"]))

    def bind_selector(node: dict[str, Any]) -> None:
        if node["type"] == "phase":
            return
        selector = node.get("selector", {})
        if selector.get("type") == "task_field":
            selector["value"] = parameters[str(selector["field"])]
        for child in node["children"]:
            bind_selector(child)

    bind_selector(spec["tree"])
    children = [spec["tree"]]
    if public_release and task["initial_inventory"].get("iron_axe", 0) > 0:
        from .plans import _equip_phase

        phase, node = _equip_phase("iron_axe", 0)
        phase["name"] = "fixed_" + phase["name"]
        phase["success_condition"] = {
            "type": "all",
            "conditions": [phase["success_condition"], {"type": "gui_closed"}],
        }
        node["phase"] = phase["name"]
        node["node_id"] = "fixed_" + node["node_id"]
        spec["phases"].insert(0, phase)
        children.insert(0, node)
    if craft_tail:
        from .plans import _phase

        for index, step in enumerate(craft_tail, start=1):
            phases, nodes = _phase(step, index, {})
            phase, node = phases[0], nodes[0]
            phase["name"] = "fixed_" + phase["name"]
            node["phase"] = phase["name"]
            node["node_id"] = "fixed_" + node["node_id"]
            spec["phases"].append(phase)
            children.append(node)
    if len(children) > 1:
        spec["tree"] = {"type": "seqand", "node_id": "fixed_wood_task_workflow",
                        "name": "wood_task_workflow", "description": "Fixed equipment when supplied, learned acquisition, and unchanged public recipe scripts.",
                        "children": children}
    return spec


def apply_shared_revision(
    shared_spec: Mapping[str, Any], decision: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replace one RL leaf by a complete local subtree, optionally sharing new heads."""
    if decision["action"] == "keep_training":
        return deepcopy(dict(shared_spec)), dict(decision)
    if decision["action"] != "revise_spec":
        raise ValueError(f"unknown shared-spec action: {decision['action']}")
    index = build_tree_index(shared_spec)
    target_id = str(decision["target_node_id"])
    target = index.node(target_id)
    if target["type"] != "phase" or target["executor"]["type"] != "rl":
        raise ValueError("shared-spec revisions target one current RL leaf")
    old_phase = next(phase for phase in shared_spec["phases"] if phase["name"] == target["phase"])
    parent_head = int(old_phase["head_id"])
    old_head_count = int(shared_spec["head_count"])
    new_heads = deepcopy(list(decision.get("new_heads") or []))
    for offset, head in enumerate(new_heads):
        if int(head["head_id"]) != old_head_count + offset:
            raise ValueError("new head IDs must append contiguously to the head bank")
        if int(head["parent_head_id"]) != parent_head:
            raise ValueError("a new independent head copies the selected parent leaf's head")
    head_count = old_head_count + len(new_heads)
    replacement = deepcopy(dict(decision["replacement"]))
    replacement_tree = replacement["tree"]
    phases = list(replacement["phases"])
    if shared_spec["benchmark"].get("fixed_public_plan") == "wood":
        _validate_binary_wood_revision(old_phase, replacement_tree, phases, new_heads, old_head_count)
    names = [str(phase["name"]) for phase in phases]
    if len(names) != len(set(names)):
        raise ValueError("replacement phase names must be unique")
    subtree_index = build_tree_index({"tree": replacement_tree})
    if tuple(names) != subtree_index.leaf_order:
        raise ValueError("replacement phases must follow the subtree's leaf order")
    for node_id, node in subtree_index.nodes.items():
        if node_id != target_id and node_id in index.nodes:
            raise ValueError(f"replacement reuses existing node ID {node_id}")
        if node["type"] not in {"phase", "seqand", "xor"}:
            raise ValueError("shared spec supports phase, seqand and xor nodes")
        if node["type"] == "xor":
            selector = node["selector"]
            if selector["type"] == "task_field":
                if selector["field"] not in PARAMETER_FIELDS:
                    raise ValueError("task selector must use a finite task field")
                destinations = list(selector["cases"].values())
                if "default" in selector:
                    destinations.append(selector["default"])
                if not set(destinations) <= set(subtree_index.children[node_id]):
                    raise ValueError("XOR cases must select direct children")
            elif selector["type"] == "minestudio_condition":
                if len(subtree_index.children[node_id]) != 2:
                    raise ValueError("condition XOR requires true and false children")
                _validate_condition(selector["condition"])
            else:
                raise ValueError("XOR selector must be task_field or minestudio_condition")
    for phase in phases:
        node = subtree_index.node(subtree_index.leaf_node_by_phase[str(phase["name"])])
        executor = node["executor"]
        if int(phase["timeout_steps"]) <= 0:
            raise ValueError("phase timeout must be positive")
        _validate_condition(phase["success_condition"])
        reward = phase["reward"]
        if reward["type"] != "phase_reward":
            raise ValueError("shared spec uses phase_reward")
        float(reward["success_reward"])
        float(reward["shaping_budget"])
        for signal in reward["signals"]:
            _validate_signal(signal)
        phase["policy_init"] = {"type": "base_model"}
        if executor["type"] == "rl":
            phase["head_id"] = int(phase.get("head_id", parent_head))
            if not 0 <= phase["head_id"] < head_count:
                raise ValueError("RL phase selects an unknown head")
            phase["action_profile"] = "jarvis_low_level"
            if not str(phase["policy_condition"]["text"]).strip():
                raise ValueError("RL phase needs a STEVE task or subgoal instruction")
        elif executor["type"] == "script":
            if executor["skill"] not in {"craft", "smelt", "equip"}:
                raise ValueError("only unchanged craft, smelt and equip scripts are allowed")
            if not executor["arguments"]["item"]:
                raise ValueError("script requires an item")
        else:
            raise ValueError("phase executor must be rl or script")

    by_name = {phase["name"]: phase for phase in phases}

    def set_head(node: dict[str, Any]) -> None:
        if node["type"] == "phase":
            if node["executor"]["type"] == "rl":
                node["executor"]["head_id"] = by_name[node["phase"]]["head_id"]
            return
        for child in node["children"]:
            set_head(child)

    set_head(replacement_tree)
    updated = deepcopy(dict(shared_spec))
    position = [phase["name"] for phase in updated["phases"]].index(old_phase["name"])
    updated["phases"][position:position + 1] = phases

    def replace(node: dict[str, Any]) -> dict[str, Any]:
        if node["node_id"] == target_id:
            return replacement_tree
        if node["type"] != "phase":
            node["children"] = [replace(child) for child in node["children"]]
        return node

    # Keeping the replacement root ID keeps its parent's XOR routes unchanged.
    if replacement_tree["node_id"] != target_id:
        raise ValueError("replacement root must retain target_node_id")
    updated["tree"] = replace(updated["tree"])
    updated["head_count"] = head_count
    updated["parent_version"] = str(shared_spec["curriculum_id"])
    updated["curriculum_id"] = str(decision["new_curriculum_id"])
    updated["created_by"] = "codex_revision"
    updated["change_reason"] = str(decision["reason"])
    new_index = build_tree_index(updated)
    if len(set(new_index.leaf_order)) != len(new_index.leaf_order):
        raise ValueError("revision duplicates an existing phase name")
    # Task bindings are resolved before actors start, so malformed placeholders
    # cannot reproduce the previous malformed-condition mid-wave crash.
    bind_parameters(updated, {field: 1 if field in {"task_index", "target_count"} else "task"
                              for field in PARAMETER_FIELDS})
    return updated, {**dict(decision), "new_heads": new_heads}


def _validate_binary_wood_revision(
    old_phase: Mapping[str, Any], tree: Mapping[str, Any], phases: list[Mapping[str, Any]],
    new_heads: list[Mapping[str, Any]], old_head_count: int,
) -> None:
    children = list(tree.get("children") or [])
    if tree["type"] not in {"seqand", "xor"} or len(phases) != 2 or len(children) != 2:
        raise ValueError("Wood revisions split exactly one RL leaf into two direct RL leaves")
    if any(child["type"] != "phase" or child["executor"]["type"] != "rl" for child in children):
        raise ValueError("Wood revisions cannot nest subtrees or modify the fixed scripts")
    if any(str(phase["name"]).startswith("fixed_") for phase in phases):
        raise ValueError("fixed_ phase names are reserved for the immutable crafting suffix")
    if len(new_heads) > 1:
        raise ValueError("a binary Wood split may clone at most one parent head")
    allowed_heads = {int(old_phase["head_id"])} | ({old_head_count} if new_heads else set())
    if any(int(phase.get("head_id", old_phase["head_id"])) not in allowed_heads for phase in phases):
        raise ValueError("binary Wood children must reuse the parent head or its single new clone")
    terminal = phases[-1:] if tree["type"] == "seqand" else phases
    if any(phase["success_condition"] != old_phase["success_condition"] for phase in terminal):
        raise ValueError("binary Wood terminal leaves must preserve the selected parent's completion condition")
    timeouts = [int(phase["timeout_steps"]) for phase in phases]
    budget = sum(timeouts) if tree["type"] == "seqand" else max(timeouts)
    if budget != int(old_phase["timeout_steps"]):
        raise ValueError("binary Wood splits must preserve the selected parent's total timeout")


def _validate_condition(condition: Mapping[str, Any]) -> None:
    fields = {
        "always": (), "task_reward_positive": (), "gui_closed": (),
        "inventory_count_at_least": ("items", "count"),
        "mainhand_item_matches": ("items",),
        "position_y_at_most": ("y", "start_y"), "position_y_at_least": ("y",),
        "phase_steps_at_least": ("steps",), "tool_tier_at_least": ("tool", "tier"),
    }
    kind = str(condition["type"])
    if kind in {"all", "any"}:
        for child in condition["conditions"]:
            _validate_condition(child)
    elif kind == "not":
        _validate_condition(condition["condition"])
    else:
        if kind not in fields:
            raise ValueError(f"unsupported shared-spec condition: {kind}")
        for name in fields[kind]:
            condition[name]


def _validate_signal(signal: Mapping[str, Any]) -> None:
    fields = {"condition_progress": ("weight",),
              "inventory_increase": ("items", "weight"),
              "depth_progress": ("direction", "scale", "weight"),
              "movement": ("scale", "weight")}
    kind = str(signal["type"])
    if kind not in fields:
        raise ValueError(f"unsupported shared-spec reward signal: {kind}")
    for name in fields[kind]:
        signal[name]
