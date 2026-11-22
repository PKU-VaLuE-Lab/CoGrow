"""One bounded Codex revision for the shared JARVIS skill templates."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping

from self_evolution.core.codex import run_codex_json


_CONDITION_FIELDS = {
    "position_y_at_most": ("y", "start_y"),
    "position_y_at_least": ("y",),
    "phase_steps_at_least": ("steps",),
    "inventory_count_at_least": ("items", "count"),
}
_SIGNAL_FIELDS = {
    "condition_progress": ("weight",),
    "inventory_increase": ("items", "weight"),
    "depth_progress": ("direction", "scale", "weight"),
    "movement": ("scale", "weight"),
}


def _validate_stages(stages: list[Any]) -> None:
    for index, raw_stage in enumerate(stages):
        if not isinstance(raw_stage, Mapping):
            raise ValueError(f"Codex stage {index} must be an object")
        for field in ("suffix", "prompt", "timeout_steps", "success_condition", "shaping_budget", "signals"):
            if field not in raw_stage:
                raise ValueError(f"Codex stage {index} is missing {field}")
        if int(raw_stage["timeout_steps"]) <= 0:
            raise ValueError(f"Codex stage {index} timeout_steps must be positive")
        condition = raw_stage["success_condition"]
        if condition != "goal":
            if not isinstance(condition, Mapping) or "type" not in condition:
                raise ValueError(f"Codex stage {index} success_condition must use the runtime condition schema")
            kind = str(condition["type"])
            if kind not in _CONDITION_FIELDS:
                raise ValueError(f"Codex stage {index} uses unsupported condition {kind!r}")
            for field in _CONDITION_FIELDS[kind]:
                if field not in condition:
                    raise ValueError(f"Codex stage {index} condition {kind!r} is missing {field}")
        signals = raw_stage["signals"]
        if not isinstance(signals, list):
            raise ValueError(f"Codex stage {index} signals must be a list")
        for signal_index, signal in enumerate(signals):
            if not isinstance(signal, Mapping) or "type" not in signal:
                raise ValueError(f"Codex stage {index} signal {signal_index} must use the runtime signal schema")
            kind = str(signal["type"])
            if kind not in _SIGNAL_FIELDS:
                raise ValueError(f"Codex stage {index} uses unsupported signal {kind!r}")
            for field in _SIGNAL_FIELDS[kind]:
                if field not in signal:
                    raise ValueError(f"Codex stage {index} signal {kind!r} is missing {field}")


def _prompt(
    templates: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str:
    return "\n".join(
        [
            "You are revising one low-level skill template in a unified JARVIS-1 Minecraft PPO run.",
            "The frozen STEVE-1 backbone is shared; every benchmark task has its own small residual actor/value head.",
            "All tasks are trained together from fresh roots. Craft, smelt, and equip are fixed public GUI scripts.",
            "The low-level policy sees RGB plus only the current STEVE subgoal, matching JARVIS-1; task identity is provided separately through the learned task head. It never sees voxels or lidar.",
            "Choose the clearest measured bottleneck. Preserve the external resource objective and environment setting.",
            "Return exactly one JSON object in one of these forms:",
            '{"action":"keep_training","reason":"..."}',
            '{"action":"revise_template","skill":"EXISTING_SKILL","reason":"...","stages":[STAGE]}' ,
            "A revision has one or two ordered STAGE objects. A stage is:",
            '{"suffix":"UNIQUE_SHORT_NAME","prompt":"STEVE SUBGOAL","timeout_steps":POSITIVE_INT,'
            '"success_condition":"goal" OR CONDITION,"shaping_budget":NUMBER,"signals":[...]}.',
            "The last stage must use success_condition=\"goal\". An intermediate CONDITION must be exactly one of:",
            '{"type":"position_y_at_most","y":NUMBER,"start_y":NUMBER}',
            '{"type":"position_y_at_least","y":NUMBER}',
            '{"type":"phase_steps_at_least","steps":POSITIVE_INT}',
            '{"type":"inventory_count_at_least","items":[STRING],"count":POSITIVE_INT}',
            "Each signals entry must be a JSON object, never a string, and exactly one of:",
            '{"type":"condition_progress","weight":NUMBER}',
            '{"type":"inventory_increase","items":[STRING],"weight":NUMBER}',
            '{"type":"depth_progress","direction":"down" OR "up","scale":POSITIVE_NUMBER,"weight":NUMBER}',
            '{"type":"movement","scale":POSITIVE_NUMBER,"weight":NUMBER}',
            "Do not change recipes, scripts, task definitions, initial inventory, horizons, seeds, or evaluation.",
            "Current templates:",
            json.dumps(templates, sort_keys=True),
            "Metrics from the latest fixed training block:",
            json.dumps(metrics, sort_keys=True),
        ]
    )


def revise_templates_once(
    templates: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    model: str,
    reasoning_effort: str,
    proxy: str,
    timeout_seconds: int,
    session_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    decision = run_codex_json(
        _prompt(templates, metrics),
        repo_root=repo_root,
        output_dir=output_dir,
        model=model,
        reasoning_effort=reasoning_effort,
        proxy=proxy,
        timeout_seconds=timeout_seconds,
        session_dir=session_dir,
    )
    if decision["action"] == "keep_training":
        return copy.deepcopy(dict(templates)), decision
    if decision["action"] != "revise_template":
        raise ValueError(f"unknown multitask Codex action: {decision['action']}")
    skill = str(decision["skill"])
    if skill not in templates:
        raise ValueError(f"Codex selected unknown skill: {skill}")
    stages = list(decision["stages"])
    if not 1 <= len(stages) <= 2 or stages[-1]["success_condition"] != "goal":
        raise ValueError("Codex skill revision must have one or two stages ending in goal")
    _validate_stages(stages)
    updated = copy.deepcopy(dict(templates))
    updated[skill] = {"stages": stages}
    return updated, decision


def _shared_prompt(shared_spec: Mapping[str, Any], metrics: Mapping[str, Any]) -> str:
    from ..benchmarks.jarvis1 import load_table2_manifest
    from ..benchmarks.jarvis1.shared_spec import PARAMETER_FIELDS, TASK_PARAMETER_FIELDS, wood_plan_parameters

    benchmark = shared_spec["benchmark"]
    tasks = load_table2_manifest(benchmark["manifest_file"], assets_dir=benchmark["assets_dir"])
    if benchmark.get("training_groups"):
        tasks = tuple(task for task in tasks if task["group"] in benchmark["training_groups"])
    wood_study = benchmark.get("fixed_public_plan") == "wood"
    definitions = [
        {key: task[key] for key in ("task_id", "task_index", "group", "target_item",
                                   "target_count", "instruction", "initial_inventory", "max_steps")}
        for task in tasks
    ]
    if wood_study:
        for definition, task in zip(definitions, tasks):
            collection, craft_tail = wood_plan_parameters(task)
            definition.update(collection)
            definition["fixed_craft_tail"] = craft_tail
    return "\n".join([
        f"Design one local revision in a {len(tasks)}-task mixed PPO run with a trainable shared STEVE-1 backbone.",
        (
            "The Wood study starts from ONE shared parameterized acquisition leaf using head 0, followed by immutable public crafting scripts."
            if wood_study else
            "The initial XOR has eleven group-level broad leaves. Heads are shared between related tasks and phases."
        ),
        "The low-level policy receives RGB and the current STEVE text subgoal, never voxels or lidar.",
        *(
            ["The fixed and evolving Wood arms use exactly the same public plan prerequisites and GUI script suffix.",
             "The public plans are permitted in this study. The fixed_craft_tail shown below is appended by the runtime and cannot be edited.",
             "Only refine the learned acquisition stage; do not add, remove or change any script, recipe, final target or task setting."]
            if wood_study else
            ["This run deliberately starts without public JARVIS workflows. Only use the task definitions below,",
             "recipes and the atomic craft/smelt/equip interfaces. Do not inspect memory.json, skill.json,",
             "public_plan/plans.py, previous runs or old task specs to recover complete prewritten plans."]
        ),
        "Recipe JSON files: " + str(Path(benchmark["assets_dir"]) / "recipes"),
        "Atomic script implementation: " + str(Path(__file__).resolve().parents[1] / "gui_skills.py"),
        'Atomic executor: {"type":"script","skill":"craft" or "smelt","arguments":{"item":"ITEM","count":NUMBER}};',
        'equip uses {"type":"script","skill":"equip","arguments":{"item":"ITEM"}}.',
        "Scripts are unchanged GUI actions, not inventory cheats, and are not PPO-trained. Recipe ingredients,",
        "crafting tables and furnaces must already be obtained. Script success conditions must include gui_closed.",
        "Provided initial items are in inventory slots 35, 34, etc., matching JARVIS; they are NOT automatically equipped.",
        "The low-level action mask cannot select inventory/hotbar items. Use an explicit equip script before assuming a provided iron axe is in hand.",
        "Return one JSON object:",
        '{"action":"keep_training","reason":"..."}',
        'or {"action":"revise_spec","target_node_id":"CURRENT_RL_LEAF","new_curriculum_id":"UNIQUE_ID",',
        '"reason":"...","new_heads":[],"replacement":{"tree":SUBTREE,"phases":[COMPLETE_PHASE,...]}}.',
        *(
            ["STRICT BINARY LOCAL SPLIT: replace one current RL leaf by a SEQAND or XOR with exactly TWO direct RL leaf children and TWO phases.",
             "No nested subtree, script child or whole-workflow rewrite. Prefer the smallest split justified by measured failures; otherwise keep_training.",
             "A SEQAND's last child must copy the parent's success_condition exactly; both XOR children must copy it exactly.",
             "Preserve the parent's timeout: child timeouts sum to it for SEQAND, or their maximum equals it for XOR.",
             "Phase names beginning fixed_ are reserved for immutable script nodes."]
            if wood_study else
            ["Replace only one existing RL leaf, but a replacement may contain any number of nested SEQAND/XOR/RL/script nodes."]
        ),
        "Keep the replacement root node_id equal to target_node_id so parent routes remain valid.",
        'Composite nodes: {"type":"seqand" or "xor","node_id":"...","name":"...","description":"...","children":[NODE,...]}.',
        'Leaves: {"type":"phase","node_id":"...","phase":"PHASE_NAME","executor":{"type":"rl"} or ATOMIC_EXECUTOR}.',
        'XOR selector: {"type":"task_field","field":"group" or another allowed field,"cases":{"FIELD_VALUE":"DIRECT_CHILD_ID",...},"default":"OPTIONAL_CHILD","reevaluate":"entry"}.',
        'Or a two-child XOR uses {"type":"minestudio_condition","condition":CONDITION,"reevaluate":"entry"}; true child first.',
        "Parameter substitution only supports these task fields: " + ", ".join(PARAMETER_FIELDS if wood_study else TASK_PARAMETER_FIELDS) + ".",
        *(["collection_item/count/items/text use the first public plan's goal key and the material corrections documented in fixed_plan_note, not its sometimes generic text field.",
           "Use {collection_items} as an entire value for the item-pattern list and {collection_count} for its integer threshold."] if wood_study else []),
        "Use {instruction} for a broad leaf, or a real stage subgoal such as 'collect {material} logs'.",
        "An entire {target_count} placeholder becomes an integer; embedded placeholders become text.",
        "Inventory conditions use actual item IDs or glob patterns (for example *_log and *_planks), not recipe tag aliases like logs or planks.",
        "Material is the item prefix (dark_oak, oak, birch, spruce, jungle, acacia, wooden, stone, iron, golden, gold, diamond); otherwise the item name.",
        "No expressions, Python, extra generated functions or mutable task parameters are supported.",
        'COMPLETE_PHASE: {"name":"UNIQUE_PHASE","description":"...","timeout_steps":POSITIVE_INT,',
        '"success_condition":CONDITION,"policy_init":{"type":"base_model"},"head_id":EXISTING_HEAD_ID,',
        '"policy_condition":{"text":"REAL TASK OR SUBGOAL","cond_scale":6.0},"action_profile":"jarvis_low_level",',
        '"reward":{"type":"phase_reward","success_reward":NUMBER,"shaping_budget":NUMBER,"signals":[SIGNAL,...]}}.',
        "For script phases omit head_id, policy_condition and action_profile. List phases in subtree depth-first leaf order.",
        "Reuse existing head IDs by default. To create an independent head, append new_heads entries",
        '{"head_id":CURRENT_HEAD_COUNT,"parent_head_id":SELECTED_LEAF_HEAD}; IDs append contiguously.',
        *(["For this Wood study new_heads has at most ONE entry; children can use only the selected parent head or that new clone."] if wood_study else []),
        "New heads copy their parent; no existing backbone/head/optimizer is reinitialized.",
        'CONDITION: {"type":"task_reward_positive"}, {"type":"always"}, {"type":"gui_closed"},',
        '{"type":"inventory_count_at_least","items":["ITEM_PATTERN"],"count":NUMBER},',
        '{"type":"mainhand_item_matches","items":["ITEM_PATTERN"]},',
        '{"type":"position_y_at_most","y":NUMBER,"start_y":NUMBER}, {"type":"position_y_at_least","y":NUMBER},',
        '{"type":"phase_steps_at_least","steps":NUMBER}, {"type":"tool_tier_at_least","tool":"pickaxe","tier":"wood" or "stone" or "iron" or "diamond"},',
        '{"type":"all" or "any","conditions":[CONDITION,...]}, {"type":"not","condition":CONDITION}.',
        'SIGNAL: {"type":"condition_progress","weight":NUMBER}, {"type":"inventory_increase","items":["PATTERN"],"weight":NUMBER},',
        '{"type":"depth_progress","direction":"down" or "up","scale":POSITIVE_NUMBER,"weight":NUMBER},',
        '{"type":"movement","scale":POSITIVE_NUMBER,"weight":NUMBER}. Do not reward oscillation.',
        "Preserve external objectives, recipes, scripts, initial inventory, task horizons, seeds and evaluation settings.",
        "Subgoals may add shaping, but true success remains external task completion. No world saves or checkpoint handoffs.",
        "Task definitions:", json.dumps(definitions, sort_keys=True),
        "Current shared spec:", json.dumps(shared_spec, sort_keys=True),
        "Current measured evidence (empty before the initial design call):", json.dumps(metrics, sort_keys=True),
    ])


def revise_shared_spec_once(
    shared_spec: Mapping[str, Any], metrics: Mapping[str, Any], *,
    repo_root: str | Path, output_dir: str | Path, model: str, reasoning_effort: str,
    proxy: str, timeout_seconds: int, session_dir: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from ..benchmarks.jarvis1.shared_spec import apply_shared_revision

    decision = run_codex_json(
        _shared_prompt(shared_spec, metrics), repo_root=repo_root, output_dir=output_dir,
        model=model, reasoning_effort=reasoning_effort, proxy=proxy,
        timeout_seconds=timeout_seconds, session_dir=session_dir,
    )
    return apply_shared_revision(shared_spec, decision)
