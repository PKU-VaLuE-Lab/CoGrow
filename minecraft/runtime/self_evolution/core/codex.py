"""Isolated Codex decision helper."""

from __future__ import annotations

import json
import os
import signal
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, Mapping

from ..components.spec_modes import resolve_spec_mode
from ..components.spec_modes.tree.routing import MIN_PHASE_ENTRY_SAMPLES


DecisionCodexRunner = Callable[..., Dict[str, Any]]


def _codex_subprocess_env(proxy: str = "") -> Dict[str, str]:
    child_env = os.environ.copy()
    proxy = str(proxy or "").strip()
    for proxy_name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        if proxy:
            child_env[proxy_name] = proxy
        else:
            child_env.pop(proxy_name, None)
    return child_env


def _decision_contract(
    trigger_phase: str,
    *,
    allow_more_evidence: bool,
    allow_continue_training: bool,
    craftax_tree_revision: bool,
    info_only_fresh_stream: bool = False,
    visual_fresh_stream: bool = False,
) -> list[str]:
    recovery_context = (
        ',"memory":"UPDATED CODEX RECOVERY CONTEXT MARKDOWN"'
        if craftax_tree_revision
        else ""
    )
    video_context = (
        ""
        if info_only_fresh_stream and not visual_fresh_stream
        else ',"video_evidence":VIDEO_EVIDENCE'
    )
    actions = []
    if allow_continue_training:
        if craftax_tree_revision and info_only_fresh_stream:
            actions.append(
                "- Keep the current tree and continue the global "
                "fresh-root training stream without selecting, resetting, or "
                "reprioritizing a phase: "
                '{"action":"keep_training",'
                '"decision_reason":"EVIDENCE-BASED REASON"'
                f'{recovery_context}{video_context}}}.'
            )
        elif craftax_tree_revision:
            actions.append(
                "- Select a tree bottleneck for one unchanged-objective "
                "training attempt, either for supported marginal learning or "
                "because no structural hypothesis is sufficiently supported: "
                '{"action":"select_bottleneck",'
                '"resume_phase":"ANY_CURRENT_PHASE",'
                '"policy_init":POLICY_INIT,'
                '"timeout_steps":POSITIVE_INTEGER,'
                '"new_curriculum_id":"NEW_UNIQUE_ID",'
                '"change_reason":"CHECKPOINT SELECTION SUMMARY",'
                '"decision_reason":"EVIDENCE-BASED REASON",'
                f'"video_evidence":VIDEO_EVIDENCE{recovery_context}}}.'
            )
        else:
            actions.append(
                "- Continue an unchanged current phase only when the supplied "
                "evidence concretely contradicts the accepted plateau or shows "
                "that more unchanged training is preferable to a spec revision: "
                '{"action":"continue_training",'
                '"resume_phase":"ANY_CURRENT_PHASE",'
                '"decision_reason":"EVIDENCE-BASED REASON",'
                f'"video_evidence":VIDEO_EVIDENCE{recovery_context}}}.'
            )
    if allow_more_evidence and not info_only_fresh_stream:
        actions.append(
            "- Request one fresh-seed diagnostic validation only after "
            "inspecting the staged evidence needed to explain the failure: "
            '{"action":"request_more_evidence",'
            '"decision_reason":"EVIDENCE-BASED REASON",'
            '"video_evidence":VIDEO_EVIDENCE}.'
        )
    revision = (
        '{"action":"revise_spec",'
        '"target_node_id":"EDITABLE_LEAF_NODE_ID",'
        '"resume_phase":"ONE_REPLACEMENT_PHASE",'
        '"decision_reason":"EVIDENCE-BASED REASON",'
        '"new_curriculum_id":"NEW_UNIQUE_ID",'
        '"change_reason":"CHANGE SUMMARY",'
        '"replacement":LOCAL_REPLACEMENT,'
        '"memory":"UPDATED CODEX RECOVERY CONTEXT MARKDOWN",'
        '"generated_functions":[...]'
        f'{video_context}}}'
        if craftax_tree_revision
        else (
            '{"action":"revise_spec",'
            '"target_node_id":"EDITABLE_LEAF_NODE_ID",'
            f'"earliest_causal_phase":'
            f'{json.dumps(trigger_phase, ensure_ascii=False)},'
            '"decision_reason":"EVIDENCE-BASED REASON",'
            '"new_spec":COMPLETE_SPEC,"generated_functions":[...]'
            f'{video_context}}}'
        )
    )
    actions.append(
        f"- Revise the spec: {revision}. "
        "Use generated_functions=[] when no generated function is referenced."
    )
    if not info_only_fresh_stream or visual_fresh_stream:
        actions.append(
            '- VIDEO_EVIDENCE is {"inspected_videos":['
            '{"path":"RELATIVE_PATH","timestamps_seconds":[NUMBER,...],'
            '"visible_observations":["VISIBLE FACT",...]}],'
            '"cross_episode_conclusion":"...",'
            '"inspection_limitations":"..."}. Include every video actually '
            "inspected, with at least three non-negative timestamps per video. Every "
            "reported timestamp and observation must come from a frame "
            "you actually opened with the view_image tool."
        )
    return [
        *(
            []
            if allow_continue_training
            else [
                "Unchanged-phase retraining is disabled for this run. Do not "
                "return keep_training, select_bottleneck, or continue_training; "
                "choose another listed action."
            ]
        ),
        "Required response schema; choose one:",
        *actions,
    ]


def _craftax_tree_revision_contract(
    reveal_diamond_position: bool,
    reveal_current_floor_diamond_presence: bool,
    info_only_fresh_stream: bool = False,
) -> list[str]:
    return [
        "Craftax tree revision contract; applies only to revise_spec:",
        (
            "- Choose target_node_id from editable_node_ids. You may replace "
            "or split any current leaf, but normal planning cannot collapse a "
            "composite subtree or roll back structure. The diagnostic trigger "
            "is evidence, not an editable-scope decision. Make one coherent "
            "leaf transaction."
        ),
        (
            "- Return LOCAL_REPLACEMENT, not a complete spec or tree. The "
            "controller preserves the selected node_id, every field outside "
            "that leaf, final_goal, benchmark, adapter, and schema; it also "
            "sets parent_version."
        ),
        (
            "- New phase names and derived "
            "PHASE_NAME + '_leaf' child ids must be unique outside the removed "
            "leaf. The replacement's maximum path timeout may not exceed "
            "the selected old leaf's timeout."
        ),
        (
            '- Single-phase LOCAL_REPLACEMENT is '
            '{"type":"phase","phases":[COMPLETE_PHASE]}.'
        ),
        (
            "- Every COMPLETE_PHASE must include policy_init. Choose a "
            "provisional POLICY_INIT for every replacement phase so the new "
            "tree has a complete deployable checkpoint bundle for root "
            "validation. resume_phase only schedules the next fresh training "
            "attempt; it does not make the other provisional initializations "
            "permanent. When a phase is selected as a later bottleneck, choose "
            "its initialization again from the then-current parent final "
            "checkpoint map."
        ),
        (
            '- seqand LOCAL_REPLACEMENT is {"type":"seqand",'
            '"name":"...","description":"...","phases":'
            '[COMPLETE_PHASE_1,COMPLETE_PHASE_2]}. The first child\'s exact '
            "terminal EnvState is the second child's initial state."
        ),
        (
            "- Do not create repeat_until. Every sequential child needs an exact "
            "completion trigger and a behaviorally distinct purpose; do not stack "
            "copies of one bounded heuristic over successive ranges."
        ),
        (
            '- xor LOCAL_REPLACEMENT is {"type":"xor","name":"...",'
            '"description":"...","selector":SELECTOR,"phases":'
            '[COMPLETE_PHASE_1,COMPLETE_PHASE_2]}. Use xor only for exhaustive, '
            "mutually exclusive, state-observable entry classes, never to hide "
            "invalid entries or an unsolvable objective."
        ),
        (
            '- An xor selector is {"type":"craftax_condition",'
            '"condition":ABSOLUTE_CONDITION}; true selects the first child. '
            "It is evaluated from the current state with initial_state equal "
            "to that same state and therefore cannot depend on state deltas."
        ),
        *(
            [
                (
                    "- The declared current-floor diamond-presence oracle is "
                    "available to XOR selectors. Route a diamond-bearing floor "
                    "to exploration/mining and a floor without diamond to "
                    "clearance/descent; do not make one policy infer global absence."
                )
            ]
            if reveal_current_floor_diamond_presence
            else []
        ),
        (
            "- Prefer a stable EnvState handoff. rollout_state may define a deterministic "
            "phase-local boundary only when current evidence supports that boundary; "
            "it resets per phase attempt and is never policy input. Do not use it in "
            "XOR selectors or encode privileged history. The final child must preserve "
            "the selected leaf's external completion semantics."
        ),
        (
            "- A revise_spec response may omit episode_memory to preserve the current "
            "setting, set it to null to remove it, or set it to exactly "
            '{"feature_size":POSITIVE_INTEGER,"initializer":'
            '{"generated_function":"INITIALIZER_ID"},"updater":'
            '{"generated_function":"UPDATER_ID"},"features":'
            '{"generated_function":"FEATURES_ID"}}. This is one run-wide, '
            "episode-local actor memory interface: reset initializes it only on a "
            "true environment reset; every environment step updates it; phase and "
            "rollout handoffs, state-pool checkpoints, and training resume preserve "
            "it. The policy receives the declared features appended to its symbolic "
            "observation. initializer sees only observation; updater sees only "
            "previous_observation, observation, action, and episode_memory; features "
            "sees only observation and episode_memory. All outputs must have fixed "
            "JAX structure, shapes, and dtypes. These functions execute once per "
            "environment before external vectorization: memory leaves have no "
            "rollout-batch dimension and features must return exactly "
            "(feature_size,). Never infer or encode information absent from the "
            "configured policy input, the complete map, or other privileged EnvState. "
            + (
                "The declared diamond hint may be used directly and need not be "
                "redundantly stored. "
                if reveal_diamond_position
                else ""
            )
            + "Design the "
            "representation from the observed failure rather than copying a "
            "SEARCH-specific encoding. Generated conditions and reward signals may "
            "read this observable history as FIELD(context['state'], "
            "'episode_memory') (and from previous_state for deltas)."
        ),
        (
            "- Preserve the selected leaf's external completion semantics. The "
            "last child of a split or a single replacement must represent the "
            "same terminal objective for every incoming route. "
            "Do not optimize a local symptom if an upstream entry distribution "
            "or decomposition is the causal defect."
        ),
        (
            "- POLICY_INIT is exactly "
            '{"type":"base_model"} or {"type":"checkpoint",'
            '"checkpoint_id":"CATALOG_ID"}. Replacement or new-phase checkpoint '
            "initialization loads model weights only and starts a fresh optimizer. "
            + (
                "Unchanged global fresh-stream training resumes every current "
                "phase's params, optimizer state, and step without selecting or "
                "reinitializing a phase. "
                if info_only_fresh_stream
                else (
                    "select_bottleneck restores params, optimizer state, and step "
                    "only when the chosen compatible same-phase checkpoint is "
                    "already the current parent final map's same-phase checkpoint; "
                    "another phase checkpoint remains weights-only. Its "
                    "attempt-local result history starts fresh. "
                )
            )
            + "Each replacement COMPLETE_PHASE stores one POLICY_INIT in its "
            "policy_init field. "
            + (
                ""
                if info_only_fresh_stream
                else (
                    "select_bottleneck returns the selected phase's POLICY_INIT "
                    "at the top level. "
                )
            )
            + "Compare the base model with behaviorally and entry-state compatible "
            "checkpoints in the current parent final map. For a split, prefer the "
            "replaced parent phase's final checkpoint unless evidence supports "
            "another current phase. No historical checkpoint is available and no "
            "sweep is performed."
        ),
        (
            "- CATALOG_ID must be a key in the supplied current parent final "
            "checkpoint catalog. Never return a checkpoint file path."
        ),
        (
            '- generated_functions is a list of exactly {"id":"UNIQUE_ID",'
            '"function":"ENTRY_POINT","source":"PURE_FUNCTION_SOURCE"} '
            "objects. Reference an item through generated_function in a generated "
            "condition, signal, rollout_state function, or episode_memory function, "
            "following "
            "the source API contract below. "
            "Use [] when no generated function is referenced; only source "
            "returned in this JSON is materialized."
        ),
        (
            '- Omit rollout_state for an instantaneous phase. Otherwise use exactly '
            '{"uses_pixels":BOOLEAN,"initializer":'
            '{"generated_function":"INITIALIZER_ID"},"updater":'
            '{"generated_function":"UPDATER_ID"}}. initializer(context) returns '
            "a fixed-shape JAX pytree whose leaves have the rollout batch as their "
            "leading dimension. updater(context) returns the same pytree structure, "
            "shapes, and dtypes. Initializer context contains observation, state, "
            "and initial_state; updater context additionally contains previous_"
            "observation, previous_state, action, info, and rollout_state. Pixel "
            "keys are present only when uses_pixels is true. A generated success "
            "condition reads context['rollout_state']; a generated reward signal "
            "may also read previous_rollout_state. Use pure JAX indexed updates, "
            "never Python mutation."
        ),
        (
            "- Never add entry_condition, when, or entry_state. Do not propose "
            "commands or hyperparameters."
        ),
        (
            "- A phase reward is the direct PPO reward: weighted signals are summed "
            "without clipping, normalization, an episode cap, or an implicit success "
            "bonus. Include {\"type\":\"success\",\"weight\":VALUE} when terminal "
            "success should be rewarded, and choose VALUE freely. Keep dense terms "
            "calibrated and avoid per-step signals that reward ordinary movement or "
            "oscillation."
        ),
    ]


def _minestudio_speed_revision_contract(adaptive_sheep: bool = False) -> list[str]:
    if adaptive_sheep:
        return [
            "Controlled-sheep adaptive tree revision contract; applies only to revise_spec:",
            "- Choose one current RL leaf from editable_node_ids. Return LOCAL_REPLACEMENT, "
            "not a complete spec; preserve the benchmark, iron-axe initial hand, "
            "and kill-a-sheep final success exactly. Each stage has its own "
            "120-step horizon; the full episode allows up to 360 steps.",
            "- Preserve the sheep-kill benchmark completion metric, but freely design "
            "the training reward: both terminal success_reward and shaping_budget/"
            "signals may change. Keep reward scale calibrated; training reward must "
            "not redefine final success or shorten any stage's 120-step horizon.",
            "- If the target has a clear visual signature, consider the stages "
            "'find target' -> 'approach target' -> 'attack target'. Give EACH "
            "stage its own short, simple STEVE-1 text instruction, such as "
            "'find a sheep', 'walk to the sheep', or 'kill a sheep'. Split only where a "
            "reliable observable stage boundary exists; evaluator-side mob "
            "coordinates are not automatically proof that the policy sees it.",
            "- On the fixed sheep spawn, an earlier mob_in_range(sheep,2.5) "
            "phase completed after one step in all 32 pilot episodes because "
            "live queries included nearby natural sheep. Do not repeat a "
            "trivial proximity split. The runtime suppresses distance shaping "
            "when root spawn estimates switch to live mob coordinates.",
            '- To shape approach to sheep, use {"type":"mob_distance_progress",'
            '"mob":"sheep","scale":NUMBER,"weight":NUMBER}. It reads '
            "per-step evaluator mob offsets and pays only new best distance "
            "progress within the shaping budget. The existing distance_progress "
            "signal reads blocks, not mobs. Explain why any proposed shaping "
            "helps kill completion rather than proximity alone.",
            '- LOCAL_REPLACEMENT is either {"type":"phase","phases":[COMPLETE_PHASE]}, '
            '{"type":"seqand","name":"...","description":"...","phases":'
            '[COMPLETE_PHASE_1,COMPLETE_PHASE_2]}, or {"type":"xor","name":"...",'
            '"description":"...","selector":SELECTOR,"phases":'
            '[COMPLETE_PHASE_1,COMPLETE_PHASE_2]}. Both child leaves are RL.',
            "- Each child of a split keeps timeout_steps=120; do not divide the "
            "old leaf's 120 steps between children. Total root path must remain "
            "within 360 steps. Each stage uses its own head_id while sharing "
            "one STEVE-1 backbone. Keep existing phase head IDs, and assign an "
            "unused ID below head_count to a new phase. A SEQAND first-child "
            "completion must be observable; "
            "the last child must preserve the original sheep-kill objective. "
            "An XOR must exhaustively route two observed entry classes.",
            "- Every COMPLETE_PHASE has policy_condition, action_profile="
            '"jarvis_release_post_sample", policy_init, an implemented MineStudio '
            "success_condition, and phase_reward. Do not use scripts or commands.",
            '- POLICY_INIT is {"type":"checkpoint","checkpoint_id":"CATALOG_ID"}. '
            "Use the selected parent's current shared STEVE checkpoint for both "
            "children; the shared policy and optimizer resume across revisions.",
            '- For numeric sheep distance, use {"type":"mob_in_range","mob":"sheep",'
            '"max_distance":NUMBER}. Initial summon coordinates are world-space '
            "estimates; live MobAction observations are player-relative offsets. "
            'It reads evaluator-side mob coordinates; '
            "the policy itself still receives only the image and STEVE text condition.",
            '- An XOR SELECTOR may be {"type":"minestudio_condition",'
            '"condition":CONDITION} (true selects the first child), or '
            '{"generated_function":"ID","reevaluate":"entry"}. '
            "A generated selector source defines function(task_name, obs, env_info, "
            "state, memory) returning {'child': CHILD_NODE_ID, 'reason': TEXT}. "
            "It may inspect obs['image'] pixels and/or env_info['mobs']; it may "
            "use only pure Python builtins and no imports. Generated functions are "
            "evaluator-side routing, not new policy inputs. Reference source using "
            "generated_functions; otherwise return [].",
            "- Do not add rollout_state, episode_memory, entry_condition, when, "
            "entry_state, or checkpoint handoffs.",
        ]
    return [
        "MineStudio fresh-root speed-mode revision contract; applies only to revise_spec:",
        (
            "- Choose one current RL leaf from editable_node_ids. Never target, "
            "replace, train, or split a script leaf. Make one coherent RL-leaf transaction."
        ),
        (
            "- Return LOCAL_REPLACEMENT, not a complete spec. It is either "
            '{"type":"phase","phases":[COMPLETE_PHASE]} or a two-phase '
            '{"type":"seqand","name":"...","description":"...","phases":'
            "[COMPLETE_PHASE_1,COMPLETE_PHASE_2]}. Every resulting leaf uses the RL executor."
        ),
        (
            "- Preserve the selected leaf's external completion objective and total "
            "timeout. Split only when two STEVE-1 language-conditioned control skills "
            "give shorter credit horizons or a reliable observable boundary."
        ),
        (
            "- Every COMPLETE_PHASE includes policy_condition, action_profile="
            '"jarvis_low_level", policy_init, an existing MineStudio condition, and '
            "a phase_reward. Native hotbar/inventory actions remain masked; GUI work "
            "belongs only to the unchanged public JARVIS scripts."
        ),
        (
            '- POLICY_INIT is exactly {"type":"checkpoint",'
            '"checkpoint_id":"CATALOG_ID"}. CATALOG_ID must come from the '
            "supplied current parent final checkpoint catalog. Reuse the selected "
            "parent leaf's current shared STEVE-1 checkpoint; speed mode resumes "
            "that shared policy and optimizer across all RL phases."
        ),
        (
            "- Do not add scripts, commands, inventory mutation, checkpoint handoffs, "
            "entry_condition, when, entry_state, repeat_until, xor, episode_memory, "
            "rollout_state, or generated functions. Return generated_functions=[]."
        ),
    ]


def _craftax_source_guidance(
    reveal_diamond_position: bool,
    nearest_offset_radius: int,
    reveal_down_ladder_position: bool = False,
) -> list[str]:
    return [
        "Craftax implementation sources:",
        (
            "- In the configured Craftax symbolic runtime, the policy receives "
            "the native local block/entity view plus inventory and player status"
            + (
                ", followed by the declared exact nearest-diamond hint "
                "(normalized relative row and column plus target-present bit). It "
                "still does not receive the complete map."
                if reveal_diamond_position
                else (
                    ", followed by fixed-radius nearest block/item/entity offsets "
                    f"declared in the effective config (radius "
                    f"{nearest_offset_radius}); these are bounded observations, "
                    "not global target coordinates."
                    if nearest_offset_radius > 0
                    else ", not the complete map or hidden target coordinates."
                )
            )
            + (
                " The policy also receives the exact current-floor down-ladder "
                "offset (normalized relative row and column plus target-present "
                "bit)."
                if reveal_down_ladder_position
                else ""
            )
            + (
                " Generated conditions may read complete EnvState for evaluation; "
                "that access does not make additional information available to the "
                "policy. Confirm the actual policy input in source if the backend "
                "changes."
            )
        ),
        (
            "- rollout_state is evaluator-side phase-local memory, not policy input, "
            "and resets at every phase attempt. By contrast, optional top-level "
            "episode_memory is derived only from actor-visible observations/actions, "
            "is appended to policy input, resets only with the true episode, and is "
            "carried through phase handoff, checkpoint pools, and resume."
        ),
        *(
            [
                (
                    "- Generated rollout-state and reward contexts expose the "
                    "actor-visible target hint under policy_context as "
                    "diamond_relative_position and diamond_target_present; "
                    "updater/reward contexts also expose "
                    "previous_policy_context. This is not permission to inspect the "
                    "complete map."
                )
            ]
            if reveal_diamond_position
            else []
        ),
        (
            "- Before creating or changing any Craftax condition, reward, or "
            "generated function, inspect these authoritative entry "
            "points under $SELF_EVOLUTION_SOURCE_ROOT: "
            "self_evolution/components/tasks/craftax_achievement.py, "
            "self_evolution/components/rl/backends/craftax/runtime.py, "
            "self_evolution/components/rl/backends/craftax/task.py, and "
            "self_evolution/components/spec_modes/tree/functions.py."
        ),
        (
            "- Treat current source as the API contract. Follow imports and "
            "callers inside $SELF_EVOLUTION_SOURCE_ROOT when needed to verify "
            "environment fields, reward crediting, validation, or runtime "
            "behavior; do not rely on remembered prompt documentation."
        ),
        (
            "- Source access is read-only. Return revisions and generated "
            "function source only through the required JSON response."
        ),
    ]


def build_prompt(
    *,
    spec: Mapping[str, Any],
    planning_trigger: Mapping[str, Any],
    validation_summary: Mapping[str, Any] | None,
    allow_continue_training: bool,
    soft_training_step_budget: int,
    reveal_diamond_position: bool = False,
    reveal_current_floor_diamond_presence: bool = False,
    reveal_down_ladder_position: bool = False,
    nearest_offset_radius: int = 0,
    allow_more_evidence: bool = False,
    prior_evidence_request: Mapping[str, Any] | None = None,
    info_only_fresh_stream: bool = False,
) -> str:
    resolved_mode = resolve_spec_mode(spec)
    trigger_phase = str(planning_trigger.get("phase") or "")
    adapter_name = str((spec.get("adapter") or {}).get("name") or "")
    craftax_task = adapter_name == "craftax_achievement_v1"
    minestudio_task = adapter_name == "dynamic_phase_v2"
    adaptive_sheep = bool(
        minestudio_task
        and dict(spec.get("benchmark") or {}).get("name") == "controlled_sheep"
        and dict(spec.get("benchmark") or {}).get("adaptive_codex_evidence")
    )
    minimum_phase_samples = 8 if minestudio_task else MIN_PHASE_ENTRY_SAMPLES
    minimum_xor_samples = 4 if minestudio_task else 32
    required_videos = list(
        (validation_summary or {}).get("required_videos") or []
    )
    available_videos = list(
        (validation_summary or {}).get("available_videos") or []
    )
    fresh_tree_revision = resolved_mode == "tree" and (
        craftax_task or (minestudio_task and info_only_fresh_stream)
    )
    lines = [
        (
            "Diagnose the RL curriculum and choose exactly one "
            "allowed action. Return exactly one JSON object and no prose."
        ),
        (
            "Current run artifacts override stale memory. Retain durable findings "
            "across rounds. Read-only inspection is allowed under "
            "$SELF_EVOLUTION_SOURCE_ROOT, $SELF_EVOLUTION_RUN_OUTPUT, evidence/, "
            "and referenced generated-function paths. Never modify source or run "
            "history or inspect unrelated experiments."
        ),
        "",
        "Decision policy:",
        (
            "- Choose the causal target from any current leaf; the trigger only "
            "explains why planning ran. Use deployed final checkpoints, supported "
            "action-required evidence, fresh-window impact, downstream consequences, "
            "and split history. Historical best is only a metric."
        ),
        (
            "- When the trigger supplies phase_candidates, compare all leaves. "
            "A missing observation has effective_success_rate 0. A leaf with fewer "
            f"than {minimum_phase_samples} entries is evidence-only "
            "(eligible=false) and cannot be "
            "selected or revised; do not reinterpret it as an upstream bottleneck."
        ),
        (
            "- Zero-step entry-satisfied success describes the handoff distribution, "
            "not learned capability. A low action-required plateau is unresolved: "
            "investigate and explain its cause before retraining, switching phases, "
            "or revising the spec."
        ),
        (
            "- Keep actor input distinct from evaluator-only state. "
            + (
                "The STEVE-1 actor receives the rendered Minecraft image and "
                "its phase text prompt. Sheep coordinates in env_info and "
                "generated visual selectors are evaluator-side only; they are "
                "not added as actor features."
                if adaptive_sheep
                else (
                "The policy observes normalized nearest-diamond row/column deltas "
                "and a target-present bit, but no other complete-map fields. Generated "
                "logic may use this declared hint, not additional privileged state as "
                "policy input."
                if reveal_diamond_position
                else (
                    "Conditions may inspect complete EnvState; rewards may use only a "
                    "disclosed, small, success-dominant phase-target potential. "
                    + (
                        "The declared current-floor diamond-presence oracle may be "
                        "used for XOR routing, but is not itself policy input. Never "
                        "expose another floor or an exact diamond coordinate."
                        if reveal_current_floor_diamond_presence
                        else (
                            "Never turn privileged state into memory, routing, policy "
                            "features, or an undeclared search oracle."
                        )
                    )
                ))
            )
            + (
                " The policy additionally observes the exact normalized relative "
                "position of the current floor's down ladder and a target-present bit."
                if reveal_down_ladder_position
                else ""
            )
        ),
        (
            "- Revise only with a concrete learnability mechanism. A new boundary "
            "needs distinct control, a shorter credit horizon, or a useful exact "
            "handoff; otherwise keep the broad stateful leaf. A causal single-phase "
            "objective or reward correction does not require a split."
        ),
        *(
            [
                (
                    "- With actor-visible diamond direction, target progress is a "
                    "valid but non-monotone signal; judge changes by control, handoff "
                    "usefulness, and downstream/root evidence."
                )
            ]
            if reveal_diamond_position and not adaptive_sheep
            else [
                (
                    "- For sheep, compare successful and failed videos, spawn geometry, "
                    "mob positions, actor actions, and fresh-start success. "
                    "A distance-based evaluator boundary is not itself an actor feature."
                    if adaptive_sheep else
                    "- For a hidden target, evaluator-only distance is not policy "
                    "progress. Use observable behavior, target sighting, survival, "
                    "handoff usefulness, and fresh-start stream outcomes."
                ),
            ]
        ),
        (
            "- A revise_spec transaction saves the current spec and full final "
            "checkpoints plus its complete fresh-start window as an immutable "
            "champion. Once the candidate has complete phase evidence and its own "
            "fresh window, "
            + (
                "equal or higher matched final success commits; only a lower rate "
                "restores the champion spec, model, optimizer, and handoffs. "
                if minestudio_task
                else "strict root-rate improvement commits; a tie or decline "
                "restores the champion spec, model, optimizer, and handoffs. "
            )
            + "Nested "
            "revisions never replace that champion."
        ),
        (
            "- Use XOR only for exhaustive observable entry classes needing different "
            f"policies. Each branch needs at least {minimum_xor_samples} recent action-required "
            + ("sampled root observations " if adaptive_sheep else "FIFO occurrences ")
            + "under the proposed selector. If branch support is insufficient "
            "or exact routing fails, the round is KEEP-only. At the operational "
            "split-depth limit, keep the leaf structurally or revise it as one phase."
        ),
        (
            "- Use the supplied split history and recovery memory. Do not repeat a "
            "rejected hypothesis without new evidence, and do not treat its model or "
            "handoff as an available resume lineage."
        ),
        *(
            [
                (
                    "- keep_training leaves the spec, timeout allocation, models, "
                    "optimizers, and global fresh-root routing unchanged. It does "
                    "not select or reset a phase."
                    if info_only_fresh_stream
                    else (
                        "- select_bottleneck keeps the objective and structure. Use "
                        "it only with a concrete unchanged-training hypothesis. The "
                        "current compatible same-phase checkpoint resumes full "
                        "TrainState; other checkpoints are weights-only."
                    )
                )
            ]
            if allow_continue_training
            else []
        ),
        *(
            [
                (
                    "- The run-wide budget is a ceiling shared by all phases, not a "
                    "reason to split. Prefer the action with higher expected matched "
                    "root gain per added environment step."
                )
            ]
            if soft_training_step_budget > 0
            else []
        ),
        (
            "- Return concise Markdown memory containing durable facts, accepted and "
            "rejected split hypotheses, the current conclusion, and unresolved "
            "questions. Do not copy facts recoverable from the current spec."
        ),
        (
            "- Reward is optimized directly, while phase success and split acceptance "
            "remain defined by the success condition and matched fresh-root score. "
            "A rollout_state-backed success boundary is a substantive decomposition "
            "change, not a reward-only edit."
        ),
        *(
            [
                (
                    "- Fresh-stream speed mode supplies no diagnostic rollout or "
                    "video. Base the decision on phase_candidates, fresh-root prefix "
                    "and action-required success, entry and transition counts, "
                    "reward/step trends, checkpoint history, and split history."
                )
            ]
            if info_only_fresh_stream and not adaptive_sheep
            else [
                *([] if info_only_fresh_stream else [
                    "- Choose initialization with the causal target. resume_phase "
                    "only schedules adaptation; timeout_steps is capped by the "
                    "remaining budget."
                ]),
                (
                    "- For each inspected video, use ffprobe, extract original "
                    "beginning, middle, and end frames with ffmpeg, and call "
                    "view_image on each. Do not transform or tile frames."
                ),
                (
                    "- Other available videos are optional. Inspect as many as "
                    "needed to distinguish entry-state classes, failure modes, and "
                    "stable phase boundaries. video_evidence.inspected_videos must "
                    "list every video actually inspected and no video that was not "
                    "opened."
                ),
            ]
        ),
        *(
            [
                (
                    "- request_more_evidence is available once. Use it only "
                    "after visually inspecting every available video and only "
                    "when the current validation still cannot support a "
                    "stable revision. It triggers fresh seeds, not more PPO."
                )
            ]
            if allow_more_evidence and not info_only_fresh_stream
            else [
                (
                    "- Supplemental fresh-seed evidence has already been "
                    "provided. Further evidence requests are unavailable."
                )
            ]
            if prior_evidence_request
            else []
        ),
        *(
            []
            if info_only_fresh_stream and not adaptive_sheep
            else [
                (
                    "- If a clip has fewer than three distinct frames, call "
                    "view_image on every distinct available frame, reuse available "
                    "timestamps in the report, and explain the limitation. "
                    "timestamps_seconds must be the frames actually opened with "
                    "view_image, and visible_observations must contain only facts "
                    "seen in those images, never metadata inference."
                )
            ]
        ),
        "",
        *_decision_contract(
            trigger_phase,
            allow_more_evidence=allow_more_evidence,
            allow_continue_training=allow_continue_training,
            craftax_tree_revision=fresh_tree_revision,
            info_only_fresh_stream=info_only_fresh_stream,
            visual_fresh_stream=adaptive_sheep,
        ),
    ]
    if resolved_mode == "tree":
        if craftax_task:
            lines.extend(
                [
                    "",
                    *_craftax_tree_revision_contract(
                        reveal_diamond_position,
                        reveal_current_floor_diamond_presence,
                        info_only_fresh_stream,
                    ),
                ]
            )
        elif fresh_tree_revision:
            lines.extend(["", *_minestudio_speed_revision_contract(adaptive_sheep)])
        else:
            lines.extend(
                [
                    "- target_node_id must be a current leaf. Preserve the tree outside "
                    "that leaf; entry comes "
                    "only from its parent route.",
                    "- The replacement subtree may contain any number of phase, seqand, "
                    "and xor nodes, but its maximum path timeout may not exceed the "
                    "replaced leaf timeout and it must preserve that leaf's external "
                    "completion objective.",
                    "- Never add entry_condition, when, or entry_state.",
                ]
            )
    else:
        lines.extend(
            [
                "- Keep spec_mode=\"chain\". phases is the execution order; a child receives the exact terminal environment state produced by its predecessor.",
                "- A seqand split must preserve the parent terminal objective and timeout budget.",
            ]
        )
    if (
        isinstance(spec.get("benchmark"), Mapping)
        and not fresh_tree_revision
    ):
        lines.append("- Preserve benchmark exactly.")
    if not fresh_tree_revision:
        lines.append(
            "- Preserve the spec outside the selected phase; every RL phase uses "
            'policy_init={"type":"base_model"}. Do not propose commands or '
            "hyperparameters."
        )
        if minestudio_task:
            lines.extend(
                [
                    "- This run uses the modified MineStudio JARVIS-1 Iron-2 setting. "
                    "Never replace the benchmark, mutate inventory after reset, use "
                    "commands for task progress, or switch to a native environment.",
                    "- RL leaves handle embodied exploration, navigation, block mining, "
                    "and resource collection. GUI-only leaves may use exactly one atomic "
                    'executor: {"type":"script","skill":"equip","arguments":{"item":"ITEM"}}, '
                    '{"type":"script","skill":"craft","arguments":{"item":"planks|crafting_table|stick|wooden_pickaxe|furnace|stone_pickaxe|iron_pickaxe|bucket","count":INTEGER}}, '
                    'or {"type":"script","skill":"smelt","arguments":{"item":"iron_ingot","count":3}}.',
                    "- Available MineStudio-specific conditions are gui_closed and "
                    "mainhand_item_matches. A task_name selector with equals=iron_pickaxe "
                    "routes the first XOR child to iron_pickaxe and the second to bucket. "
                    "These are atomic GUI tools, not task-level macros; Codex must choose "
                    "their sequence and resource preconditions.",
                ]
            )
    if fresh_tree_revision:
        lines.extend(
            [
                "",
                "Investigation:",
                (
                    "- Start at $SELF_EVOLUTION_RUN_OUTPUT/loop_state.json. Follow "
                    "its current_spec_path, policy_init_checkpoint_map, active or "
                    "latest round training_manifest and validation evidence, and "
                    "planner/memory.md. The active round's root, training, or planning "
                    "bottleneck is only the trigger. "
                    + (
                        "Use the staged numeric evidence; no diagnostic video is "
                        "collected in fresh-stream speed mode. "
                        if info_only_fresh_stream and not adaptive_sheep
                        else "Inspect staged videos under evidence/. "
                    )
                    + "Trace relevant implementations under "
                    "$SELF_EVOLUTION_SOURCE_ROOT."
                ),
                (
                    "- During causal diagnosis, pay particular attention to successful "
                    "versus failed entries, inventory and other prerequisites, upstream "
                    "distribution, local objective/reward/credit/control, phase "
                    "boundaries, downstream root impact, and prior attempts. These are "
                    "prompts for investigation, not an exhaustive checklist. Cite the "
                    "artifacts that support the decision."
                ),
                (
                    "- Before changing conditions, rewards, policy prompts, or routing, "
                    "inspect the current spec and their owning validators and runtime "
                    "implementations. Do not invent fields or semantics."
                ),
            ]
        )
    elif craftax_task:
        lines.extend(
            [
                "",
                *_craftax_source_guidance(
                    reveal_diamond_position,
                    nearest_offset_radius,
                    reveal_down_ladder_position,
                ),
            ]
        )
    elif not minestudio_task:
        lines.append(
            "- Use only condition and reward constructs already present in the current spec."
        )
    if not fresh_tree_revision:
        lines.extend(
            [
                "",
                "Current spec:",
                json.dumps(
                    spec,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
                "",
                "Planning trigger (not the selected target):",
                json.dumps(
                    dict(planning_trigger),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
                "",
                "Round-end root and phase diagnostic evidence:",
                json.dumps(
                    dict(validation_summary or {}),
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
            ]
        )
    if prior_evidence_request and not fresh_tree_revision:
        prior_video_evidence = dict(
            prior_evidence_request.get("video_evidence") or {}
        )
        lines.extend(
            [
                "",
                "Prior evidence request from the first validation:",
                json.dumps(
                    {
                        "decision_reason": prior_evidence_request.get(
                            "decision_reason"
                        ),
                        "cross_episode_conclusion": prior_video_evidence.get(
                            "cross_episode_conclusion"
                        ),
                        "inspection_limitations": prior_video_evidence.get(
                            "inspection_limitations"
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
            ]
        )
    if adaptive_sheep:
        lines.extend([
            "",
            "Controlled-sheep fresh-stream evidence:",
            "- Read evidence/episode_samples.json for recent success/failure cases, "
            "including initial and final mob positions, player pose, equipment, "
            "and the mob_coordinate_frame field (initial world-space summon "
            "estimate versus live player-relative offsets), "
            "and raw root-observation PNG paths. The complete 128-episode wave JSON "
            "files are under the current training directory. Video samples are "
            "from those same PPO rollout episodes, not separate evaluation seeds.",
            "- Required videos: " + json.dumps([
                {"path": row["path"], "success": row["success"],
                 "root_observation_path": row.get("root_observation_path", "")}
                for row in required_videos
            ], ensure_ascii=False),
            "- Additional available videos: " + json.dumps([
                row["path"] for row in available_videos
            ], ensure_ascii=False),
        ])
    if (not info_only_fresh_stream or adaptive_sheep) and not required_videos and not available_videos:
        lines.append(
            "\nNo diagnostic video is available. State this limitation and do not claim visual inspection."
        )
    return "\n".join(lines)


def stage_validation_evidence(
    validation_summary: Mapping[str, Any] | None,
    output_dir: str | Path,
) -> Dict[str, Any] | None:
    """Copy validation videos into the only artifact directory Codex can read."""

    evidence_dir = Path(output_dir) / "evidence"
    if evidence_dir.exists():
        shutil.rmtree(evidence_dir)
    if validation_summary is None:
        return None
    staged = {
        key: validation_summary[key]
        for key in (
            "seeds",
            "diagnostic_phase",
            "overall",
            "failure_counts",
            "phase_attempts",
            "phase_attempt_successes",
            "phase_attempt_failures",
            "timestep_cost",
            "phase_success_rates",
            "phase_summary",
            "xor_route_summary",
            "repeat_summary",
            "start_repeat_iteration_summary",
            "fresh_evaluation",
            "fresh_split_evaluation",
        )
        if key in validation_summary
    }
    video_dir = evidence_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    episodes = []
    for index, row in enumerate(validation_summary.get("video_episodes") or []):
        source = Path(str(row["path"])).resolve()
        target = video_dir / f"episode_{index:03d}_{int(row['episode_index']):06d}.mp4"
        shutil.copy2(source, target)
        staged_row = {**dict(row), "path": str(Path("evidence") / "videos" / target.name)}
        root_image = str(row.get("root_observation_path") or "")
        if root_image:
            image_target = evidence_dir / "images" / f"episode_{index:03d}_{int(row['episode_index']):06d}.png"
            image_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root_image, image_target)
            staged_row["root_observation_path"] = str(Path("evidence") / "images" / image_target.name)
        episodes.append(staged_row)
    if episodes:
        (evidence_dir / "episode_samples.json").write_text(
            json.dumps(episodes, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        staged["episode_samples_path"] = "evidence/episode_samples.json"
    successes = sorted(
        (row for row in episodes if row["success"]),
        key=lambda row: (
            sum(int(value) for value in row["phase_steps"].values()),
            int(row["episode_index"]),
        ),
    )
    failures = sorted(
        (row for row in episodes if not row["success"]),
        key=lambda row: (
            sum(int(value) for value in row["phase_steps"].values()),
            int(row["episode_index"]),
        ),
    )
    required = successes[:1]
    required_failure_count = min(3, len(failures))
    if required_failure_count == 1:
        required.extend(failures[:1])
    elif required_failure_count > 1:
        required.extend(
            failures[
                round(
                    index
                    * (len(failures) - 1)
                    / (required_failure_count - 1)
                )
            ]
            for index in range(required_failure_count)
        )
    required_paths = {str(row["path"]) for row in required}
    staged["required_videos"] = required
    staged["available_videos"] = [
        row for row in episodes if str(row["path"]) not in required_paths
    ]
    return staged


def _thread_id_from_events(path: Path) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event.get("type") == "thread.started":
            return str(event["thread_id"])
    return ""


def _run_codex_once(
    prompt: str,
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    model: str,
    reasoning_effort: str,
    proxy: str,
    timeout_seconds: int,
    session_dir: str | Path | None = None,
) -> str:
    output_dir = Path(output_dir)
    source_root = Path(repo_root).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = output_dir / "evidence"
    evidence_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = output_dir / "codex_stdout.log"
    stderr_path = output_dir / "codex_stderr.log"
    events_path = output_dir / "codex_events.jsonl"
    model = str(model).strip()
    reasoning_effort = str(reasoning_effort).strip()
    codex_binary = Path(shutil.which("codex")).resolve()
    code_mode_host = codex_binary.with_name("codex-code-mode-host")
    auth_path = Path.home() / ".codex" / "auth.json"
    binary_fd = os.open(codex_binary, os.O_RDONLY)
    code_mode_host_fd = os.open(code_mode_host, os.O_RDONLY)
    auth_fd = os.open(auth_path, os.O_RDONLY)
    persistent = session_dir is not None
    session_fd = -1
    result_fd = -1
    run_output_dir = Path()
    session_id = ""
    session_path = Path()
    last_message_path = Path()
    if persistent:
        session_dir = Path(session_dir)
        run_output_dir = session_dir.parent.resolve()
        session_home = session_dir / "home"
        session_home.mkdir(parents=True, exist_ok=True)
        session_path = session_dir / "session.json"
        if session_path.is_file():
            session_id = str(
                json.loads(session_path.read_text(encoding="utf-8"))[
                    "thread_id"
                ]
            )
        elif events_path.is_file():
            session_id = _thread_id_from_events(events_path)
            if session_id:
                session_path.write_text(
                    json.dumps({"thread_id": session_id}, indent=2) + "\n",
                    encoding="utf-8",
                )
        result_dir = output_dir / "codex_result"
        result_dir.mkdir(parents=True, exist_ok=True)
        last_message_path = result_dir / "last_message.txt"
        if last_message_path.is_file():
            last_message_path.unlink()
        session_fd = os.open(session_home, os.O_RDONLY | os.O_DIRECTORY)
        result_fd = os.open(result_dir, os.O_RDONLY | os.O_DIRECTORY)
    isolated_workspace = "/tmp/codex-workspace"
    isolated_home = "/tmp/codex-home"
    command = [
        "bwrap",
        "--ro-bind",
        "/",
        "/",
        "--proc",
        "/proc",
        "--dev-bind",
        "/dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--dir",
        isolated_workspace,
        "--ro-bind",
        str(evidence_dir),
        f"{isolated_workspace}/evidence",
        "--dir",
        isolated_home,
        "--dir",
        f"{isolated_home}/.codex",
        *(
            [
                "--bind-fd",
                str(session_fd),
                f"{isolated_home}/.codex",
                "--dir",
                f"{isolated_workspace}/codex_output",
                "--bind-fd",
                str(result_fd),
                f"{isolated_workspace}/codex_output",
            ]
            if persistent
            else []
        ),
        "--ro-bind-fd",
        str(binary_fd),
        f"{isolated_home}/codex",
        "--ro-bind-fd",
        str(code_mode_host_fd),
        f"{isolated_home}/codex-code-mode-host",
        "--ro-bind-fd",
        str(auth_fd),
        f"{isolated_home}/.codex/auth.json",
        *(
            [
                "--setenv",
                "SELF_EVOLUTION_SOURCE_ROOT",
                str(source_root),
                "--setenv",
                "SELF_EVOLUTION_RUN_OUTPUT",
                str(run_output_dir),
            ]
            if persistent
            else [
                "--tmpfs",
                str(source_root),
                "--tmpfs",
                str(output_dir.parent.parent.resolve()),
            ]
        ),
        "--setenv",
        "HOME",
        isolated_home,
        "--setenv",
        "CODEX_HOME",
        f"{isolated_home}/.codex",
        "--chdir",
        isolated_workspace,
        f"{isolated_home}/codex",
        "exec",
        *( ["resume"] if session_id else [] ),
        "--model",
        model,
        "--config",
        f"model_reasoning_effort={json.dumps(reasoning_effort)}",
        # Fresh decision homes must not re-download account plugins on every call.
        # These decisions use local evidence, not connected apps or plugin tools.
        "--config",
        "features.plugins=false",
        "--config",
        "features.remote_plugin=false",
        "--config",
        "features.apps=false",
        *(
            [
                "--sandbox",
                "danger-full-access",
                "--cd",
                isolated_workspace,
            ]
            if not session_id
            else [
                "--dangerously-bypass-approvals-and-sandbox",
            ]
        ),
        "--skip-git-repo-check",
        "--ignore-user-config",
        "--ignore-rules",
        *(
            [
                "--json",
                "--output-last-message",
                f"{isolated_workspace}/codex_output/last_message.txt",
                *([session_id] if session_id else []),
            ]
            if persistent
            else ["--ephemeral"]
        ),
        "-",
    ]
    child_env = _codex_subprocess_env(proxy)
    started = time.monotonic()
    print(
        f"[self-evolution] codex_start output_dir={output_dir} "
        f"model={model} reasoning_effort={reasoning_effort} "
        f"session={session_id or ('new' if persistent else 'ephemeral')}",
        flush=True,
    )
    try:
        process_stdout_path = events_path if persistent else stdout_path
        with process_stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=stdout,
                stderr=stderr,
                text=True,
                start_new_session=True,
                env=child_env,
                pass_fds=tuple(
                    fd
                    for fd in (
                        binary_fd,
                        code_mode_host_fd,
                        auth_fd,
                        session_fd,
                        result_fd,
                    )
                    if fd >= 0
                ),
            )
            try:
                process.communicate(input=prompt, timeout=int(timeout_seconds))
            except subprocess.TimeoutExpired:
                # bwrap can exit while its Codex child survives as an orphan.
                # The new session lets us terminate the whole invocation.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.communicate()
                raise
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, command)
    finally:
        os.close(binary_fd)
        os.close(code_mode_host_fd)
        os.close(auth_fd)
        if session_fd >= 0:
            os.close(session_fd)
        if result_fd >= 0:
            os.close(result_fd)
        if persistent and not session_id:
            session_id = _thread_id_from_events(events_path)
            if session_id:
                session_path.write_text(
                    json.dumps({"thread_id": session_id}, indent=2) + "\n",
                    encoding="utf-8",
                )
    if persistent:
        if not session_id:
            raise ValueError("Codex did not report a persistent thread ID")
        stdout_path.write_text(
            last_message_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    elapsed = int(time.monotonic() - started)
    print(f"[self-evolution] codex_finished elapsed_seconds={elapsed}", flush=True)
    return stdout_path.read_text(encoding="utf-8")


def run_codex_json(
    prompt: str,
    *,
    repo_root: str | Path,
    output_dir: str | Path,
    model: str,
    reasoning_effort: str,
    proxy: str,
    timeout_seconds: int,
    session_dir: str | Path | None = None,
) -> Dict[str, Any]:
    return json.loads(_run_codex_once(
        prompt,
        repo_root=repo_root,
        output_dir=output_dir,
        model=model,
        reasoning_effort=reasoning_effort,
        proxy=proxy,
        timeout_seconds=timeout_seconds,
        session_dir=session_dir,
    ).strip())
