"""Additive rollout summaries for the planner, never policy inputs."""

from typing import Any

from craftax.craftax.constants import Action
import jax
import jax.numpy as jnp
import numpy as np


ACTION_NAMES = tuple(action.name for action in Action)
REWARD_NAMES = ("total", "phase", "native_applied", "extra", "native_raw")
COUNT_NAMES = (
    "frames", "precompleted", "environment_done", "target_success", "deaths",
    "alive_handoffs", "sleeping", "resting", "hostile_kills",
)
PLAYER_FIELDS = (
    "player_level", "player_health", "player_food", "player_drink",
    "player_energy", "player_mana", "player_xp", "player_dexterity",
    "player_strength", "player_intelligence",
)
INVENTORY_FIELDS = (
    "wood", "stone", "coal", "iron", "diamond", "sapling", "pickaxe",
    "sword", "bow", "arrows", "torches", "ruby", "sapphire", "books",
)
STATE_NAMES = (
    *PLAYER_FIELDS, "current_level_kills",
    *(f"inventory.{name}" for name in INVENTORY_FIELDS),
    *(f"inventory.armour[{index}]" for index in range(4)),
    *(f"inventory.potions[{index}]" for index in range(6)),
)
NO_EFFECT_ACTION_MASK = tuple(
    action not in (Action.NOOP, Action.SLEEP, Action.REST) for action in Action
)
FIELD_DESCRIPTIONS = {
    "counts": "Per-source-leaf counts, columns COUNT_NAMES; frames includes precompleted steps.",
    "reward_sums": "Per-leaf sums, columns REWARD_NAMES; phase includes its health/dense terms; extra=total-phase-native_applied.",
    "state_sums": "Action-before state sums, columns STATE_NAMES; divide by frames for means.",
    "state_zero_counts": "Action-before exact-zero counts, columns STATE_NAMES.",
    "state_positive_deltas": "Positive pre/post state differences summed; STATE_NAMES. These are not causal action effects and floor changes can change current_level_kills.",
    "state_negative_deltas": "Magnitudes of negative pre/post state differences summed; STATE_NAMES.",
    "handoff_state_sums": "Post-step state sums at nonterminal live forward handoffs, grouped by source leaf; divide by alive_handoffs.",
    "death_state_sums": "Post-step state sums when health crosses from positive to nonpositive; divide by deaths.",
    "floor_counts": "Action-before floor counts; column is absolute floor index.",
    "action_counts": "Sampled action counts, columns ACTION_NAMES; sleep/rest may override sampled actions in the environment.",
    "awake_action_counts": "Action counts excluding sleeping/resting/precompleted steps, columns ACTION_NAMES. Summaries retain every action name, including zeros. Divide by sampled_awake_attempts for awake action frequency; that total includes awake NOOP/SLEEP/REST attempts, whereas the no-effect proxy denominator uses only NO_EFFECT_ACTION_MASK.",
    "no_effect_action_counts": "Awake non-precompleted attempts with no displacement (movement) or no tracked outcome-state change (other actions); NOOP/SLEEP/REST excluded. A conservative proxy, not proof of invalidity: autonomous changes can hide ineffective interactions. Compared outcomes: player position/floor/vitals/attributes/inventory, sleep/rest, achievements, kills, chest counts, spells/enchantments, current-floor blocks/items/mob health/masks and active player-projectile positions. Excludes clocks/RNG/direction, fractional metabolism, ordinary mob movement, inactive projectile positions and cooldowns.",
}


def state_values(state: Any) -> Any:
    indices = jnp.arange(state.player_level.shape[0])
    scalars = [getattr(state, name) for name in PLAYER_FIELDS]
    scalars.append(state.monsters_killed[indices, state.player_level])
    scalars.extend(getattr(state.inventory, name) for name in INVENTORY_FIELDS)
    return jnp.concatenate((
        jnp.stack(scalars, axis=-1), state.inventory.armour,
        state.inventory.potions,
    ), axis=-1).astype(jnp.float32)


def empty_diagnostics(skill_count: int, num_levels: int) -> dict[str, Any]:
    shapes = {
        "counts": (len(COUNT_NAMES), jnp.int32),
        "reward_sums": (len(REWARD_NAMES), jnp.float32),
        "state_sums": (len(STATE_NAMES), jnp.float32),
        "state_zero_counts": (len(STATE_NAMES), jnp.int32),
        "state_positive_deltas": (len(STATE_NAMES), jnp.float32),
        "state_negative_deltas": (len(STATE_NAMES), jnp.float32),
        "handoff_state_sums": (len(STATE_NAMES), jnp.float32),
        "death_state_sums": (len(STATE_NAMES), jnp.float32),
        "floor_counts": (num_levels, jnp.int32),
        "action_counts": (len(ACTION_NAMES), jnp.int32),
        "awake_action_counts": (len(ACTION_NAMES), jnp.int32),
        "no_effect_action_counts": (len(ACTION_NAMES), jnp.int32),
    }
    return {name: jnp.zeros((skill_count, width), dtype=dtype)
            for name, (width, dtype) in shapes.items()}


def summarize_step(
    previous: Any, state: Any, skill_ids: Any, stepped_skill_ids: Any,
    action: Any, reward: Any, phase_reward: Any, native_reward: Any,
    native_applied: Any, environment_done: Any, success: Any,
    precompleted: Any, target_end: Any, skill_count: int,
) -> dict[str, Any]:
    """Reduce one real environment step before any episode/frontier reset."""
    before = state_values(previous)
    after = state_values(state)
    delta = after - before
    awake = ~(previous.is_sleeping | previous.is_resting | precompleted)
    deaths = (previous.player_health > 0) & (state.player_health <= 0)
    handoffs = (
        (stepped_skill_ids > skill_ids) & (stepped_skill_ids <= target_end)
        & ~(environment_done | success | precompleted) & (state.player_health > 0)
    )
    counts = jnp.stack((
        jnp.ones_like(skill_ids), precompleted, environment_done, success,
        deaths, handoffs, previous.is_sleeping, previous.is_resting,
        jnp.maximum(state.monsters_killed - previous.monsters_killed, 0).sum(axis=-1),
    ), axis=-1).astype(jnp.int32)
    rewards = jnp.stack((
        reward, phase_reward, native_applied,
        reward - phase_reward - native_applied, native_reward,
    ), axis=-1)

    def unchanged(left: Any, right: Any) -> Any:
        return jnp.all(left == right, axis=tuple(range(1, left.ndim)))

    same_outcome = unchanged(before, after)
    for field in (
        "player_position", "is_sleeping", "is_resting", "learned_spells",
        "sword_enchantment", "bow_enchantment", "armour_enchantments",
        "achievements", "monsters_killed", "chests_opened",
    ):
        same_outcome &= unchanged(getattr(previous, field), getattr(state, field))
    indices = jnp.arange(skill_ids.shape[0])
    level = previous.player_level
    for field in ("map", "item_map"):
        same_outcome &= unchanged(
            getattr(previous, field)[indices, level], getattr(state, field)[indices, level])
    for field in ("melee_mobs", "passive_mobs", "ranged_mobs", "player_projectiles"):
        old_mobs, new_mobs = getattr(previous, field), getattr(state, field)
        for attribute in ("health", "mask"):
            same_outcome &= unchanged(
                getattr(old_mobs, attribute)[indices, level],
                getattr(new_mobs, attribute)[indices, level])
    # Craftax moves the stored positions of inactive projectile slots too.
    # Those bookkeeping changes must not mask an otherwise unchanged outcome.
    active_projectiles = (previous.player_projectiles.mask[indices, level]
                          | state.player_projectiles.mask[indices, level])
    same_projectile_positions = jnp.all(
        previous.player_projectiles.position[indices, level]
        == state.player_projectiles.position[indices, level], axis=-1)
    same_outcome &= jnp.all(~active_projectiles | same_projectile_positions, axis=-1)
    moved = ((previous.player_level != state.player_level)
             | jnp.any(previous.player_position != state.player_position, axis=-1))
    movement = (action >= Action.LEFT.value) & (action <= Action.DOWN.value)
    no_effect = (
        awake & jnp.asarray(NO_EFFECT_ACTION_MASK)[action]
        & jnp.where(movement, ~moved, same_outcome)
    )
    actions = jax.nn.one_hot(action, len(ACTION_NAMES), dtype=jnp.int32)
    values = {
        "counts": counts,
        "reward_sums": rewards,
        "state_sums": before,
        "state_zero_counts": (before == 0).astype(jnp.int32),
        "state_positive_deltas": jnp.maximum(delta, 0),
        "state_negative_deltas": jnp.maximum(-delta, 0),
        "handoff_state_sums": jnp.where(handoffs[:, None], after, 0.0),
        "death_state_sums": jnp.where(deaths[:, None], after, 0.0),
        "floor_counts": jax.nn.one_hot(
            previous.player_level, previous.map.shape[1], dtype=jnp.int32),
        "action_counts": actions,
        "awake_action_counts": actions * awake[:, None],
        "no_effect_action_counts": actions * no_effect[:, None],
    }
    return {name: jax.ops.segment_sum(value, skill_ids, num_segments=skill_count)
            for name, value in values.items()}


def summarize_diagnostics(window: dict[str, Any], phase_names: list[str]) -> list[dict[str, Any]]:
    """Compact JSON-ready view of an additive, same-tree review window."""
    rows = []
    for index, name in enumerate(phase_names):
        counts = dict(zip(COUNT_NAMES, map(int, window["counts"][index])))
        frames = counts["frames"]
        row = {"phase": name, "frames": frames}
        if not frames:
            rows.append(row)
            continue
        means = window["state_sums"][index] / frames
        zeros = window["state_zero_counts"][index] / frames
        gains = window["state_positive_deltas"][index]
        losses = window["state_negative_deltas"][index]
        row.update(
            events={key: value for key, value in counts.items() if key != "frames"},
            mean_rewards=dict(zip(REWARD_NAMES, map(float, window["reward_sums"][index] / frames))),
            state_means={key: float(means[column]) for column, key in enumerate(STATE_NAMES)
                         if not key.startswith("inventory.")},
            zero_fractions={key: float(zeros[STATE_NAMES.index(key)]) for key in
                            ("player_health", "player_food", "player_drink", "player_energy")},
            inventory={key.removeprefix("inventory."): {
                "mean": float(means[column]), "zero_fraction": float(zeros[column]),
                "gained": float(gains[column]), "spent": float(losses[column]),
            } for column, key in enumerate(STATE_NAMES) if key.startswith("inventory.")
                and (means[column] != 0 or gains[column] != 0 or losses[column] != 0)},
            state_gains={key: float(gains[column]) for column, key in enumerate(STATE_NAMES)
                         if not key.startswith("inventory.") and gains[column] != 0},
            state_losses={key: float(losses[column]) for column, key in enumerate(STATE_NAMES)
                          if not key.startswith("inventory.") and losses[column] != 0},
            floor_counts={str(level): int(count) for level, count in enumerate(window["floor_counts"][index]) if count},
        )
        for field, denominator in (("handoff_state_sums", counts["alive_handoffs"]),
                                   ("death_state_sums", counts["deaths"])):
            if denominator:
                event_means = window[field][index] / denominator
                row[field.replace("_sums", "_means")] = {
                    key: float(value) for key, value in zip(STATE_NAMES, event_means)
                    if not key.startswith("inventory.") or value != 0
                }
        actions = window["action_counts"][index]
        awake = window["awake_action_counts"][index]
        no_effect = window["no_effect_action_counts"][index]
        row["sampled_awake_attempts"] = int(awake.sum())
        row["awake_action_counts"] = dict(zip(ACTION_NAMES, map(int, awake)))
        top = [int(action) for action in np.argsort(-actions, kind="stable")[:10] if actions[action]]
        row["top_actions"] = [{
            "action": ACTION_NAMES[action], "count": int(actions[action]),
            "awake_count": int(awake[action]),
            "no_effect_count": int(no_effect[action]),
            "no_effect_fraction": (float(no_effect[action] / awake[action])
                                   if awake[action] and NO_EFFECT_ACTION_MASK[action] else None),
        } for action in top]
        row["top_action_coverage"] = float(actions[top].sum() / frames)
        eligible = int(awake[np.asarray(NO_EFFECT_ACTION_MASK)].sum())
        row["no_effect_proxy"] = {
            "count": int(no_effect.sum()), "eligible_awake_attempts": eligible,
            "fraction": float(no_effect.sum() / eligible) if eligible else None,
        }
        rows.append(row)
    return rows


def summarize_evaluation_endpoints(run: Any, phase_names: list[str]) -> dict[str, Any]:
    """Describe development episode endpoints without inferring failure causes.

    Entry-satisfied samples are reported separately, matching conditional
    evaluation's exclusion of episodes that require no action. Endpoint states
    are frozen at each episode's success/termination, not at the batch end.
    """
    evaluation, values, active = jax.device_get(run)
    values = np.asarray(values)
    success = np.asarray(evaluation.success, dtype=bool)
    required = ~np.asarray(evaluation.entry_satisfied, dtype=bool)
    active = np.asarray(active, dtype=bool)
    steps = np.asarray(evaluation.steps)
    phases = np.asarray(evaluation.phase_ids)
    failure = required & ~success
    health = values[:, STATE_NAMES.index("player_health")]

    def group(mask):
        count = int(mask.sum())
        row = dict(episodes=count)
        if not count:
            return row
        means = values[mask].mean(axis=0)
        row.update(
            steps_mean=float(steps[mask].mean()),
            steps_quantiles=dict(zip(("p10", "median", "p90"),
                                     map(float, np.percentile(steps[mask], (10, 50, 90))))),
            terminal_state_means={name: float(value) for name, value in zip(STATE_NAMES, means)
                                  if not name.startswith("inventory.") or value != 0},
            terminal_zero_fractions={name: float((values[mask, STATE_NAMES.index(name)] == 0).mean())
                                     for name in ("player_food", "player_drink", "player_energy")},
        )
        return row

    by_phase = []
    for phase_id in np.unique(phases[failure]):
        row = group(failure & (phases == phase_id))
        row.update(phase_id=int(phase_id),
                   phase=(phase_names[int(phase_id)] if 0 <= phase_id < len(phase_names)
                          else "tree_exit_without_final_goal"))
        by_phase.append(row)
    return dict(
        episodes=len(success), action_required_episodes=int(required.sum()),
        entry_satisfied_episodes=int((~required).sum()),
        success_after_action=group(required & success), failure=group(failure),
        failure_endings=dict(
            nonpositive_health=int((failure & (health <= 0)).sum()),
            environment_ended_alive=int((failure & (health > 0) & ~active).sum()),
            evaluation_limit_alive=int((failure & (health > 0) & active).sum()),
        ),
        failure_by_phase=by_phase,
        interpretation="Development endpoints only, not causal failure diagnoses. Zero food/drink/energy at termination does not identify the cause of death. Entry-satisfied episodes are excluded from outcome groups. Evaluation-limit episodes are still active when the evaluator stops; environment-ended-alive episodes may include the environment's own time limit. Repeated development worlds are not independent trials.",
    )
