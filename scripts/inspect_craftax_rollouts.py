"""Inspect stochastic fresh-root development rollouts, without changing task success."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from craftax.craftax.constants import Action, BlockType
from craftax.craftax.util.game_logic_utils import is_near_block
from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from beat.craftax.model import PhaseActorCritic
from beat.craftax.train import down_ladder_facts, make_observer, melee_damage, tree_select
from beat.craftax.tree import compile_tree_runtime, make_initial_curriculum

IRON_INVENTORY_FIELDS = ("wood", "stone", "coal", "iron", "pickaxe", "sword")


def iron_crafting_facts(states):
    inventory = jnp.stack([getattr(states.inventory, field)
                           for field in IRON_INVENTORY_FIELDS], axis=-1)
    table = jax.vmap(lambda state: is_near_block(state, BlockType.CRAFTING_TABLE.value))(states)
    furnace = jax.vmap(lambda state: is_near_block(state, BlockType.FURNACE.value))(states)
    ingredients = (inventory[:, :4] >= 1).all(axis=-1)
    return inventory, table, furnace, ingredients


def make_inspector(environment, environment_params, network, observe, runtime, target, max_steps,
                   track_repeated_actions=False, track_floor1_clear=False,
                   track_iron_sword_crafting=False, no_rest_after_floor1_clear=False):
    step_batch = jax.vmap(environment.step, in_axes=(0, 0, 0, None))
    observe_batch = jax.vmap(observe)
    damage_batch = jax.vmap(melee_damage)
    phase_count = len(runtime.skills)
    craft_actions = jnp.asarray([action.name.startswith("MAKE_") for action in Action])
    rest_actions = ((jnp.arange(network.action_dim) == Action.SLEEP.value)
                    | (jnp.arange(network.action_dim) == Action.REST.value))
    if track_iron_sword_crafting:
        iron_phase = [skill["name"] for skill in runtime.skills].index("make_iron_sword")
        iron_actions = jnp.asarray([Action.MAKE_IRON_PICKAXE.value, Action.MAKE_IRON_SWORD.value])

    @jax.jit
    def inspect(parameters, states, rng):
        phase_ids = runtime.advance(states, runtime.root_skill(states), target.end)
        success = runtime.goal_complete(states)
        zeros = jnp.zeros(success.shape, dtype=jnp.int32)
        stats = {
            "success": success,
            "steps": zeros,
            "max_floor": states.player_level,
            "floor1_max_kills": states.monsters_killed[:, 1],
            "obtained_stone_sword": states.inventory.sword >= 2,
            "entered_floor1": states.player_level == 1,
            "floor1_steps": zeros,
            "floor1_entry_health": jnp.full(success.shape, -1.0),
            "floor1_entry_food": jnp.full(success.shape, -1),
            "floor1_entry_drink": jnp.full(success.shape, -1),
            "floor1_entry_energy": jnp.full(success.shape, -1),
            "floor1_entry_xp": jnp.full(success.shape, -1),
            "floor1_entry_strength": jnp.full(success.shape, -1),
            "floor1_entry_sword": jnp.full(success.shape, -1),
        }
        if track_repeated_actions:
            stats.update(
                last_executed_action=jnp.full(success.shape, -1),
                same_action_streak=zeros,
                max_same_action_streak=zeros,
                awake_stationary_same_action_streak=zeros,
                max_awake_stationary_same_action_streak=zeros,
            )
        if track_floor1_clear:
            stats.update(
                floor1_clear_step=jnp.full(success.shape, -1),
                floor1_clear_alive=jnp.zeros(success.shape, dtype=bool),
                floor1_clear_environment_done=jnp.zeros(success.shape, dtype=bool),
                floor1_clear_health=jnp.full(success.shape, -1.0),
                floor1_clear_food=jnp.full(success.shape, -1),
                floor1_clear_drink=jnp.full(success.shape, -1),
                floor1_clear_energy=jnp.full(success.shape, -1),
                floor1_clear_position=jnp.full(states.player_position.shape, -1),
                floor1_clear_ladder_distance=jnp.full(success.shape, -1),
                post_floor1_clear_action_counts=jnp.zeros(
                    (*success.shape, network.action_dim), dtype=jnp.int32),
            )
        if track_iron_sword_crafting:
            for prefix in ("iron_sword_entry", "iron_sword_first_ready"):
                stats[prefix + "_step"] = jnp.full(success.shape, -1)
                stats[prefix + "_inventory"] = jnp.full((*success.shape, 6), -1)
                stats[prefix + "_position"] = jnp.full(states.player_position.shape, -1)
                for field in ("table_near", "furnace_near", "ingredients", "sleeping", "resting"):
                    stats[prefix + "_" + field] = jnp.zeros(success.shape, dtype=bool)
            for name in ("phase_steps", "ingredients_steps", "both_stations_steps",
                         "ready_steps", "awake_ready_steps"):
                stats["iron_sword_" + name] = zeros
            stats["iron_sword_first_ready_sampled_action"] = jnp.full(success.shape, -1)
            stats["iron_sword_first_ready_executed_action"] = jnp.full(success.shape, -1)
            for name in ("sampled", "executed", "successes"):
                stats["iron_sword_craft_" + name] = jnp.zeros((*success.shape, 2), dtype=jnp.int32)
            stats["iron_sword_craft_resources_consumed"] = jnp.zeros(
                (*success.shape, 2, 4), dtype=jnp.int32)
        counts = {
            "executed_actions": jnp.zeros((phase_count, network.action_dim), dtype=jnp.int32),
            "sampled_actions": jnp.zeros((phase_count, network.action_dim), dtype=jnp.int32),
            "combat_do": jnp.zeros(phase_count, dtype=jnp.int32),
            "melee_hits": jnp.zeros(phase_count, dtype=jnp.int32),
            "melee_damage": jnp.zeros(phase_count, dtype=jnp.float32),
        }
        for name in ("combat_actions", "potion_consumed", "craft_inventory_changed",
                     "craft_product_increased", "level_up_xp_consumed", "spell_mana_spent"):
            counts[name] = jnp.zeros((phase_count, network.action_dim), dtype=jnp.int32)

        def step(carry):
            state, ids, active, key, stats, iteration, counts = carry
            ids = runtime.advance(state, ids, target.end)
            active_ids = jnp.minimum(ids, target.end)
            logits, _ = network.apply(parameters, observe_batch(state), active_ids)
            if no_rest_after_floor1_clear:
                cleared = (state.player_level == 1) & (state.monsters_killed[:, 1] >= 8)
                logits = jnp.where(cleared[:, None] & rest_actions[None, :], -jnp.inf, logits)
            key, action_key, step_key = jax.random.split(key, 3)
            actions = jax.random.categorical(action_key, logits)
            executed_actions = jnp.where(state.is_sleeping | state.is_resting, Action.NOOP.value, actions)
            damage = jnp.where(active, damage_batch(state, actions), 0.0)
            combat = active & (state.player_level == 1) & (state.monsters_killed[:, 1] < 8)
            combat_do = combat & (executed_actions == Action.DO.value)
            next_counts = dict(counts)
            next_counts.update({
                "executed_actions": counts["executed_actions"].at[active_ids, executed_actions].add(active.astype(jnp.int32)),
                "sampled_actions": counts["sampled_actions"].at[active_ids, actions].add(active.astype(jnp.int32)),
                "combat_do": counts["combat_do"].at[active_ids].add(combat_do.astype(jnp.int32)),
                "melee_hits": counts["melee_hits"].at[active_ids].add((damage > 0).astype(jnp.int32)),
                "melee_damage": counts["melee_damage"].at[active_ids].add(damage),
            })
            _, stepped, _, done, _ = step_batch(
                jax.random.split(step_key, active.shape[0]), state, actions, environment_params)
            potion = ((executed_actions >= Action.DRINK_POTION_RED.value)
                      & (executed_actions <= Action.DRINK_POTION_YELLOW.value))
            craft = craft_actions[executed_actions]
            level_up = ((executed_actions >= Action.LEVEL_UP_DEXTERITY.value)
                        & (executed_actions <= Action.LEVEL_UP_INTELLIGENCE.value))
            spell = ((executed_actions == Action.CAST_FIREBALL.value)
                     | (executed_actions == Action.CAST_ICEBALL.value))
            inventory_changed = jnp.any(jnp.stack([
                jnp.any((before != after).reshape((active.shape[0], -1)), axis=1)
                for before, after in zip(jax.tree.leaves(state.inventory),
                                         jax.tree.leaves(stepped.inventory))
            ]), axis=0)
            product_increased = jnp.any(jnp.stack([
                jnp.any((getattr(stepped.inventory, field) > getattr(state.inventory, field))
                        .reshape((active.shape[0], -1)), axis=1)
                for field in ("pickaxe", "sword", "armour", "arrows", "torches")
            ]), axis=0)
            effects = {
                "combat_actions": jnp.ones_like(active),
                "potion_consumed": potion & jnp.any(stepped.inventory.potions < state.inventory.potions, axis=1),
                "craft_inventory_changed": craft & inventory_changed,
                "craft_product_increased": craft & product_increased,
                "level_up_xp_consumed": level_up & (stepped.player_xp < state.player_xp),
                "spell_mana_spent": spell & (stepped.player_mana < state.player_mana),
            }
            for name, effect in effects.items():
                next_counts[name] = counts[name].at[active_ids, executed_actions].add(
                    (combat & effect).astype(jnp.int32))
            new_ids = runtime.advance(stepped, ids, target.end)
            newly_successful = active & runtime.goal_complete(stepped)
            next_state = tree_select(active, stepped, state)
            first_entry = active & (next_state.player_level == 1) & ~stats["entered_floor1"]
            updated = dict(stats)
            updated.update(
                success=stats["success"] | newly_successful,
                steps=stats["steps"] + active.astype(jnp.int32),
                max_floor=jnp.maximum(stats["max_floor"], next_state.player_level),
                floor1_max_kills=jnp.maximum(stats["floor1_max_kills"], next_state.monsters_killed[:, 1]),
                obtained_stone_sword=stats["obtained_stone_sword"] | (next_state.inventory.sword >= 2),
                entered_floor1=stats["entered_floor1"] | first_entry,
                floor1_steps=stats["floor1_steps"] + (active & (state.player_level == 1)).astype(jnp.int32),
            )
            if track_iron_sword_crafting:
                in_phase = active & (active_ids == iron_phase)
                inventory, table, furnace, ingredients = iron_crafting_facts(state)
                ready = in_phase & ingredients & table & furnace & (state.inventory.sword < 3)
                first_ready = ready & (stats["iron_sword_first_ready_step"] < 0)
                for prefix, first in (
                    ("iron_sword_entry", in_phase & (stats["iron_sword_entry_step"] < 0)),
                    ("iron_sword_first_ready", first_ready),
                ):
                    updated[prefix + "_step"] = jnp.where(first, stats["steps"], stats[prefix + "_step"])
                    for field, value in (("inventory", inventory), ("position", state.player_position)):
                        updated[prefix + "_" + field] = jnp.where(first[:, None], value, stats[prefix + "_" + field])
                    for field, value in (("table_near", table), ("furnace_near", furnace),
                                         ("ingredients", ingredients), ("sleeping", state.is_sleeping),
                                         ("resting", state.is_resting)):
                        updated[prefix + "_" + field] = jnp.where(first, value, stats[prefix + "_" + field])
                for name, mask in (("phase_steps", in_phase), ("ingredients_steps", in_phase & ingredients),
                                   ("both_stations_steps", in_phase & table & furnace),
                                   ("ready_steps", ready),
                                   ("awake_ready_steps", ready & ~state.is_sleeping & ~state.is_resting)):
                    updated["iron_sword_" + name] = stats["iron_sword_" + name] + mask.astype(jnp.int32)
                for name, action in (("sampled", actions), ("executed", executed_actions)):
                    updated["iron_sword_first_ready_" + name + "_action"] = jnp.where(
                        first_ready, action, stats["iron_sword_first_ready_" + name + "_action"])
                    updated["iron_sword_craft_" + name] = stats["iron_sword_craft_" + name] + (
                        in_phase[:, None] & (action[:, None] == iron_actions)).astype(jnp.int32)
                increased = jnp.stack((
                    (stepped.inventory.pickaxe >= 3) & (stepped.inventory.pickaxe > state.inventory.pickaxe),
                    (stepped.inventory.sword >= 3) & (stepped.inventory.sword > state.inventory.sword),
                ), axis=-1)
                crafted = in_phase[:, None] & (executed_actions[:, None] == iron_actions) & increased
                updated["iron_sword_craft_successes"] = stats["iron_sword_craft_successes"] + crafted.astype(jnp.int32)
                consumed = jnp.stack([jnp.maximum(getattr(state.inventory, field) - getattr(stepped.inventory, field), 0)
                                      for field in IRON_INVENTORY_FIELDS[:4]], axis=-1)
                updated["iron_sword_craft_resources_consumed"] = stats["iron_sword_craft_resources_consumed"] + (
                    crafted[:, :, None] * consumed[:, None, :])
            if track_floor1_clear:
                first_clear = (active & (stats["floor1_clear_step"] < 0)
                               & (next_state.player_level == 1)
                               & (next_state.monsters_killed[:, 1] >= 8))
                ladder_distance, _, _ = down_ladder_facts(next_state)
                for name, value in (
                    ("floor1_clear_step", stats["steps"] + 1),
                    ("floor1_clear_alive", next_state.player_health > 0),
                    ("floor1_clear_environment_done", done),
                    ("floor1_clear_health", next_state.player_health),
                    ("floor1_clear_food", next_state.player_food),
                    ("floor1_clear_drink", next_state.player_drink),
                    ("floor1_clear_energy", next_state.player_energy),
                    ("floor1_clear_ladder_distance", ladder_distance),
                ):
                    updated[name] = jnp.where(first_clear, value, stats[name])
                updated["floor1_clear_position"] = jnp.where(
                    first_clear[:, None], next_state.player_position, stats["floor1_clear_position"])
                # Exclude the eighth-kill step itself and all steps after death/goal.
                post_clear = active & (stats["floor1_clear_step"] >= 0)
                updated["post_floor1_clear_action_counts"] = stats["post_floor1_clear_action_counts"] + (
                    post_clear[:, None]
                    * jax.nn.one_hot(executed_actions, network.action_dim, dtype=jnp.int32))
            if track_repeated_actions:
                same_action = executed_actions == stats["last_executed_action"]
                same_streak = jnp.where(same_action, stats["same_action_streak"] + 1, 1)
                awake_stationary = (~state.is_sleeping & ~state.is_resting
                                    & (stepped.player_position == state.player_position).all(axis=-1)
                                    & (stepped.player_level == state.player_level))
                stationary_streak = jnp.where(
                    awake_stationary,
                    jnp.where(same_action, stats["awake_stationary_same_action_streak"] + 1, 1),
                    0,
                )
                for name, value in (
                    ("last_executed_action", executed_actions),
                    ("same_action_streak", same_streak),
                    ("awake_stationary_same_action_streak", stationary_streak),
                    ("max_same_action_streak", jnp.maximum(stats["max_same_action_streak"], same_streak)),
                    ("max_awake_stationary_same_action_streak", jnp.maximum(
                        stats["max_awake_stationary_same_action_streak"], stationary_streak)),
                ):
                    updated[name] = jnp.where(active, value, stats[name])
            for field in ("health", "food", "drink", "energy", "xp", "strength"):
                name = "floor1_entry_" + field
                updated[name] = jnp.where(first_entry, getattr(next_state, "player_" + field), stats[name])
            updated["floor1_entry_sword"] = jnp.where(
                first_entry, next_state.inventory.sword, stats["floor1_entry_sword"])
            return (next_state, jnp.where(active, new_ids, ids),
                    active & ~(done | newly_successful), key, updated, iteration + 1, next_counts)

        result = jax.lax.while_loop(
            lambda carry: jnp.any(carry[2]) & (carry[5] < max_steps), step,
            (states, phase_ids, ~success, rng, stats, jnp.asarray(0), counts),
        )
        state, _, active, _, stats, _, counts = result
        if track_repeated_actions:
            stats = {name: value for name, value in stats.items() if name not in {
                "last_executed_action", "same_action_streak", "awake_stationary_same_action_streak"}}
        if track_floor1_clear:
            stats.update(
                post_floor1_clear_steps=stats["post_floor1_clear_action_counts"].sum(axis=-1),
                post_floor1_clear_descend_count=stats["post_floor1_clear_action_counts"][:, Action.DESCEND.value],
                final_alive=state.player_health > 0,
            )
        return (dict(stats, final_floor=state.player_level, final_health=state.player_health,
                     final_food=state.player_food, final_drink=state.player_drink,
                     final_energy=state.player_energy, final_xp=state.player_xp,
                     dead=state.player_health <= 0,
                     truncated=active | (state.timestep >= environment_params.max_timesteps)), counts)

    return inspect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=70_030_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--track-floor1-clear", action="store_true",
                        help="Record first eight-kill state and later executed actions; diagnostic state only, never policy input.")
    parser.add_argument("--no-rest-after-floor1-clear", action="store_true",
                        help="Diagnostic intervention: zero SLEEP/REST probability only on floor 1 after eight kills; retain categorical sampling.")
    parser.add_argument("--track-iron-sword-crafting", action="store_true",
                        help="Record make_iron_sword entry, recipe/station readiness and actual iron crafting; diagnostic only.")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    config = json.loads(Path(manifest["config"]).read_text())
    curriculum = manifest.get("curriculum")
    if curriculum is None:
        curriculum = make_initial_curriculum(json.loads(Path(manifest["skills"]).read_text())["skills"])
    checkpoint = manifest["latest_checkpoint"]
    payload = serialization.msgpack_restore(Path(checkpoint).read_bytes())
    model = payload["model_config"]
    environment = make_craftax_env_from_name(config["env_id"], auto_reset=False)
    environment_params = environment.default_params.replace(
        max_timesteps=config["max_episode_steps"], always_diamond=config["always_diamond"])
    observe = make_observer(
        environment, radius=model["nearest_offset_radius"],
        block_names=model["nearest_offset_blocks"].split(","),
        entity_names=model["nearest_offset_entities"].split(","))
    runtime = compile_tree_runtime(
        curriculum, radius=config["nearest_offset_radius"],
        dense_reward_scale=config["dense_reward_scale"],
        health_penalty_scale=config["health_penalty_scale"],
        reward_clip=config.get("reward_clip", 1.0),
        kill_progress_scale=float(config.get("kill_progress_scale", 1.0)))
    network = PhaseActorCritic(
        action_dim=model["action_dim"], skill_count=model["skill_count"],
        layer_width=model["layer_width"], architecture=model["architecture"])
    _, states = jax.vmap(environment.reset, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(args.seed), args.episodes), environment_params)
    inspector = make_inspector(
        environment, environment_params, network, observe, runtime,
        runtime.target(curriculum, curriculum["stage_node_ids"][-1]), config["max_episode_steps"],
        track_floor1_clear=args.track_floor1_clear,
        track_iron_sword_crafting=args.track_iron_sword_crafting,
        no_rest_after_floor1_clear=args.no_rest_after_floor1_clear)
    stats, counts = jax.device_get(inspector(payload["params"], states, jax.random.PRNGKey(args.seed + 1)))
    records = []
    for index in range(args.episodes):
        record = {name: np.asarray(values)[index].tolist() for name, values in stats.items()}
        record["episode_index"] = index
        if not record["entered_floor1"]:
            for field in ("health", "food", "drink", "energy", "xp", "strength", "sword"):
                record["floor1_entry_" + field] = None
        records.append(record)
    kills = np.asarray(stats["floor1_max_kills"], dtype=int)
    entered = np.asarray(stats["entered_floor1"], dtype=bool)
    histogram = lambda values: {str(k): int(n) for k, n in enumerate(np.bincount(values, minlength=9))}
    summary = dict(
        episodes=args.episodes, successes=int(np.asarray(stats["success"]).sum()),
        success_rate=float(np.asarray(stats["success"]).mean()),
        deaths=int(np.asarray(stats["dead"]).sum()), entered_floor1=int(entered.sum()),
        obtained_stone_sword=int(np.asarray(stats["obtained_stone_sword"]).sum()),
        mean_steps=float(np.asarray(stats["steps"]).mean()),
        floor1_kills_at_least_1=int((kills >= 1).sum()),
        floor1_kills_at_least_4=int((kills >= 4).sum()),
        floor1_kills_at_least_8=int((kills >= 8).sum()),
        kill_histogram_all=histogram(kills), kill_histogram_entered_floor1=histogram(kills[entered]),
    )
    if args.track_floor1_clear:
        cleared = np.asarray(stats["floor1_clear_step"]) >= 0
        summary.update(
            alive_at_first_floor1_clear=int(np.asarray(stats["floor1_clear_alive"]).sum()),
            terminal_at_first_floor1_clear=int(np.asarray(stats["floor1_clear_environment_done"]).sum()),
            acted_after_floor1_clear=int((np.asarray(stats["post_floor1_clear_steps"]) > 0).sum()),
            attempted_descend_after_floor1_clear=int((np.asarray(stats["post_floor1_clear_descend_count"]) > 0).sum()),
            succeeded_after_floor1_clear=int((cleared & np.asarray(stats["success"])).sum()),
        )
    phase_names = [skill["name"] for skill in runtime.skills]
    event_effects = {
        "DRINK_POTION_": "potion_consumed", "MAKE_": "craft_inventory_changed",
        "LEVEL_UP_": "level_up_xp_consumed", "CAST_": "spell_mana_spent",
    }
    event_by_phase = {}
    for index, name in enumerate(phase_names):
        rows = {}
        for action in Action:
            effect = next((value for prefix, value in event_effects.items()
                           if action.name.startswith(prefix)), None)
            if effect is None:
                continue
            attempts = int(counts["combat_actions"][index, action.value])
            effective = int(counts[effect][index, action.value])
            rows[action.name] = dict(attempts=attempts, effect=effect,
                                     effective=effective, without_effect=attempts-effective)
            if action.name.startswith("MAKE_"):
                rows[action.name]["product_increased"] = int(counts["craft_product_increased"][index, action.value])
        total_steps = int(counts["combat_actions"][index].sum())
        without_effect = sum(row["without_effect"] for row in rows.values())
        event_by_phase[name] = dict(
            combat_steps=total_steps, inspected_attempts=sum(row["attempts"] for row in rows.values()),
            without_effect=without_effect,
            without_effect_fraction_of_combat_steps=without_effect / total_steps if total_steps else None,
            actions=rows,
        )
    combat_by_phase = {}
    for index, name in enumerate(phase_names):
        do_count = int(counts["combat_do"][index])
        hits = int(counts["melee_hits"][index])
        combat_by_phase[name] = dict(
            do_actions=do_count, hit_count=hits, total_damage=float(counts["melee_damage"][index]),
            hit_rate=hits / do_count if do_count else None,
        )
    output = dict(
        purpose="fresh-root development diagnostic, not final test", seed=args.seed,
        manifest=str(args.manifest.resolve()), checkpoint=checkpoint,
        checkpoint_frames=payload.get("metadata", {}).get("total_frames"),
        action_selection="stochastic categorical", max_steps=config["max_episode_steps"],
        floor1_clear_tracking=args.track_floor1_clear,
        no_rest_after_floor1_clear=args.no_rest_after_floor1_clear,
        final_goal_condition=curriculum["final_goal_condition"],
        summary=summary, episodes=records,
        action_counts_by_phase=dict(
            phase_names=phase_names,
            action_names=[Action(index).name for index in range(network.action_dim)],
            counts=np.asarray(counts["executed_actions"]).tolist(),
            sampled_counts=np.asarray(counts["sampled_actions"]).tolist(),
            counts_semantics="Executed actions; sleeping/resting replaces sampled action with NOOP. Only active episode steps count.",
        ),
        melee_damage_by_phase=dict(
            scope="Hostile DO melee hits on floor 1 before eight kills, excluding sleeping/resting; effective HP damage capped by pre-hit health.",
            phases=combat_by_phase,
        ),
        combat_action_events=dict(
            scope="Active executed actions on floor 1 before eight kills; sleeping/resting uses NOOP.",
            semantics=("Potion effect means an inventory potion was consumed, not that its hidden effect was beneficial. "
                       "Craft effect means actual inventory change; product_increased separately checks tools/armour/arrows/torches. "
                       "Level-up effect means XP decreased. Spell effect means mana decreased (cast costs 2; regeneration is at most 1). "
                       "Without-effect totals cover only these action families; movement, DO, rest, placement, etc. are not classified."),
            phases=event_by_phase,
        ),
    )
    if args.track_iron_sword_crafting:
        entered_phase = np.asarray(stats["iron_sword_entry_step"]) >= 0
        ready = np.asarray(stats["iron_sword_first_ready_step"]) >= 0
        output["iron_sword_crafting"] = dict(
            inventory_fields=IRON_INVENTORY_FIELDS,
            resource_fields=IRON_INVENTORY_FIELDS[:4],
            action_names=["MAKE_IRON_PICKAXE", "MAKE_IRON_SWORD"],
            semantics=("Only active make_iron_sword steps. Station proximity uses Craftax is_near_block. "
                       "Ready means wood/stone/coal/iron each >=1, both stations nearby and sword<3; "
                       "awake_ready_steps additionally excludes sleep/rest. Success requires the executed "
                       "craft action and actual corresponding tool upgrade to iron. Resource counts are "
                       "actual inventory decreases on successful craft steps. Snapshots precede the action; "
                       "missing snapshots have step -1. Tracking is never passed to the actor."),
            entered_phase=int(entered_phase.sum()), recipe_and_stations_ready=int(ready.sum()),
            ready_fraction_of_entries=float(ready.sum() / entered_phase.sum()) if entered_phase.any() else None,
            phase_steps=int(np.asarray(stats["iron_sword_phase_steps"]).sum()),
            ingredients_steps=int(np.asarray(stats["iron_sword_ingredients_steps"]).sum()),
            both_stations_steps=int(np.asarray(stats["iron_sword_both_stations_steps"]).sum()),
            ready_steps=int(np.asarray(stats["iron_sword_ready_steps"]).sum()),
            awake_ready_steps=int(np.asarray(stats["iron_sword_awake_ready_steps"]).sum()),
            **{name: np.asarray(stats["iron_sword_craft_" + name]).sum(axis=0).tolist()
               for name in ("sampled", "executed", "successes", "resources_consumed")},
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
