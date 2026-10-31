"""Paired development-only action-prior and temperature diagnostics on one frozen checkpoint."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from craftax.craftax.constants import Action, DIRECTIONS
from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np

from beat.craftax.model import PhaseActorCritic
from beat.craftax.train import make_observer
from beat.craftax.tree import compile_tree_runtime
from scripts.inspect_craftax_rollouts import make_inspector


class AdjacentCombatPrior:
    """Wrap only the actor logits using features already present in observations."""

    def __init__(self, network, model, skills, use_first_xp_for_dexterity=False,
                 dexterity_skills=None, temperature_skills=None,
                 mask_impossible_combat_actions=False):
        self.network = network
        self.action_dim = network.action_dim
        self.use_first_xp_for_dexterity = use_first_xp_for_dexterity
        self.mask_impossible_combat_actions = mask_impossible_combat_actions
        self.radius = model["nearest_offset_radius"]
        blocks = model["nearest_offset_blocks"].split(",")
        entities = model["nearest_offset_entities"].split(",")
        self.base_size = model["observation_size"] - 2 * (len(blocks) + len(entities))
        entity_start = self.base_size + 2 * len(blocks)
        self.offset_indices = jnp.asarray([
            [entity_start + 2 * entities.index(name) + axis for axis in range(2)]
            for name in ("melee_mobs", "ranged_mobs")
        ])
        if mask_impossible_combat_actions:
            self.crafting_offset_indices = jnp.asarray([
                [self.base_size + 2 * blocks.index(name) + axis for axis in range(2)]
                for name in ("CRAFTING_TABLE", "FURNACE")
            ])
        self.combat = jnp.asarray([
            skill["reward"]["progress"]["type"] == "current_level_kills"
            for skill in skills
        ])
        self.dexterity_skills = self.combat if dexterity_skills is None else jnp.asarray([
            skill["name"] in dexterity_skills for skill in skills
        ])
        self.temperature_skills = self.combat if temperature_skills is None else jnp.asarray([
            skill["name"] in temperature_skills for skill in skills
        ])

    def recommended_action(self, observations):
        # renderer tail: direction(4), armour(4), enchantments(4), special(8).
        direction = jnp.argmax(observations[..., self.base_size - 20:self.base_size - 16], axis=-1) + 1
        offsets = jnp.rint(jnp.take(observations, self.offset_indices, axis=-1) * self.radius).astype(jnp.int32)
        distances = jnp.abs(offsets).sum(axis=-1)
        adjacent = distances == 1
        facing = jnp.all(offsets == DIRECTIONS[direction][..., None, :], axis=-1) & adjacent
        nearest = jnp.argmin(distances, axis=-1)
        offset = jnp.take_along_axis(offsets, nearest[..., None, None], axis=-2)[..., 0, :]
        toward = jnp.argmax(jnp.all(offset[..., None, :] == DIRECTIONS[1:5], axis=-1), axis=-1) + 1
        # Both adjacent enemies are equally near: prefer one already in front;
        # otherwise argmin breaks the tie in favor of the melee enemy.
        action = jnp.where(jnp.any(facing, axis=-1), Action.DO.value, toward)
        return action, jnp.any(adjacent, axis=-1)

    def impossible_combat_actions(self, observations, skill_ids):
        base = self.base_size
        inventory = observations[..., base - 51:base - 35]
        counts = jnp.rint(jnp.square(inventory[..., :10] * 10))
        wood, stone, coal, iron, diamond = [counts[..., index] for index in range(5)]
        pickaxe, sword = [jnp.rint(inventory[..., index] * 4) for index in (11, 12)]
        armour = jnp.rint(observations[..., base - 16:base - 12] * 2)
        offsets = jnp.rint(jnp.take(observations, self.crafting_offset_indices, axis=-1) * self.radius)
        # Crafting includes diagonal neighbours. Manhattan-distance-2 ties may
        # select an axial tile, so retain every distance <= 2 as possibly near.
        possibly_near = jnp.abs(offsets).sum(axis=-1) <= 2
        table, furnace = possibly_near[..., 0], possibly_near[..., 1]
        wood_stone = (wood >= 1) & (stone >= 1)
        iron_recipe = wood_stone & (coal >= 1) & (iron >= 1) & furnace
        recipes = (
            (Action.MAKE_WOOD_PICKAXE, (wood >= 1) & (pickaxe < 1)),
            (Action.MAKE_STONE_PICKAXE, wood_stone & (pickaxe < 2)),
            (Action.MAKE_IRON_PICKAXE, iron_recipe & (pickaxe < 3)),
            (Action.MAKE_DIAMOND_PICKAXE, (wood >= 1) & (diamond >= 3) & (pickaxe < 4)),
            (Action.MAKE_WOOD_SWORD, (wood >= 1) & (sword < 1)),
            (Action.MAKE_STONE_SWORD, wood_stone & (sword < 2)),
            (Action.MAKE_IRON_SWORD, iron_recipe & (sword < 3)),
            (Action.MAKE_DIAMOND_SWORD, (wood >= 1) & (diamond >= 2) & (sword < 4)),
            (Action.MAKE_IRON_ARMOUR, (iron >= 3) & (coal >= 3) & furnace & jnp.any(armour < 1, axis=-1)),
            (Action.MAKE_DIAMOND_ARMOUR, (diamond >= 3) & jnp.any(armour < 2, axis=-1)),
            (Action.MAKE_ARROW, wood_stone & (counts[..., 9] < 99)),
            (Action.MAKE_TORCH, (wood >= 1) & (coal >= 1) & (counts[..., 8] < 99)),
        )
        impossible = jnp.zeros((*observations.shape[:-1], self.action_dim), dtype=jnp.bool_)
        for action, possible in recipes:
            impossible = impossible.at[..., action.value].set(~(table & possible))
        impossible = impossible.at[..., 29:35].set(observations[..., base - 35:base - 29] <= 0)
        mana = jnp.rint(observations[..., base - 25] * 10)
        impossible = impossible.at[..., 26:28].set(
            (mana < 2)[..., None] | (observations[..., base - 5:base - 3] < 0.5))
        xp = jnp.rint(observations[..., base - 24] * 10)
        attributes = jnp.rint(observations[..., base - 23:base - 20] * 10)
        impossible = impossible.at[..., 39:42].set((xp < 1)[..., None] | (attributes >= 5))
        active = (self.combat[skill_ids]
                  & (jnp.rint(observations[..., base - 3] * 10) == 1)
                  & (observations[..., base - 2] < 0.5)
                  & (observations[..., base - 7] < 0.5)
                  & (observations[..., base - 6] < 0.5))
        return impossible & active[..., None]

    def apply(self, parameters_and_settings, observations, skill_ids):
        parameters, bias, temperature = parameters_and_settings
        logits, values = self.network.apply(parameters, observations, skill_ids)
        action, adjacent = self.recommended_action(observations)
        active = self.combat[skill_ids] & adjacent
        logits = logits + bias * active[..., None] * jax.nn.one_hot(action, self.action_dim)
        if self.mask_impossible_combat_actions:
            impossible = self.impossible_combat_actions(observations, skill_ids)
            logits = jnp.where(impossible, -jnp.inf, logits)
        greedy = jnp.where(
            jax.nn.one_hot(jnp.argmax(logits, axis=-1), self.action_dim, dtype=jnp.bool_),
            0.0, -1.0e9,
        )
        divisor = jnp.where(temperature == 0, 1.0, temperature)
        combat_logits = jnp.where(temperature == 0, greedy, logits / divisor)
        logits = jnp.where(self.temperature_skills[skill_ids][..., None], combat_logits, logits)
        if self.use_first_xp_for_dexterity:
            # Symbolic intrinsics end in XP, DEX, STR, INT, each divided by 10.
            xp = jnp.rint(observations[..., self.base_size - 24] * 10)
            dexterity = jnp.rint(observations[..., self.base_size - 23] * 10)
            upgrade = self.dexterity_skills[skill_ids] & (xp >= 1) & (dexterity == 1)
            dex_logits = jnp.where(
                jnp.arange(self.action_dim) == Action.LEVEL_UP_DEXTERITY.value,
                0.0, -1.0e9,
            )
            logits = jnp.where(upgrade[..., None], dex_logits, logits)
            if self.mask_impossible_combat_actions:
                logits = jnp.where(impossible, -jnp.inf, logits)
        return logits, values


def summarize(stats, counts):
    entered = np.asarray(stats["entered_floor1"], dtype=bool)
    kills = np.asarray(stats["floor1_max_kills"])[entered]
    steps = np.asarray(stats["floor1_steps"])[entered]
    do_count = int(np.asarray(counts["combat_do"]).sum())
    hits = int(np.asarray(counts["melee_hits"]).sum())
    damage = float(np.asarray(counts["melee_damage"]).sum())
    combat_steps = int(np.asarray(counts["combat_actions"]).sum())
    action_effects = {}
    for family, prefix, event in (
        ("craft", "MAKE_", "craft_inventory_changed"),
        ("spell", "CAST_", "spell_mana_spent"),
        ("potion", "DRINK_POTION_", "potion_consumed"),
    ):
        indices = [action.value for action in Action if action.name.startswith(prefix)]
        attempts = int(np.asarray(counts["combat_actions"])[:, indices].sum())
        effective = int(np.asarray(counts[event])[:, indices].sum())
        action_effects[family] = dict(attempts=attempts, effective=effective, without_effect=attempts-effective)
    ineffective = sum(row["without_effect"] for row in action_effects.values())
    return dict(
        episodes=len(entered), successes=int(np.asarray(stats["success"]).sum()),
        entered_floor1=int(entered.sum()),
        conditional_success_rate=float(np.asarray(stats["success"])[entered].mean()) if entered.any() else None,
        mean_kills_entered=float(kills.mean()) if entered.any() else None,
        max_kills_entered=int(kills.max()) if entered.any() else None,
        kill_histogram_entered={str(k): int(n) for k, n in enumerate(np.bincount(kills, minlength=9))},
        mean_floor1_steps=float(steps.mean()) if entered.any() else None,
        median_floor1_steps=float(np.median(steps)) if entered.any() else None,
        entered_deaths=int(np.asarray(stats["dead"])[entered].sum()),
        deaths=int(np.asarray(stats["dead"]).sum()),
        truncated=int(np.asarray(stats["truncated"]).sum()),
        combat_steps=combat_steps, combat_do=do_count, melee_hits=hits,
        do_hit_rate=hits / do_count if do_count else None,
        effective_damage=damage, damage_per_combat_step=damage / combat_steps if combat_steps else None,
        mean_entry_health=float(np.asarray(stats["floor1_entry_health"])[entered].mean()) if entered.any() else None,
        mean_entry_drink=float(np.asarray(stats["floor1_entry_drink"])[entered].mean()) if entered.any() else None,
        mean_entry_energy=float(np.asarray(stats["floor1_entry_energy"])[entered].mean()) if entered.any() else None,
        entered_final_drink_zero=int((np.asarray(stats["final_drink"])[entered] == 0).sum()),
        entered_final_energy_zero=int((np.asarray(stats["final_energy"])[entered] == 0).sum()),
        combat_action_effects=action_effects,
        craft_spell_potion_without_effect=ineffective,
        craft_spell_potion_without_effect_fraction=ineffective / combat_steps if combat_steps else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Use this explicit frozen checkpoint instead of manifest.latest_checkpoint.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--seed", type=int, default=70_030_000)
    parser.add_argument("--biases", type=float, nargs="+", default=[0.0, 1.0, 2.0, 4.0])
    parser.add_argument("--temperatures", nargs="+", default=["1"], help="Temperatures for selected skills (default combat), or greedy for strict argmax.")
    parser.add_argument("--temperature-skills", nargs="+",
                        help="Exact skill names where temperature applies; defaults to combat leaves.")
    parser.add_argument("--track-repeated-actions", action="store_true",
                        help="Record per-episode longest repeated action and awake stationary repeated action streaks.")
    parser.add_argument("--track-floor1-clear", action="store_true",
                        help="Record first eight-kill state and later executed actions; diagnostic state only, never policy input.")
    parser.add_argument("--use-first-xp-for-dexterity", action="store_true",
                        help="In combat or explicitly selected leaves, spend available XP on DEX when DEX is still 1, using only original observations.")
    parser.add_argument("--dexterity-skills", nargs="+",
                        help="Exact skill names where the DEX intervention applies; defaults to combat leaves.")
    parser.add_argument("--mask-impossible-combat-actions", action="store_true",
                        help="Use only existing observations to mask provably impossible crafting, spells, potions and upgrades during awake floor1 combat.")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    config = json.loads(Path(manifest["config"]).read_text())
    curriculum = manifest["curriculum"]
    checkpoint = str(args.checkpoint.resolve()) if args.checkpoint else manifest["latest_checkpoint"]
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
        dense_reward_scale=config["dense_reward_scale"], health_penalty_scale=config["health_penalty_scale"],
        reward_clip=config.get("reward_clip", 1.0), kill_progress_scale=config.get("kill_progress_scale", 1.0))
    network = PhaseActorCritic(
        action_dim=model["action_dim"], skill_count=model["skill_count"],
        layer_width=model["layer_width"], architecture=model["architecture"])
    prior = AdjacentCombatPrior(network, model, runtime.skills, args.use_first_xp_for_dexterity,
                               args.dexterity_skills, args.temperature_skills,
                               args.mask_impossible_combat_actions)
    _, states = jax.vmap(environment.reset, in_axes=(0, None))(
        jax.random.split(jax.random.PRNGKey(args.seed), args.episodes), environment_params)
    inspect = make_inspector(environment, environment_params, prior, observe, runtime,
                             runtime.target(curriculum, curriculum["stage_node_ids"][-1]), config["max_episode_steps"],
                             track_repeated_actions=args.track_repeated_actions,
                             track_floor1_clear=args.track_floor1_clear)
    output = dict(
        purpose="Paired frozen-checkpoint development diagnostic; inference modification, not trained-method or SOTA evidence.",
        manifest=str(args.manifest.resolve()), checkpoint=checkpoint,
        checkpoint_frames=payload.get("metadata", {}).get("total_frames"), seed=args.seed,
        episodes=args.episodes, action_rng_seed=args.seed + 1,
        final_goal_condition=curriculum["final_goal_condition"],
        observation_boundary=dict(
            raw_symbolic_size=prior.base_size,
            direction_indices=list(range(prior.base_size - 20, prior.base_size - 16)),
            melee_ranged_offset_indices=np.asarray(prior.offset_indices).tolist(),
            xp_dexterity_indices=[prior.base_size - 24, prior.base_size - 23],
            offset_multiplier=prior.radius,
            source="renderer.py inventory, intrinsics, direction and special flags, plus make_observer appended offsets; prior has no EnvState input.",
        ),
        phase_names=[skill["name"] for skill in runtime.skills],
        combat_phase_mask=np.asarray(prior.combat).tolist(),
        dexterity_phase_mask=np.asarray(prior.dexterity_skills).tolist(),
        temperature_phase_mask=np.asarray(prior.temperature_skills).tolist(),
        action_names=[Action(index).name for index in range(network.action_dim)], results=[],
        temperature_scope="Selected skill heads only, defaulting to combat leaves; other logits and critic unchanged. Temperature 0 encodes greedy internally.",
        repeated_action_tracking=args.track_repeated_actions,
        floor1_clear_tracking=args.track_floor1_clear,
        use_first_xp_for_dexterity=args.use_first_xp_for_dexterity,
        mask_impossible_combat_actions=args.mask_impossible_combat_actions,
        action_effect_semantics="Craft: inventory changed; spell: mana spent; potion: a potion consumed. Counts are executed floor1 combat actions.",
    )
    print(json.dumps({key: output[key] for key in ("checkpoint_frames", "observation_boundary", "combat_phase_mask", "dexterity_phase_mask", "temperature_phase_mask")}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = [(bias, temperature) for bias in args.biases for temperature in args.temperatures]
    for bias, label in settings:
        temperature = 0.0 if label == "greedy" else float(label)
        # Both settings are dynamic leaves: all variants share one compiled inspector.
        stats, counts = jax.device_get(inspect(
            (payload["params"], jnp.asarray(bias, dtype=jnp.float32),
             jnp.asarray(temperature, dtype=jnp.float32)), states,
            jax.random.PRNGKey(args.seed + 1)))
        records = [{"episode_index": index, **{
            name: np.asarray(values)[index].tolist() for name, values in stats.items()
        }} for index in range(args.episodes)]
        result = dict(bias=bias, temperature=label, summary=summarize(stats, counts), episodes=records,
                      counts={name: np.asarray(values).tolist() for name, values in counts.items()})
        output["results"].append(result)
        args.output.write_text(json.dumps(output, indent=2) + "\n")
        print(json.dumps(dict(bias=bias, temperature=label, **result["summary"])), flush=True)


if __name__ == "__main__":
    main()
