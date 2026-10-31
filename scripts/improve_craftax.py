"""Train BEAT candidates; selection uses development worlds, without final tests.

Training seed n uses development-world seed 70000000 + 10000*n.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "runs/beat_improvement_20261018"
CANDIDATES = EXPERIMENT / "candidates/reward_curriculum"
TASKS = ("collect_diamond", "enter_dungeon", "unlock_gnomish_ladder", "enter_gnomish_mines")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True,
                        choices=("coarse_reward", "combat_bridge", "native_diamond",
                                 "chest_route", "damage_reward", "long_horizon",
                                 "native_navigation", "chest_xor", "joint_frontier",
                                 "combat_finish", "combat_inherit", "hydrated_navigation",
                                 "navigation_split", "dexterity_combat", "dexterity_mines",
                                 "dexterity_damage", "dexterity_finish", "dexterity_memory_combat", "survival_navigation", "survival_navigation_split",
                                 "survival_long_horizon", "survival_memory_navigation", "survival_memory_long_horizon", "survival_first_visit",
                                 "internal_frontier_mines", "dexterity_internal_mines", "dexterity_survival_mines",
                                 "dexterity_energy_mines", "dexterity_memory_mines",
                                 "cnn_navigation", "cnn_survival_navigation", "iron_strength_combat",
                                 "iron_strength_mines", "iron_no_native_combat", "iron_no_native_mines",
                                 "iron_survival_combat"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--gpus", nargs="+", type=int, required=True)
    parser.add_argument("--output-root", type=Path, default=EXPERIMENT)
    args = parser.parse_args()
    output = args.output_root.resolve() / args.variant
    output.mkdir(parents=True, exist_ok=True)
    prior = (CANDIDATES / "planner_prior.txt").read_text() + "\n\n" + (
        EXPERIMENT / "candidates/planner/mechanics_and_planning_prior.txt").read_text()
    prior += "\nThis candidate disables total phase-reward clipping and retains stage-entry replay across compatible splits. "
    prior += "Kill shaping is multiplied by 8: use reward.progress.target=8 for every combat leaf, independently of its success threshold, so each kill gives 1. "
    prior += "Planner revisions stop at 400M; use the remaining budget to consolidate the learned skills.\n"
    if args.variant == "chest_route":
        prior += (EXPERIMENT / "candidates/planner/chest_diamond_prior.txt").read_text()
    if args.variant in ("damage_reward", "dexterity_damage", "dexterity_finish"):
        prior += "\nCombat phases additionally receive 0.1 per actual effective hostile HP removed by a melee hit, only on floor 1 before eight kills.\n"
    if args.variant in ("native_navigation", "hydrated_navigation", "navigation_split",
                        "survival_navigation", "survival_navigation_split", "survival_long_horizon", "survival_memory_navigation",
                        "cnn_navigation", "cnn_survival_navigation"):
        health_prior = "" if args.variant in ("survival_navigation", "survival_navigation_split", "survival_long_horizon", "survival_memory_navigation", "cnn_survival_navigation") else "duplicated damage penalty is removed, "
        prior = ("Navigation candidate: start from one complete navigation task and learn from fresh roots. "
                 "This simple task does not require a manually staged replay scaffold. Native rewards are enabled, "
                 f"{health_prior}and first attainment of the immutable final goal gives bonus 5. "
                 "Preserve survival and drinking while finding the ladder. Split only a demonstrated distinct control bottleneck.\n\n" + prior)
    if args.variant == "hydrated_navigation":
        prior += ("\nLow-drink learning uses potential-based shaping with Phi=0.1*min(drink,3): "
                  "gamma*Phi(next)-Phi(previous), with next potential zero at every episode terminal. "
                  "This includes both replenishment and consumption; repeated drinking does not add net discounted return.\n")
    if args.variant == "chest_xor":
        prior += (EXPERIMENT / "candidates/planner/chest_xor_prior.txt").read_text()
        prior += "\nEvery actual chest opening gives an additional 0.1 reward, including later chests. Only obtaining a real diamond satisfies the final goal.\n"
    if args.variant in ("joint_frontier", "internal_frontier_mines"):
        prior += ("\nThe final training stage jointly contains clearing eight dungeon monsters and descending into the mines. "
                  "Its replay entry is dungeon entry before combat; keep these two control skills within this joint final stage. "
                  "The immutable final goal remains entering floor 2.\n")
    if args.variant in ("combat_finish", "combat_inherit", "navigation_split",
                        "survival_navigation_split", "dexterity_combat", "dexterity_mines"):
        prior += (EXPERIMENT / f"candidates/planner/{args.variant}_prior.txt").read_text()
    if args.variant in ("dexterity_internal_mines", "dexterity_survival_mines", "dexterity_energy_mines"):
        dexterity_prior = (EXPERIMENT / "candidates/planner/dexterity_mines_prior.txt").read_text()
        if args.variant == "dexterity_survival_mines":
            dexterity_prior = dexterity_prior.replace(
                "Use exactly the joint_frontier run configuration.",
                "Use the dexterity_internal_mines run configuration with health_penalty_scale=0.1.")
        if args.variant == "dexterity_energy_mines":
            dexterity_prior = dexterity_prior.replace(
                "Use exactly the joint_frontier run configuration.",
                "Use the dexterity_internal_mines run configuration with energy_potential_scale=0.1.")
        prior += dexterity_prior
    if args.variant in ("iron_strength_combat", "iron_strength_mines", "iron_no_native_combat", "iron_no_native_mines",
                        "iron_survival_combat"):
        iron_prior = (EXPERIMENT / "candidates/planner/iron_strength_prior.txt").read_text()
        if args.variant in ("iron_no_native_combat", "iron_no_native_mines", "iron_survival_combat"):
            iron_prior = iron_prior.replace(
                "Do not add iron armour or change rewards in this candidate.",
                "Do not add iron armour or change rewards beyond the native-reward ablation described below.")
            iron_prior = iron_prior.replace("Preserve the native rewards, ",
                                            "Native rewards are disabled. Preserve the ")
        if args.variant == "iron_survival_combat":
            iron_prior = iron_prior.replace("native-reward ablation described below",
                                            "native-free health-penalty experiment described below")
        prior += iron_prior
    if args.variant == "iron_no_native_combat":
        prior += ("\nThis candidate changes only add_native_reward from True to False relative to iron_strength_combat. "
                  "All native achievement rewards and native health-change rewards are disabled throughout training. "
                  "Phase-defined progress, dense shaping and achievement rewards remain unchanged; "
                  "health_penalty_scale remains 0.0. Keep the same initial iron-sword and STR2 curriculum, "
                  "original observation, immutable eight-kill goal and 800M budget. "
                  "The effect of this reward ablation has not yet been measured.\n")
    if args.variant == "iron_no_native_mines":
        prior += ("\nThis candidate changes only add_native_reward from True to False relative to iron_strength_mines. "
                  "All native achievement rewards and native health-change rewards are disabled throughout "
                  "equipment preparation, navigation, combat and final descent. Phase-defined progress, dense shaping "
                  "and achievement rewards remain unchanged; health_penalty_scale remains 0.0. Keep the same initial "
                  "iron-sword and STR2 curriculum, joint final stage, internal-entry replay, original observation, "
                  "immutable floor-2 goal and 800M budget. Faster equipment preparation observed in the combat "
                  "candidate does not establish improved combat, survival or final Mines success.\n")
    if args.variant == "iron_survival_combat":
        prior += ("\nThis candidate changes only health_penalty_scale from 0.0 to 0.1 relative to iron_no_native_combat. "
                  "All native achievement rewards and native health-change rewards remain disabled throughout training. "
                  "The added phase reward is 0.1 * min(0, next_health - previous_health) in every phase, including "
                  "equipment preparation, navigation and combat; HP recovery gives no reward. All other phase-defined "
                  "progress, dense shaping and achievement rewards remain unchanged. This tests whether restoring "
                  "only an HP-loss penalty improves survival after native rewards were removed. It may also suppress "
                  "necessary combat; neither benefit nor harm has been established. Keep the same initial ten leaves, "
                  "nine stages, iron sword, STR2, original observation, immutable eight-kill goal and 800M budget.\n")
    if args.variant in ("dexterity_damage", "dexterity_finish"):
        dexterity_prior = (EXPERIMENT / "candidates/planner/dexterity_combat_prior.txt").read_text()
        if args.variant == "dexterity_finish":
            dexterity_prior = dexterity_prior.replace(
                "Keep all config values equal to coarse_reward Unlock. Do not simultaneously add melee damage shaping, goal_completion_bonus, hydration potential, altered gamma/lambda, action biases, or other reward coefficients.",
                "Keep all config values equal to dexterity_damage Unlock except goal_completion_bonus=5.0. Retain melee_damage_reward_scale=0.1. Do not add hydration potential, altered gamma/lambda, action biases, or other reward changes.")
        prior += dexterity_prior
        if args.variant == "dexterity_damage":
            prior += "\nThis combination additionally uses the effective melee-damage reward described above. All other settings match dexterity_combat.\n"
        else:
            prior += ("\nThis candidate changes only goal_completion_bonus from 0.0 to 5.0 relative to dexterity_damage. "
                      "The bonus is added on a transition from false to true of the immutable final-goal predicate: "
                      "player_level == 1 AND current_level_kills >= 8. The reward branch checks this predicate "
                      "in every training phase; it is not gated on the active stage being the final stage. "
                      "DEX upgrades, ordinary stage completion, individual earlier kills and episode termination "
                      "alone receive no such bonus. Keep the same initial four leaves and three stages, native rewards, "
                      "effective melee-damage shaping, health_penalty_scale=0.0, original observation and 800M budget. "
                      "This tests an explicit eight-kill completion incentive; reward ratios do not establish the "
                      "cause of current failures or guarantee improved final success. Do not add other changes.\n")
    if args.variant == "survival_navigation":
        prior += ("\nThis candidate changes only health_penalty_scale from 0.0 to 0.1 relative to native_navigation. "
                  "The extra damage penalty is 0.1 * min(0, next_health - previous_health), added to the phase reward "
                  "on top of the existing native health reward. All other settings, initial task, observation, "
                  "final goal and planner guidance remain the same.\n")
    if args.variant == "survival_long_horizon":
        prior += ("\nThis candidate changes only gamma from 0.99 to 0.997 and gae_lambda from 0.8 to 0.95 "
                  "relative to survival_navigation. Native rewards, health_penalty_scale=0.1 and final-goal bonus 5 "
                  "remain enabled. The extra damage penalty is 0.1 * min(0, next_health - previous_health), "
                  "added to the phase reward on top of the existing native health reward. Larger gamma gives "
                  "more weight to delayed dungeon entry; larger GAE lambda propagates TD residuals farther "
                  "within each rollout and relies less on short-horizon value estimates. This tests a long-range "
                  "credit-assignment hypothesis, not an established cause of failures or a guaranteed improvement. "
                  "It adds no navigation memory or information about an unseen ladder. Keep the same initial "
                  "single navigation task, rewards, observation, model, replay settings, entropy coefficient, "
                  "800M budget and immutable floor-1 goal. Evaluation uses the original stochastic policy. "
                  "Use the same curriculum decision rules; do not introduce other changes.\n")
    if args.variant == "survival_memory_navigation":
        prior += ("\nThis candidate changes only model_architecture to gru_memory relative to survival_navigation. "
                  "Each actor/critic has its own shared Dense encoder and GRU128. The current encoded observation "
                  "is concatenated with recurrent memory before the existing phase heads. Training uses complete "
                  "64-step environment sequences for truncated backpropagation, with memory retained between "
                  "rollouts and internal phase handoffs and zeroed at fresh/frontier resets. Shared memory weights "
                  "and Adam state are preserved when splitting heads; the existing split reset starts new histories. "
                  "The observation is unchanged: memory receives no privileged state or unseen ladder location. "
                  "Native rewards, health_penalty_scale=0.1, goal bonus 5, gamma=0.99, gae_lambda=0.8 and the "
                  "800M budget remain unchanged. Evaluation uses the same recurrent stochastic policy with zero "
                  "initial memory. This tests whether observation history improves navigation; improvement is not "
                  "established. Keep the initial single navigation task, immutable floor-1 goal and existing "
                  "curriculum decision rules. Do not revise the fixed architecture or add other changes.\n")
    if args.variant in ("cnn_navigation", "cnn_survival_navigation"):
        if args.variant == "cnn_navigation":
            prior += "\nThis candidate changes only model_architecture to scene_cnn relative to native_navigation. "
        else:
            prior += ("\nThis candidate combines scene_cnn with health_penalty_scale=0.1. "
                      "Relative to cnn_navigation, only health_penalty_scale changes from 0.0 to 0.1. "
                      "The extra damage penalty is 0.1 * min(0, next_health - previous_health), "
                      "added to the phase reward on top of the existing native health reward. "
                      "All other settings and the initial single navigation task remain unchanged. ")
        prior += ("The fixed actor and critic each have their own encoder shared across phases: two "
                  "3x3 SAME Conv32 layers with tanh, then spatial flattening concatenated with the "
                  "unchanged non-spatial observation tail, followed by the shared Dense layer and "
                  "the existing phase-specific heads. The CNN uses the same symbolic observation "
                  "without additional information. Splits copy parent heads and preserve shared "
                  "encoder weights and Adam state. Do not revise the network architecture; use the "
                  "same curriculum decision rules and immutable final goal as native_navigation.\n")
    if args.variant in ("internal_frontier_mines", "dexterity_internal_mines", "dexterity_survival_mines", "dexterity_energy_mines",
                        "iron_strength_mines", "iron_no_native_mines"):
        prior += ("\nIn addition to the stage entrance described above, replay stores real forward "
                  "handoffs between leaves within the joint final stage only, including surviving eight-kill "
                  "states before descent. Environment termination, final-goal success and already "
                  "completed episodes are excluded. These states share the existing stage-entry "
                  "buffer and are sampled uniformly over its valid slots with the unchanged replay "
                  "probability; there is no per-leaf quota or separate buffer. Reset routing skips "
                  "leaves already satisfied in the sampled state. Earlier stages keep their original "
                  "entry-only replay. Keep the same joint final stage, "
                  "rewards, observations and immutable floor-2 final goal.\n")
    if args.variant == "dexterity_survival_mines":
        prior += ("\nThis candidate changes only health_penalty_scale from 0.0 to 0.1 relative to dexterity_internal_mines. "
                  "The added reward is 0.1 * min(0, next_health - previous_health) in every phase, including "
                  "preparation, required combat and descent after eight kills. Native achievement and health-change "
                  "rewards remain enabled, so net HP loss is penalized more while HP recovery reward is unchanged. "
                  "This global penalty may improve survival or suppress necessary combat; neither effect is established "
                  "for this candidate. Compare eight-kill handoffs and final floor-2 success separately. "
                  "Keep the same initial five leaves, DEX upgrade, internal-entry replay and 800M budget; "
                  "do not add other reward or observation changes.\n")
    if args.variant == "dexterity_energy_mines":
        prior += ("\nThis candidate changes only energy_potential_scale from 0.0 to 0.1 relative to dexterity_internal_mines. "
                  "In every phase, Phi=0.1*min(player_energy,3) adds gamma*Phi(next)-Phi(previous); next potential is zero "
                  "on environment termination, current training-target success or an already completed target, before reset. "
                  "DEX and eight-kill internal handoffs do not end the joint final stage and do not zero the potential. "
                  "The discounted shaping sum over a complete episode is minus its initial potential, so repeated energy "
                  "recovery is not a reward loop. Energy and sleep/rest flags are already observed. SLEEP restores energy "
                  "but cannot be voluntarily cancelled; REST does not restore energy and energy zero alone does not force "
                  "NOOP. Sleep/rest remain ordinary legal actions. This tests energy-management learning; it does not "
                  "establish energy as the sole failure cause or guarantee improvement. Keep native rewards enabled, "
                  "health_penalty_scale=0.0, the same five initial leaves, three stages, DEX upgrade, internal-entry replay, "
                  "original observation, immutable floor-2 goal and 800M budget. Do not add other reward changes.\n")
    if args.variant == "survival_first_visit":
        prior = (EXPERIMENT / "survival_navigation/planner_prior.txt").read_text()
        prior += ("\nRelative to the completed survival_navigation configuration, this candidate only adds "
                  "a training reward for the first visit to each floor-0 tile in an episode. Both the previous "
                  "and next state must be on floor 0, and the transition must not terminate the episode or "
                  "current training target. The coefficient is 0.005*max(0,1-global_frames/400000000), "
                  "with no such bonus from 400M onward. A training-only 48x48 Boolean visited map marks the "
                  "starting tile, persists across rollouts/internal leaf handoffs, and resets on episode, "
                  "stage or planner-split resets; fresh/frontier resets mark their new starting tile. "
                  "The map and coordinates are never added to the policy observation. Evaluation receives "
                  "no exploration bonus or visited map. Keep the original MLP, gamma=0.99, gae_lambda=0.8, "
                  "native rewards, health_penalty_scale=0.1, goal bonus 5, initial single navigation leaf, "
                  "800M budget and immutable floor-1 goal. Keep existing planner decision rules; do not "
                  "add memory or other changes. This tests early exploration, not an established benefit.\n")
    if args.variant == "dexterity_memory_combat":
        prior = (EXPERIMENT / "dexterity_damage/planner_prior.txt").read_text()
        prior += ("\nThis candidate changes only model_architecture to gru_memory relative to the completed "
                  "dexterity_damage run. Retain its existing native rewards and melee_damage_reward_scale=0.1, "
                  "health_penalty_scale=0.0, no goal-completion bonus, gamma=0.99 and gae_lambda=0.8. "
                  "The earlier embedded coarse-setting guidance describes its ancestry; the current DEXdamage "
                  "reward configuration remains authoritative. Each actor/critic combines its current Dense "
                  "features with its own shared GRU128 before the original phase heads. PPO uses complete "
                  "64-step environment sequences. Memory is preserved between rollouts and internal leaf "
                  "handoffs, including DEX upgrading into eight-kill combat in the same final stage. Episode, "
                  "fresh/frontier, stage and planner-split resets start with zero memory. Splits preserve shared "
                  "GRU/encoder parameters and Adam state while copying parent heads. Evaluation follows the "
                  "same memory rules and original stochastic policy. No visited map, exploration bonus, new "
                  "observation, health penalty, altered discount or finish bonus is added. Keep the same initial "
                  "four leaves, three stages, DEX-before-combat order, 800M budget and immutable floor-1 eight-kill "
                  "goal. Use the existing planner rules and fixed architecture. Navigation memory gains do not "
                  "establish a combat benefit; this candidate tests that transfer.\n")
    if args.variant == "survival_memory_long_horizon":
        prior = (EXPERIMENT / "survival_memory_navigation/planner_prior.txt").read_text()
        prior = prior.replace(
            "This candidate changes only model_architecture to gru_memory relative to survival_navigation.",
            "This candidate retains gru_memory and changes only gamma and gae_lambda relative to survival_memory_navigation.")
        prior = prior.replace(
            "Native rewards, health_penalty_scale=0.1, goal bonus 5, gamma=0.99, gae_lambda=0.8 and the 800M budget remain unchanged.",
            "Native rewards, health_penalty_scale=0.1, goal bonus 5 and the 800M budget remain unchanged; gamma=0.997 and gae_lambda=0.95 replace the original 0.99/0.8 settings.")
        prior = prior.replace(
            "This tests whether observation history improves navigation; improvement is not established.",
            "This tests whether recurrent memory and longer credit assignment complement one another; a combined benefit is not established.")
        prior += ("\nKeep the original single navigation leaf, observation, recurrent PPO/reset semantics and "
                  "planner rules. No first-visit bonus, other reward change or additional mechanism is introduced.\n")
    if args.variant == "dexterity_memory_mines":
        prior = (EXPERIMENT / "dexterity_survival_mines/planner_prior.txt").read_text()
        prior += ("\nThis candidate changes only model_architecture to gru_memory relative to the completed "
                  "dexterity_survival_mines run. Its actual health_penalty_scale=0.1 and final-stage internal-entry "
                  "replay remain authoritative over earlier ancestry descriptions above. Each actor/critic combines "
                  "its current Dense features with its own shared GRU128 before the original phase heads. PPO uses "
                  "complete 64-step environment sequences. Memory is preserved across rollouts and living internal "
                  "handoffs from DEX upgrading to combat and from eight kills to descent in the joint final stage. "
                  "Episode, fresh/frontier, stage and planner-split resets start with zero memory; replay states do "
                  "not include their earlier histories. Splits preserve shared GRU/encoder parameters and Adam "
                  "state while copying parent heads. Evaluation uses the same recurrent stochastic policy. Keep "
                  "the same original observation, five initial leaves, three stages, uniform replay buffer, native "
                  "rewards, gamma=0.99, gae_lambda=0.8, 800M budget and immutable floor-2 goal. No goal-completion "
                  "bonus, melee-damage shaping, energy potential, first-visit reward or other mechanism is added. "
                  "Use existing planner rules and the fixed architecture. This independent development candidate "
                  "tests whether memory helps final Mines success; improvement is not established.\n")
    prior_path = output / "planner_prior.txt"
    prior_path.write_text(prior)
    jobs = Queue()
    records = []
    for task in args.tasks:
        for seed in args.seeds:
            directory = output / task / f"s{seed}"
            directory.mkdir(parents=True, exist_ok=False)
            config = json.loads((CANDIDATES / f"{task}.s0.config.json").read_text())
            config.update(seed=seed, evaluation_seed=int(config["evaluation_seed"]) + 10000 * seed)
            config.update(reward_clip=None, kill_progress_scale=8.0,
                          retain_frontier_on_split=True, planner_stop_frames=400_000_000,
                          planner_fresh_context=True)
            skills = json.loads((CANDIDATES / f"{task}.json").read_text())
            if args.variant == "native_diamond":
                config.update(add_native_reward=True, health_penalty_scale=0.0)
            if args.variant == "chest_route":
                skills = json.loads((EXPERIMENT / "candidates/planner/chest_diamond.json").read_text())
            if args.variant in ("damage_reward", "dexterity_damage", "dexterity_finish"):
                config["melee_damage_reward_scale"] = 0.1
            if args.variant == "long_horizon":
                config.update(gamma=0.995, gae_lambda=0.95, frontier_reset_probability=0.5)
            if args.variant in ("native_navigation", "hydrated_navigation", "navigation_split",
                                "survival_navigation", "survival_navigation_split", "survival_long_horizon", "survival_memory_navigation",
                                "cnn_navigation", "cnn_survival_navigation"):
                skills = json.loads((ROOT / "assets/craftax/initial/enter_dungeon.json").read_text())
                config.update(add_native_reward=True, health_penalty_scale=0.0,
                              goal_completion_bonus=5.0)
            if args.variant in ("survival_navigation", "survival_navigation_split", "survival_long_horizon", "survival_memory_navigation", "cnn_survival_navigation"):
                config["health_penalty_scale"] = 0.1
            if args.variant == "survival_long_horizon":
                config.update(gamma=0.997, gae_lambda=0.95)
            if args.variant == "survival_memory_navigation":
                config["model_architecture"] = "gru_memory"
            if args.variant in ("cnn_navigation", "cnn_survival_navigation"):
                config["model_architecture"] = "scene_cnn"
            if args.variant in ("navigation_split", "survival_navigation_split", "dexterity_combat", "dexterity_mines"):
                initial_spec = "navigation_split" if args.variant == "survival_navigation_split" else args.variant
                skills = json.loads((EXPERIMENT / f"candidates/planner/{initial_spec}.json").read_text())
            if args.variant in ("dexterity_damage", "dexterity_finish"):
                skills = json.loads((EXPERIMENT / "candidates/planner/dexterity_combat.json").read_text())
            if args.variant in ("dexterity_internal_mines", "dexterity_survival_mines", "dexterity_energy_mines"):
                skills = json.loads((EXPERIMENT / "candidates/planner/dexterity_mines.json").read_text())
            if args.variant == "dexterity_survival_mines":
                config["health_penalty_scale"] = 0.1
            if args.variant == "dexterity_energy_mines":
                config["energy_potential_scale"] = 0.1
            if args.variant in ("iron_strength_combat", "iron_strength_mines", "iron_no_native_combat", "iron_no_native_mines",
                                "iron_survival_combat"):
                iron_spec = args.variant.replace("iron_no_native_", "iron_strength_").replace("iron_survival_", "iron_strength_")
                skills = json.loads((EXPERIMENT / f"candidates/planner/{iron_spec}.json").read_text())
            if args.variant in ("iron_no_native_combat", "iron_no_native_mines", "iron_survival_combat"):
                config["add_native_reward"] = False
            if args.variant == "iron_survival_combat":
                config["health_penalty_scale"] = 0.1
            if args.variant in ("internal_frontier_mines", "dexterity_internal_mines", "dexterity_survival_mines", "dexterity_energy_mines",
                                "iron_strength_mines", "iron_no_native_mines"):
                config["replay_internal_skill_entries"] = True
            if args.variant == "hydrated_navigation":
                config["hydration_potential_scale"] = 0.1
            if args.variant == "chest_xor":
                skills = json.loads((EXPERIMENT / "candidates/planner/chest_xor.json").read_text())
                config.update(graduation_success_rate=0.9, adaptive_frontier_replay=True,
                              chest_open_reward_scale=0.1)
            if args.variant in ("joint_frontier", "internal_frontier_mines"):
                skills = json.loads((EXPERIMENT / "candidates/learner/mines_joint_final.json").read_text())
            if args.variant == "combat_finish":
                skills = json.loads((EXPERIMENT / "candidates/planner/combat_finish.json").read_text())
            if args.variant in ("combat_finish", "combat_inherit", "dexterity_finish"):
                config["goal_completion_bonus"] = 5.0
            if args.variant == "combat_bridge":
                combat_index = next(i for i, skill in enumerate(skills["skills"])
                                    if skill["reward"]["progress"]["type"] == "current_level_kills")
                bridge = deepcopy(skills["skills"][combat_index])
                bridge["name"] = "defeat_four_dungeon_monsters"
                bridge["success_condition"] = {"type": "all", "conditions": [
                    {"type": "player_level_equals", "level": 1},
                    {"type": "current_level_kills_at_least", "kills": 4}]}
                skills["skills"].insert(combat_index, bridge)
            if args.variant == "survival_first_visit":
                survival = EXPERIMENT / "survival_navigation" / task / "s0"
                config = json.loads((survival / "config.json").read_text())
                config.update(seed=seed, evaluation_seed=int(config["evaluation_seed"]) + 10000 * seed,
                              first_visit_reward_scale=0.005, first_visit_decay_frames=400_000_000)
                skills = json.loads((survival / "skills.json").read_text())
            if args.variant == "dexterity_memory_combat":
                damage = EXPERIMENT / "dexterity_damage" / task / "s0"
                config = json.loads((damage / "config.json").read_text())
                config.update(seed=seed, evaluation_seed=int(config["evaluation_seed"]) + 10000 * seed,
                              model_architecture="gru_memory")
                skills = json.loads((damage / "skills.json").read_text())
            if args.variant == "survival_memory_long_horizon":
                memory = EXPERIMENT / "survival_memory_navigation" / task / "s0"
                config = json.loads((memory / "config.json").read_text())
                config.update(seed=seed, evaluation_seed=int(config["evaluation_seed"]) + 10000 * seed,
                              gamma=0.997, gae_lambda=0.95)
                skills = json.loads((memory / "skills.json").read_text())
            if args.variant == "dexterity_memory_mines":
                survival = EXPERIMENT / "dexterity_survival_mines" / task / "s0"
                config = json.loads((survival / "config.json").read_text())
                config.update(seed=seed, evaluation_seed=int(config["evaluation_seed"]) + 10000 * seed,
                              model_architecture="gru_memory")
                skills = json.loads((survival / "skills.json").read_text())
            (directory / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            (directory / "skills.json").write_text(json.dumps(skills, indent=2) + "\n")
            records.append(dict(task=task, seed=seed, directory=str(directory)))
            jobs.put((task, seed, directory))
    (output / "jobs.json").write_text(json.dumps(records, indent=2) + "\n")

    def worker(gpu):
        codes = []
        while True:
            try:
                task, seed, directory = jobs.get_nowait()
            except Empty:
                break
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), JAX_PLATFORMS="cuda",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false", OPENBLAS_NUM_THREADS="1",
                       OMP_NUM_THREADS="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
            command = ["taskset", "-c", f"{gpu*16}-{gpu*16+15}", sys.executable, "-u",
                       "-m", "beat.craftax.adaptive", "--config", str(directory / "config.json"),
                       "--skills", str(directory / "skills.json"), "--output-dir", str(directory),
                       "--planner-prior", str(prior_path), "--codex-model", "gpt-5.6-sol",
                       "--codex-reasoning-effort", "xhigh", "--codex-proxy", "http://127.0.0.1:7891"]
            with (directory / "train.log").open("w") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=log)
                print(f"START variant={args.variant} task={task} seed={seed} gpu={gpu} pid={process.pid}", flush=True)
                code = process.wait()
            print(f"FINISH variant={args.variant} task={task} seed={seed} gpu={gpu} exit_code={code}", flush=True)
            codes.append(code)
            if code:
                break
        return codes

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        codes = [code for group in executor.map(worker, args.gpus) for code in group]
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
