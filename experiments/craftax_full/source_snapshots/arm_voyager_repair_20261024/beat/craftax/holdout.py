"""Shared contracts for two-cohort frozen-policy Craftax evaluation."""
import math

WORLD_SEEDS = (100_000_000, 100_010_000)
EPISODES = 1024


def validate_world_seeds(world_seeds):
    seeds = tuple(world_seeds)
    if (len(seeds) != 2 or len(set(seeds)) != 2
            or any(type(seed) is not int or not 0 <= seed < 2**32-1 for seed in seeds)):
        raise ValueError("provide two distinct integer world seeds in [0, 2**32-2]")
    return seeds


def validate_result(result, world_seeds=WORLD_SEEDS):
    seeds = validate_world_seeds(world_seeds)
    index = result["holdout_index"]
    if index not in (0, 1) or result["world_seed"] != seeds[index]:
        raise ValueError("unexpected holdout world seed")
    if result["episodes"] != EPISODES or len(result["worlds"]) != EPISODES:
        raise ValueError("incomplete holdout episode count")
    if sorted(w["episode_index"] for w in result["worlds"]) != list(range(EPISODES)):
        raise ValueError("duplicate or missing holdout world indices")
    if any(type(w["success"]) is not bool for w in result["worlds"]):
        raise ValueError("world success must be boolean")
    hits = sum(w["success"] for w in result["worlds"])
    expected_rate = hits/EPISODES
    if (hits != result["successes"]
            or not math.isfinite(result["success_rate"])
            or abs(result["success_rate"]-expected_rate) > 1e-8+1e-5*abs(expected_rate)):
        raise ValueError("holdout summary disagrees with world results")
