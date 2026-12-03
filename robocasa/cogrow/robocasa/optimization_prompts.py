"""Select the prompt for a recorded PPO planner protocol."""
from cogrow_core.planning.prompts import read_prompt

ACTIVE_REFINEMENT = read_prompt("robocasa/optimization/active.txt")
CENSUS_REFINEMENT = read_prompt("robocasa/optimization/census.txt")
REWARD_CALIBRATION = read_prompt("robocasa/optimization/calibration.txt")


def select_contract(evidence, base, *, calibration=None):
    protocol = evidence.get("environment_prior", {}).get("optimization_protocol", {})
    variant = protocol.get("planner_prompt_variant", "conservative")
    if variant == "active":
        return base + ACTIVE_REFINEMENT
    if variant == "census":
        return base + CENSUS_REFINEMENT
    if variant == "calibrated" and calibration is not None:
        return base + CENSUS_REFINEMENT + calibration
    return base
