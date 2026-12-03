"""Select the November paper runtime before importing the learner or task adapter."""
import json
import sys
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOMAIN = HERE.parents[1] / "robocasa"
# Retain the seed allocation from the original twelve-task schedule.
TEST_SEED_INDEX = {
    "StartCoffeeMachine": 0, "TurnOffMicrowave": 1, "CloseDrawer": 2,
    "TurnOnMicrowave": 3, "OpenDrawer": 4, "OpenMicrowave": 5,
    "CloseMicrowave": 6, "TurnOnStove": 9, "TurnOffStove": 10,
}
TASKS = tuple(TEST_SEED_INDEX)
FRESH = {
    ("OpenMicrowave", "cogrow"): ("microwave", 800_000),
    ("TurnOffStove", "cogrow"): ("stove", 1_000_000),
    ("TurnOffStove", "ppo-prior"): ("stove_prior", 1_000_000),
}
TWO_STAGE = {"OpenDrawer", "TurnOnStove"}
EXTENSIONS = {
    "OpenDrawer": "doors", "OpenMicrowave": "doors", "CloseMicrowave": "doors",
    "TurnOnStove": "on", "TurnOffStove": "off",
}
_active_task = None


def activate(task):
    """Add only task-specific overrides to the released RoboCasa package."""
    global _active_task
    if task not in TASKS:
        raise ValueError(f"Unknown paper task: {task}")
    if _active_task is not None:
        if _active_task != task:
            raise RuntimeError("Launch each task in a fresh Python process.")
        return
    sys.path.insert(0, str(DOMAIN))
    for name in ("robocasa", "robotics"):
        package = import_module(f"cogrow.{name}")
        extensions = HERE / "runtime" / "cogrow" / name
        package.__path__.insert(0, str(extensions))
        if name == "robocasa" and task in EXTENSIONS:
            package.__path__[:0] = [str(extensions / EXTENSIONS[task]), str(extensions / "extended")]
    _active_task = task


def settings(task):
    return json.loads((HERE / "configs" / f"{task}.json").read_text(encoding="utf-8"))


def set_prior(task, experiment):
    prior = json.loads((HERE / "priors" / f"{task}.json").read_text(encoding="utf-8"))
    experiment["initial_weights"] = prior["weights"]


def environment_class(task):
    if task in ("StartCoffeeMachine", "TurnOffMicrowave"):
        from cogrow.robocasa.button_environment import ButtonFrontierRobocasaEnv
        return ButtonFrontierRobocasaEnv
    if task == "CloseDrawer":
        from cogrow.robocasa.adaptive_environment import AdaptiveRobocasaEnv
        return AdaptiveRobocasaEnv
    if task == "TurnOnMicrowave":
        from cogrow.robocasa.microwave_frontier_environment import MicrowaveFrontierRobocasaEnv
        return MicrowaveFrontierRobocasaEnv
    if task in ("OpenDrawer", "CloseMicrowave", "OpenMicrowave"):
        from cogrow.robocasa.door_environment import FreshDrawerEnv, MicrowaveDoorEnv
        return FreshDrawerEnv if task == "OpenDrawer" else MicrowaveDoorEnv
    if task == "TurnOnStove":
        from cogrow.robocasa.stove_on_environment import StoveKnobEnv
        return StoveKnobEnv
    if task == "TurnOffStove":
        from cogrow.robocasa.stove_off_environment import StoveOffEnv
        return StoveOffEnv
    raise ValueError(f"Unknown paper task: {task}")
