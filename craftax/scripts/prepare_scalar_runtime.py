"""Prepare the released SCALAR learner with compatibility and matched-game patches."""
from __future__ import annotations

import ast
import fcntl
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/scalar_upstream"
RUNTIME = ROOT / "runs/scalar_runtime"
BENCHMARK = ROOT / "third_party/craftax/craftax"


def function_text(source, name):
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
    return "\n".join(source.splitlines()[node.lineno-1:node.end_lineno]) + "\n"


def prepare():
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    lock = (RUNTIME.parent / "scalar_prepare.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    marker = RUNTIME / "COGROW_READY_V1.json"
    if marker.exists():
        return RUNTIME
    RUNTIME.mkdir(exist_ok=True)
    archives = UPSTREAM / "source_archives"
    for filename, destination in (("flow-rl.tar.gz", RUNTIME), ("craftax-flow.tar.gz", RUNTIME / "Craftax")):
        with tarfile.open(archives / filename) as archive:
            for member in archive.getmembers():
                parts = Path(member.name).parts[1:]
                if not parts or ".." in parts or member.issym() or member.islnk():
                    continue
                member.name = str(Path(*parts))
                archive.extract(member, destination)
    fork = RUNTIME / "Craftax/craftax"
    # The benchmark constants have identical game values and lazy texture loading.
    shutil.copy2(BENCHMARK / "craftax/constants.py", fork / "craftax/constants.py")
    shutil.copy2(BENCHMARK / "environment_base/spaces.py", fork / "environment_base/spaces.py")
    for name in ("craftax_flow_symbolic_env.py", "craftax_symbolic_env.py"):
        p = fork / "craftax/envs" / name
        text = p.read_text().replace("from gymnax.environments import spaces, environment",
                                     "from craftax.environment_base import spaces")
        p.write_text(text)
    game = fork / "craftax/game_logic.py"
    text = game.read_text()
    benchmark_game = (BENCHMARK / "craftax/game_logic.py").read_text()
    text = text.replace(function_text(text, "add_items_from_chest"),
                        function_text(benchmark_game, "add_items_from_chest"))
    game.write_text(text)
    local_categorical = function_text(
        (ROOT / "third_party/craftax_baselines/models/actor_critic.py").read_text(), "Categorical")
    (RUNTIME / "flowrl/distributions.py").write_text(
        "import jax\nimport jax.numpy as jnp\nfrom typing import NamedTuple\n\n" + local_categorical)
    models = RUNTIME / "flowrl/models/actor_critic.py"
    models.write_text(models.read_text().replace("import distrax", "from flowrl import distributions as distrax"))
    source = (RUNTIME / "flowrl/ppo_flow_w_reset.py").read_text()
    training = function_text(source, "Transition") + "\n" + function_text(source, "make_train")
    needle = "        # runner_state, metric = jax.lax.scan("
    training = training.replace(needle,
        '        if config.get("RETURN_RUNNER_STEP", False):\n'
        "            return runner_state, _update_step\n\n" + needle, 1)
    header = '''import importlib.util
import jax
import jax.numpy as jnp
import numpy as np
import optax
from typing import NamedTuple
from flax.training.train_state import TrainState
from craftax.craftax_env import make_craftax_flow_env_from_name
from .models.actor_critic import (ActorCritic, ActorCriticConv, ActorCriticMoE,
    ActorCriticMoEImproved, ActorCriticMoEFrameStack, ActorCriticMoEShared, ActorCriticMoEGV)
from .wrappers import LogWrapper, OptimisticResetVecEnvWrapper, BatchEnvWrapper, AutoResetEnvWrapper
'''
    (RUNTIME / "flowrl/cogrow_training.py").write_text(header + "\n" + training)
    marker.write_text(json.dumps(dict(
        learner_commit="e0d940fc2b193d1d884038b8139d77cffbc7b6e2",
        environment_commit="96cd5e1706d02b09500e28d7498e635e578e4815",
        changes=["expose unmodified PPO update for checkpointed chunks",
                 "equivalent categorical and space operations; lazy textures",
                 "use benchmark chest RNG/loot implementation",
                 "omit upstream CLI, remote logging, obsolete Orbax interface"]), indent=2) + "\n")
    return RUNTIME


def make_task_module(task, destination):
    runtime = prepare()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    if task != "collect_diamond":
        source = (runtime / "paper_experiments/craftax_enter_gnomish_shared1/1.py").read_text()
        count = {"enter_dungeon": 10, "unlock_gnomish_ladder": 12, "enter_gnomish_mines": 13}[task]
        lines = []
        for node in ast.parse(source).body:
            match = re.match(r"task_(\d+)_", node.name) if isinstance(node, ast.FunctionDef) else None
            if match and int(match.group(1)) >= count:
                continue
            lines.append("\n".join(source.splitlines()[node.lineno-1:node.end_lineno]))
        destination.write_text("\n\n".join(lines) + "\n")
        provenance = dict(source="paper_experiments/craftax_enter_gnomish_shared1/1.py",
                          selection=f"First {count} published stages, through requested goal")
    else:
        sys.path.insert(0, str(runtime))
        from flowrl.skill_depenency_resolver_new import SkillDependencyResolver
        skills = json.loads((runtime / "resources/craftax_knowledgebase_verified_with_code.json").read_text())["skills"]
        by_name = {s["skill_name"]: s for s in skills}
        wrapped = {name: dict(skill_with_consumption=s, functions=s["functions"]) for name, s in by_name.items()}
        plan = SkillDependencyResolver(wrapped).resolve_dependencies("Collect Diamond", inline_ephemeral=True)
        names = list(dict.fromkeys(name for name, count in plan))
        steps = []
        for name, count in plan:
            code = by_name[name]["functions"].strip().removeprefix("```python").removesuffix("```").strip()
            functions = [function_text(code, f) for f in ("task_is_done", "task_reward")]
            steps.append(dict(skill_name=name, count=count, functions=functions))
        # Use the author's code generator without importing its obsolete checkpoint API.
        source = (runtime / "flowrl/parallel/training_setup.py").read_text()
        namespace = dict(Dict=dict, List=list, re=re)
        exec(function_text(source, "generate_module_with_remapping"), namespace)
        global_to_local = dict(enumerate(range(len(names))))
        target_index = names.index("Collect Diamond")
        generated = namespace["generate_module_with_remapping"](
            "Collect Diamond", dict(execution_plan=steps,
                                   dependency_expert_map={name: i for i, name in enumerate(names)}),
            global_to_local, global_to_local, target_index)
        destination.write_text(generated)
        provenance = dict(source="resources/craftax_knowledgebase_verified_with_code.json",
                          planner="author SkillDependencyResolver; inline_ephemeral=True",
                          execution_plan=plan,
                          note="Full Craftax Diamond extension; not the paper's Classic Diamond task.")
    destination.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    return destination


def make_full_diamond_published_module(destination):
    """Adapt the published Diamond chain's interfaces, preserving its plan and rewards."""
    import hashlib
    runtime = prepare()
    source_path = runtime / "paper_experiments/craftax_classic_diamond_shared1/0.py"
    source = source_path.read_text()
    text = source.replace("from craftax.craftax_classic.constants import *",
                          "from craftax.craftax.constants import *")
    text = text.replace("from craftax.craftax_classic.envs.craftax_state import Inventory",
                        "from craftax.craftax.craftax_state import Inventory")
    # Full Craftax supplies floor/kills arguments in addition to the Classic API.
    text = text.replace("closest_blocks_prev, player_intrinsics,",
                        "closest_blocks_prev, player_level, monsters_killed, player_intrinsics,")
    text = text.replace("closest_blocks_prev, player_intrinsics_diff,",
                        "closest_blocks_prev, player_level_diff, monsters_killed_diff, player_intrinsics_diff,")
    for tier, name, achievement in ((1, 'wood', 'MAKE_WOOD_PICKAXE'),
                                    (2, 'stone', 'MAKE_STONE_PICKAXE'),
                                    (3, 'iron', 'MAKE_IRON_PICKAXE')):
        # Classic retains separate binary tools; Full Craftax has one tier-valued tool.
        text = text.replace(f"inventory.{name}_pickaxe >= n", f"inventory.pickaxe >= {tier}")
        text = text.replace(f"inventory_diff.{name}_pickaxe",
                            f"achievements_diff[Achievement.{achievement}.value]")
    assert 'craftax_classic' not in text
    assert not re.search(r'inventory(?:_diff)?\.(?:wood|stone|iron)_pickaxe', text)
    ast.parse(text)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.read_text() != text:
        raise FileExistsError(f"different existing Diamond module: {destination}")
    destination.write_text(text)
    names = ['Collect Wood', 'Make Wooden Pickaxe', 'Collect Wood', 'Mine Stone',
             'Make Stone Pickaxe', 'Mine Stone', 'Collect Wood', 'Mine Stone',
             'Collect Coal', 'Collect Iron', 'Make Iron Pickaxe', 'Collect Diamond']
    counts = [3, 1, 3, 1, 1, 1, 3, 3, 1, 1, 1, 1]
    provenance = dict(
        source=source_path.relative_to(ROOT.parent).as_posix(), source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        variant='Published SCALAR shared1 Diamond skill module adapted to Full Craftax',
        execution_plan=list(zip(names, counts)), online_llm_refinement=False,
        changes=['Full Craftax import paths and callback signatures',
                 'Binary pickaxe completion translated to Full Craftax tool tiers',
                 'Binary pickaxe increments translated to matching achievement increments'],
        preserved=['All 12 stages, resource targets, reward coefficients and expert sharing IDs',
                   'Full Craftax game, random world distribution and diamond inventory success predicate'],
        supersedes='Unrefined Full Craftax KB/resolver chain with 27 stages and unnecessary mandatory mine descent',
        note='Environment adaptation of a published fixed prior; not the full SCALAR online refinement pipeline.')
    destination.with_suffix('.json').write_text(json.dumps(provenance, indent=2) + '\n')
    return destination


if __name__ == "__main__":
    print(prepare())
