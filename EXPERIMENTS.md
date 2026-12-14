# Experiment guide

All four paper environments share the [root launcher](run.py). Run commands from the repository root. The domain directories contain simulator bindings, task definitions, native implementations and archived evidence.

## Launch an experiment

```sh
ENV=robocasa
python run.py list --env "$ENV"
python run.py --env "$ENV" --dry-run
python run.py --env "$ENV"
```

The last command starts the full training budget and evaluates the selected checkpoint. Substitute `minecraft`, `craftax`, `robocasa` or `language_table` for `ENV`. Select a task and a baseline with `--task` and `--method`.

| Environment | Methods in the launcher | Evaluation default |
| --- | --- | ---: |
| Minecraft | `cogrow`, `frozen` and `point` (the last two support evaluation only) | 32 episodes |
| Full Craftax | `cogrow`, `fixed`, `ppo`, `pqn`, `ppo_rnn`, `weak_prior` | 1,024 worlds |
| RoboCasa | `cogrow`, `ppo-prior`, `pqn-ac`, `ppo` | 64 episodes |
| Language Table | `cogrow`, `ppo`, `sac` | 64 episodes |

Training and evaluation share the same [run plan](cogrow_core/runner.py). Each environment [adapter](cogrow_core/routing/) supplies its task catalog, training stages and checkpoint selection rules. Simulator processes use separate Python environments.

### Paths and checkpoints

- The default run directory is `runs/<env>/<task>/<method>/seed-<n>/`. In the full workflow, `--output DIR` puts training in `DIR/train/` and evaluation in `DIR/evaluate/`.
- With `train` or `evaluate` alone, `--output` specifies that stage's exact directory. By default, `evaluate` reads the matching training run. Set `--checkpoint` to evaluate a custom run.
- Each `evaluation.json` records `env`, `task`, `method`, `seed`, `checkpoint`, `episodes`, `successes` and `success_rate` (a fraction from 0 to 1), plus simulator-specific metrics. Use a new evaluation directory for each repeat.

```sh
python run.py train --env language_table --task block_to_block --output runs/blocks/train
python run.py evaluate --env language_table --task block_to_block \
  --checkpoint runs/blocks/train --episodes 128 --output runs/blocks/evaluate
```

### Paper protocols

- **Minecraft.** The 30-task experiment trains the bottleneck controllers on the supplied skill trees. The PPO schedule selects a phase for each ten-update visit, with a cumulative budget of 30 updates. The `frozen` and `point` baselines evaluate the pretrained controller directly.
- **Craftax.** CoGrow and `fixed` select a checkpoint and its skill tree from the same development run. The four native baselines train one policy across the goals under `all-goals/` and select the checkpoint for each evaluation goal independently.
- **RoboCasa.** The [nine-task recipes](experiments/robocasa_paper/README.md) use training seed 0. The launcher handles task-specific continuations. For separate evaluation, `--seed` selects a held-out seed block. The paper reports final **training** success. The independent evaluation reports fresh episode outcomes.
- **Language Table.** Evaluation restores the saved policy and its matching curriculum. The appendix reports three seeds for each of four tasks.

## Setup

Create a separate Python environment in `.venvs/<env>/` for each simulator you use. The launcher selects it from `--env`. To use an existing installation, set `COGROW_PYTHON_MINECRAFT`, `COGROW_PYTHON_CRAFTAX`, `COGROW_PYTHON_ROBOCASA` or `COGROW_PYTHON_LANGUAGE_TABLE` to the interpreter path. Otherwise, the launcher falls back to its current Python.

| Environment | Installation |
| --- | --- |
| Minecraft | Run `python scripts/fetch_dependencies.py minecraft`, install the [requirements](minecraft/requirements.txt) and run `python -m pip install -e minecraft/third_party/MineStudio`. Install Java 8 and the renderer. The default PPO configuration uses four CUDA devices. Set `COGROW_MINECRAFT_JAR` and `COGROW_STEVE_MODEL` to the engine JAR and STEVE-1 model directory. For PPO, set `COGROW_MINECRAFT_INITIAL_CHECKPOINT` to the initial VPT checkpoint. |
| Craftax | Use Python 3.11, `python -m pip install -r craftax/requirements.txt` and a compatible JAX GPU backend. |
| RoboCasa | Follow the [nine-task simulator and kitchen asset guide](experiments/robocasa_paper/README.md#installation), including the official kitchen assets. |
| Language Table | Run `python scripts/fetch_dependencies.py language_table`, install the [requirements](language_table/requirements.txt) and run `python -m pip install --no-deps -e language_table/third_party/language-table`. |

Online planning requires an authenticated Codex CLI, `codex-code-mode-host` and Linux `bwrap`.

Planning can use an explicit proxy via `COGROW_PROXY`. Minecraft records local results by default. To enable optional online tracking, install SwanLab, configure its credentials and set `COGROW_SWANLAB_MODE=online`.

## Recorded results

The following commands read the checked-in CSV records, average over seeds within each task and report the unweighted mean across tasks. Add `--env` to inspect task-level rates.

```sh
python run.py results
python run.py results --env robocasa
```

### Source and evidence

| Paper experiment | Code and settings | Results |
| --- | --- | --- |
| Minecraft, 30 item-acquisition tasks | [Training schedule](cogrow_core/training/minecraft.py), [phase evaluation](cogrow_core/evaluation/minecraft.py), [baseline runners](minecraft/runtime/Minecraft/), [30 task specifications](minecraft/assets/minecraft/specs/) | [Per-task records](minecraft/results/minecraft_all_results.csv) and [tier averages](minecraft/results/minecraft_summary.csv) |
| Minecraft, six-task planner comparison | [Point and tree evaluation](minecraft/cogrow/minecraft/run.py), [Chain and Code harnesses](minecraft/cogrow/minecraft/structure_ablation.py), [per-phase PPO](minecraft/cogrow/minecraft/rl_finetune.py) | [Success rates as reported in the paper](minecraft/results/planner_ablation.csv) |
| Full Craftax, four goals and three seeds | [Adaptive training](cogrow_core/training/craftax.py), [native and planner baselines](craftax/cogrow/craftax/), [SCALAR](craftax/scripts/run_selected_scalar.py), [run settings](craftax/settings/) | [Held-out tests at 800M frames](craftax/results/final_test_per_seed_800M.csv) and [development curves](craftax/results/development_curves.csv). The CoGrow run family has the identifier `v2`. |
| Craftax diamond case study, seed 2 | [Planner prompts and decisions](craftax/prompts/diamond_seed2/planner.jsonl), [initial and final configurations](craftax/example_diamond_seed2/) | [Figure data](craftax/example_diamond_seed2/case_data.json) include 81 development evaluations and the four tree edits. The floor-dependent mining split (C) is marked at 518M frames. |
| RoboCasa, nine kitchen tasks | [Training commands and task-specific recipes](experiments/robocasa_paper/README.md) for CoGrow, fixed-prior PPO, PPO and PQN-AC | The [nine-task release](experiments/robocasa_paper/) includes the archived training success measurements. The separate [four-task archive](robocasa/results/) records an earlier study with independent test episodes. |
| Language Table, four tasks and three seeds | [Training](cogrow_core/training/language_table.py), [planner](language_table/cogrow/language_table/planner.py), [initial specifications](language_table/evidence/initial_specs/) | [36 evaluation records](language_table/evidence/table8_records.csv) for CoGrow, fixed-specification PPO and SAC at 9,961,472 steps. CoGrow is recorded as `adaptive`. |

The repository includes source, configurations and recorded results. Minecraft requires the external game and pretrained controller assets. Some historical Minecraft baselines have only aggregate records. Checkpoint files are distributed separately where available. The archived Language Table development histories identify the paper evaluation step. The RoboCasa nine-task averages measure success during training.


<details>
<summary>Optional archive · Evaluate earlier RoboCasa checkpoints</summary>

The [four-task evaluation](robocasa/evaluate.py) uses a separate archive of 20 checkpoints. If you have extracted it to `../cogrow-archive`, run these commands from the repository root.

```sh
python robocasa/scripts/import_atomic_weights.py ../cogrow-archive/robocasa/weights
python robocasa/evaluate.py --run 00_StartCoffeeMachine_cogrow --output runs/coffee_eval.json
```

</details>
