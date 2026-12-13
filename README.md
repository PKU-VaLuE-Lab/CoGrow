# CoGrow

**Agentic Co-Evolution for Mastering Long-Horizon Tasks**

[Project page](https://pku-value-lab.github.io/CoGrow-homepage/) · [Paper](https://pku-value-lab.github.io/CoGrow-homepage/CoGrow.pdf) · [Watch the five-minute video](https://pku-value-lab.github.io/CoGrow-homepage/#video) · [Download MP4](https://pku-value-lab.github.io/CoGrow-homepage/CoGrow.mp4)

CoGrow is an agentic framework in which the planner and its controllers co-evolve through closed-loop task execution. When a skill repeatedly fails, CoGrow trains its controller on the states where it gets stuck. If progress stalls, the planner can split that skill into stages or choose a different skill for each situation. The affected controllers learn the revised skills, and CoGrow tests the new planner and controllers together on the complete task.

![How CoGrow uses execution feedback to revise a skill tree and train its controllers](assets/cogrow-overview.png)

## Experiments

| Environment | Paper result | Data |
| --- | --- | --- |
| Minecraft | 58.6% average success across 30 item-acquisition tasks | [Task results](minecraft/results/minecraft_all_results.csv) |
| Full Craftax | 40.13% average held-out success across four goals learned from scratch | [Per-seed results](craftax/results/final_test_per_seed_800M.csv) |
| RoboCasa | 72.36% average final training success across nine kitchen tasks | [Training protocol and results](experiments/robocasa_paper/) |
| Language Table | Higher success than fixed-specification PPO on three of four tabletop tasks | [Evaluation records](language_table/evidence/table8_records.csv) |

The [experiment guide](EXPERIMENTS.md) also links the six-task Minecraft ablation, the Craftax diamond case study and the recorded evaluation data.

## Train and evaluate

From the repository root, choose one environment. The same two commands train its default CoGrow task and evaluate the resulting controller.

```sh
ENV=robocasa    # minecraft, craftax, robocasa, or language_table
python run.py train    --env "$ENV"
python run.py evaluate --env "$ENV"
```

Use `python run.py list` to see each environment's tasks and methods. The first task listed is the default. To select a task or inspect the native commands without starting a simulator:

```sh
python run.py train --env robocasa --task OpenDrawer --dry-run
python run.py evaluate --env craftax --task collect_diamond --episodes 128 --dry-run
```

The launcher stores each run under `runs/<env>/<task>/<method>/seed-<n>/`. The default `evaluate` command reads the matching `train/` and writes to `evaluate/`. To use a custom training directory, pass `--output <dir>` to train and `--checkpoint <dir>` to evaluate. Relative paths start at the repository root. The four native Craftax baselines train one policy across all goals and share an `all-goals/` training directory. The RoboCasa paper recipes use learner seed 0 and select the appropriate continuation stages automatically.

## Setup

Clone the development branch with `git clone -b hkc https://github.com/PKU-VaLuE-Lab/CoGrow.git` and enter the repository. Each simulator has its own dependencies. Install them once in `.venvs/<env>/` and the launcher selects that interpreter whenever you change `--env`. To use an existing installation, set its interpreter path in `COGROW_PYTHON_MINECRAFT`, `COGROW_PYTHON_CRAFTAX`, `COGROW_PYTHON_ROBOCASA` or `COGROW_PYTHON_LANGUAGE_TABLE`. Otherwise the launcher uses its current Python.

| Environment | Installation |
| --- | --- |
| Minecraft | Install [requirements](minecraft/requirements.txt), fetch the pinned sources with `python scripts/fetch_dependencies.py minecraft`, then run `python -m pip install -e minecraft/third_party/MineStudio`. Install Java 8 and the renderer. Set `COGROW_MINECRAFT_JAR` and `COGROW_STEVE_MODEL` to the external assets. Bottleneck PPO also needs the initial VPT checkpoint configured by `COGROW_MINECRAFT_INITIAL_CHECKPOINT`. The `frozen` and `point` methods support evaluation only. |
| Craftax | Install [requirements](craftax/requirements.txt) with Python 3.11 and a compatible JAX GPU backend. |
| RoboCasa | Follow the [nine-task simulator and asset setup](experiments/robocasa_paper/README.md), using `.venvs/robocasa` for the virtual environment or setting its interpreter as described above. |
| Language Table | Fetch the simulator with `python scripts/fetch_dependencies.py language_table`, install [requirements](language_table/requirements.txt), then run `python -m pip install --no-deps -e language_table/third_party/language-table`. |

Online planner runs use an authenticated Codex CLI, `codex-code-mode-host`, and Linux `bwrap`. You can inspect the routing and print archived RoboCasa results before installing any simulator with `python run.py list` and `python experiments/robocasa_paper/report.py`.

## Code layout

| Directory | Contents |
| --- | --- |
| [routing](cogrow_core/routing/) | Environment selection, task names and native command arguments |
| [training](cogrow_core/training/) and [evaluation](cogrow_core/evaluation/) | Experiment scheduling, training loops and checkpoint evaluation |
| [algorithms](cogrow_core/algorithms/) | JAX PPO for Craftax, VPT PPO for Minecraft, shared SB3 policies and continuous-action PQN |
| [planning](cogrow_core/planning/) and [prompts](assets/prompts/) | Shared planner client and environment-specific prompt text |

The four domain directories retain simulator adapters, task definitions, measured results and the original entry points. The [experiment guide](EXPERIMENTS.md) maps these to the paper.

## Archived RoboCasa policies

The separate [four-task RoboCasa evaluation](robocasa/evaluate.py) uses an optional archive of 20 checkpoints. For an archive extracted alongside this repository in `../cogrow-archive`, run the following from the repository root.

```sh
python robocasa/scripts/import_atomic_weights.py ../cogrow-archive/robocasa/weights
python robocasa/evaluate.py --run 00_StartCoffeeMachine_cogrow --output runs/coffee_eval.json
```

## License

CoGrow uses the [MIT License](LICENSE). Bundled dependencies retain their [upstream licenses](THIRD_PARTY.md).
