<h1 align="center">CoGrow: Agentic Co-Evolution for Mastering Long-Horizon Tasks</h1>

<p align="center">
  Kaichen He<sup>1</sup>, Siyuan Cao<sup>1</sup>, Zihao Wang<sup>1</sup>, Yitao Liang<sup>1</sup>, Zilong Zheng<sup>2</sup>, Yiwu Zhong<sup>1</sup><br>
  <sup>1</sup> Peking University &nbsp;·&nbsp; <sup>2</sup> Beijing Institute for General Artificial Intelligence
</p>

<p align="center">
  <a href="https://pku-value-lab.github.io/CoGrow-homepage/">Project page</a> · <a href="https://pku-value-lab.github.io/CoGrow-homepage/CoGrow.pdf">Paper</a> · <a href="#demo">Demo</a> · <a href="EXPERIMENTS.md">Experiments</a> · <a href="https://pku-value-lab.github.io/CoGrow-homepage/#citation">BibTeX</a>
</p>

**CoGrow** is an agentic framework in which the planner and its controllers co-evolve through closed-loop task execution. The planner organizes skills into an executable tree, and each controller maps observations and skill instructions to actions. CoGrow leverages execution feedback to guide both skill tree revisions and controller training.

## Demo

https://github.com/user-attachments/assets/655a61c2-93bc-4257-96a8-a452e27858b6

**0:00** Overview · **1:11** Method and results · **2:18** Craftax · **3:22** RoboCasa · **4:11** Minecraft

[Full HD video with English captions](https://pku-value-lab.github.io/CoGrow-homepage/#video) · [Download MP4](https://pku-value-lab.github.io/CoGrow-homepage/CoGrow.mp4)

<details>
<summary>About the six rollouts</summary>

Two rollouts per environment illustrate how the skill tree evolves. The highlighted node indicates the active skill. In Minecraft, we evaluated each tree with a frozen STEVE-1 controller under matched initial conditions. We aligned each revision with the corresponding training frame in a separate PPO run.

</details>

## How the planner and controllers co-evolve

![Execution feedback guides edits to the planner’s skill tree and training of the affected controllers.](assets/cogrow-overview.png)

1. **Bottleneck identification.** The planner analyzes full-task rollouts to identify skills or transitions that limit task completion.
2. **Controller learning.** CoGrow trains the corresponding controller with online PPO from states recorded at skill entry during full-task rollouts.
3. **Planner evolution.** When local learning plateaus and failures persist, the planner can decompose a skill into a sequence or introduce conditional branches. CoGrow trains the affected controllers on the revised skills and compares the original and revised agents on the full task.

## Results

| Environment | Tasks | Best baseline | CoGrow | Relative gain |
| --- | --- | ---: | ---: | ---: |
| [Minecraft](minecraft/results/minecraft_all_results.csv) | 30 item-acquisition tasks | MineEvolve · 53.6% | **58.6%** | +9.3% |
| [Full Craftax](craftax/results/final_test_per_seed_800M.csv) | 4 goals learned from scratch | PPO-RNN · 22.68% | **40.13%** | +76.9% |
| [RoboCasa](experiments/robocasa_paper/) | 9 kitchen tasks | PPO+prior · 59.62% | **72.36%** | +21.4% |

Minecraft and Craftax report average evaluation success. RoboCasa reports average final training success in simulated kitchens.

On a [six-task Minecraft subset](https://pku-value-lab.github.io/CoGrow-homepage/CoGrow.pdf#page=10), training the controllers alongside the evolving planner raises success from **56.8% to 67.7%**. On [Language Table](language_table/evidence/table8_records.csv), CoGrow outperforms fixed-specification PPO on three of four tasks.

## Train and evaluate

The `hkc` branch provides one [launcher](run.py) for all four environments. You can list the available tasks and print the recorded RoboCasa results before installing any simulator.

```sh
git clone -b hkc https://github.com/PKU-VaLuE-Lab/CoGrow.git
cd CoGrow
python run.py list
python experiments/robocasa_paper/report.py
```

After [setting up the simulator](#setup), change `ENV` to run its default task. The first task in each list is the default.

```sh
ENV=robocasa    # minecraft, craftax, robocasa, or language_table
python run.py train    --env "$ENV"
python run.py evaluate --env "$ENV"
```

Use `--task` to select a task and `--dry-run` to preview the commands without starting a simulator.

```sh
python run.py train --env robocasa --task OpenDrawer --dry-run
python run.py evaluate --env craftax --task collect_diamond --episodes 128 --dry-run
```

<details>
<summary>Run directories and checkpoints</summary>

The launcher stores each run in `runs/<env>/<task>/<method>/seed-<n>/`. Evaluation reads the matching `train/` directory and writes to `evaluate/`. For a custom directory, pair `train --output <dir>` with `evaluate --checkpoint <dir>`. Relative paths start at the repository root.

The four native Craftax baselines train one policy across all goals and share an `all-goals/` training directory. The RoboCasa paper recipes use learner seed 0 and select continuation stages automatically. Minecraft’s `frozen` and `point` methods support evaluation only.

</details>

## Setup

Create a separate Python environment in `.venvs/<env>/` for each simulator you use. The launcher selects it from `--env`. To use an existing installation, set `COGROW_PYTHON_MINECRAFT`, `COGROW_PYTHON_CRAFTAX`, `COGROW_PYTHON_ROBOCASA` or `COGROW_PYTHON_LANGUAGE_TABLE` to the interpreter path. Otherwise, the launcher falls back to its current Python.

| Environment | Installation |
| --- | --- |
| Minecraft | Run `python scripts/fetch_dependencies.py minecraft`, install the [requirements](minecraft/requirements.txt) and run `python -m pip install -e minecraft/third_party/MineStudio`. Install Java 8 and the renderer. Set `COGROW_MINECRAFT_JAR` and `COGROW_STEVE_MODEL` to the engine JAR and STEVE-1 model directory. For PPO, set `COGROW_MINECRAFT_INITIAL_CHECKPOINT` to the initial VPT checkpoint. |
| Craftax | Use Python 3.11, the [pinned dependencies](craftax/requirements.txt) and a compatible JAX GPU backend. |
| RoboCasa | Follow the [nine-task simulator and kitchen asset guide](experiments/robocasa_paper/README.md#installation), using `.venvs/robocasa` or setting the interpreter path above. |
| Language Table | Run `python scripts/fetch_dependencies.py language_table`, install the [requirements](language_table/requirements.txt) and run `python -m pip install --no-deps -e language_table/third_party/language-table`. |

Online planning requires an authenticated Codex CLI, `codex-code-mode-host` and Linux `bwrap`.

## Code layout

| Directory | Purpose |
| --- | --- |
| [Routing](cogrow_core/routing/) | Resolve environments, tasks and simulator arguments |
| [Training](cogrow_core/training/) and [evaluation](cogrow_core/evaluation/) | Schedule experiments, train controllers and evaluate checkpoints |
| [Algorithms](cogrow_core/algorithms/) | Implement JAX PPO, VPT PPO, shared SB3 policies and continuous-action PQN |
| [Planning](cogrow_core/planning/) and [prompts](assets/prompts/) | Connect the planner to environment-specific instructions |

<details>
<summary>Optional archive · Evaluate earlier RoboCasa checkpoints</summary>

The [four-task evaluation](robocasa/evaluate.py) uses a separate archive of 20 checkpoints. If you have extracted it to `../cogrow-archive`, run these commands from the repository root.

```sh
python robocasa/scripts/import_atomic_weights.py ../cogrow-archive/robocasa/weights
python robocasa/evaluate.py --run 00_StartCoffeeMachine_cogrow --output runs/coffee_eval.json
```

</details>

The [experiment guide](EXPERIMENTS.md) links the paper’s training recipes, evaluation records, Minecraft ablation and Craftax diamond case study.

## License

CoGrow is licensed under the [MIT License](LICENSE). Bundled dependencies retain their [upstream licenses](THIRD_PARTY.md).
