<h1 align="center">CoGrow: Agentic Co-Evolution for Mastering Long-Horizon Tasks</h1>

<p align="center">
  Kaichen He<sup>1</sup>, Siyuan Cao<sup>1</sup>, Zihao Wang<sup>1</sup>, Yitao Liang<sup>1</sup>, Zilong Zheng<sup>2</sup>, Yiwu Zhong<sup>1</sup><br>
  <sup>1</sup> Peking University &nbsp;·&nbsp; <sup>2</sup> Beijing Institute for General Artificial Intelligence
</p>

<p align="center">
  <a href="https://pku-value-lab.github.io/CoGrow-homepage/">Project page</a> · <a href="https://pku-value-lab.github.io/CoGrow-homepage/CoGrow.pdf">Paper</a> · <a href="#quick-start">Quick start</a> · <a href="#demo">Demo</a> · <a href="EXPERIMENTS.md">Experiments</a> · <a href="https://pku-value-lab.github.io/CoGrow-homepage/#citation">BibTeX</a>
</p>

**CoGrow** is an agentic framework in which the planner and its controllers co-evolve through closed-loop task execution. The planner organizes skills into an executable tree, and each controller maps observations and skill instructions to actions. CoGrow leverages execution feedback to guide both skill tree revisions and controller training.

## Quick start

[`run.py`](run.py) trains and evaluates CoGrow in all four environments. Change only `--env` to switch experiments. Preview the full sequence from a fresh checkout with Python alone.

```sh
git clone https://github.com/PKU-VaLuE-Lab/CoGrow.git
cd CoGrow
python run.py --env robocasa --dry-run
```

After [installing the simulator](EXPERIMENTS.md#setup), remove `--dry-run` to train the default task and evaluate the resulting policy.

```sh
python run.py --env robocasa
```

| `--env` | Default task | Tasks |
| --- | --- | ---: |
| `minecraft` | `bucket` | 30 |
| `craftax` | `collect_diamond` | 4 |
| `robocasa` | `CloseMicrowave` | 9 |
| `language_table` | `block_to_absolute` | 4 |

Use `python run.py list` to inspect tasks and methods, or `python run.py results` to summarize the recorded CoGrow results. Neither command starts a simulator.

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

## Running experiments

The [experiment guide](EXPERIMENTS.md) covers setup, task selection, baselines, checkpoints and the paper's evaluation protocols. Use `--task` to select a different goal. The launcher schedules all training stages and passes the resulting checkpoint to evaluation.

```sh
python run.py --env robocasa --task OpenDrawer --output runs/drawer
```

This example writes checkpoints under `runs/drawer/train/` and the independent evaluation to `runs/drawer/evaluate/evaluation.json`. The same directory structure applies to all four environments.

<details>
<summary>Train or evaluate independently</summary>

```sh
python run.py train --env craftax --task collect_diamond
python run.py evaluate --env craftax --task collect_diamond --episodes 128
```

Without `--output`, the launcher matches runs by environment, task, method and seed. To evaluate a custom run, supply its training directory with `--checkpoint`.

</details>

## Code layout

| Component | Responsibility |
| --- | --- |
| [Runner](cogrow_core/runner.py) and [routing](cogrow_core/routing/) | Resolve the task, interpreter, training stages and checkpoint paths |
| [Training](cogrow_core/training/) and [evaluation](cogrow_core/evaluation/) | Train controllers and report episode outcomes in a common format |
| [Algorithms](cogrow_core/algorithms/) | PPO for JAX, VPT and Stable-Baselines3, plus continuous-action PQN |
| [Planning](cogrow_core/planning/) and [prompts](assets/prompts/) | Share the planner client and load environment-specific instructions |

## License

CoGrow is licensed under the [MIT License](LICENSE). Bundled dependencies retain their [upstream licenses](THIRD_PARTY.md).
