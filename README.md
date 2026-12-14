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

## Run an experiment

Clone the repository and print the recorded RoboCasa results using Python alone.

```sh
git clone https://github.com/PKU-VaLuE-Lab/CoGrow.git
cd CoGrow
python experiments/robocasa_paper/report.py
```

For new runs, use a separate Python environment for each simulator. Start each example at the repository root. Online planning requires an authenticated Codex CLI, `codex-code-mode-host` and Linux `bwrap`.

### RoboCasa

Follow the [simulator and kitchen asset setup](experiments/robocasa_paper/README.md#installation). Closing the microwave door uses an initial training stage and one continuation.

```sh
paper=experiments/robocasa_paper
python "$paper/train.py" --task CloseMicrowave --method cogrow \
  --output runs/microwave/initial
python "$paper/variants/extend.py" --task CloseMicrowave --method cogrow \
  --parent runs/microwave/initial --output runs/microwave/final
```

The [nine-task guide](experiments/robocasa_paper/README.md#training) lists the training budgets and stages for each method.

<details>
<summary><strong>Minecraft</strong> · Evaluate the skill tree for crafting a bucket</summary>

Install Java 8 and the MineStudio renderer. Set `COGROW_MINECRAFT_JAR` to the engine JAR and `COGROW_STEVE_MODEL` to the STEVE-1 model directory.

```sh
python scripts/fetch_dependencies.py minecraft
python -m pip install -r minecraft/requirements.txt
cd minecraft
python -m pip install -e third_party/MineStudio
python -m cogrow.minecraft.run --tasks bucket --method cogrow --output runs/bucket
```

This example keeps the controller frozen. For the 30-task comparison, use the [bottleneck PPO trainer](minecraft/runtime/Minecraft/rl_bottleneck.py) and set `COGROW_MINECRAFT_INITIAL_CHECKPOINT` to the initial VPT checkpoint.

</details>

<details>
<summary><strong>Full Craftax</strong> · Train on CollectDiamond</summary>

Use Python 3.11 and a JAX GPU backend compatible with the [pinned dependencies](craftax/requirements.txt).

```sh
cd craftax
python -m pip install -r requirements.txt
python scripts/run_craftax_online.py --tasks collect_diamond --arms online \
  --seeds 0 --gpus 0 --review-policy adaptive --max-calls 12 \
  --review-interval 50000000 --minimum-post-review 100000000 \
  --allow-architecture-change --output runs/diamond
```

The [checkpoint evaluator](craftax/scripts/evaluate_craftax_frozen.py) measures success on fresh worlds.

</details>

<details>
<summary><strong>Language Table</strong> · Train a controller to push a block to a target</summary>

```sh
python scripts/fetch_dependencies.py language_table
python -m pip install -r language_table/requirements.txt
cd language_table
python -m pip install --no-deps -e third_party/language-table
python -m cogrow.language_table.train --task block_to_absolute --method cogrow \
  --seed 0 --output-dir runs/block_to_absolute/s0
```

</details>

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
