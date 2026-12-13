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

## Setup

```sh
git clone https://github.com/PKU-VaLuE-Lab/CoGrow.git
cd CoGrow
```

Use a separate Python environment for each simulator. For Craftax, `python -m pip install -r craftax/requirements.txt` installs the pinned simulator. For Minecraft and Language Table, run `python scripts/fetch_dependencies.py <domain>` and `python -m pip install -r <domain>/requirements.txt` from the repository root, using `minecraft` or `language_table` for `<domain>`. The RoboCasa guide below covers its simulator and kitchen assets. Online planner runs require an authenticated Codex CLI, `codex-code-mode-host` and Linux `bwrap`.

## Training and evaluation

Start each example from the repository root with the corresponding environment active.

**Minecraft.** Install Java 8 and MineStudio with its renderer. Set `COGROW_MINECRAFT_JAR` to the engine JAR and `COGROW_STEVE_MODEL` to the STEVE-1 model directory. The command evaluates the released skill tree for crafting a bucket. The [bottleneck PPO trainer](minecraft/runtime/Minecraft/rl_bottleneck.py) trains controllers for the 30-task comparison.

```sh
cd minecraft
python -m pip install -e third_party/MineStudio
python -m cogrow.minecraft.run --tasks bucket --method cogrow --output runs/bucket
```

**Full Craftax.** Use Python 3.11 and a JAX GPU backend compatible with the [pinned versions](craftax/requirements.txt). This example trains one seed on CollectDiamond. The [checkpoint evaluator](craftax/scripts/evaluate_craftax_frozen.py) measures success on fresh worlds.

```sh
cd craftax
python scripts/run_craftax_online.py --tasks collect_diamond --arms online \
  --seeds 0 --gpus 0 --review-policy adaptive --max-calls 12 \
  --review-interval 50000000 --minimum-post-review 100000000 \
  --allow-architecture-change --output runs/diamond
```

**RoboCasa.** Install the simulator and official kitchen assets as described in the [nine-task guide](experiments/robocasa_paper/README.md). To train CoGrow on closing the microwave door, run

```sh
python experiments/robocasa_paper/train.py --task CloseMicrowave --method cogrow \
  --output runs/robocasa/CloseMicrowave/cogrow
```

The guide gives the per-task training budgets and the continuation settings used for the published curves.

**Language Table.** The agent observes block poses, the end effector, and the target. This example trains the controller to push a block to an absolute target position.

```sh
cd language_table
python -m pip install --no-deps -e third_party/language-table
python -m cogrow.language_table.train --task block_to_absolute --method cogrow \
  --seed 0 --output-dir runs/block_to_absolute/s0
```

## Archived RoboCasa policies

The separate [four-task RoboCasa evaluation](robocasa/evaluate.py) uses an optional archive of 20 checkpoints. For an archive extracted alongside this repository in `../cogrow-archive`, run the following from the repository root.

```sh
python robocasa/scripts/import_atomic_weights.py ../cogrow-archive/robocasa/weights
python robocasa/evaluate.py --run 00_StartCoffeeMachine_cogrow --output runs/coffee_eval.json
```

## License

CoGrow uses the [MIT License](LICENSE). Bundled dependencies retain their [upstream licenses](THIRD_PARTY.md).
