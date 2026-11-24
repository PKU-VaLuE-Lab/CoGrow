# CoGrow

Anonymous research release. The historical Python package name `beat` is retained so saved checkpoints remain loadable.

For the RoboCasa one-shot AI reward baseline, run `python launch.py --run 02_StartCoffeeMachine_fixed --ai-prior --prior-scene initial_scene.png --output runs/coffee_ai` from `robocasa/`. Supply a PNG of the initial native scene. The vision-language model sees this image, the task and success definitions, and the available reward features. It chooses one fixed potential before training. To initialize adaptive CoGrow with that exact reward, add `--initial-ai-reward runs/coffee_ai/initial_ai_reward.json` to the corresponding CoGrow launch. The native composite trainer also accepts `--method ai_prior --prior-scene initial_scene.png` and `--initial-ai-reward`. The archived fixed-prior results use the original hand-designed rewards.

| Experiment | Code and inputs | Results |
|---|---|---|
| Full Craftax (Tables 2/12; learning and prior curves) | `craftax/beat`, `craftax/assets`, `craftax/prompts` | `craftax/results` |
| Minecraft (30 tasks; structure/RL comparisons) | `minecraft/` | `minecraft/results` |
| Language Table (4 tasks, state observations) | `language_table/beat` | `language_table/results` |
| RoboCasa (4 tasks × 5 methods) | `robocasa/beat`, `robocasa/weights` | `robocasa/results` |

Use a separate Python environment for each domain. From the repository root, run `python scripts/fetch_dependencies.py DOMAIN` (DOMAIN: `craftax`, `scalar`, `robocasa`, `minecraft`, `language_table`). The fetcher places recorded simulator revisions in `<domain>/third_party/`; `scalar` uses `craftax/third_party/`. Then enter the domain directory, install its `requirements.txt`, and install the fetched checkout with `pip install -e third_party/NAME`. Run the domain commands below from that domain's directory. CUDA, Java/Minecraft, and simulator assets are external. Online planning additionally uses the authenticated Codex CLI plus `codex-code-mode-host` and Linux `bwrap`; authentication stays outside this repository.

**Craftax** (Python 3.11):

```bash
cd craftax
pip install -r requirements.txt
python scripts/run_craftax_online.py --output runs/new \
  --arms online --seeds 0 1 2 --gpus 0 1 2 3 --review-policy adaptive \
  --max-calls 12 --review-interval 50000000 --minimum-post-review 100000000 \
  --allow-architecture-change
```

This uses the current Python interpreter and launches all four tasks at 800M transitions; set `--gpus` to your available GPU IDs. Initial tasks and priors are under `assets/craftax`; one complete 12-call trace is in `prompts/diamond_seed2`. Native learner entry: `python -m beat.craftax.native_experiment --help`; frozen checkpoint evaluation: `python scripts/evaluate_craftax_frozen.py --help`.

**RoboCasa** (Python 3.11):

```bash
cd robocasa
pip install -r requirements.txt
python evaluate.py --run 00_StartCoffeeMachine_beat --output runs/coffee_test.json
```

Install official RoboCasa assets (the recovered installation reports RoboCasa 1.0.1 / RoboSuite 1.5.2) first. `weights/index.json` lists the selected models and matching curricula. Evaluation uses the original 450-step horizon and 1,024 fresh reset seeds. For a new run of the original online configuration: `python launch.py --run 00_StartCoffeeMachine_beat --output runs/coffee_train`. This retains the original 524,288-step schedule; the paper selects its checkpoint within 200k. `train.py` runs the documented 196,608-step baseline replacements, e.g. `python train.py --run 01_StartCoffeeMachine_ppo --output runs/ppo`.

**Minecraft**: install Java 8, MineStudio and STEVE-1, then set `BEAT_MINECRAFT_JAR` and `BEAT_STEVE_MODEL` to their local paths. From `minecraft/`, evaluate the released frozen trees with `python -m beat.minecraft.run --tasks bucket --method beat --output runs/bucket`; change `--method point` for the Point organization. Chain/Code: `python -m beat.minecraft.structure_ablation --tasks bucket --methods chain code --workers 16 --output runs/structure`. The compact frozen-tree adapter is distinct from the original October table runtime under `runtime/`; that runtime's training entry is `python -m Minecraft.rl_bottleneck` (from `minecraft/runtime/`). Set `BEAT_MINECRAFT_SPEC_DIR` to an absolute task-spec directory (the released trees are `minecraft/assets/minecraft/specs`) and `BEAT_MINECRAFT_INITIAL_CHECKPOINT` to the STEVE-1 native-value initialization. Without the explicit spec directory, it uses the historical source index.

**Language Table**: install its upstream simulator, then run `python -m beat.language_table.train --task block_to_absolute --method beat --seed 0 --output-dir runs/new --spec assets/language_table/block_to_absolute.json`. Other tasks: `block_to_block`, `block_to_reloc`, `separate_blocks`; methods: `beat`, `ppo`, `sac`.

The code uses the existing MIT license; bundled upstream code retains its own notices. The 20 RoboCasa weights are distributed with this package, separately from Git. The separate `cogrow-craftax-scalar-weights.tgz` contains nine selected SCALAR checkpoints; extract it under `craftax/weights/` (selection index: `craftax/weights/scalar_index.json`).

See `EXPERIMENTS.md` for the experiment-to-file map and the few remaining artifacts needed to complete the historical release. No experiments were rerun for packaging.

The [RoboCasa extension](robocasa/composite/README.md) includes three native composite tasks and a continuous microwave skill-transfer experiment. [Results and failure analysis](robocasa/composite/RESULTS.md) report the new measurements. To use the supplied weights, unpack `cogrow-anonymous.zip` and `cogrow-robocasa-extension.zip` into the same directory, then run the example from `cogrow-anonymous/robocasa/composite/`.
