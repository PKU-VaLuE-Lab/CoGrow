# Experiment map

The source is grouped by simulator to keep different historical runtimes separate. `beat` is the old implementation name of CoGrow.

| Paper experiment | Implementation / configuration | Measured inputs |
|---|---|---|
| Full Craftax CoGrow, four goals, seeds 0/1/2 | `craftax/beat/craftax/online.py` (review/controller), `online_control.py` (allowed updates), `tree.py`/`adaptive.py` (organization), `train.py`/`model.py` (PPO and policy); `assets/craftax/initial` and `priors` | `craftax/results/final_test_per_seed_800M.csv` (96 method-task-seed records), `final_test_summary_800M.csv`, development curves |
| Craftax PPO/PQN/Weak-prior/PPO-RNN | `craftax/beat/craftax/native_experiment.py`, `selected_native.py`, `native_parameters.py`, `third_party/craftax_baselines` | Same per-seed CSV; selection/configuration under `craftax/settings` |
| Craftax ARM-FM / Voyager | `craftax/beat/craftax/baselines/arm_fm`, `voyager` | Same per-seed CSV |
| Craftax SCALAR (Strong Prior) | `craftax/scripts/{prepare_scalar_runtime,run_selected_scalar}.py` and `craftax/settings/scalar/*/*/inputs/reward_module.py` | Same per-seed CSV |
| Craftax planner example | `craftax/prompts/diamond_seed2/planner.jsonl`: 12 complete prompts, decisions and supplied curriculum/statistics | `craftax/example_diamond_seed2`: initial/final configuration and selected manifest |
| Minecraft 30-task results | `minecraft/runtime/Minecraft/{rl_bottleneck,eval_main_baselines,recent_baselines}.py` plus the curated `self_evolution` dependencies; task-level records under `minecraft/results` | `minecraft_all_results.csv`, `cogrow_evaluations.json`, historical and recent baseline counts |
| Minecraft Point/Chain/Code/no-RL structure comparison | `minecraft/beat/minecraft/{run,structure_ablation,rl_finetune}.py`: the compact public adapter plus 30 frozen trees in `minecraft/assets/minecraft/specs`, separate from the original October runtime | Six representative tasks are a separate comparison from the 30-task main table |
| Language Table, 4 tasks × 3 methods × 3 seeds | `language_table/beat/language_table/{train,planner,environment,policy}.py`; state observations and original simulator reward | `language_table/evidence/table8_records.csv`, 36 runs, original initial specs, inherited prompts/decisions and development histories |
| RoboCasa, 4 tasks × 5 methods | `robocasa/beat/robotics/train.py`, `beat/robocasa/{adaptive,button,microwave_frontier}_environment.py`, task planners and `optimization.py`; original launch settings under `results/original_settings` | `results/independent_test` (episode rows), `development`, `training_cohort_200k.csv`; `weights/index.json` pairs 20 selected models with their curricula |

## Artifact status

- RoboCasa selected models are included. The archived CloseDrawer CoGrow checkpoint corresponds to **575/1024** successes. The paper's later **962/1024** author-reported retest is preserved separately in `results/author_updates`; its matching checkpoint/episode record has not yet been recovered.
- Nine selected Craftax SCALAR checkpoints are distributed separately in `cogrow-craftax-scalar-weights.tgz`; the three non-Diamond seed-0 checkpoints are not recovered. CoGrow/other Craftax and Minecraft selected weights remain unavailable. The included results and prompt trace are archived artifacts. The Minecraft table also contains historical summary-only baseline rows.
- Language Table's paper values occur in the fixed-seed development histories. The recovered later checkpoints are not substituted for the paper's 9,961,472-step policies.

Initial priors, observation features, training/reset schemes, and baseline adaptations follow the retained experiment configurations. The historical code is preserved; the packaging does not add a new candidate-acceptance procedure or rewrite old measurements.
