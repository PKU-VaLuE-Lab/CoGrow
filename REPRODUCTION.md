> Historical release notes. For the retained October 2026 main results, start with the [experiment index](README.md#experiment-index). These older notes are not the specification of every final experiment.

# Reproduction notes

The code retains the experiment implementations and task interfaces available
in the source archive. This cleanup did not rerun long experiments or establish
numerical equivalence to the paper. A fresh run produces new evidence; it does
not reconstruct an unavailable training history.

| Item | Release behavior and boundary |
|---|---|
| Budgets | Craftax defaults to the manuscript's 800M transitions. Some archived launchers used approximately 1B. Language Table uses the common 9,961,472-step comparison point. |
| Craftax initialization | The BEAT inputs contain one terminal task leaf, retaining its original success predicate and shaping. The archived fixed inputs have 13/1/2/2 stages for Diamond/Dungeon/Unlock/Mines. Some older BEAT runs began with those multi-stage inputs or received manual interventions; the one-leaf public defaults cannot reproduce those trajectories exactly. `--initial-spec` and `--planner-prior` allow explicit alternative task inputs. |
| Fixed-prior ablation | `strong_prior` retains the archived fixed phase-PPO route. The available `weak_prior` code adds fixed achievement reward bonuses to native PPO. This differs from the manuscript's description of a manually staged weak-prior policy. That distinction is preserved rather than silently replacing an experimental method. |
| Planner | Planner requests are stochastic, the model alias is not a dated snapshot, and the CLI adapter has external runtime requirements. Archived Craftax/LT defaults use `high`; Minecraft compilation uses its retained planner settings. The manuscript describes an `xhigh` reference. |
| Craftax selection | BEAT/phase-PPO best checkpoints are selected using their fresh-root development evaluations; the matching tree is saved with the selection. Final evaluation uses 256 fresh worlds with a separate default seed. Native training logs retain their original episode/reset semantics; use the fresh-world evaluator on candidate checkpoints for manuscript-style selection, then evaluate the selected checkpoint with a different seed. |
| PQN | The archived external checkout was unavailable. The release vendors the public PQN learner at the revision in THIRD_PARTY.md with the archived hyperparameters. Its checkpoint writer now includes BatchRenorm statistics, allowing evaluation without borrowed or reconstructed normalization state. |
| Minecraft artifacts | The 30 frozen task trees are retained. They are enough to evaluate the supplied organizations with an external STEVE-1 model. Planner development can produce different trees. The public evaluator uses independent seeds by default; other archived baseline drivers use the original task seed ranges. Use `--seed-offset 0` for the original range, and use separate development worlds when creating new trees. |
| Minecraft RL | Public fixed defaults follow Table 8: two epochs and learning rate 2e-5. Some archived runs used one epoch and 2e-6, or a later specialist continuation. Their final scores cannot be attributed to the new defaults without rerunning. Every rollout starts from a fresh world; world-checkpoint reuse and persistent world lanes are excluded. Model checkpoints and recurrent training states remain supported. |
| Language Table | Only the state-observation experiment is retained. It uses the original simulator/reward implementation with a file-I/O-only dependency patch. This is not an RGB/language benchmark. |
| Checkpoints and resume | Learned weights and private initial checkpoints are excluded. Policy initialization is fresh. Craftax manifest resume does not restore the exact simulator/RNG/Adam trajectory; Language Table resume restores policy/optimizer but resets simulators; Minecraft stores policy, optimizer, and training RNG snapshots. |

The main comparison algorithms and all three environment pipelines remain
available. Exact historical table values also depend on the original seeds,
selected checkpoints, planner replies, interventions, and launch settings.
This release does not claim those values were verified.

## Fresh two-seed Full Craftax experiment (2026-10-16)

`scripts/reproduce_craftax.py --output runs/full_craftax_2seed_20261016_rerun`
runs BEAT on all four tasks with seeds 0 and 1, assigning GPUs 0--7 to the
eight runs. Invoke it with the historical `heuristic-agent-diamond` Python
environment. Each run uses the public single-leaf input, random policy
initialization, the 800M-transition budget, and the manuscript's planner
setting `gpt-5.6-sol` / `xhigh`. It automatically evaluates the selected
checkpoint on 256 independent worlds and writes the combined report.
The final evaluation seeds are 80000000 and 80010000; development uses
70000000. Run `scripts/report_craftax.py --output DIR` to refresh figures
and CSV tables while training is in progress.

This experiment uses the existing GPU environment (JAX 0.6.1, Flax 0.10.6,
Optax 0.2.5) and the required Craftax source revision. The launcher removes
the shell's conflicting CUDA library path and passes `HTTPS_PROXY` explicitly
to the planner. The first attempt (`full_craftax_2seed_20261016`) was stopped
after its first planner requests failed without that proxy; those trajectories
are excluded, and the rerun starts from random initialization again.
Replaying a failed planner request with the proxy returned a valid decision
whose empty reward lists were omitted. The reward compiler now interprets
omitted `dense_blocks` and `achievements` as empty lists; a targeted test
checks that its ladder shaping remains unchanged.
`SkillDense` now multiplies the
batch by the skill kernels before selecting outputs, avoiding per-sample
kernel materialization. This retains the architecture and objective, with
normal floating-point reduction differences. Its layer benchmark and
gradient comparison are saved in the experiment directory. Learning curves
use fresh-root development success with a 20M-step EWMA half-life; final
success rates come exclusively from the independent evaluation. Pending
results are left empty rather than reported as zero.
The formal run also records missed planner reviews: EnterDungeon seed 1 at
200M received a model-capacity error, and EnterGnomishMines seed 0 at 750M
received a CLI thread-resume error (`list_turns is not supported yet`).
Training continued under the existing error policy; neither review was
manually retried or replaced with another model. Per-run error counts are
in the CSV and raw planner logs.

The separate `full_craftax_two_stage_300m_20261016` pilot tests the archived
two-stage inputs for UnlockGnomishLadder and EnterGnomishMines with both seeds.
`scripts/craftax_two_stage_pilot.py --primary RUN_DIR --output PILOT_DIR`
waits for each corresponding formal run and test to release its GPU, then
trains a fresh adaptive BEAT agent for 300M transitions. This permits the
existing second-stage entry-buffer sampling and supplies the archived
preparation shaping. It is an exploratory initialization change, not an
isolated reset ablation, a fixed-prior baseline, or an 800M paper reproduction.
Its learning rate decays over its own 300M budget. Final evaluation still uses
256 independent worlds per seed. Report it separately with
`scripts/report_craftax.py --output PILOT_DIR --label "Two-stage BEAT pilot"`.

## All-method extension requested during the run

`scripts/reproduce_craftax_baselines.py` queues the remaining methods after
the existing formal runs and pilots release their GPUs. The combined output
is `runs/full_craftax_all_methods_2seed_20261016`, whose `beat` directory links
to the original eight formal BEAT runs. The comparison includes BEAT, PPO,
PQN, SAC, GRPO, ARM-FM, SkillRL, Voyager, Weak-prior PPO, and Strong-prior PPO.
Every method-task pair has seeds 0 and 1 and a separate 256-world final test.
The five native-reward methods share their trained policy across the four
tasks, selecting a checkpoint independently for each task. This yields 50
training trajectories and 80 method-task-seed test results, with an 800M
training budget per trajectory. The 300M exploratory pilot remains separate.

The native experiment driver retains the released learner settings and
optimistic-reset training. It saves inference checkpoints approximately every
10M transitions and evaluates them after training on 256 fresh worlds using
development seed 70000000. These evaluations supply both checkpoint selection
and learning curves; optimistic-reset training statistics are excluded.
Categorical policies sample actions, while PQN uses greedy Q actions with its
saved BatchRenorm state. Final world seeds remain 80000000 and 80010000.
PPO checkpoint callbacks preserve its existing eight-update training chunks;
SAC/GRPO use their existing checkpoint callbacks. No optimizer or simulator
state is reset to obtain a development evaluation. The existing environment
was missing `wandb`; installing it supplied the baseline import dependency.
All experiment logging remains local.
The first native PPO seed-0 launch failed at its first host callback because
`JAX_PLATFORMS=cuda` excluded the CPU backend required by JAX 0.6.1 callbacks.
It saved only the zero-step initialization. That directory is retained as
`ppo/shared/s0_startup_failed` and excluded from results. Native jobs now expose
`cuda,cpu` (CUDA remains the default); seed 0 was restarted from initialization
with the same budget and settings.

Structured baselines use their released task inputs and adapters. Planner
calls explicitly use `gpt-5.6-sol`, `xhigh`, and the working HTTPS proxy.
ARM-FM generates and freezes its reward machine before each run; SkillRL and
Voyager retain their respective adaptive memory/library rules. Strong-prior
PPO uses the archived fixed stages. Weak-prior PPO is labelled as the release
variant because its achievement bonuses differ from the manuscript's staged
description; the unavailable historical decomposition is not reconstructed.
SkillRL UnlockGnomishLadder seed 1 also missed its 600M planner review after
the CLI returned `thread/resume failed: list_turns is not supported yet`.
Its existing policy continued training under the released error policy; the
raw error is retained and counted in the per-seed results.

`scripts/report_craftax_all.py --output RUN_DIR` produces the combined curves,
per-seed CSV, mean/standard-deviation table, and independent-test heatmap.
Incomplete measurements are explicitly marked pending. Published Table 2
numbers are references; no numerical reference is invented for the fixed-prior
curves, whose endpoint values are not tabulated there.

## Weak-start online control study (2026-10-19)

`scripts/run_craftax_online_study.py --output RUN_DIR` runs the four tasks with
training seeds 0 and 1, comparing online control with a matched fixed arm. Both
start from the released one-leaf JSON, original domain prior, random MLP512
policy, and 800M-transition budget (799,997,952 complete-batch transitions).
Both use unclipped declarative rewards and unit kill-progress scale; these
common initial settings must not be counted as an online-control improvement.

The experiment's Codex planner defaults to `gpt-6.1-sol` / `xhigh`. The adaptive
study allows up to 12 isolated evidence reviews, starting after approximately
50M transitions. The planner chooses a 30M--100M exposure interval before its
next review, rounded to evaluation boundaries. It can revise the declarative
curriculum and allowed learning controls and can add GRU memory from evidence.
An MLP-to-GRU change initially gives the new recurrent inputs zero head weight,
preserving the old policy outputs before further learning. Report any such
capacity changes when interpreting the online/fixed comparison.

Planner calls receive only their own statistics, current organization, original
prior, DSL, explicit decision memory, and literal installed environment source.
Other experiment results, tuned recipes, and final test worlds are excluded
from the planner mount. The study does not supply reference success targets.
Each decision and its measured frame of application are recorded. The model
name is an alias rather than a pinned model snapshot.

The study supervisor runs final evaluation only after all 16 learners complete.
It compares selected policies with the 80 retained baseline selections and
eight earlier prior-engineered selections on 1024 fresh worlds per policy,
using seeds 100000000 and 100010000. Checkpoint selection uses the repeated
256-world development sets, never these final worlds. Paired tests validate
world seed, episode IDs, task, and horizon. Their uncertainty is conditional on
the selected policies; two training seeds do not establish population-level
seed robustness. A numerical lead in this protocol is not a claim about a
general Craftax leaderboard. Missing or incomplete results cannot pass the
report's completion checks.

New online runs save full recovery snapshots at evaluation boundaries: policy,
Adam state, simulator/frontier state, RNG, recurrent state, diagnostic window,
and controller metadata are committed together. Resume the supervisor with
`--resume`, using the same frozen source and settings. Legacy files containing
only policy weights require the learner's explicit `--allow-policy-resume`
option and are marked non-exact; they cannot satisfy confirmation checks.
GPU operations can differ in floating-point rounding even for equal inputs;
full-state recovery does not imply GPU bitwise reproducibility.

The Sol study is stored at `runs/beat_online_weak_prior_sol_20261019`, with an
immutable source copy, file hashes, protocol, and validation records. The prior
Luna runs at `runs/beat_online_weak_prior_20261019` stopped before their budget
and remain exploratory evidence. They are not final comparison results.
