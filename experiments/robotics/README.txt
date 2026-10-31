BEAT robotics supplement: October 2026
======================================

This directory centralizes the October native robosuite result and a clearly
dated RoboCasa progress snapshot. It is a small supplement to the full run
trees under ../../runs; it does not replace those training records. Neither
experiment is a BEHAVIOR-1K result, a full RoboCasa365 result, or a SOTA claim.

RoboCasa scope amendment — 2026-10-31
-------------------------------------
After the 17:07:50 CST snapshot below, the active RoboCasa study scope was
narrowed to seed 0: CloseDrawer and OpenDrawer across four methods, or eight
run records. Per-run budgets are unchanged at 524,288 training steps, 32
development-evaluation episodes, and 256 final-test episodes. The study
records seeds [0] and the reason for the selection in selection.json; the report
script reads that selection by default. The three already-running
CloseDrawer/seed-0 trainers were not restarted. This amendment records the
declared scope; check the live queue and completed report before treating any
run count as finished. The historical three-seed RoboCasa snapshot and the
completed 24-run robosuite result below are unchanged.

The amendment and effective protocol are copied in robocasa_seed0_scope/.
Single-seed curves have no across-seed standard-deviation band. The live
selected_queue_status.json reports the eight selected runs separately from
the 16 excluded runs. The already-running supervisor has an in-memory copy
of the old 24-job queue: future excluded invocations exit 20 before creating
any simulator, leaving cancellation records under cancellations/. Its raw
queue_status.json may still show excluded jobs as pending and later failed,
and its eventual service exit may be 1 for those cancellations. Those raw
records are retained; consult selected_queue_status.json and report_status.json
for the amended experiment's status. No cancelled job is counted as completed.
Newly launched queues support filtering pending seeds directly. The current
supervisor remains responsible for waiting/reaping all its child processes.

October experiment blocks
-------------------------

1. Native robosuite Lift and Door is complete. The queue finished 24 of 24
seed-runs and all 8 task/method groups, with 128 matched development points.
Methods were online BEAT, fixed one-leaf BEAT with native dense reward, sparse
PPO, and native-dense SAC. Each task/method has seeds 0, 1, 2, 524,288 training
interactions per run, and 256 independent final-test episodes per seed. The
reported values are native task success, aggregated across final tests as
mean +/- sample standard deviation across three training seeds.

| Method | Lift success (%) | Door success (%) |
|---|---:|---:|
| BEAT online | 4.69 +/- 2.44 | 0.39 +/- 0.68 |
| BEAT fixed (native dense) | 5.47 +/- 0.78 | 3.39 +/- 2.93 |
| PPO (native sparse) | 0.13 +/- 0.23 | 0.00 +/- 0.00 |
| SAC (native dense) | 12.37 +/- 7.03 | 5.21 +/- 9.02 |

The evaluation budget, short 300-step horizon, privileged state interface,
architecture, and exact comparison rules are in robosuite/protocol.txt. Results
and source versions are copied in robosuite/. The untouched full source run is
../../runs/robotics_light_20261031. In particular, learning_curves.png and
learning_curves.pdf show only development success; final-test results are in
the CSV/LaTeX tables.

2. RoboCasa CloseDrawer and OpenDrawer is in progress. This is a snapshot taken
at 2026-10-31 17:07:50 CST, not a final report. The queue file reported 3 active
CloseDrawer/seed-0 runs (online BEAT, fixed-prior PPO, sparse PPO), 21 pending,
and 0 of 24 completed. The three latest flushed training-progress events were
262,144 / 524,288 frames for online BEAT, 253,952 / 524,288 for fixed-prior
PPO, and 262,144 / 524,288 for sparse PPO. Those frame counters are progress
only; this supplement intentionally includes no interim success rates. Queue
status can advance after this snapshot. See
inventory_status.json for the observed PIDs, event-file timestamps, exact
runtime, protocol, and native smoke facts. The copied runtime and protocol are
in robocasa_snapshot/; the full active run remains in
../../runs/robocasa_light_20261031. Do not treat its current placeholder plots
or partial logs as complete comparisons.

RoboCasa uses native PandaOmron control and fresh native resets, a fixed
layout/style pair (1,1), an Objaverse-only task-object registry, no cameras,
and unchanged native success checks. It is a privileged-state task subset. Its
fixed geometry prior is shared by the fixed PPO and SAC comparisons; sparse
PPO uses native sparse reward. Entry-state replay is disabled. See the copied
protocol and native_smoke.json for exact conditions and initialization timing.

3. Language Table is a separate historical domain, not a result in this
robotics supplement. The main README documents its trainer and requirements;
the `beat.language_table.policy` module supplies the shared PPO policy used by
the robotics trainer. No `runs/language_table` result files were present in the
October run tree when this inventory was made.

Files and commands
------------------

- robosuite/ contains the completed protocol, runtime record, final success
  tables, per-seed table, matched-frame development CSV, compact PNG/PDF
  development curves, and 96 small source files across 24 method/task/seed
  records (events, final test, manifest, and selected settings). These records
  preserve measured development/final data and structured decisions; no model
  checkpoints or raw planner prompts are included.
- robocasa_snapshot/ contains a copy of the protocol, runtime record, and
  native simulator smoke record. It deliberately does not contain the live
  partial learning curves or interim results.
- inventory_status.json records original and copied artifact sizes and the
  live-queue snapshot. The original full run directories remain under runs/.

Run these commands from the BEAT repository root. Dry-run prints the planned
jobs without starting training or simulation:

    .venv-robotics/bin/python scripts/run_robotics_light.py --benchmark robosuite --dry-run
    .venv-robocasa/bin/python scripts/run_robotics_light.py --benchmark robocasa --dry-run

To launch a new full study, choose a new output directory so existing records
are not overwritten. For example:

    .venv-robotics/bin/python scripts/run_robotics_light.py --benchmark robosuite --study runs/robotics_rerun_2026MMDD
    .venv-robocasa/bin/python scripts/run_robotics_light.py --benchmark robocasa --study runs/robocasa_seed0_rerun_20261031 --seeds 0

The RoboCasa command selects the amended single-seed scope (two tasks times
four methods). The seed selection is separate from the unchanged per-run
training, development-evaluation, and final-test budgets above.

The queue takes up to three trainers; that is 15 simulators for robosuite
(four training environments plus one evaluation environment per trainer) and
nine for RoboCasa (two plus one). The queue owns child processes, uses Linux
process controls, and refuses to overwrite incomplete job outputs. Do not
launch another queue against a live study. After a queue completes, regenerate
its report with:

    .venv-robotics/bin/python scripts/report_robotics_light.py --benchmark robosuite --study runs/robotics_light_20261031
    .venv-robocasa/bin/python scripts/report_robotics_light.py --benchmark robocasa --study runs/robocasa_light_20261031

The last command writes into the RoboCasa run directory, so run it only after
the active queue has finished. It is not needed to inspect this snapshot.

The completed robosuite report is regenerable from the compact copied records
without the original full run tree. From the repository root, run:

    .venv-robotics/bin/python scripts/report_robotics_light.py --benchmark robosuite --study experiments/robotics/robosuite

This rewrites the copied CSV, LaTeX, PNG, and PDF report files plus
report_status.json in place. The current regenerated report covers 24/24
seed-runs, 8/8 groups, and 128 matched development points.

Runtime and portability
-----------------------

The tested versions are recorded in robosuite/runtime.json and
robocasa_snapshot/runtime.json. Core versions:

| Component | robosuite run | RoboCasa run |
|---|---|---|
| Python | 3.10.15 | 3.11.11 |
| robosuite | 1.5.2 | 1.5.2 (source revision recorded) |
| RoboCasa | -- | 1.0.1 (source revision recorded) |
| MuJoCo | 3.3.7 | 3.3.1 |
| NumPy | 1.26.4 | 2.2.5 |
| Gymnasium | 0.28.1 | 0.29.1 |
| Stable-Baselines3 | 2.3.2 | 2.7.1 |
| PyTorch | 2.4.1 | 2.7.1+cpu |
| Numba / SciPy | 0.61.2 / 1.14.1 | 0.61.2 / 1.15.3 |

The robotics runtime record shows that NumPy, PyTorch, Stable-Baselines3, and
Gymnasium were imported from the host Conda environment through the virtual
environment's site-package path. That environment is not hermetic. The
RoboCasa runtime passed `uv pip check` for its 128 installed packages, but a
clean checkout still needs those packages, Linux/EGL MuJoCo support, the
official RoboCasa and robosuite source revisions, and external asset archives.
Its recorded required assets occupy about 3.30 GB compressed and 8.57 GB when
expanded; they are not copied here or checked into the experiment bundle.
Panda/PandaOmron do not require the absent optional `robosuite_models`, Mink,
or MimicGen components recorded by the runtime audit.

Online BEAT also depends on external Codex executables (`codex`, its sibling
`codex-code-mode-host`, and Linux `bwrap`), local authentication outside this
repository, and an available model endpoint. The queue defaults to the local
proxy `http://127.0.0.1:7891`; pass `--proxy` to select another endpoint. These
are host services rather than Python package requirements. The launch script
uses Linux `fcntl` and `prctl` process management and is not portable to
Windows without adaptation.

The dependency files beside this README are exact top-level versions observed
for each tested runtime. They are version records, not complete transitive
lockfiles or one-command installers; use the upstream setup metadata and the
runtime/asset notes above when rebuilding an environment.
