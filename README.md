# BEAT

Research code and retained results for the October 2026 experiments. The three
maintained experiment groups are **Full Craftax**, the **Minecraft main table**,
and the **robotics supplement**.

## Experiment index

| Group | Authoritative bundle | Status and scope |
|---|---|---|
| Full Craftax | [Guide](experiments/craftax_full/README.txt), [curves](experiments/craftax_full/figures/craftax_800M_3seeds.png), [final scores](experiments/craftax_full/results/final_test_summary_800M.csv) | Eight methods, four tasks, three seeds; 96 completed independent tests selected within 800M training transitions. Corrected October 26 result. |
| Minecraft | [Guide](experiments/minecraft/README.txt), [inventory](experiments/minecraft/inventory.json) | October main table and recent BAR-static, PSN, MineEvolve adaptations. The guide distinguishes retained measurements, unsupported tasks, and missing historical raw data. |
| Robotics | [Guide](experiments/robotics/README.txt), [robosuite curves](experiments/robotics/robosuite/learning_curves.png), [status snapshot](experiments/robotics/inventory_status.json) | Robosuite Lift/Door: 24 completed runs. RoboCasa OpenDrawer/CloseDrawer: a separate ongoing 24-run study at the time of this archive. |

**RoboCasa scope amendment (2026-10-31).** After the archived 17:07:50
snapshot, the active RoboCasa study scope was narrowed to seed 0: two tasks
times four methods, for eight run records. The per-run budget remains 524,288
training steps, 32 development-evaluation episodes, and 256 final-test episodes.
The older 24-run snapshot below remains a record of the original three-seed
plan; the completed robosuite 24-run study is unchanged. The active study
records `seeds: [0]` in `selection.json`, which the report script reads by default.
The three already-running CloseDrawer/seed-0 trainers were not restarted; this
note records the declared scope and does not certify queue completion.

These are separate experiments with different interfaces and budgets. Consult
each guide before comparing methods. In particular, the Craftax comparison
contains method-specific architectures and prior access; the robotics runs are
lightweight state-based adaptations. The completed robosuite results do not
show an advantage for BEAT over SAC. An ongoing RoboCasa run is not a final result.

The final Craftax figures use the historical name **CoGrow / CoGrow (v2)** for
BEAT v2. Their method ID is `v2`; the guide maps the other historical labels.
The 1B continuation and earlier pilot experiments are excluded from this main
result. `BEAT.pdf` is a historical manuscript, not an automatically updated view
of the current tables.

## Repository layout

```text
beat/                         Main BEAT implementations and domain adapters
assets/                       Small task specifications and declared priors
scripts/                      Training, evaluation, and reporting entry points
requirements/                 Domain dependency files from the original release
experiments/craftax_full/      Final results, settings, historical source snapshots
experiments/minecraft/         Main table, summaries, and exact October runtime
experiments/robotics/          Completed robosuite inputs and RoboCasa status snapshot
third_party/                  Retained baseline source, patches, ignored checkouts
runs/                         Local full experiments and checkpoints (Git-ignored)
docs/                         Maintenance notes and historical release documentation
```

The current `beat/minecraft` package is the compact release implementation.
The October main table used a larger runtime with additional RL and baseline
features; its preserved code lives in `experiments/minecraft/runtime`. Those
implementations are kept distinct so a clean-up does not silently change the
code behind reported numbers.

Git contains source, small inputs, settings, tables, curves, and the measured
inputs needed to rebuild the retained reports. Checkpoints, simulator assets,
virtual environments, credentials, session databases, and large run logs are
excluded. The existing full local Craftax and robotics runs remain under
`runs/`; available October Minecraft measurements are centralized there too.
Cloning this repository does not download trained weights or simulator assets.

## Rebuild the reports without training

Run commands from this directory in a Python environment with NumPy and
Matplotlib installed. This reads committed measurements; it does not run
simulators, evaluate new worlds, or call a planner.

```sh
python scripts/plot_craftax_800m_complete.py \
  --study experiments/craftax_full/results --output runs/craftax_bundle_replot
python scripts/write_craftax_table_800m.py --study experiments/craftax_full/results
python experiments/minecraft/rebuild.py
python scripts/report_robotics_light.py \
  --benchmark robosuite --study experiments/robotics/robosuite
```

The Minecraft guide provides its offline table/figure command and identifies
which historical data cannot be reconstructed from the currently available
files. Unsupported BAR-static tasks are missing values, not failures scored as
zero. The existing Minecraft manuscript PDF predates the latest main-table file.

## Run new experiments

Use separate environments for each domain and install the main package with
`python -m pip install -e .`. Always choose a new directory under `runs/` for a
new experiment; archived configurations and active queues must not be overwritten.

- **Full Craftax:** start with
  [historical dependencies](experiments/craftax_full/requirements-final.txt) and
  [training/evaluation commands](experiments/craftax_full/rerun_commands.txt).
  `requirements/craftax.txt` belongs to the earlier release setup and has newer
  JAX/Flax versions than the final experiment; it is not its historical lockfile.
  The pinned benchmark checkout is obtained with
  `python scripts/fetch_dependencies.py craftax`. SCALAR additionally needs
  `python scripts/fetch_dependencies.py scalar` and the documented runtime patches.
- **Minecraft:** use the runtime, explicit asset paths, and bounded launch
  commands in [its guide](experiments/minecraft/README.txt). Keep at most 16
  Minecraft environments running concurrently. STEVE-1 weights, the Minecraft
  engine, Java, and rendering services are external dependencies.
- **Robotics:** use the separate tested-version records and setup instructions
  in [its guide](experiments/robotics/README.txt). Fetch pinned sources with
  `python scripts/fetch_dependencies.py robocasa`; install the official assets
  separately. The current RoboCasa queue uses at most nine simulators and
  defaults to Luna max for online planning. `--dry-run` prints the planned jobs.
  For a fresh single-seed RoboCasa study, use a new output directory and select
  seed 0 explicitly:

  ```sh
  .venv-robocasa/bin/python scripts/run_robotics_light.py --benchmark robocasa --study runs/robocasa_seed0_rerun_20261031 --seeds 0
  ```

The dependency fetcher creates new directories; it does not modify an existing
checkout. The recorded RoboCasa layout/style and asset subset must be preserved
when reproducing this particular experiment.

Online planning uses the Codex CLI, its `codex-code-mode-host` companion,
Linux `bwrap`, and authentication stored outside the repository. Model aliases
and API access are external requirements; original Craftax runs used Sol/xhigh,
whereas the robotics supplement uses Luna/max. Replacing a planner or dependency
version creates a new experimental setting and should be recorded as such.

## Updating results

Keep the full run in `runs/`, regenerate its report with the domain script,
then update the corresponding small experiment bundle and its status. Preserve
per-seed measurements and the development-versus-held-out distinction. Do not
copy a partially completed queue into a final table or fill missing seeds with
zeros. Commit source/configuration changes together with their explanation;
commit newly completed result snapshots separately when practical.

[Maintenance notes](docs/maintenance.txt) describe the local migration and
artifact boundaries. [REPRODUCTION.md](REPRODUCTION.md) and the
[October 7 release guide](docs/release_20261007.txt) retain the older release
context, including Language Table, which is not part of this robotics result.
See [THIRD_PARTY.md](THIRD_PARTY.md) for upstream sources and licenses.
