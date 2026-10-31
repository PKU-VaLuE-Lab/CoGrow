October Minecraft experiments consolidated into BEAT
==================================================

This directory contains an independent copy of the Minecraft source used for
the October main-table work, a small export of reported results, and a bounded
inventory of the original data. The original HeuristicAgent_diamond project
was not edited. No simulation, model download, new evaluation, or training
was launched during this consolidation. Existing beat/minecraft was preserved.

Files to read first
-------------------
exports/main_table.csv                  All 12 currently reported method rows.
paper/table/minecraft_main_table_u00_u25.tex
                                       Exact copied latest October table.
exports/main_table.tex                  Rebuilt table fragment, same values.
exports/minecraft_representative_rl.png Combined six-task development curves.
exports/minecraft_representative_rl.pdf Vector version of the combined plot.
curves/                                Six original per-task PNG and CSV pairs.
table_inputs.json                      Reported table cells; absent cells null.
summaries/                             Small recent-baseline measurements/configs.
inventory.json                         Source paths, data availability, and sizes.
runtime/                               Standalone Minecraft/self_evolution source.

Rebuild the exported table and curves from bundled small inputs, from BEAT:

    python experiments/minecraft/rebuild.py

This command needs Python and matplotlib only. It imports neither MineStudio
nor the copied runtime. It does not recover the missing old episode data: old
method rows are transcribed reported cells in table_inputs.json. The copied
new-method task CSVs and evaluation summaries retain their underlying counts.
The LaTeX fragment requires the paper's usual table packages and bibliography;
compile it from exports/ for its relative icon paths.

Actual main-table coverage and interpretation
--------------------------------------------
Latest table: Minecraft/paper/table/minecraft_main_table_u00_u25.tex in the
original project. The old paper/experiments.tex still embeds an older September
ROOT table, so its compiled paper PDF is not the latest October source of truth.

Methods retained with their historical labels: GPT-5.6, Reflexion, Plan4MC,
DEPS, Optimus-1, JARVIS, XENON, BAR-static (2025), PSN (2026), MineEvolve (2026),
ECHO w/o RL, ECHO. ECHO/ROOT are the historical labels in these artifacts; the
copy does not silently rename them or change measured numbers to BEAT.

Each completed recent task has 32 evaluation episodes. PSN and MineEvolve
complete 30/30 tasks; BAR-static completes 28/30. BAR's lantern and
powered_rail_routing are incompatible with this adapter's unique-producer
structure. They were not measured as zero success; Hard and Overall are blank.

Reported tier/overall SD is population SD ACROSS TASK SUCCESS RATES (10 or 30
tasks), not seed SD, standard error, or statistical significance. Overall is
an unweighted macro-average. The table is not a two/three-seed learning study.

BAR-static, PSN, and MineEvolve are shared-controller frozen-evaluation
adaptations, not end-to-end reproductions of the original agents. They use
STEVE-1 and the same GUI skills. Recent planners use gpt-6-luna/max, differing
from the historical GPT-5.6 backbone. Recent evaluation worlds reconstruct the
original deterministic seed/start recipe; historical raw world snapshots were
unavailable. BAR uses no development episodes; PSN and MineEvolve use four
paired development cases before and after one repair pass. Test-time LLM calls
are disabled. MineEvolve freezes task-local memory and repair candidates; it
does not reproduce online induction or cross-task accumulation. See the copied
survey and BAR limitations note for detailed scope.

The six curves are single-run training phase reward and 32-case development
success through cumulative PPO update 30. They are not fresh held-out test
curves or seed averages. Their update-30 endpoints need not equal the displayed
u00_u25 table cells; missing original RL histories/checkpoints prevent verifying
the historical checkpoint selection behind every table cell.

Independent runtime and dependencies
------------------------------------
runtime/Minecraft contains recent BAR/PSN/MineEvolve adapters, the shared runner,
historical main-table evaluator, bottleneck RL driver, plotting code, and their
authored tests. runtime/self_evolution contains their import dependencies and
two training configurations. The shared component factory is restricted to
MineStudio so importing these experiments does not require a Craftax install.
Released JARVIS recipe/skill JSON and license are bundled in runtime/assets.
No symlink points back to HeuristicAgent_diamond. Existing beat/minecraft was
not overwritten because it has a different, intentionally reduced interface.

Run Python modules from runtime/, or put that directory first on PYTHONPATH.
Use the MineStudio Python environment and its torch/numpy/Pillow/PyYAML and
MineStudio dependencies. Java 8, Xvfb, native OpenGL libraries, the MineStudio
engine JAR and STEVE-1 weights are external dependencies. Planning also needs
the working Codex CLI, code-mode host, bubblewrap, and user authentication.
Authentication files and Codex session homes were not copied.

The copied launcher accepts these explicit environment variables:
  BEAT_MINECRAFT_PYTHON  Python executable with MineStudio installed.
  BEAT_MINESTUDIO_SOURCE Optional MineStudio checkout; default third_party/MineStudio.
  BEAT_MINECRAFT_RUNTIME MineStudio runtime directory; default assets/minecraft_runtime.
  BEAT_MINECRAFT_JAR     Engine JAR, otherwise runtime/engine/build/libs/mcprec-6.13.jar.
  BEAT_STEVE_MODEL       STEVE-1 directory, otherwise assets/models/steve1.
  BEAT_MINECRAFT_GPUS    Visible devices, default 0,7.
  JAVA_HOME             Java 8 installation if not already selected by PATH.
Historical RL also accepts BEAT_MINECRAFT_RL_ROOT and
BEAT_MINECRAFT_INITIAL_CHECKPOINT. The existing initial native-value checkpoint
was recovered and copied (998,439,704 bytes) to the ignored local default
assets/models/minecraft_initial/initial_official_native_value.pt. Standard
STEVE-1 weights and the JAR remain external; nothing was downloaded.
Current host locations and sizes are recorded in inventory.json as external
dependencies; those host-specific locations are not executable defaults.

When separately authorized to evaluate, the supervised launcher is:

    bash experiments/minecraft/runtime/Minecraft/start_recent_baselines.sh \
      --workers 16 --task-workers 4 --output /absolute/new-or-resumed-output

For MineEvolve add --methods mineevolve_frozen. The service is named
beat-minecraft-october.service, separate from the old project's unit. It uses
KillMode=control-group and a child subreaper, checks this user's total live
Minecraft count against 16, and reaps only its own descendants. It retains the
demonstrated Java Popen wait and stale-reset cleanup fixes. It targets this
host's systemd cgroup-v1 layout. No continuation watcher was enabled or copied.
The launcher was syntax-checked; no service was started during consolidation.

Historical RL's copied entry point now caps workers at 16 while keeping its
32-episode training/evaluation batch. Its original experiment used 32 workers;
this concurrency change must be reported if a new experiment is launched.

Raw measurements and unavailable historical inputs
--------------------------------------------------
Ignored data is stored under BEAT/runs/minecraft_october/:
  recent_baselines_20261029/  BAR+PSN: 1,856 final evaluation episodes.
  mineevolve_20261030/        MineEvolve: 960 final evaluation episodes.

Only setting/protocol/errors/task CSV/summary files, frozen/initial/candidate
artifacts, and evaluation/development result.json and summary.json were copied.
The original compilation/session SQLite files, auth state, logs, screenshots,
videos, caches, and standard controller weights were excluded. The separate
recovered RL initial checkpoint is described above. All three methods' 88 frozen
artifacts and 88 completed task summaries are retained. Original setting/result
records retain their historical source-path strings as evidence, not defaults.

The original October RL root, seven-baseline paired evaluation root, and old
offline compilation root are absent at their original /scratch paths. The
copied runtime/Minecraft/paper/minecraft_task_results.csv is a historical source
index, not a substitute for those missing files. The legacy RL/main-baseline
drivers require restored specs, frozen plans, histories, and cases before those
historical runs can be reproduced. The initial checkpoint is available locally.
Existing BEAT specs
were not silently substituted. See inventory.json for the exact missing inputs.
Rebuilding the available summary exports remains
fully independent of those missing paths.

Potential historical telemetry was also preserved locally: eight October 1
Swanlab binary backups under runs/minecraft_october/historical_telemetry_20261001.
They contain telemetry markers, including eval_u000 in one file, but have not
been decoded. They are not restored episode datasets and do not establish any
additional result. The backup inventory records their source and local paths;
these opaque files remain Git-ignored.
