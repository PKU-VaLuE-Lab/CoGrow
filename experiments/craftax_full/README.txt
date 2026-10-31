Full Craftax: retained October 2026 final comparison

This bundle documents an already completed experiment. Curation did not run
training, simulators, final evaluation, or an LLM. The authoritative pointer is
runs/selected_craftax_3seed_20261020/primary_result.json. Its final report is
retained_800M/, and its corrected presentation figure is dated 2026-10-26.
The earlier 2026-10-25 figure predates the corrected SCALAR Diamond result.

Start here
  figures/paper_style_clean_pair/    Latest requested pair: full baseline list;
                                    prior excludes PPO/PPO-RNN and uses legacy
                                    2-seed Dungeon, with no in-figure footer
  figures/paper_style_3seed/          Fig. 3 baselines and Fig. 4 prior comparison
                                    (PNG/PDF, three seeds, paper-style layout)
  figures/paper_style_prior_followup/ Prior comparison with three-seed PPO-RNN;
                                    separate dashed historical two-seed reference
  figures/paper_style_prior_task_specific/ Shared strong-prior label; explicitly
                                    uses legacy two-seed prior for EnterDungeon
  figures/craftax_800M_3seeds.png       All eight methods, four task panels
  results/table_craftax_800M.tex       Final table, exact-count mean/rank
  results/final_test_summary_800M.csv  Mean and sample SD across three seeds
  results/final_test_per_seed_800M.csv All 96 selected-policy test results
  results/learning_curves.csv         Unsummarized development curve points
  results/curve_seed_counts.csv       Smoothed mean/SD and contributing seeds
  results/heldout_results_compact.json Verified final counts; world rows omitted
  manifest.json                      File inventory and original relative paths
  provenance/run_index.json           Source trajectory for every result
  provenance/selection.json           Development-selected checkpoint provenance
  settings/                          Initial/final configs and small input assets
  selected_policies/                  Selected trees/settings, without weights
  source_snapshots/                   Literal historical code, no symlinks
  rerun_commands.txt                  Plot regeneration and training entrypoints

Completed scope
  Environment: Full Craftax, Craftax-Symbolic-v1; not Craftax-Classic.
  Tasks: collect_diamond, enter_dungeon, unlock_gnomish_ladder,
         enter_gnomish_mines. Native task predicates remain unchanged.
  Methods: BEAT v2, PQN, PPO, ARM-FM, Voyager, SCALAR, PPO-RNN, Weak-prior.
  Seeds: 0, 1, 2. There are 60 distinct training trajectories and 96 task/seed
  results. PPO/PQN/PPO-RNN/Weak-prior each share one training trajectory across
  four tasks per seed; the other four methods train separately per task.
  Selection: highest raw fresh-root development success at <=800M transitions,
  earliest checkpoint on ties. Development has 256 repeated worlds; BEAT v2
  uses 70000000 + 10000*training_seed. Earlier baseline development seeds follow
  their archived configs; they are not retroactively changed to that formula.
  Final test: all 96/96 completed, 1024 fresh worlds per selected policy,
  world seeds 110000000, 110010000, 110020000. Maximum episode length 100000.
  During curation each saved count was checked against its 1024 original world
  rows and the selected frame. Those raw world rows and weights are excluded.

Final independent-test success (%; mean over three training seeds)
  Method             Diamond   Dungeon   Unlock ladder   Enter mines
  BEAT v2              24.35     90.07        30.11            15.98
  PQN                   5.92     53.26         0.36             0.00
  PPO                   7.19     48.24         0.98             0.07
  ARM-FM               10.77     69.56         3.39             0.03
  Voyager               2.31     70.74         1.33             0.03
  SCALAR               12.01     37.86         9.41             1.24
  PPO-RNN              11.85     78.84         0.03             0.00
  Weak-prior            6.61     50.59         0.39             0.03
  BEAT v2 sample SD:     5.47      2.48        14.40             6.60

The figure calls BEAT v2 "CoGrow (v2)" and the table calls it "CoGrow";
these are labels for the same method ID v2. The table's "Strong Prior" is
SCALAR, and "Human-designed Prior" is the release achievement-bonus Weak-prior
variant. These labels do not make either implementation a different method.
The numerical lead is within this selected comparison, not a verified general
Craftax leaderboard claim. The final table contains eight methods, not all ten
methods from the earlier two-seed study.

What the curve means
Each line is development success, not final-test success. Apply a 20M-frame EWMA
to each seed, then an unweighted mean and sample SD. The presentation figure
uses only evaluation ranges shared by all three seeds; it does not extrapolate
or fill missing tails. Final success comes from the independent test above.

Online BEAT protocol
The final v2 starts from each original single-leaf JSON and original domain
prior, a random MLP512 policy, and no transferred policy/planner memory. It
exposes the original environment source, observation contract, its own current
organization, diagnostics, development evidence and decision memory to an
isolated planner. No baseline results, tuned target scores or final-test worlds
are mounted. The planner may revise the declarative tree/rewards/focus, inherit
heads, and change whitelisted learning/replay controls. Optional GRU transfer
was permitted, but all 12 final runs retained first_layer_shared MLP policies.
The common initial unclipped reward and unit kill-progress scale are initial
settings, not gains attributable to online adaptation.
All 12 runs executed 799997952 complete-batch transitions and started 12 reviews.
Planner: gpt-6.1-sol / xhigh. First review after 50M; subsequent planner-selected
intervals 30M-100M measured from application and rounded to evaluation boundaries;
no new review after 700M. One Diamond seed-1 planner error was retained under the
normal error policy. Actual event counts/config changes are preserved in
provenance/online_control_summary.json. This was not a Luna-planned study.

Necessary interpretation boundaries
1. The primary result retains <=800M prefixes. 800M-to-1B continuations were
   excluded after a continuation-discontinuity audit. SCALAR, PPO-RNN and some
   seed-2 ARM-FM/Voyager prefixes still use their original 1B LR schedules.
   Therefore "selected within 800M" is more precise than claiming every run
   was initially scheduled identically. Per-trajectory schedules are retained.
2. Five missing seed-2 ARM-FM/Voyager checkpoints required fresh replacement
   runs with the original inputs and 1B schedules, capped at 800M. Both their
   curves and tests were replaced. Three SCALAR Diamond runs were also replaced
   after correcting the Full/Classic prerequisite mismatch. No old zero-score
   SCALAR Diamond curve is mixed with the corrected test results.
3. SCALAR is published fixed skill modules, not its full online LLM refinement.
   Diamond uses its published Classic Diamond chain with Full Craftax interface
   adaptations; other objectives use prefixes of its published Gnomish chain.
   The actual retained runtime marker identifies flow-rl commit
   e0d940fc2b193d1d884038b8139d77cffbc7b6e2 and its Craftax fork commit
   96cd5e1706d02b09500e28d7498e635e578e4815. Do not substitute a different
   extracted-tree marker for these runtime/source-archive identities.
4. ARM-FM and Voyager are typed shared-learner adaptations, not full original
   agents. Their seed-0/1 planner calls used gpt-5.6-sol/xhigh by retained user
   choice; newer calls used gpt-6.1-sol/xhigh. Model aliases are not dated weights.
5. Observation/architecture/prior access is not perfectly matched: BEAT and
   phase-based structured adapters include nearest block/entity offsets with
   radius 30; native PPO/PPO-RNN/Weak-prior configs use radius 0. PQN retains its
   own native network/settings. SCALAR retains its published skill interface.
   These are method comparisons, not an isolated causal test of online control.
6. Native learners use their optimistic-reset training; structured learners can
   use frontier replay. Selection and final tests always use fresh-root starts.
   The release Weak-prior uses achievement bonuses, not the manuscript's staged
   weak-prior description. Inspect the copied settings before comparing methods.

Source and runtime
Current entrypoints: beat/craftax/online.py, online_control.py, adaptive.py,
train.py, tree.py, model.py; beat/craftax/native_experiment.py, selected_native.py;
beat/craftax/baselines/{arm_fm,voyager}/; scripts/run_selected_scalar.py and
scripts/prepare_scalar_runtime.py. Original task/prior assets are assets/craftax/.
All final v2 runs used source_snapshots/v2_20261019. Repairs used the respective
dated snapshots. The snapshots retain original source text, including historical
paths; configs/indexes in this bundle use repository-relative paths. They must
be rebased to a new run when executing, not passed blindly to a historical path.
The SCALAR snapshot preserves symbolic runtime Python code, not renderer image
assets or the entire upstream project. Root third_party source archives and
upstream licenses remain the source for the full runtime.

The frozen v2 environment record reports Python 3.11.15, JAX/JAXlib 0.6.1,
Flax 0.10.6, Optax 0.2.5, Craftax 1.6.1. The benchmark Craftax revision is
c3c2e0d038c4e641f9481320c158f457f30c28f3 (THIRD_PARTY.md); the archived record
also contains exact hashes of planner-visible environment files. The current
requirements/craftax.txt may target newer packages; it is not the historical
lockfile. Historical runs used an external heuristic-agent-diamond conda env
and Craftax checkout; fresh runs need a compatible installed Craftax, JAX/CUDA,
and authenticated Codex planner runtime. See the repository dependency docs for
current portable setup. Exact historical scores also require the excluded
selected weights and stochastic planner responses; a fresh run is new evidence.
requirements-final.txt pins only the historical versions evidenced by the
environment record plus the documented Craftax source revision. Install it in
a separate Python 3.11 environment; it does not invent missing CUDA/transitive
pins or claim to be a complete historical lockfile.

Only a concise inventory of earlier pilots/studies is retained in
provenance/history_inventory.json. They are not merged into this main result.
No checkpoints, optimizer/simulator snapshots, large logs, or live process files
are included. Original runs were not modified.
