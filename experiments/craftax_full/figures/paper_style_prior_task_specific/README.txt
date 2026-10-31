Task-specific prior comparison requested after inspecting the earlier figures
============================================================================

fig4_prior_task_specific.png / .pdf uses one shared strong-prior legend item
and the same solid yellow curve style in all four panels. PPO remains purple;
Weak-prior PPO, PPO-RNN and BEAT retain their previous colors and measurements.

Strong-prior sources:
  EnterDungeon: historical fixed-tree strong_prior, seeds 0 and 1.
  CollectDiamond / UnlockGnomishLadder / EnterGnomishMines: retained published
  SCALAR fixed-module adaptation, seeds 0, 1 and 2.

The figure itself notes the two-seed historical EnterDungeon exception. The
shared label does not make the underlying implementations identical. This
is a requested task-specific presentation selected after observing results;
it is not an all-three-seed or uniform-method prior ablation. The original
figures, source measurements and final comparison table remain unchanged.

Curves show development success with 20M-frame causal EWMA per seed and mean
+/- sample SD after alignment within each method's common observed range.
No extra seed, zero-filled endpoint, extrapolation or invented measurement
is added. The plotted CSV keeps the true source method ID and seed count even
when the display label is shared; metadata.json maps every panel and legend
item to its implementation and seeds.

The current methods use ../../results/curve_seed_counts.csv. Historical inputs
and their original hashes/configs are preserved in
../paper_style_prior_followup/legacy_inputs/. See that directory's guide for
the EnterDungeon audit and the distinction between these implementations.

Regenerate from the repository root:
  python scripts/plot_craftax_paper_figures.py \
    --output experiments/craftax_full/figures/paper_style_prior_task_specific \
    --legacy-curves experiments/craftax_full/figures/paper_style_prior_followup/legacy_inputs/learning_curves.csv \
    --task-specific-prior
