EnterDungeon prior-comparison follow-up
=======================================

fig4_prior_with_ppo_rnn.png / .pdf
  All curves have three training seeds. Adds PPO-RNN as a stronger recurrent
  PPO comparator to PPO, Weak-prior PPO, strong-prior (SCALAR) and BEAT.
  PPO-RNN is an architecture control, not a different prior treatment.

fig4_prior_legacy_reference.png / .pdf
  Also overlays the historical fixed-tree strong_prior adapter as a dashed
  gray line labelled "strong-prior (legacy, 2 seeds)" in all four panels.
  This reference has seeds 0/1 only; the other five methods have seeds 0/1/2.
  This mixed-seed reference figure must not be called an all-three-seed result.

The original two figures in ../paper_style_3seed are preserved. All retained
three-seed values and their labels, including the current SCALAR result, are
unchanged. No run or task panel is replaced based on its observed score.

EnterDungeon audit
------------------
The retained SCALAR curve matches all three original fresh-root evaluation
logs. The final task_9 predicate is ENTER_DUNGEON and SUCCESS_STATE_INDEX=10
correctly denotes completion of ten phases. The independent test evaluates
player_level >= 1 from native fresh resets. No plotting or goal-index error
was found. The curve endpoint is approximately 32.03% (smoothed development
success), distinct from the selected-policy independent test below.

Independent final tests, for context (these values are NOT curve endpoints):
  Current SCALAR, three seeds x 1024 worlds: 37.86% +/- 2.18% sample SD.
  Current PPO, three seeds x 1024 worlds: 48.24% +/- 1.52%.
  Current PPO-RNN, three seeds x 1024 worlds: 78.84% +/- 4.82%.
  Historical strong_prior, two seeds x 256 worlds: 76.17% in each seed.
The historical cohort, seed count and implementation differ; this is an
explicitly identified supplementary reference, not a matched final-test row.

Current SCALAR uses the author's published fixed module functions adapted to
the goal; EnterDungeon retains the first ten phases and uses reset probability
0.9. The legacy strong_prior instead uses assets/craftax/strong_prior JSON
trees with the BEAT fixed-tree learner. These are not the same implementation.
The original current-SCALAR 1B results average 46.91%, but are outside the
800M reporting cap and are not substituted into either figure.

Statistics and provenance
--------------------------
Current methods reuse ../../results/curve_seed_counts.csv unchanged: 20M-frame
causal EWMA per seed, linear alignment within observed common ranges, mean
and sample SD. The legacy source CSV retains per-seed measured counts and EWMA
values, checked against the original root_goal_history. Both legacy seeds
are aggregated over their common range using the same smoothing convention.
No extra seed, extrapolated tail or test result is added to a learning curve.
The selected historical source is shown consistently across all four tasks.

legacy_inputs/ retains the compact measured data, original config/test records,
fixed trees and source hashes. Per-figure plotted CSVs and metadata.json make
the exact included seed counts and source identities explicit.

Regenerate from the repository root:
  python scripts/plot_craftax_paper_figures.py \
    --output experiments/craftax_full/figures/paper_style_prior_followup \
    --legacy-curves experiments/craftax_full/figures/paper_style_prior_followup/legacy_inputs/learning_curves.csv
