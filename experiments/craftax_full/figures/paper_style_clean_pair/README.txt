Requested baseline and prior figure pair
========================================

PDF delivery copies, freshly regenerated and checked against the PNGs:
  fig3_baselines_with_PPO_and_PPO_RNN.pdf
  fig4_prior_final.pdf
These contain the same measurements and layouts as the canonical PDFs below;
the explicit filenames distinguish them from earlier downloaded versions.

fig3_baselines.png / .pdf
  BEAT, ARM-FM, Voyager, PPO, PQN, PPO-RNN, scalar. All four tasks use three seeds,
  including the retained SCALAR EnterDungeon result.

fig4_prior_ablation.png / .pdf
  Weak-prior PPO, strong-prior, BEAT. The yellow strong-prior curve uses
  the legacy fixed-tree implementation with seeds 0/1 for EnterDungeon only.
  Its other three panels use retained SCALAR with seeds 0/1/2. All other
  methods use seeds 0/1/2.

Native PPO and PPO-RNN appear in the ordinary baseline figure only. The
prior figure has no small note below it. Provenance remains explicit here, in metadata.json
and in the plotted CSVs. The prior figure combines different implementations
and seed counts after inspection of results; it must not be described as a
uniform-method, all-three-seed ablation. The original figures and main table
are preserved. No measured values, seeds or uncertainty were fabricated.

Both figures retain the paper's four-panel layout, axes, bottom legend and
20M-frame causal EWMA. Lines show development success (not final held-out
test success), averaged across the available declared seeds; bands show
sample SD. Alignment is within observed common ranges, without extrapolation.

Inputs: ../../results/curve_seed_counts.csv and the archived historical
measurements in ../paper_style_prior_followup/legacy_inputs/learning_curves.csv.

Regenerate from the repository root:
  python scripts/plot_craftax_paper_figures.py \
    --output experiments/craftax_full/figures/paper_style_clean_pair \
    --legacy-curves experiments/craftax_full/figures/paper_style_prior_followup/legacy_inputs/learning_curves.csv \
    --clean-pair
