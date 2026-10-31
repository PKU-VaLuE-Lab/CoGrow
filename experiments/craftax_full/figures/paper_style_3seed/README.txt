Craftax three-seed figures in the style of BEAT.pdf Figures 3 and 4
================================================================

fig3_baselines.png / .pdf
  BEAT, ARM-FM, Voyager, PPO, PQN, PPO-RNN, scalar.
fig4_prior_ablation.png / .pdf
  PPO, Weak-prior PPO, strong-prior, BEAT.

Both use the corrected retained <=800M results, seeds 0/1/2. BEAT maps to
method ID v2 (CoGrow (v2) in the earlier overview). The scalar and strong-prior
labels deliberately refer to exactly the same SCALAR curves, including the
corrected Full Craftax Diamond runs. No training or evaluation was rerun.
The 800M limit is a reporting cap; some methods retain original 1B learning-
rate schedules, as documented in the main experiment guide.

Layout follows the manuscript: four panels in one row, the same task titles,
shared Environment steps (M) label, Success rate (%) on the left, bottom
legend, sans-serif fonts and the corresponding method colors. Both figures
use identical axes. Diamond and Dungeon retain the paper's 30% and 100%
ceilings; Ladder and Mines increase to 50% and 25% to contain the new data
and uncertainty. PNGs are 4080 x 1230 at 300 dpi; PDFs contain vector graphics.

Statistics: development success, not independent final-test success. Each
seed was causally smoothed with a 20M-frame EWMA half-life, then linearly
aligned within the common observed range to compute an unweighted mean and
sample SD (ddof=1). These exports reuse results/curve_seed_counts.csv exactly.
Every included aggregate has seeds 0, 1 and 2; partial-seed tails are omitted.
No extrapolation, new smoothing or synthetic initial/final points are added.
Bands show mean +/- sample SD and are clipped only at probability bounds.
The per-figure CSVs and metadata.json retain exact plotted values and labels.

Differences from the manuscript's original comparisons
------------------------------------------------------
SAC, GRPO and SkillRL have only older two-seed records and are not inserted
into these three-seed figures. PPO-RNN and corrected SCALAR are available
additional baselines. Weak-prior PPO is the release achievement-bonus variant,
not the manuscript's manually staged variant. SCALAR uses adapted published
fixed modules, not a new VLM-refinement run. The paper's original Figure 4
caption about manually/VLM-generated decompositions cannot be reused verbatim.
These are method comparisons, with the interface/prior differences documented
in ../../README.txt, rather than an isolated causal test of online control.

Suggested captions
------------------
Figure 3: Learning curves on Full Craftax. BEAT is compared with structured
and general RL baselines over four goals within 800M environment steps.
Curves show three-seed mean development success and shaded sample standard
deviation, after a 20M-step causal EWMA per seed and alignment within the
common observed range.

Figure 4: Adaptive organization and fixed priors in Full Craftax. BEAT is
compared with PPO, the fixed achievement-bonus Weak-prior PPO variant, and
strong-prior PPO using SCALAR's fixed skill modules. Curves use the same
three-seed development-success statistics and smoothing as Figure 3.

Regenerate from the repository root:
  python scripts/plot_craftax_paper_figures.py

The existing overview figure and original experiment records are unchanged.
