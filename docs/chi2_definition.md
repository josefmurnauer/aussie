# chi2 definition: unification of 2026-11-26

Reviewer feedback: chi2 values were computed differently in different places. Requirement (user):
one definition, absolute yields, never normalised histograms.

## The definition (owner: `src/utils/metrics.py`)

- `chi2_per_bin(y, var, y_ref, var_ref)`: mean over the bins with filled reference of
  `((y - y_ref) / sqrt(var + var_ref))^2`, absolute yields, `var = sum w^2`.
- `combine_repeats(hists)` / `prediction_hist(vals, w[K, N], bins)`: a curve made of K repeats
  (trainings, ensemble members, posterior samples on the same events) is the mean over K with
  `var` = mean stat. variance + spread^2 over K (ddof=1). `chi2_of_repeats` returns its chi2 and
  the single-repeat (stat-only) chi2 values.
- `observable_bins(...)`: the one binning rule, for plots and chi2. Discrete observables
  (`discrete=True` or an integer width) get bins centred on the values; `xlims` are the OUTER
  edges, otherwise the data range.
- Test: `tests/test_chi2_definition.py` (absolute yields, discrete bin centres, plot legend chi2
  == `compute_chi2` for both plotting modules, signed weights, repeat combination).

## What was different before, and where

| Where | Before | Now |
| --- | --- | --- |
| HEAD `metrics.compute_chi2` (committed) | unit-area histograms, sum / (num_bins - 1) | `chi2_per_bin` (working tree since the morning of 11-26) |
| `plotting.py` x3, `plotting_atlasstyle._compute_bins` | own bins; discrete `xlims` read as bin CENTRES, data range up to max | `observable_bins` |
| plot legends / `metrics.pdf` for a curve with weights [K, N] | stat. only (mean of w^2) | `prediction_hist` (stat. + spread) |
| `plot_repeat_summary.py --reference` | reference weights rescaled to the pseudo-data total before chi2 and chi2_ref | absolute yield |
| `plot_repeat_summary`, `compare_orderings`, `bkg_subtraction_test`, `evaluate_effake` (`abs`), `plot_effake_clean` | local copies of stat (+) spread, with (mean sigma)^2 | `combine_repeats` (mean sigma^2) |
| `evaluate_effake` `explicit_abs` | stat. only, no spread | `combine_repeats` |
| `evaluate_effake` `paired_abs` | prediction error from the PRIOR weights, no spread | unfolded weights, `combine_repeats` |
| `compare_orderings` bins, `InclusiveBinned` bins | local quantile/logspace copies | `observable_bins` |
| zjet datasets `discrete=2, xlims=(0, 60)` | centres | `xlims=(-1, 61)` (outer edges; same bins as before) |
| `plotting*.py` lognormal moments | `exp(log w + v/2)`: NaN for negative weights | `w * exp(v/2)` (sign-safe, same for w > 0) |

Deliberately different quantities with their own names (not the chi2 against data):
`chi2_ref` (plot_repeat_summary) and `chi2_same` (closure_metrics) compare two reweightings of the
same events with the variance of their difference and no data variance; `modelling_bands` adds
systematic bands to the variance.

## Checks

- `python -m pytest tests/test_chi2_definition.py`: 10 passed. The absolute-yield test fails on
  the HEAD definition (a 5 % yield scale cancels after unit-area normalisation).
- Real artifact: `plot_repeat_summary.py` rerun of `runs/heldout_eval/summary_oct26/tt40_flav`
  into `.../tt40_flav_chi2unified` (same cache): all 210 chi2 values in summary.json bit-identical.
  Expected: each group there has one run, so the repeat combination is stat. only, and the n_jets
  data-range bins equal the old fixed 2.5..10.5 bins (verified at reco and truth level).
- Not rerun: evaluate_effake / plot_effake_clean / bkg_subtraction_test / compare_orderings
  (only imports + an undefined-name scan); `explicit_abs`, `paired_abs` and multi-repeat curves
  will change when rerun.

## Follow-up commits of 2026-11-26

- Classifier loss sums both classes over one common count: it learns W_dat/W_sim independent of
  N_dat/N_sim (tests/test_classifier_loss.py). Takes effect for newly trained classifiers.
- Weights (src/utils/weights.py): signed MC weights everywhere (`event_weights`); members of an
  ensemble / repeats combined by the arithmetic mean of the weights (`mean_logweight`), which keeps
  their mean yield (the geometric mean lowered it by 0.074 % on 7 members of r40_path_epochs).
- evaluate_heldout.py: per-run held-out inputs; iterated runs start from nu_{k-1} w.
- Regeneration status: runs/heldout_eval/_regen_2026-11-26/README.md (most effake/bkg outputs are
  blocked by purged run configs and input files).
