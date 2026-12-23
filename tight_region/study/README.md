# Tight-region data unfolding: Pythia vs Herwig setup, with and without W+jets subtraction, with fakes and misses

The analyser's own run of the student handover `tight_region/convert/README.md`, to compare with the
student's results, plus a third study with fakes and misses. Decisions of the analyser (2026-12-16):

- The target is always the **real 2023 data** (`convert/data`), unfolded once with the Pythia setup
  and once with the Herwig setup. The difference is the ttbar shower/hadronisation model uncertainty.
  There are no MC pseudo-data closures in this study.
- Current standard AUSSIE setup (as `runs/tt40_notracks_{cls,unf}`).
- At most **10M MC events**; the reader scales the weights by all/used events
  (`weight_scale = total / num`), so the MC normalisation is kept.

## Studies

| study | simulation (training) | target (data population) | unfolded result |
|---|---|---|---|
| s1 (check 1) | matched ttbar + tW | data + negated W+jets of the setup | matched particle level |
| s2 (check 2) | matched ttbar + tW | data | matched particle level |
| s3a | matched ttbar + tW | (data + negated W+jets) x delta(x) | fiducial particle level (matched + misses) |
| s3b | matched ttbar + tW | data x delta(x) | fiducial particle level (matched + misses) |

- **matched** = `pass_reco & pass_truth`. The fiducial region is the converter's particle-level selection
  itself (`fiducial=pass_truth`, new reader option): the tight cuts at particle level.
- **W+jets subtraction** (reco level, README "Background Subtraction" on GitHub `main`): the W+jets half
  of the setup goes into the data population with all linear weights negated (`inputs/wjets_neg`), and the
  reader keeps the sign of every weight (`signed_weights=true`). The step-1 classifier then learns
  (data - W+jets) / simulation, and step 2 transfers that to particle level. All data and template
  events are used (`holdout_data=none`); the subtracted yield is 5233 (Pythia half) / 5035 (Herwig half)
  events.
- **Fakes** (study 3): acceptance classifier delta(x) = P(fiducial | x) trained on the setup's signal
  sim (fakes vs matched reco events, 2 repeats averaged), applied to every target event
  (`apply_acceptance_tight.py`), including the negated W+jets. **Misses**: the unfolding weight nu(z)
  learned on matched events is applied to the misses too (implicit efficiency; manual chapter
  "Acceptance and efficiency").
- Data events get weight 1 (`unit_weight_dsid=0`; x delta in study 3).

## Setup (both steps; see `run_chain.sh`)

SALT transformer (`cls/wwbb_salt`, `unf/wwbb_salt` = AutoDiffUnfolder), PCBT b-tagging at reco level,
particle-level flavour labels, 10 jets, `holdout=exclude` for the sim (the held-out 10 % are used for
the evaluation), 150 epochs with patience 10, classifier lr 3e-4. Two repeats per run.

## Files

- `make_inputs.py`: negated W+jets copies and the target directories (symlinks).
- `run_chain.sh <setup> <rep> <gpu> [smoke]`: one chain (acceptance classifier, s1, s2, delta, s3a, s3b).
- `launch_all.sh`: four chains in detached tmux (GPU 0-3). Status: `logs/status_tight_*.txt`.
- `apply_acceptance_tight.py`: delta(x) on the targets, matched by row order (data eventNumbers repeat
  across runs).
- `evaluate_tight.py`: unfolded yields and distributions, Pythia vs Herwig per study (`model.pdf`), the
  studies per setup (`studies.pdf`), acceptance closure on held-out MC, `summary.md`.
- Code changes in the repository: `src/datasets/wwbb.py` (`fiducial="pass_truth"`, `holdout_data`,
  `unit_weight_dsid`, weight detection over all files of a population), `src/utils/metrics.weighted_auc`
  (AUC with signed weights; sklearn refused them); tests `tests/test_tight_region_reader.py`,
  `tests/test_weighted_auc.py`.

## Uncertainties shown

MC statistics of the held-out sim and the spread of the two repeats. The statistical uncertainty of the
data is **not** included (no bootstrap), so chi2 values between unfolded results measure differences
relative to MC statistics + training noise only.
