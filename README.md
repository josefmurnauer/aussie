# AUSSIE — Adversary-free Unfolding SanS Iteration or Emulation

AUSSIE is a non-iterative, discriminative method for unbinned unfolding of multidimensional collider observables. It reweights a simulated reference dataset to correct for detector effects without requiring iterations, adversarial training, or surrogate forward models.

> **Paper** &nbsp; *"Unfolding without Iterations, Adversaries, or Surrogates"*
> Ayodele Ore and Tilman Plehn — [arXiv:2602.24282](https://arxiv.org/abs/2602.24282)

## Overview

Unfolding is the inverse problem of deconvolving observed (reco-level) measurements to recover the underlying truth (part-level) distributions. AUSSIE phrases this problem in terms of density ratios and solves it in two steps:

1. **Classification** — Train a classifier $R_\theta(x)$ to estimate the reco-level density ratio $p_\text{data}(x) / p_\text{sim}(x)$.
2. **Unfolding** — Train a part-level network $\overline R_\varphi(z)$ such that its forward mapping matches $R_\theta(x)$, by minimizing the RKHS norm of the functional gradient of an MLC loss. This directly yields part-level weights that solve the unfolding integral equation — no iterations needed.

Two unfolding model subclasses are provided for the second step:

| Model | Best for | Description |
|------|----------|-------------|
| `KernelUnfolder` | Low-dimensional observables | Analytic Gaussian kernel with a scale hyperparameter $\Lambda$ |
| `AutoDiffUnfolder` | High-dimensional / point-cloud data | Uses the Neural Tangent Kernel via `autograd`; no extra hyperparameters |

As baselines/cross-checks alongside AUSSIE, this repository also provides:

| Baseline | Description |
|---|---|
| `OmniFolder` / `IterationExperiment` | Classic iterative OmniFold reweighting |
| `TUnfoldExperiment` | Binned, unregularized matrix-inversion unfolding (naive TUnfold), including an $A$/$B$ response-matrix comparison with/without AUSSIE/OmniFold reweighting applied to the response |

## Project Structure

```
aussie/
├── aussie.py               # Entry point (Hydra)
├── config/                 # Hydra configuration files
│   ├── default.yaml        #   Global defaults
│   ├── cls.yaml            #   Classification experiment
│   ├── unf.yaml            #   Unfolding experiment
│   ├── itr.yaml            #   OmniFold iteration experiment
│   ├── tun.yaml             #   TUnfold binned baseline experiment
│   ├── pretrain.yaml       #   Self-supervised backbone pretraining
│   ├── dataset/            #   Dataset configs (zjet, gaussian_toy, wwbb, wwbb_multi, …)
│   ├── net/                #   Network configs (mlp, lgatr, …)
│   └── cluster/            #   Cluster submission configs
├── src/
│   ├── datasets/           # Dataset readers & preprocessors
│   │   ├── gaussian.py     #   Gaussian toy example
│   │   ├── zjet.py         #   Zj substructure observables
│   │   ├── zjet_particle.py#   Zj jet constituents
│   │   ├── wwbb.py         #   WWbb reco (token/four-vector-based, LGATr) events
│   │   └── wwbb_multi.py   #   WWbb reco (fixed scalar features, MLP) events
│   ├── experiments/        # Experiment logic
│   │   ├── classification.py   # Step 1: reco-level classifier
│   │   ├── unfolding.py        # Step 2: AUSSIE unfolder (+ statistical uncertainty)
│   │   ├── iteration.py        # OmniFold iterative baseline
│   │   ├── tunfold.py           # Binned, unregularized TUnfold baseline
│   │   └── pretraining.py       # Self-supervised backbone pretraining
│   ├── models/             # Model wrappers
│   │   ├── classifier.py   #   Classifier model
│   │   ├── unfolder.py     #   Unfolder models (Kernel & AutoDiff subclasses)
│   │   └── pretrain.py     #   Masked feature/token reconstruction pretext tasks
│   ├── networks/           # Neural network architectures
│   │   ├── mlp.py          #   Multi-layer perceptron
│   │   ├── lgatr.py        #   Lorentz Geometric Algebra Transformer
│   │   └── transformer.py  #   Transformer backbone
│   └── utils/              # Utilities
│       ├── trainer.py      #   Training loop (incl. distributed/DDP support)
│       ├── plotting.py     #   Result plotting
│       ├── plotting_atlasstyle.py  # ATLAS-style plotting variant
│       ├── transforms.py   #   Data preprocessing
│       ├── metrics.py      #   chi2 / Wasserstein / MSE evaluation metrics
│       ├── tunfold.py      #   TUnfold response-matrix inversion + covariance propagation
│       ├── tunfold_ab.py   #   A/B response-matrix construction (with/without unfolding weights)
│       ├── uncertainty.py  #   Bootstrap & replica-based statistical uncertainty estimation
│       ├── replica.py      #   Per-event replica bootstrap weight attachment
│       ├── pretrain.py     #   Pretrained-backbone transfer loading
│       ├── distributed.py  #   Multi-GPU (DDP) helpers
│       └── cluster.py      #   SLURM/PBS/Moab job submission
├── compare_tunfold_ab.py    # Standalone: A/B response-matrix comparison script
├── compare_uncertainty_evolution.py  # Standalone: uncertainty evolution over OmniFold iterations
├── check_replica_lognormality.py     # Standalone: replica-weight distribution diagnostic
├── compare_classifiers_uncertainty.py# Standalone: classifier comparison with uncertainty
├── env.yaml                # Conda environment specification
├── setup.sh                # Environment setup script (for clusters)
└── LICENSE                 # MIT License
```

## Installation

Create the conda environment and install dependencies:

```bash
conda env create -f env.yaml
conda activate aussie
```

**Requirements:** Python 3.10, PyTorch, Hydra, NumPy, Matplotlib, Pandas, scikit-learn, SciPy, TensorBoard, [schedulefree](https://github.com/facebookresearch/schedule_free), [energyflow](https://energyflow.network/) (for the Zj dataset).

For constituent-level / token-based experiments using LGATr (`wwbb`), `xformers` and `jvp_flash_attention` are additionally required.

## Usage

AUSSIE is configured and launched with [Hydra](https://hydra.cc). All experiments are run through the same entry point:

```bash
python aussie.py --config-name <CONFIG> [overrides]
```

### Step 1 — Classification

Train the reco-level density ratio classifier:

```bash
python aussie.py --config-name cls/gaussian
```

### Step 2 — Unfolding (AUSSIE)

Train the part-level unfolder, pointing to the trained classifier:

```bash
python aussie.py --config-name unf/gaussian model.cls_path=<path/to/classifier/run>
```

### OmniFold Baseline

Run iterative OmniFold for comparison:

```bash
python aussie.py --config-name itr/gaussian iterations=10
```

### Common Overrides

Override any config value from the command line:

```bash
# Change batch size and learning rate
python aussie.py --config-name unf ... training.batch_size=2048 training.lr=5e-4

# Use a different dataset
python aussie.py --config-name cls/wwbb_multi

# Chain AUSSIE steps 1 & 2 using the iteration experiment
python aussie.py --config-name itr/wwbb_multi unf.model._target_=src.models.AutoDiffUnfolder iterations=1

# Skip training and only evaluate / plot existing results
python aussie.py prev_exp_dir=<path/to/run> train=false
```

**Note on rerunning existing directories:** when using `prev_exp_dir=<path>`, Hydra validates any CLI overrides against `config/rerun.yaml`'s bare structure *before* the target run's own saved config is loaded — so any key that isn't part of `rerun.yaml`/`default.yaml` (e.g. `tunfold.*`, `uncertainty.*`) must be prefixed with `+`, regardless of whether the target run's own config already contains that key:

```bash
python aussie.py prev_exp_dir=<path/to/run> train=false evaluate=false +tunfold.enabled=true +uncertainty.enabled=true
```

### Available Datasets

| Config name | Description |
|---|---|
| `gaussian` | 1D Gaussian toy example |
| `zjet` | Jet substructure observables (6D) |
| `zjet_corrected` | Jet substructure observables with hidden variables correction (6D) |
| `zjet_particle` | Jet constituents (full phase space) |
| `wwbb` | $WWbb$ reco-level events as token clouds (four-vectors + type flags), for use with LGATr |
| `wwbb_multi` | $WWbb$ reco-level events as 8 fixed scalar observables (muon/jet $p_T$, $E$), for use with a plain MLP |

`wwbb`/`wwbb_multi` support both closure tests (e.g. Pythia-vs-Herwig pseudodata, or Pythia-vs-Pythia self-closure) and real-data unfolding, depending on which population is pointed to by `path_data` in the dataset config. See [Closure Tests](#closure-tests) below.

## Outputs

Each run is saved to `runs/<run_name>/<timestamp>/` and contains:

- **Hydra config** — full resolved configuration (`.hydra/`)
- **Checkpoints** — best and optionally periodic model checkpoints
- **TensorBoard logs** — training / validation loss curves
- **Plots** — reco- and part-level distribution comparisons, evaluation metrics, and (optionally) statistical-uncertainty and response-matrix diagnostics — see below

View training curves with:

```bash
tensorboard --logdir runs/
```

### Standard plot outputs (`plots/` subdirectory of every `cls`/`unf` run)

| File | Contents |
|---|---|
| `latents.pdf` | Part-level (truth) observable distributions: Data, Sim, Classifier, AUSSIE, and (if enabled) TUnfold reweighted curves, with ratio/pull panels |
| `observables.pdf` | Reco-level observable distributions + classifier score/AUC diagnostic |
| `metrics.pdf` / `metrics.npz` | $\chi^2/N$ and Wasserstein distance per observable, per curve (log-scale bar charts); `metrics.npz` additionally stores the MSE |
| `tunfold_correlations.pdf` | TUnfold's truth-bin correlation matrices per observable (if `tunfold.enabled=true`) |
| `uncertainty_matrices.pdf` | Statistical-uncertainty covariance/correlation matrices and relative-error comparisons (if `uncertainty.enabled=true`) — see [Statistical Uncertainties](#statistical-uncertainties) below |

## TUnfold Baseline

`TUnfoldExperiment` (and the equivalent integration inside `UnfoldingExperiment.plot()`) implements a **binned, deliberately UNREGULARIZED** matrix-inversion unfolding baseline (the $\tau=0$ limit of TUnfold, cf. Schmitt, *TUnfold*, JINST 2012), included specifically to illustrate the numerical instability of plain matrix inversion relative to AUSSIE/OmniFold.

For each benchmark observable, a 1D truth-reco migration matrix $A$ (column-normalized: $A_{ij} = P(\text{reco}=i \mid \text{truth}=j)$) is built from simulation, using twice as many reco bins as truth bins. The observed data histogram is unfolded via the **unregularized Moore-Penrose pseudo-inverse** $\hat y = A^+ y$, with negative bins clipped to zero.

### Running standalone

```bash
python aussie.py --config-name tun/wwbb_multi
```

Produces `plots/latents.pdf` (Sim/Data/TUnfold curves), `plots/tunfold_correlations.pdf`, and `plots/metrics.npz` (with a `"TUnfold"` curve entry), in the same format as `ClassificationExperiment`/`UnfoldingExperiment`.

### Integrated into an AUSSIE unfolding run

Set in `unf.yaml` (or override on the command line):

```yaml
tunfold:
  enabled: true
  num_bins_truth: ${plotting.num_bins}
  reco_bin_factor: 2
  clip_negative: true
```

With this enabled, every `latents.pdf` page additionally shows a **TUnfold** curve (dark navy blue, alongside the green Classifier and yellow AUSSIE curves) with a correctly error-propagated uncertainty band, and `metrics.npz`/`metrics.pdf` gain a `"TUnfold"` column for direct $\chi^2$/Wasserstein comparison.

### Statistical uncertainty propagation

TUnfold's uncertainty is propagated analytically (not by resampling): assuming the pseudodata's per-bin statistical uncertainty is uncorrelated (diagonal $V_y$), standard linear error propagation gives

$$\hat y = A^+ y, \qquad V_{\hat y} = A^+ \, V_y \, (A^+)^\top$$

Note that $V_{\hat y}$ is **not** diagonal in general — any correlations appearing in it are induced entirely by the (unregularized) matrix inversion mixing reco bins together, which is exactly the instability this baseline is meant to expose.

### A/B response-matrix comparison

The standalone script `compare_tunfold_ab.py` compares **two** binned unfolding strategies built from the same joint (reco, truth) simulation histogram $M$:

- **$A$** — column-normalized ($P(\text{reco}\mid\text{truth})$), unfolded via the unregularized pseudo-inverse (equivalent to the TUnfold baseline above).
- **$B$** — row-normalized ($P(\text{truth}\mid\text{reco})$), unfolded via a **direct**, one-shot correction $\hat y = B\, y_\text{reco}$ — no inversion, automatically non-negative, but biased toward the simulation's truth-level prior (equivalent to the zeroth iteration of D'Agostini-style "Bayesian" unfolding).

For each of $A$ and $B$, a **starred** variant ($A^*$, $B^*$) is additionally built using a simulation population reweighted by a **converged AUSSIE/OmniFold run's final per-event weight** (the observed pseudodata is unchanged). Comparing $A$ to $A^*$ answers: *was $A$'s instability mostly a prior/migration-shape mismatch (fixable by reweighting the simulation), or is it intrinsic to the detector's migrations for this observable (persists even given a near-perfect prior)?*

```bash
python compare_tunfold_ab.py --omnifold_unf_dir runs/unfold_wwbb_multi/<timestamp> --num_bins_truth 15 --reco_bin_factor 2
```

Produces:
- `compare_tunfold_ab.pdf` — overlay/ratio-to-data plots and $A$/$B$/$A^*$/$B^*$ metrics bar charts
- `compare_tunfold_ab_correlations.pdf` — truth-bin correlation matrices for each of $A$/$B$/$A^*$/$B^*$
- `compare_tunfold_ab_matrices.pdf` — heatmaps of the response matrices $A$, $A^*$, $B$, $B^*$ themselves, the raw joint histogram $M$ (log-scaled, for both raw and reweighted simulation — exposing low-statistics response-matrix bins that normalization alone hides), and the $A^*-A$ difference map showing exactly where the reweighting redistributes probability mass

The script also prints a `cond(A)` vs. `cond(A^*)` table (condition number of the response matrix) and a count of negative pre-clip bins for each — a large improvement in $A^*$'s conditioning indicates a prior/migration-shape effect; near-identical conditioning indicates an intrinsic, detector-driven instability.

Pass `--split train` instead of the default `--split test` to run the **same comparison as a closure test** — evaluating the response matrix and pseudodata against the *training* events instead of held-out ones, to check for overfitting (a large train-vs-test gap in $\chi^2$ or in the $A$-vs-$A^*$ conditioning improvement indicates the classifier/unfolder has memorized aspects of the training sample rather than learning something that generalizes).

## Statistical Uncertainties

AUSSIE/OmniFold's statistical uncertainty is decomposed into several distinct, clearly-labeled pieces, since naively bootstrapping a trained ML-based unfolder conflates several different effects. All machinery is in `src/utils/uncertainty.py` and `src/utils/replica.py`, and is written into every `unf` run's `plots/uncertainty_matrices.pdf` when enabled.

### 1. MC-stat / data-reference-stat (cheap, no retraining required)

Enable via, in `unf.yaml`:

```yaml
uncertainty:
  enabled: true
  n_boot: 200
  seed: 0
  distribution: lognormal   # or "poisson"
  lognormal_sigma: 1.0
  control_exp_dir: null
```

For each observable and each curve (Classifier, AUSSIE), the already-computed per-event weight is perturbed by independent per-event multiplicative noise (Poisson(1) or log-normal with matched mean 1), repeated `n_boot` times, and the resulting histogram covariance/correlation matrix is estimated empirically. The same is done for the data/pseudodata reference population. **This captures only the statistical uncertainty of a fixed, already-trained weight function due to the finite size of the population being histogrammed** — it is retraining-free and cheap, but it does *not* capture how sensitive the *trained network itself* is to which data sample was used for training.

Also produced: a relative-error comparison plot per observable/curve, overlaying $\sqrt{\Sigma w^2}$ (the simple closed-form, diagonal-only formula), $\sqrt{\mathrm{diag}(\mathrm{Cov})}$ (from the full bootstrap covariance — should coincide with the simple formula in the $n_\text{boot}\to\infty$ limit, serving as a closure check), and the same formula evaluated **before unfolding** (on the raw simulation weight), to visualize how much reweighting inflates the per-bin relative uncertainty.

### 2. Genuine data-statistical uncertainty (requires retraining, via replicas)

This requires training a **$K$-way ensembled** classifier (and, via `joint_ensembling=true`, a matched $K$-way ensembled unfolder), where each of the $K$ "replica" ensemble members is trained on its own independent bootstrap draw of the **data/pseudodata** population only (simulation events are never bootstrap-varied). All $K$ replicas train in a single job via `MLP`'s `StackedLinear`-based batched-ensemble mechanism — this is *not* the same as $K$ fully separate training jobs.

```yaml
model:
  net:
    ensembled: 60          # K, must match replica_bootstrap.n_replicas exactly

replica_bootstrap:
  enabled: true
  n_replicas: 60
  seed: 0
  distribution: poisson    # or "lognormal" -- controls the TRAINING-time
                            # bootstrap; independent of uncertainty.distribution
                            # above, which only affects the retraining-free
                            # evaluation-time diagnostics
  lognormal_sigma: 1.0
```

For the unfolder, additionally set `model.joint_ensembling: true` so unfolder replica $k$ is trained specifically against classifier replica $k$'s frozen output.

**Important caveat:** the resulting $K$-replica ensemble spread **conflates genuine data-statistical variation with training/initialization stochasticity** (each `StackedLinear` ensemble member also has its own independent weight initialization). To isolate the former cleanly, train a matching **control ensemble** — identical architecture and $K$, but with `replica_bootstrap.enabled: false`, so every member sees identical, unperturbed data and the only source of spread is initialization/optimization noise:

```bash
# 1. Data-varying classifier
python aussie.py --config-name cls/wwbb_multi

# 2. Control classifier (same K, bootstrap OFF)
python aussie.py --config-name cls/wwbb_multi_control

# 3. Data-varying unfolder
python aussie.py --config-name unf/wwbb_multi model.cls_path=<path/to/run-1>

# 4. Control unfolder
python aussie.py --config-name unf/wwbb_multi_control model.cls_path=<path/to/run-2>

# 5. Regenerate run-3's plots with control subtraction
python aussie.py prev_exp_dir=<path/to/run-3> train=false evaluate=false +uncertainty.control_exp_dir=<path/to/run-4>
```

`decompose_data_stat_covariance` then computes $\mathrm{Cov}_\text{data} \approx \mathrm{Cov}_\text{total} - \mathrm{Cov}_\text{training-only}$ (negative resulting diagonal entries, if any, are clipped to zero and logged — a frequent occurrence here indicates training stochasticity is *not* subdominant to data-bootstrap variance, and the fixed-seed disjoint-subsample retraining approach below should be preferred instead).

`plots/uncertainty_matrices.pdf` then additionally contains, per observable: the conflated bootstrap-ensemble covariance/correlation, the control-ensemble ("training-only") covariance, and the clean, control-subtracted data-statistical covariance/correlation — for both AUSSIE and (if available) the Classifier.

### 3. Iteration evolution (OmniFold)

Since `IterationExperiment` reuses the identical seed for the training-time replica bootstrap across all iterations, a genuine bootstrap replica corresponds to the *same* resampled pseudodataset carried through the entire iterative procedure. No extra training is needed to visualize how the uncertainty structure evolves — everything is already on disk after running the iteration loop (twice: once data-varying, once control) to convergence:

```bash
python compare_uncertainty_evolution.py --data_exp_dir runs/iterate_wwbb_multi/<timestamp> --control_exp_dir runs/iterate_wwbb_multi_control/<timestamp>
```

Produces `uncertainty_evolution.pdf`: per observable, a scalar line plot of mean relative statistical error vs. iteration (conflated and, if available, control-subtracted "clean" series), plus small-multiples correlation-matrix heatmap grids at representative iterations.

### 4. Diagnosing the replica-weight distribution

`check_replica_lognormality.py` pools every `(event, replica)` weight pair from a $K$-way ensembled run (each event standardized by its own across-replica mean, so events of very different absolute weight scale can be compared on equal footing) and checks whether the replica-to-replica fluctuation is well-described by a log-normal distribution — via a pooled histogram with a variance-matched log-normal overlay, a pooled QQ-plot (the more sensitive check), a per-event relative-std histogram, and a scatter of relative-std vs. mean weight (to check whether fluctuation size depends on how extreme the reweighting is for a given event):

```bash
python check_replica_lognormality.py --exp_dir runs/unfold_wwbb_multi/<timestamp> --curve aussie
```

## Closure Tests

Both `wwbb` and `wwbb_multi` support closure tests, where `path_data` is pointed at a second, independent Monte Carlo sample instead of real data — either a different generator (e.g. Herwig pseudodata against Pythia sim, the default configuration) or, for a stricter self-consistency (null) test, the **same** generator against itself.

**Important:** for a Pythia-vs-Pythia self-closure test, `path_sim` and `path_data` must point at **physically disjoint** sets of events. Pointing both at the same directory with the same fixed seed (the default `seed=42` used identically for both populations in `WWbbData.read`/`WWbbMultiData.read`) will silently draw the **same** indices for both populations via `numpy`'s `default_rng(seed).choice(...)`, producing 100% overlap rather than two independent draws. Split your Monte Carlo sample's parquet chunk files into two disjoint file sets beforehand (e.g. via a simple even/odd chunk-index split) and point `path_sim`/`path_data` at the two resulting directories — no code changes are required once the files themselves are disjoint.

In a correctly-constructed closure test, the classifier should learn $R_\theta(x) \approx 1$ everywhere (AUC $\approx 0.5$) and AUSSIE's unfolded truth-level curve should closely match the raw simulation truth curve, unchanged. Any systematic deviation is attributable to the pipeline's own bias rather than genuine physics differences between populations.

## Background Subtraction

**Recommended method: reco-level subtraction with signed weights.** The background is removed from the data *before* the unfolding. Add the background MC to the data population with negated event weights. The classifier and the unfolder then see data minus background, and the simulation contains the signal only (`ttbar` + `tW`). This is the ±1 weighting of the AUSSIE paper. Nothing in the code is specific to background subtraction; it only requires that the reader keeps the sign of the weights.

The alternative is particle-level subtraction: unfold signal + background against data, then subtract the nominal particle-level background from the unfolded total. It was tested and is **not** recommended. The weights ν(z) also reweight the background, which then no longer cancels per bin, and the $b$-jet observables degrade (see the results below).

### Inputs

| population | content |
| --- | --- |
| `path_sim` | signal MC only: `ttbar` (Pythia 601229/601230) + `tW` (601352/601355) |
| `path_data` | data (or pseudo-data) **plus** every background sample with its weights multiplied by −1 |

- Backgrounds used so far:
  - W+jets: 700777–700784;
  - Z+jets: 700785–700794;
  - diboson: 701085–701125;
  - other single top: 601348/601350/601351.
- W+jets and Z+jets carry about 14 % negative weights already. The signed weights must therefore be kept everywhere, not only for the negated templates.
- `path_data` accepts a directory, a file, or a list of both. Either put symlinks to the data files and the negated templates into one directory, or pass a list.
- `make_split_parts.py` writes the negated copy of a background sample (`--out_aneg`). Every linear weight column is multiplied by −1 (`weight_total_NOSYS`, `weight_truth_NOSYS`, `particleLevel_PL_weight_mc_NOSYS`). `weight_total_squared_NOSYS` stays positive.

### Running it

Step 1 (classifier) and step 2 (unfolder) with the usual configs, plus two settings:

```bash
python aussie.py --config-name cls/wwbb_salt \
    dataset.reader.path_sim=<signal_sim_dir> \
    dataset.reader.path_data=<data_plus_negated_bkg_dir> \
    +dataset.reader.signed_weights=true \
    run_name=<name>_cls

python aussie.py --config-name unf/wwbb_salt \
    dataset.reader.path_sim=<signal_sim_dir> \
    dataset.reader.path_data=<data_plus_negated_bkg_dir> \
    +dataset.reader.signed_weights=true \
    model.cls_path=<path/to/the/classifier/run> \
    run_name=<name>_unf
```

- **`+dataset.reader.signed_weights=true` is mandatory** (default `false`). Without it the reader uses |w|: the negated background is *added* instead of subtracted, and the negative W/Z+jets weights flip sign as well. This was a real bug; the reader's docstring in `src/datasets/wwbb.py` documents the option.
- **Use all events of the data population.** Do not set `dataset.reader.num_data` below the total number of data plus template events (the October runs used `10000000`). A random subsample would drop data and background events independently, and the subtraction would no longer be exact.
- With `normalize`, the data yield is the **signed** sum, i.e. data minus background.
- The October test runs also used `+dataset.reader.holdout=exclude`, `dataset.reader.max_jets=10`, `training.epochs=150` and `training.patience=10`.

### Closure test of the method

`bkg_subtraction_test.py` compares three variants on the event-number held-out events:
- `psub`: particle-level subtraction;
- `recosub`: reco-level subtraction;
- `sigonly`: no background at all, the reference for the Herwig non-closure.

The test samples are built as follows:
- Pseudo-data are Herwig `ttbar` + `tW` plus the backgrounds.
- `make_split_parts.py` splits the background MC into two independent halves, by `(eventNumber // 10) % 2`, with the weights ×2 so that each half carries the full yield.
  - Half B goes into the pseudo-data.
  - Half A provides the templates: the simulation for `psub`, and the negated templates (`Aneg`) for `recosub`.

```bash
python make_split_parts.py --out_a data/bkgtest_parts/A --out_b data/bkgtest_parts/B \
    --out_aneg data/bkgtest_parts/Aneg <background parquet files>
# train the cls/unf runs bkgsub_{cls,unf}_{psub,recosub,sigonly}_rep{1,2} as above, then
python bkg_subtraction_test.py --out runs/heldout_eval/bkgsub
```

Results (chapter "Background subtraction" of `docs/manual/aussie_manual.tex`):
- **Yield:** both methods reproduce the truth yield to 0.1 %.
- **Reco-level subtraction** is as good as no background in the $b$-jet observables. Leading / subleading $b$-jet $p_T$: χ² 3.5 / 11.0 vs 3.8 / 12.9 without background. $m(bb)$: 4.9 vs 5.6. It is slightly worse in the light jets ($N_\text{jets}$: 54.6 vs 31.8).
- **Particle-level subtraction** degrades the $b$-jet observables: $b$-jet $p_T$ 6.8 / 16.4, $m(bb)$ 11.2.
- **What the test does and does not cover:** it uses the same background MC on both sides, so it validates the method, not the background modelling. On real data the background normalisation and shape uncertainties have to be propagated separately, for example by varying the negated templates.
- **Inputs are not in the repository.** The background parquet files and the split parts must be produced from the ntuples (`converter.py` / `convert_to_parquet.py`, then `make_split_parts.py`).

## Self-Supervised Pretraining

Since classification is fundamentally limited by however many labeled (sim vs. data) events are available, `PretrainingExperiment` provides a **self-supervised, label-free** pretraining stage for the classifier's backbone, using the full reco-level event population (simulation *and* data/pseudodata combined, with labels ignored entirely) — giving the network access to strictly more effective statistics than the downstream, label-limited classification task.

Two pretext tasks are provided, matching the two network families:

- **`MaskedFeatureReconstructor`** (MLP / `wwbb_multi`): randomly zeroes a fraction of the (already-standardized) input features per event and trains the network to reconstruct the original values at the corrupted positions (masked denoising-autoencoder loss).
- **`MaskedTokenReconstructor`** (LGATr / `wwbb`): removes one random real token per event (excluded from attention/pooling) and trains the network to predict that particle's own $(p_T, E)$ — a valid regression target for an equivariant scalar output, since both are expressible as Lorentz-invariant combinations given the fixed beam-spurion reference already used elsewhere in the pipeline.

```bash
# 1. Pretrain the backbone (no labels needed -- uses sim+data combined)
python aussie.py --config-name pretrain/wwbb_multi

# 2. Fine-tune the real classifier, transferring the pretrained backbone
python aussie.py --config-name cls/wwbb_multi pretrain_path=<path/to/pretrain/run>
```

`load_pretrained_backbone` transfers weights by matching parameter **name and shape** — anything that doesn't match (typically just the final output layer, since pretraining uses a different `dim_out`) is silently skipped and left at its fresh initialization. Set `freeze_pretrained=true` in the fine-tuning config to freeze the transferred parameters entirely during fine-tuning.

Pretraining the step-2 (unfolder) backbone in the same way is possible but expected to help less: the unfolder's actual difficulty lies in its loss function (matching the frozen classifier's output via a kernel or NTK-gradient objective), which has no self-supervised analogue — pretraining can only warm-start the truth-level backbone's general representation, not the harder, classifier-matching part of the objective.

## SALT Classifier Backbone

As a non-equivariant alternative to LGATr for the token-based `wwbb` dataset, `SALTTransformer` (`src/networks/salt.py`) wraps the [SALT](https://gitlab.cern.ch/atlas-flavor-tagging-tools/algorithms/salt) transformer used for ATLAS flavour tagging (GN2/GN3), built from `salt.models` primitives:

- **Featurization inside the network.** The `wwbb` tokens `[E, px, py, pz, is_mu, is_met, is_jet]` (tailored to LGATr) are converted to per-token $\log p_T$, $\log E$, $\eta$, $\log(1+m)$ (standardized) plus type flags. The LGATr beam-spurion tokens are masked out. The dataset/transform therefore stays shared, so a SALT classifier can be paired with an LGATr unfolder.
- **ParT-style pairwise features** (`edge_embed_dim > 0`): $\log\Delta R$, $\log k_T$, $\log z$, $\log m_{ij}$, $|\Delta\phi|$ and a self-loop flag enter every attention layer as a learned bias via SALT's `EdgeAttention`.
- **Pooling**: `mean`, `attention` (`GlobalAttentionPooling`) or `class_attention` (`ClassAttentionPooling`, ParT/CaiT-style).
- **Head**: the usual AUSSIE `MLP`, so K-way ensembling (`head.ensembled`) works as for LGATr.

```bash
conda env create -f env_salt.yaml && conda activate aussie-salt
python aussie.py --config-name cls/wwbb_salt
python aussie.py --config-name unf/wwbb model.cls_path=<path/to/salt/cls/run>
```

`AutoDiffUnfolder` needs second derivatives of the classifier, which only the math attention kernel provides. It therefore calls `set_attn_backend("torch-math")` on a loaded SALT classifier, since SALT selects its SDPA backend internally and would override the unfolder's outer `sdpa_kernel` context. The standardization constants in `salt.py` were computed on 2M sim events via `compute_feature_stats()`.

## Multi-GPU Training

Distributed (multi-GPU, single-node or multi-node) training is supported via `torchrun` and `DistributedDataParallel`:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 aussie.py --config-name pretrain/wwbb
```

`aussie.py` detects the `torchrun`-launched environment automatically (`src.utils.distributed.setup_distributed`) and assigns each process its own GPU. All checkpoint saving, TensorBoard logging, and plotting is gated to the main process (rank 0) only; validation loss is averaged across ranks via `all_reduce` for consistent early-stopping/best-checkpoint decisions. Before reaching for multi-GPU training, consider first increasing `training.batch_size` and enabling `use_amp=true` on a single GPU — for small-to-medium models, this is often sufficient to reach high GPU utilization without any distributed-training complexity.

## Citation

If you use this code, please cite:

```bibtex
@article{Ore:2026qgp,
    author = "Ore, Ayodele and Plehn, Tilman",
    title = "{Unfolding without Iterations, Adversaries, or Surrogates}",
    eprint = "2602.24282",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "2",
    year = "2026"
}
```

## License

This project is licensed under the [MIT License](LICENSE).