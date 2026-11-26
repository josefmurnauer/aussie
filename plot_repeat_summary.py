"""
Summary plots over repeated trainings, evaluated on the common
eventNumber held-out set (see evaluate_heldout.py).

For every observable, at reco level (observables.pdf) and truth level
(latents.pdf), one ATLAS-style plot shows the Herwig data, the
unweighted Pythia sim and, for each method (group of repeats), the MEAN
histogram (absolute event yields, never normalised) over the repeats, with the STD across repeats as
error bars and the statistical error (sqrt(sum w^2) of one repeat) as a
shaded band. The legend gives chi2/N (absolute yields, src.utils.metrics.chi2_per_bin via
BinnedObservable in evaluate_heldout) as
mean ± std over repeats (rep.) ± paired-bootstrap std (stat.).

Classifier runs (step 1) reweight sim with exp(lw_x); unfolder runs
(step 2) with exp(lw_z), applied at truth level (latents) and pushed
forward to reco level (observables).

Each PDF starts with the overall-performance pages (one per group, first run):
  reco : log R_theta(x) of the run's classifier for Herwig, the Pythia prior and the
         reweighted Pythia -- the reweighted Pythia should follow Herwig everywhere
  truth: log nu(z) of the unfolder evaluated on Herwig truth and on Pythia truth,
         and the reweighted Pythia (the particle-level counterpart)
  --judge RUN: log R(z) of an independent particle-level classifier trained on Herwig
         truth vs Pythia truth (classifier with dataset.reader.swap_levels=true), all
         groups on one common axis
The legends give the weighted AUCs (Herwig vs Pythia): 0.5 = indistinguishable.
  --reference RUN: reweighted-Pythia baseline (as for the rwp pseudo-data): Pythia weighted with
         the density ratio r(z) of a particle-level classifier Herwig vs Pythia, i.e. the best
         direct particle-level reweighting of Pythia onto Herwig with one weight per event
         (absolute yield, NOT renormalised; the classifier's constant is not exact). It is
         drawn as an extra curve (its chi2 vs the pseudo-data is the floor reachable with one weight
         per event), and every curve gets chi2_ref/N against it: squared differences over the
         variance of the difference of the two weightings of the SAME Pythia events,
         sum_i (w_i nu_i - w_i r_i)^2, plus the repeat spread.
The observables are the low-level set of flavour_observables.lowlevel_observables
(--obs_set standard / flavour for the former sets).

Usage (defaults reproduce the SALT vs LGATr repeat study):
    python plot_repeat_summary.py --out runs/heldout_eval/summary_plots
    python plot_repeat_summary.py --group "SALT cls" cls "runs/rep_salt_rep*/*/" ...
"""

import argparse
import glob
import json
import os
import shlex
import sys

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from evaluate_heldout import BinnedObservable, HeldoutCache, event_weights, predict, run_inputs
from evaluate_unfolding_heldout import predict_unfolder
from flavour_observables import flavour_observables, lowlevel_observables
from src.datasets.wwbb import WWbbData
from src.utils.weights import mean_logweight
from src.datasets.wwbb import WWbbProcess
from src.utils import plotting_atlasstyle as pa
from src.utils.metrics import chi2_per_bin, combine_repeats, observable_bins

DEFAULT_GROUPS = [
    # label, kind, glob, color, linestyle
    ("SALT classifier", "cls", "runs/rep_salt_rep*/*/", "#009826", "--"),
    ("LGATr classifier", "cls", "runs/rep_lgatr_rep*/*/", "#13b2b7", "--"),
    ("SALT AUSSIE", "unf", "runs/unfrep_salt_cls*_rep1/*/", "#FFC300", "-"),
    ("LGATr AUSSIE", "unf", "runs/unfrep_lgatr_cls*_rep1/*/", "#6A4C93", "-"),
]
COLOR_DATA, COLOR_SIM = "black", "#B22222"
COLORS_REF = ["#444444", "#9E9E9E"]  # reweighted-Pythia baselines (--reference)
COLORS_PHI = ["#F77F00", "#8D6E63"]  # particle-level step-1 analogue Pythia x R_phi(z) (--particle_cls)
COLOR_STEP1 = "#D81B60"  # reco-level step-1 classifier Pythia x R_theta(x) (--step1_curve)
NAME_DATA, NAME_SIM = "Herwig Pseudo-Data", "MC Simulation Pythia"  # --data_name / --sim_name


def plot_bins(obs, exp_vals, sim_vals, num_bins):
    """bins of the plots and of chi2 (src.utils.metrics.observable_bins: log bins / integer bins
    where the observable asks)"""
    return observable_bins(exp_vals, sim_vals, num_bins, obs.qlims, obs.xlims, obs.log_bins, obs.discrete)


def hist(vals, w, bins):
    """weighted histogram (absolute yields) and its stat. error sqrt(sum w^2)"""
    y, _ = np.histogram(vals, bins=bins, weights=w)
    y2, _ = np.histogram(vals, bins=bins, weights=w**2)
    return y, np.sqrt(y2)


def weighted_auc(s_pos, w_pos, s_neg, w_neg):
    """ROC AUC of the score s for positives (Herwig) vs negatives (Pythia) with event weights"""
    order = np.argsort(np.concatenate([s_pos, s_neg]), kind="stable")
    is_neg = np.concatenate([np.zeros(len(s_pos), bool), np.ones(len(s_neg), bool)])[order]
    w = np.concatenate([w_pos, w_neg])[order]
    neg_below = np.cumsum(np.where(is_neg, w, 0.0))
    return float(np.sum(np.where(~is_neg, w * neg_below, 0.0)) / (w_pos.sum() * w_neg.sum()))


class ScoreObservable:
    """a per-event score (log weight of a classifier) shown like an observable: precomputed values for all held-out
    events (sim and data) instead of a compute function"""

    def __init__(self, name, label, values, xlims=None, qlims=None, log_bins=False, logy=False, num_bins=31,
                 ratio_ylim=(0.5, 1.5)):
        self.name, self.label, self.values = name, label, values
        self.xlims, self.qlims, self.log_bins, self.logy, self.discrete = xlims, qlims, log_bins, logy, False
        self.num_bins, self.ratio_ylim = num_bins, ratio_ylim


def score_observables(score, sym, what):
    """three pages for a classifier score (log R): the weight R in the bulk (0.1-99.9 %), R over the full range
    (log y), and the classifier output R / (1 + R)"""
    r = np.exp(score)
    sig = 0.5 * (1.0 + np.tanh(0.5 * score))
    tag = "x" if "theta" in sym else "z"
    return [
        ScoreObservable(f"score_{tag}", rf"${sym}$ ({what})", r, qlims=(1e-3, 1 - 1e-3), log_bins=True),
        ScoreObservable(f"score_{tag}_full", rf"${sym}$ ({what}, full range)", r,
                        xlims=(r[np.isfinite(r)].min(), r[np.isfinite(r)].max()), log_bins=True, logy=True, num_bins=61),
        ScoreObservable(f"score_{tag}_prob", rf"classifier output ${sym} / (1 + {sym})$", sig, xlims=(0.0, 1.0),
                        logy=True, num_bins=51),
    ]


def score_page(pdf, png, s_dat, w_dat, s_sim, w_sim, curves, xlabel, second, num_bins=40, full=False, prob=False,
               prior_label=None):
    """distribution of a per-event score for Herwig, the Pythia prior and reweighted Pythia curves
    [(label, weights, color, ls[, scores])] (scores: own event set, default s_sim), absolute yields, with ratio to
    Herwig and pull; legend with AUCs. The scores are log weights (log R, log nu); the x axis shows the weight
    exp(score) on a logarithmic axis, the y axis is linear (bulk: 0.1-99.9% quantiles, overflow in the
    edge bins). full=True: the full score range of all events (prior and curves) on a logarithmic y axis,
    to show isolated populations outside the bulk. prob=True: the raw classifier output
    sigmoid(score) = R / (1 + R) in [0, 1] on a linear x axis, logarithmic y axis"""
    ok_d, ok_s = np.isfinite(s_dat), np.isfinite(s_sim)
    if prob:
        sig = lambda v: 0.5 * (1.0 + np.tanh(0.5 * v))  # overflow-free sigmoid
        s_dat, s_sim = sig(s_dat), sig(s_sim)
        curves = [(*c[:4], sig(c[4])) if len(c) > 4 else c for c in curves]
        lo, hi = 0.0, 1.0
        num_bins = 50
    elif full:
        num_bins *= 2
        lo, hi = min(s_dat[ok_d].min(), s_sim[ok_s].min()), max(s_dat[ok_d].max(), s_sim[ok_s].max())
        for _, _, _, _, *s_c in curves:
            if s_c:
                lo, hi = min(lo, np.nanmin(s_c[0])), max(hi, np.nanmax(s_c[0]))
    else:
        lo, hi = np.quantile(np.concatenate([s_dat[ok_d], s_sim[ok_s]]), [1e-3, 1 - 1e-3])
    bins = np.linspace(lo, hi, num_bins + 1)
    centers = 0.5 * (bins[1:] + bins[:-1])
    y_dat, e_dat = hist(np.clip(s_dat, lo, hi), w_dat, bins)  # absolute yields
    fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([7, 7.0]), n_ratios=2)
    rax.axhline(1.0, color="gray", lw=1); pax.axhline(0.0, color="gray", lw=1)
    pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)
    auc_prior = weighted_auc(s_dat, w_dat, s_sim, w_sim)
    edges = bins  # histogramming in the score (log weight)
    if not prob:
        bins, centers = np.exp(bins), np.exp(centers)  # display the weight itself (log x axis)
    ax.errorbar(centers, y_dat, yerr=e_dat, fmt="o", ms=4, color=COLOR_DATA, zorder=6, label=NAME_DATA)
    # w_sim: the reference curve, by default the Pythia prior (iterated step 1: the Pythia input of that iteration)
    for label, w_c, color, ls, *s_c in [(prior_label or f"{NAME_SIM} (prior)", w_sim, COLOR_SIM, ":")] + curves:
        s_c = s_c[0] if s_c else s_sim
        y, e = hist(np.clip(s_c, lo, hi), w_c, edges)
        auc = auc_prior if w_c is w_sim else weighted_auc(s_dat, w_dat, s_c, w_c)
        ax.step(bins, pa._dup_last(y), where="post", color=color, ls=ls, lw=1.6, label=f"{label}: AUC = {auc:.4f}")
        with np.errstate(divide="ignore", invalid="ignore"):
            rax.step(bins, pa._dup_last(y / y_dat), where="post", color=color, ls=ls, lw=1.4)
            pull = (y - y_dat) / np.sqrt(e**2 + e_dat**2)
        good = np.isfinite(pull)
        pax.plot(centers[good], pull[good], marker="o", ms=2.5, lw=1.0, ls=ls, color=color)
    span = np.inf if prob else np.log10(bins[-1] / bins[0])
    if prob:
        ticks = list(np.linspace(0, 1, 11))
        labels = [f"{t:.1f}" for t in ticks]
    elif span < 3:  # readable intermediate values
        ticks = [t for t in (0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 30, 100) if bins[0] <= t <= bins[-1]]
        labels = [f"{t:g}" for t in ticks]
    else:  # wide range: decades only, every second one beyond 6 decades
        k = np.arange(np.ceil(np.log10(bins[0])), np.floor(np.log10(bins[-1])) + 1)
        k = k[(k % 2 == 0)] if span > 6 else k
        ticks, labels = list(10.0 ** k), [rf"$10^{{{int(e)}}}$" for e in k]
    for a_ in (ax, rax, pax):
        if not prob:
            a_.semilogx()
        a_.set_xticks(ticks)
        a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    pax.set_xticklabels(labels)
    ax.set_xlim(bins[0], bins[-1]); rax.set_ylim(0.5, 1.5); pax.set_ylim(-5, 5)
    ax.set_ylabel("Events / bin", fontsize=pa.AXIS_LABEL_FONTSIZE)
    rax.set_ylabel(r"$\frac{\mathrm{Pred.}}{\mathrm{Data}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
    pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
    pax.set_xlabel(xlabel, fontsize=pa.AXIS_LABEL_FONTSIZE)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.80), **{**pa.LEGEND_KWARGS, "fontsize": 7})
    if full or prob:
        ax.set_yscale("log")
        pos = y_dat[y_dat > 0]
        # at most 7 decades: single events with tiny MC weights would otherwise set the floor
        ax.set_ylim(max(0.3 * pos.min(), 1e-7 * pos.max()) if len(pos) else 1e-3, ax.get_ylim()[1] * 1e3)
    else:
        ax.set_ylim(0, ax.get_ylim()[1] * 1.8)
    pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress", atlas_second=second)
    pdf.savefig(fig)
    fig.savefig(png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs=3, action="append", metavar=("LABEL", "KIND", "GLOB"),
                    help="add a group of repeats (KIND: cls | unf | ens = one ensemble of unfolders, "
                         "log nu averaged over the runs); replaces the defaults")
    ap.add_argument("--out", default="runs/heldout_eval/summary_plots")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--n_boot", type=int, default=50, help="bootstrap replicas for the chi2 stat. error")
    ap.add_argument("--pagewidth", type=float, default=14)
    ap.add_argument("--obs_order", default="pt", choices=("pt", "dr3", "dr_all"),
                    help="jet ordering defining j1, j2, ... in the plots (event weights do not depend on it; "
                         "each run gets its inputs in its own training ordering)")
    ap.add_argument("--flavour_obs", type=int, default=None, metavar="WP",
                    help="plot the flavour-split observables of flavour_observables.py instead "
                         "(two leading b / light / any jets; reco b-tag: PCBT bin >= WP)")
    ap.add_argument("--obs_set", default="lowlevel", choices=("lowlevel", "standard", "flavour"))
    ap.add_argument("--wp", type=int, default=4, help="PCBT working point of the reco b-jets (lowlevel / flavour)")
    ap.add_argument("--no_scores", action="store_true",
                    help="skip the classifier-score / nu(z) pages (e.g. runs whose models were deleted; observables from the cache)")
    ap.add_argument("--data_name", default="Herwig Pseudo-Data", help="legend name of the pseudo-data")
    ap.add_argument("--sim_name", default="MC Simulation Pythia", help="legend name of the simulation")
    ap.add_argument("--judge", action="append", default=[], metavar="[NAME=]GLOB",
                    help="particle-level judge classifier run (swap_levels=true); repeatable")
    ap.add_argument("--particle_cls", action="append", default=[], metavar="[NAME=]GLOB",
                    help="particle-level classifier run (swap_levels=true, Herwig vs Pythia truth): the step-1 "
                         "procedure at particle level, Pythia x R_phi(z) in ABSOLUTE yields (not normalised); "
                         "R_phi(z) score pages and an extra curve in the particle-level and reco observables (reco: pushed forward "
                         "through the Pythia response, compared with the step-1 ratio); repeatable")
    ap.add_argument("--compact", action="store_true",
                    help="no per-group score / judge pages; instead three score pages in the observable style with "
                         "all curves: reco level on the first group's step-1 classifier axis R_theta(x), particle "
                         "level on the first --particle_cls axis R_phi(z) (weight, full range, classifier output)")
    ap.add_argument("--step1_curve", action="store_true",
                    help="reco-level observables: also draw Pythia x R_theta(x) of the first group's step-1 "
                         "classifier (the reco-level target that the unfolded weight nu(z) has to reproduce)")
    ap.add_argument("--reference", action="append", default=[], metavar="[NAME=]GLOB",
                    help="particle-level classifier run (swap_levels=true) whose ratio r(z) reweights Pythia "
                         "as reweighted-Pythia baseline; chi2_ref/N of all curves against the first one; repeatable")
    args = ap.parse_args()
    global NAME_DATA, NAME_SIM
    NAME_DATA, NAME_SIM = args.data_name, args.sim_name
    if args.flavour_obs is not None:
        args.obs_set, args.wp = "flavour", args.flavour_obs
    if args.obs_set != "standard":
        assert args.obs_order == "pt", "flavour observables are defined on pT-ordered jets"

    if args.group:
        palette = ["#009826", "#13b2b7", "#FFC300", "#6A4C93", "#3A86FF", "#F77F00", "#E5383B", "#8D6E63"]
        groups = [(l, k, g, palette[i % len(palette)], "--" if k == "cls" else "-")
                  for i, (l, k, g) in enumerate(args.group)]
    else:
        groups = DEFAULT_GROUPS
    groups = [(l, k, sorted(r for p in g.split() for r in glob.glob(p)), c, ls) for l, k, g, c, ls in groups]  # GLOB: space-separated patterns
    groups = [g for g in groups if g[2]]
    for l, k, runs, *_ in groups:
        print(f"{l:20s} ({k}): {len(runs)} runs")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "cmd.txt"), "w") as f:  # to regenerate the page later
        f.write(" ".join(shlex.quote(x) for x in sys.argv) + "\n")
    cache_path = os.path.join(args.out, "predictions_cache.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}

    first_cfg = OmegaConf.load(os.path.join(groups[0][2][0], ".hydra/config.yaml"))
    heldout = HeldoutCache(first_cfg.dataset.reader)
    # observables (j1, j2, ...) are defined in this jet ordering
    raw = heldout(args.obs_order) if args.obs_set == "standard" else heldout("pt", "pcbt", True)
    labels = raw.labels.numpy().astype(int)
    w = event_weights(raw)
    sim, dat = labels == 0, labels == 1
    w_sim, w_dat = w[sim], w[dat]
    max_jets = raw.mask_x.shape[1] - 2

    # per-run sim event weights (cached, inference is the slow part)
    weights = {}
    for label, kind, runs, *_ in groups:
        weights[label] = []
        for r in runs:
            key = os.path.normpath(r)
            if key not in cache:
                print(f"  predicting {key}")
                raw_r = heldout(**run_inputs(OmegaConf.load(os.path.join(r, ".hydra/config.yaml"))))
                lw = predict(r, raw_r, args.device)[sim] if kind == "cls" else \
                    predict_unfolder(r, raw_r, sim, args.device)
                cache[key] = mean_logweight(lw) if lw.ndim > 1 else lw
                np.savez(cache_path, **cache)
            weights[label].append(w_sim * np.exp(cache[key]))
        if kind == "ens":
            weights[label] = [w_sim * np.exp(mean_logweight([cache[os.path.normpath(r)] for r in runs]))]  # arithmetic mean of nu

    # overall-performance scores (cached): the classifier score log R_theta(x) on all events and,
    # for unfolders, log nu(z) on the Herwig truth (the sim part is the reweighting itself)
    def cached(key, fn):
        if key not in cache:
            print(f"  predicting {key}")
            cache[key] = fn()
            np.savez(cache_path, **cache)
        return cache[key]

    scores = {}
    for label, kind, runs, *_ in ([] if args.no_scores else groups):
        r = runs[0]
        cfg_r = OmegaConf.load(os.path.join(r, ".hydra/config.yaml"))
        cls_run = r if kind == "cls" else os.path.normpath(cfg_r.model.cls_path)
        raw_r = lambda: heldout(**run_inputs(OmegaConf.load(os.path.join(cls_run, ".hydra/config.yaml"))))
        s = {"x": cached(f"score_x:{cls_run}", lambda: predict(cls_run, raw_r(), args.device))}
        # iterated OmniFold / AUSSIE: the step-1 classifier of iteration k separates Herwig from Pythia x nu_{k-1}(z)
        # (chained weights of the previous iterations); s["x_in"] = log nu_{k-1} on the sim events (0: iteration 1)
        s["x_in"], s["it_in"] = np.zeros(sim.sum()), None
        if (prev := OmegaConf.load(os.path.join(cls_run, ".hydra/config.yaml")).get("prev_it_path", None)):
            prev_unf = os.path.normpath(os.path.relpath(os.path.join(prev, "unf")))
            s["x_in"] = cached(prev_unf, lambda: predict_unfolder(
                prev_unf, heldout(**run_inputs(OmegaConf.load(os.path.join(prev_unf, ".hydra/config.yaml")))),
                sim, args.device))
            s["it_in"] = os.path.basename(os.path.normpath(prev))
        if kind in ("unf", "ens"):
            raw_u = lambda cfg_r=cfg_r: heldout(**run_inputs(cfg_r))  # loaded only if a prediction is missing
            members = runs if kind == "ens" else runs[:1]
            s["z_dat"] = np.mean([cached(f"nu_dat:{os.path.normpath(m)}",
                                         lambda m=m: predict_unfolder(m, raw_u(), dat, args.device)) for m in members], 0)
            s["z_sim"] = np.mean([cache[os.path.normpath(m)] for m in members], 0)
        scores[label] = s
    def judge_scores(spec, default_name):
        """(name, log R(z) on all held-out events) of a particle-level classifier (swap_levels=true)"""
        name, pattern = spec.split("=", 1) if "=" in spec else (default_name, spec)
        judge = os.path.normpath(glob.glob(pattern)[0])

        def run(judge=judge):
            rj = heldout(**run_inputs(OmegaConf.load(os.path.join(judge, ".hydra/config.yaml"))))
            swapped = WWbbData(x=rj.z, z=rj.x, mask_x=rj.mask_z, mask_z=rj.mask_x, labels=rj.labels,
                               batch_size=[len(rj)])
            return predict(judge, swapped, args.device)
        return name, cached(f"judge:{judge}", run)

    judges = dict(judge_scores(spec, "judge") for spec in args.judge)
    # reweighted-Pythia baselines: Pythia weighted with the particle-level ratio r(z)
    references = {}
    for spec in args.reference:
        name, s_ref = judge_scores(spec, "reference")
        w_ref = w_sim * np.exp(s_ref[sim])
        # absolute yields like every other curve (no renormalisation to the pseudo-data yield): the
        # classifier's constant is not exact (+1 to +4 % for the 40 GeV judges) and that shows in its chi2
        print(f"reference {name}: yield / pseudo-data = {w_ref.sum() / w_dat.sum():.4f}")
        references[name] = w_ref
    # step 1 at particle level: Pythia x R_phi(z), absolute yields
    phis = {}
    for spec in args.particle_cls:
        name, s_phi = judge_scores(spec, "R_phi")
        phis[name] = (s_phi, w_sim * np.exp(s_phi[sim]))
        print(f"R_phi {name}: yield / pseudo-data = {phis[name][1].sum() / w_dat.sum():.4f}")
    summary = {"auc_x_cls": {}, "auc_x": {}, "auc_z": {}, "auc_z_phi": {}, "auc_judge": {}, "auc_judges": {}}

    # paired Poisson bootstrap (same seed/convention as evaluate_heldout.py)
    # for the statistical error of chi2
    rng = np.random.default_rng(0)
    boot = [(rng.poisson(1.0, sim.sum()), rng.poisson(1.0, dat.sum())) for _ in range(args.n_boot)]

    def chi2_stat_err(binned, w_curve):
        return np.std([binned.chi2(w_dat * md, w_curve * ms) for ms, md in boot])

    process = WWbbProcess()
    pw = args.pagewidth
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    levels = (
        ("reco", process.observables_x, raw.x, "observables.pdf"),
        ("truth", process.observables_z, raw.z, "latents.pdf"),
    ) if args.obs_set == "standard" else (
        ("reco", flavour_observables("reco", args.wp), raw.x, "flavour_observables.pdf"),
        ("truth", flavour_observables("truth", args.wp), raw.z, "flavour_latents.pdf"),
    ) if args.obs_set == "flavour" else (
        ("reco", lowlevel_observables("reco", args.wp), raw.x, "observables.pdf"),
        ("truth", lowlevel_observables("truth", args.wp), raw.z, "latents.pdf"),
    )
    page = (lambda *a, **k: None) if args.compact else score_page

    if args.compact:  # score axes as extra "observables" (precomputed per-event values), same style and curves
        axes_x = (scores[groups[0][0]]["x"], r"R_\theta(x)", "step-1 classifier") if groups[0][0] in scores else None
        axes_z = (next(iter(phis.values()))[0], r"R_\phi(z)", "particle-level classifier") if phis else None
        nu_obs = []
        if groups[0][0] in scores and "z_dat" in scores[groups[0][0]]:  # common nu(z) axis: the first unfolder
            s0 = scores[groups[0][0]]
            lnu = np.zeros(len(labels))
            lnu[sim], lnu[dat] = s0["z_sim"], s0["z_dat"]
            nu = np.exp(lnu)
            nu_obs = [ScoreObservable("score_nu", rf"$\nu(z)$ ({groups[0][0]})", nu, qlims=(1e-3, 1 - 1e-3), log_bins=True),
                      ScoreObservable("score_nu_full", rf"$\nu(z)$ ({groups[0][0]}, full range)", nu,
                                      xlims=(nu.min(), nu.max()), log_bins=True, logy=True, num_bins=61)]
        judge_obs = nu_obs + [ScoreObservable(f"judge_{jn}", rf"$R_{{\rm judge}}(z)$ (judge: {jn})", np.exp(sj),
                                     qlims=(1e-3, 1 - 1e-3), log_bins=True) for jn, sj in judges.items()]
        levels = tuple((lvl, (score_observables(*ax_) if ax_ else []) + (judge_obs if lvl == "truth" else [])
                        + list(obs_l), f, fn)
                       for (lvl, obs_l, f, fn), ax_ in zip(levels, (axes_x, axes_z)))

    for level, observables, feats, fname in levels:
        print(f"Plotting {level} level -> {fname}")
        with PdfPages(os.path.join(args.out, fname)) as pdf:
            # overall performance first
            for gi, (label, kind, runs, color, ls) in enumerate(groups):
                if label not in scores:
                    continue
                s = scores[label]
                w_curve = weights[label][0]
                if level == "reco":
                    # step-1 classifier ratio: Pythia x R_theta(x) on the axis of its own score; for unfolding
                    # groups also Pythia x nu(z) (the particle-level weight pulled back) on the same axis.
                    # Each: bulk, the full range (log y) for populations outside it, the raw output in [0, 1]
                    w_in = w_sim * np.exp(s["x_in"])  # Pythia input of this step 1 (prior, or x nu_{k-1})
                    in_label = None if s["it_in"] is None else \
                        rf"{NAME_SIM} $\times \nu(z)$ of {s['it_in'].replace('_', ' ')} (step-1 input)"
                    w_cls = w_in * np.exp(s["x"][sim])
                    sets = [("", f"{label}: step-1 classifier (run 1)",
                             (rf"{NAME_SIM} $\times$" + (r" $\nu_{k-1}(z)$" if in_label else "") + r" $R_\theta(x)$ (step 1)",
                              w_cls))]
                    if kind != "cls":
                        sets.append(("_nu", f"{label}: unfolder weight on the classifier axis (run 1)",
                                     (rf"{NAME_SIM} $\times \nu(z)$ (unfolded, run 1)", w_curve)))
                    sets = [(vtag, second, [(clabel, wc, color, ls)]) for vtag, second, (clabel, wc) in sets]
                    if phis:  # the particle-level ratio pushed forward: Pythia x R_phi(z) vs what step 1 demands
                        sets.append(("_phi", f"{label}: particle-level ratio on the classifier axis",
                                     [(sets[0][2][0][0], w_cls, color, ls)] +
                                     [(rf"{NAME_SIM} $\times R_\phi(z)$, {pname}", w_phi, COLORS_PHI[pi % len(COLORS_PHI)], "-.")
                                      for pi, (pname, (_, w_phi)) in enumerate(phis.items())]))
                    for vtag, second, curves_v in sets:
                        for tag, xl, kw in (("", r"$R_\theta(x)$", {}),
                                            ("_full", r"$R_\theta(x)$ (full range)", dict(full=True)),
                                            ("_prob", r"classifier output $R_\theta / (1 + R_\theta)$", dict(prob=True))):
                            page(pdf, os.path.join(args.out, "png", f"reco_score_{gi}{vtag}{tag}.png"),
                                       s["x"][dat], w_dat, s["x"][sim], w_in if vtag != "_nu" else w_sim,
                                       curves_v, xl, second,
                                       prior_label=in_label if vtag != "_nu" else None, **kw)
                    summary["auc_x_cls"][label] = weighted_auc(s["x"][dat], w_dat, s["x"][sim], w_cls)
                    summary["auc_x"][label] = weighted_auc(s["x"][dat], w_dat, s["x"][sim], w_curve)
                elif "z_dat" in s:
                    for pi, (pname, (s_phi, w_phi)) in enumerate(phis.items()):
                        for tag, xl, kw in (("", r"$R_\phi(z)$", {}),
                                            ("_full", r"$R_\phi(z)$ (full range)", dict(full=True)),
                                            ("_prob", r"classifier output $R_\phi / (1 + R_\phi)$", dict(prob=True))):
                            page(pdf, os.path.join(args.out, "png", f"truth_phi_{pname}_{gi}{tag}.png"),
                                       s_phi[dat], w_dat, s_phi[sim], w_sim,
                                       [(rf"{NAME_SIM} $\times R_\phi(z)$", w_phi, COLORS_PHI[pi % len(COLORS_PHI)], "-."),
                                        (rf"{label}: {NAME_SIM} $\times \nu(z)$ (run 1)", w_curve, color, ls)],
                                       xl, f"{label} on the particle-level classifier axis ({pname})", **kw)
                    second = f"{label}: own unfolder (run 1)"
                    page(pdf, os.path.join(args.out, "png", f"truth_score_{gi}.png"), s["z_dat"], w_dat,
                               s["z_sim"], w_sim, [(f"{label} (run 1)", w_curve, color, ls)],
                               r"$\nu(z)$", second)
                    summary["auc_z"][label] = weighted_auc(s["z_dat"], w_dat, s["z_sim"], w_curve)
            for pi, (pname, (s_phi, w_phi)) in enumerate(phis.items() if level != "reco" else ()):
                # the step-1 pages at particle level: bulk, full range (log y), raw output in [0, 1]
                for tag, xl, kw in (("", r"$R_\phi(z)$", {}),
                                    ("_full", r"$R_\phi(z)$ (full range)", dict(full=True)),
                                    ("_prob", r"classifier output $R_\phi / (1 + R_\phi)$", dict(prob=True))):
                    page(pdf, os.path.join(args.out, "png", f"truth_phi_{pname}{tag}.png"),
                               s_phi[dat], w_dat, s_phi[sim], w_sim,
                               [(rf"{NAME_SIM} $\times R_\phi(z)$", w_phi, COLORS_PHI[pi % len(COLORS_PHI)], "-")],
                               xl, f"particle-level classifier R_phi(z): {pname}", **kw)
                summary["auc_z_phi"][pname] = weighted_auc(s_phi[dat], w_dat, s_phi[sim], w_phi)
            for ji, (jname, s_judge) in enumerate(judges.items() if level != "reco" else ()):
                curves = [(label, np.mean(weights[label], 0), color, ls) for label, kind, runs, color, ls in groups]
                page(pdf, os.path.join(args.out, "png", f"truth_judge_{jname}.png"), s_judge[dat], w_dat,
                           s_judge[sim], w_sim, curves,
                           rf"$R_{{\rm judge}}(z)$ ({jname}; particle-level classifier Herwig vs Pythia)",
                           f"independent particle-level judge: {jname}")
                aucs = {label: weighted_auc(s_judge[dat], w_dat, s_judge[sim], wc) for label, wc, *_ in curves}
                aucs["prior"] = weighted_auc(s_judge[dat], w_dat, s_judge[sim], w_sim)
                summary["auc_judges"][jname] = aucs
                if ji == 0:
                    summary["auc_judge"] = aucs
            for obs in observables:
                if isinstance(obs, ScoreObservable):
                    exp_vals, sim_vals = obs.values[dat], obs.values[sim]
                else:
                    exp_vals = obs.compute(feats[dat]).numpy()
                    sim_vals = obs.compute(feats[sim]).numpy()

                binned = BinnedObservable(obs, exp_vals, sim_vals, getattr(obs, "num_bins", args.num_bins))
                bins = binned.bins  # chi2 and pulls in the same bins, absolute yields
                centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])
                widths = np.diff(np.log(bins) if obs.log_bins else bins)

                y_dat, e_dat = hist(exp_vals, w_dat, bins)
                y_sim, e_sim = hist(sim_vals, w_sim, bins)
                chi2_sim = binned.chi2(w_dat, w_sim)
                summary.setdefault("chi2", {}).setdefault(obs.name, {})["prior"] = float(chi2_sim)
                chi2_sim_stat = chi2_stat_err(binned, w_sim)

                fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([1, 1.0]) * pw / 2, n_ratios=2)
                rax.axhline(1.0, color="gray", lw=1.0, zorder=0)
                pax.axhline(0.0, color="gray", lw=1.0, zorder=0)
                pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)

                def draw_pull(y, err, color, ls="-"):
                    # pull = (pred - data) / sqrt(err_pred^2 + err_data^2), per bin
                    pull = pa._compute_pull(y, err, y_dat, e_dat)
                    ok = np.isfinite(pull)
                    pax.plot(centers[ok], pull[ok], marker="o", ms=3, lw=1.2, ls=ls, color=color, zorder=4)

                pa._draw_data(ax, bins, y_dat, e_dat, NAME_DATA, zorder=6, color=COLOR_DATA)
                pa._draw_ratio_data(rax, bins, np.ones_like(y_dat),
                                    np.divide(e_dat, y_dat, out=np.zeros_like(e_dat), where=y_dat > 0),
                                    color=COLOR_DATA)
                pa._draw_mc_filled(ax, bins, y_sim, e_sim, COLOR_SIM,
                                   rf"{NAME_SIM}, $\chi^2/N$ = {chi2_sim:.2f} $\pm$ "
                                   rf"{chi2_sim_stat:.2f} (stat.)", zorder=2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pa._draw_ratio_curve(rax, bins, y_sim / y_dat, e_sim / y_dat, COLOR_SIM, zorder=2)
                draw_pull(y_sim, e_sim, COLOR_SIM)

                # reweighted-Pythia baselines (the first one is the chi2_ref reference)
                y_ref = None
                for ri, (rname, w_ref) in enumerate(references.items()):
                    y_r, e_r = hist(sim_vals, w_ref, bins)
                    chi2_r = binned.chi2(w_dat, w_ref)
                    summary.setdefault("chi2", {}).setdefault(obs.name, {})[f"ref: {rname}"] = float(chi2_r)
                    c_ref = COLORS_REF[ri % len(COLORS_REF)]
                    ax.step(bins, pa._dup_last(y_r), where="post", color=c_ref, ls=":", lw=1.6, zorder=5,
                            label=rf"Pythia $\times\, r(z)$, {rname} (rwp baseline), $\chi^2/N$ = {chi2_r:.2f}")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rax.step(bins, pa._dup_last(y_r / y_dat), where="post", color=c_ref, ls=":", lw=1.6, zorder=5)
                    draw_pull(y_r, e_r, c_ref, ":")
                    if ri == 0:
                        y_ref, w_ref0 = y_r, w_ref

                def chi2_to_ref(mean, ws, std=0.0):
                    """chi2/N of a curve against the first reference: both are reweightings of the same Pythia
                    events, so the variance is that of the difference, sum_i (w_i - w_ref,i)^2 (+ repeat spread)"""
                    var = np.mean([hist(sim_vals, wr - w_ref0, bins)[1] ** 2 for wr in ws], 0) + std**2
                    return chi2_per_bin(mean, var, y_ref, np.zeros_like(var))

                if y_ref is not None:
                    summary.setdefault("chi2_ref", {}).setdefault(obs.name, {})["prior"] = chi2_to_ref(y_sim, [w_sim])

                n_g = len(groups)
                for gi, (label, kind, runs, color, ls) in enumerate(groups):
                    hs = [hist(sim_vals, wr, bins) for wr in weights[label]]
                    hists = np.array([h[0] for h in hs])
                    stat = np.mean([h[1] for h in hs], 0)  # per-bin stat. error of one repeat
                    chi2s = np.array([binned.chi2(w_dat, wr) for wr in weights[label]])  # per repeat (spread)
                    chi2_stat = np.mean([chi2_stat_err(binned, wr) for wr in weights[label]])
                    mean, std = hists.mean(0), hists.std(0, ddof=1) if len(hists) > 1 else np.zeros(len(bins) - 1)
                    # chi2/N of the mean curve with stat. + spread over repeats (src.utils.metrics.combine_repeats)
                    chi2_mean = binned.chi2_hist(w_dat, *combine_repeats([(h[0], h[1] ** 2) for h in hs]))
                    summary.setdefault("chi2", {}).setdefault(obs.name, {})[label] = float(chi2_mean)
                    leg = (rf"{label} ($n$={len(runs)}), $\chi^2/N$ = {chi2_mean:.2f}"
                           + (rf" $\pm$ {chi2s.std(ddof=1):.2f} (rep.)" if len(chi2s) > 1 else "")
                           + rf" $\pm$ {chi2_stat:.2f} (stat.)")
                    if y_ref is not None:
                        chi2_r = chi2_to_ref(mean, weights[label], std)
                        summary.setdefault("chi2_ref", {}).setdefault(obs.name, {})[label] = chi2_r
                        leg += rf", $\chi^2_{{\rm ref}}/N$ = {chi2_r:.2f}"

                    # mean: step line; stat. error: shaded band; std over
                    # repeats: error bars at slightly offset bin positions so
                    # the groups stay readable
                    offset = (gi - (n_g - 1) / 2) * 0.12 * widths
                    xs = np.exp(np.log(centers) + offset) if obs.log_bins else centers + offset
                    ax.step(bins, pa._dup_last(mean), where="post", color=color, ls=ls, lw=1.4,
                            label=leg, zorder=4)
                    ax.fill_between(bins, pa._dup_last(mean - stat), pa._dup_last(mean + stat),
                                    step="post", facecolor=color, alpha=0.2, zorder=3.5)
                    ax.errorbar(xs, mean, yerr=std, fmt="none", ecolor=color, elinewidth=1.4,
                                capsize=2, zorder=4.5)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rax.step(bins, pa._dup_last(mean / y_dat), where="post", color=color, ls=ls,
                                 lw=1.4, zorder=4)
                        rax.fill_between(bins, pa._dup_last((mean - stat) / y_dat),
                                         pa._dup_last((mean + stat) / y_dat), step="post",
                                         facecolor=color, alpha=0.2, zorder=3.5)
                        rax.errorbar(xs, mean / y_dat, yerr=std / y_dat, fmt="none", ecolor=color,
                                     elinewidth=1.4, capsize=2, zorder=4.5)
                    # pull of the mean: stat. and repeat-to-repeat spread in quadrature
                    draw_pull(mean, np.sqrt(stat**2 + std**2), color, ls)

                # reco level: the step-1 classifier ratio itself, Pythia x R_theta(x) (first group)
                if args.step1_curve and level == "reco" and groups[0][0] in scores:
                    s0 = scores[groups[0][0]]
                    w_th = w_sim * np.exp(s0["x_in"] + s0["x"][sim])
                    y_t, e_t = hist(sim_vals, w_th, bins)
                    chi2_t = binned.chi2(w_dat, w_th)
                    summary["chi2"][obs.name]["R_theta (step 1)"] = float(chi2_t)
                    ax.step(bins, pa._dup_last(y_t), where="post", color=COLOR_STEP1, ls="--", lw=1.6, zorder=5,
                            label=rf"{NAME_SIM} $\times R_\theta(x)$ (step-1 classifier), $\chi^2/N$ = {chi2_t:.2f}")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rax.step(bins, pa._dup_last(y_t / y_dat), where="post", color=COLOR_STEP1, ls="--", lw=1.6, zorder=5)
                    draw_pull(y_t, e_t, COLOR_STEP1, "--")

                # particle level: Pythia x R_phi(z) (step 1 at particle level, absolute yields)
                # reco level: the particle-level ratio pushed forward through the Pythia response
                for pi, (pname, (_, w_phi)) in enumerate(phis.items()):
                    y_p, e_p = hist(sim_vals, w_phi, bins)
                    chi2_p = binned.chi2(w_dat, w_phi)
                    summary["chi2"][obs.name][f"R_phi: {pname}"] = float(chi2_p)
                    c_p = COLORS_PHI[pi % len(COLORS_PHI)]
                    ax.step(bins, pa._dup_last(y_p), where="post", color=c_p, ls="-.", lw=1.6, zorder=5,
                            label=rf"{NAME_SIM} $\times R_\phi(z)$, {pname}, $\chi^2/N$ = {chi2_p:.2f}")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rax.step(bins, pa._dup_last(y_p / y_dat), where="post", color=c_p, ls="-.", lw=1.6, zorder=5)
                    draw_pull(y_p, e_p, c_p, "-.")

                if obs.log_bins:
                    ax.semilogx()
                    rax.semilogx()
                    pax.semilogx()
                if obs.logy:
                    ax.semilogy()
                ax.set_xlim(bins[0], bins[-1])
                rax.set_ylim(*getattr(obs, "ratio_ylim", (0.85, 1.15)))
                pax.set_ylim(-5, 5)
                pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
                ax.set_ylabel("Events / bin",
                              fontsize=pa.AXIS_LABEL_FONTSIZE)
                rax.set_ylabel(r"$\frac{\mathrm{Pred.}}{\mathrm{Data}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
                xlabel = obs.label
                if args.obs_order != "pt":  # j1-j3 are the jets closest to the muon, not the hardest
                    for old_name, k in (("Leading jet", 1), ("Subleading jet", 2), ("3rd jet", 3)):
                        xlabel = xlabel.replace(old_name, rf"Jet {k} ($\Delta R(\mu)$-ordered)")
                pax.set_xlabel(xlabel, fontsize=pa.AXIS_LABEL_FONTSIZE)
                # legend below the ATLAS label; headroom so neither covers the curves
                pa._legend_with_data_first(
                    ax, NAME_DATA, loc="upper left", bbox_to_anchor=(0.02, 0.80),
                    title="repeats: mean, bars = std over repeats, band = stat.;\n"
                          r"$\chi^2/N$ = mean of the squared pulls (absolute yields, same bins)"
                          + ("\n" r"$\chi^2_{\rm ref}/N$: vs. the rwp baseline Pythia $\times\, r(z)$" if references else ""),
                    title_fontsize=7, **{**pa.LEGEND_KWARGS, "fontsize": 7},
                )
                ymin, ymax = ax.get_ylim()
                ax.set_ylim(ymin if obs.logy else 0.0, ymax * (3e4 if obs.logy else 2.6))
                pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress",
                                   atlas_second=f"{level} level, held-out events"
                                                + {"pt": "", "dr3": r", jets 1-3 by $\Delta R(\mu)$",
                                                   "dr_all": r", jets by $\Delta R(\mu)$"}[args.obs_order])
                pdf.savefig(fig)
                fig.savefig(os.path.join(args.out, "png", f"{level}_{obs.name}.png"), dpi=120)
                plt.close(fig)

    # summary table: AUCs and chi2/N per observable (mean over repeats)
    labels_g = [g[0] for g in groups] + ["prior"] + [f"ref: {n}" for n in references] + [f"R_phi: {n}" for n in phis] + ["R_theta (step 1)"] * args.step1_curve
    lines = [f"{'':24s}" + "".join(f"{l[:20]:>22s}" for l in labels_g)]
    # auc_x: classifier score, Pythia x nu(z) (unfolded) -- auc_x_cls: the same score, Pythia x R_theta(x) (step 1)
    auc_rows = [("AUC R_th(x): x R_th", summary["auc_x_cls"]), ("AUC R_th(x): x nu(z)", summary["auc_x"]),
                ("AUC log nu(z)", summary["auc_z"]),
                ("AUC R_phi(z): x R_phi", {f"R_phi: {n}": a for n, a in summary["auc_z_phi"].items()})] + \
        [(f"AUC judge {n}"[:24], a) for n, a in summary["auc_judges"].items()]
    for name, row in auc_rows:
        if row:
            lines.append(f"{name:24s}" + "".join(f"{row[l]:22.4f}" if l in row else f"{'-':>22s}" for l in labels_g))
    # normalisation: total yield of the (re)weighted sim over the pseudo-data, all selected events
    def yield_ratio(ws):
        """mean over repeats, error = stat. (sim and data sum w^2) + spread over repeats"""
        r = [wr.sum() / w_dat.sum() for wr in ws]
        rel = np.hypot(np.sqrt((ws[0] ** 2).sum()) / ws[0].sum(), np.sqrt((w_dat ** 2).sum()) / w_dat.sum())
        return float(np.mean(r)), float(np.hypot(np.mean(r) * rel, np.std(r, ddof=1) if len(r) > 1 else 0.0))
    norms = {label: yield_ratio(weights[label]) for label, *_ in groups}
    norms["prior"] = yield_ratio([w_sim])
    norms.update({f"ref: {n}": yield_ratio([wr]) for n, wr in references.items()})
    norms.update({f"R_phi: {n}": yield_ratio([wp]) for n, (_, wp) in phis.items()})
    if args.step1_curve and groups[0][0] in scores:
        s0 = scores[groups[0][0]]
        norms["R_theta (step 1)"] = yield_ratio([w_sim * np.exp(s0["x_in"] + s0["x"][sim])])
    labels_g = [l for l in labels_g if l in norms]
    summary["yield_ratio"] = {l: {"ratio": r, "err": e} for l, (r, e) in norms.items()}
    lines.append(f"{'yield sim / data':24s}" + "".join(f"{norms[l][0]:16.4f}+-{norms[l][1]:.4f}" for l in labels_g))
    lines.append("\nabsolute chi2/N (yields, stat. + repeat spread)")
    for obs_name, row in summary.get("chi2", {}).items():
        lines.append(f"{obs_name:24s}" + "".join(f"{row[l]:22.1f}" if l in row else f"{'-':>22s}" for l in labels_g))
    if summary.get("chi2_ref"):
        lines.append(f"\nchi2_ref/N against the reweighted-Pythia baseline ({next(iter(references))})")
        for obs_name, row in summary["chi2_ref"].items():
            lines.append(f"{obs_name:24s}" + "".join(f"{row[l]:22.1f}" if l in row else f"{'-':>22s}" for l in labels_g))
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Wrote {', '.join(os.path.join(args.out, l[3]) for l in levels)}")


if __name__ == "__main__":
    main()
