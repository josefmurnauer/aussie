"""
Summary plots over repeated trainings, evaluated on the common
eventNumber held-out set (see evaluate_heldout.py).

For every observable, at reco level (observables.pdf) and truth level
(latents.pdf), one ATLAS-style plot shows the Herwig data, the
unweighted Pythia sim and, for each method (group of repeats), the MEAN
histogram (absolute event yields, or unit-area with --normalize) over the repeats, with the STD across repeats as
error bars and the statistical error (sqrt(sum w^2) of one repeat) as a
shaded band. The legend gives chi2/N (same definition as
src.utils.metrics.compute_chi2, i.e. linear bins) as
mean ± std over repeats (rep.) ± paired-bootstrap std (stat.).

Classifier runs (step 1) reweight sim with exp(lw_x); unfolder runs
(step 2) with exp(lw_z), applied at truth level (latents) and pushed
forward to reco level (observables).

Usage (defaults reproduce the SALT vs LGATr repeat study):
    python plot_repeat_summary.py --out runs/heldout_eval/summary_plots
    python plot_repeat_summary.py --group "SALT cls" cls "runs/rep_salt_rep*/*/" ...
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from evaluate_heldout import BinnedObservable, HeldoutCache, event_weights, predict, run_inputs
from evaluate_unfolding_heldout import predict_unfolder
from flavour_observables import flavour_observables
from src.datasets.wwbb import WWbbProcess
from src.utils import plotting_atlasstyle as pa

DEFAULT_GROUPS = [
    # label, kind, glob, color, linestyle
    ("SALT classifier", "cls", "runs/rep_salt_rep*/*/", "#009826", "--"),
    ("LGATr classifier", "cls", "runs/rep_lgatr_rep*/*/", "#13b2b7", "--"),
    ("SALT AUSSIE", "unf", "runs/unfrep_salt_cls*_rep1/*/", "#FFC300", "-"),
    ("LGATr AUSSIE", "unf", "runs/unfrep_lgatr_cls*_rep1/*/", "#6A4C93", "-"),
]
COLOR_DATA, COLOR_SIM = "black", "#B22222"


def plot_bins(obs, exp_vals, sim_vals, num_bins, max_jets):
    """Display binning, following plotting_atlasstyle._compute_bins
    (log bins / integer-aligned discrete bins where the observable asks)."""
    if obs.discrete:
        lo, hi = obs.xlims or (2.5, max_jets + 0.5)
        return np.arange(lo, hi + 1)
    vals = np.hstack([exp_vals, sim_vals])
    vals = vals[np.isfinite(vals) & ((vals > 0) if obs.log_bins else True)]
    lo, hi = obs.xlims or np.quantile(vals, obs.qlims or (0.005, 0.995))
    if obs.log_bins:
        return np.logspace(np.log10(max(lo, 1e-10)), np.log10(hi), num_bins)
    return np.linspace(lo, hi, num_bins)


def hist(vals, w, bins, normalize=False):
    """weighted histogram and its stat. error sqrt(sum w^2), optionally
    normalized to unit area"""
    y, _ = np.histogram(vals, bins=bins, weights=w)
    y2, _ = np.histogram(vals, bins=bins, weights=w**2)
    norm = y.sum() if normalize else 1.0
    return y / norm, np.sqrt(y2) / norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs=3, action="append", metavar=("LABEL", "KIND", "GLOB"),
                    help="add a group of repeats (KIND: cls | unf); replaces the defaults")
    ap.add_argument("--out", default="runs/heldout_eval/summary_plots")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--n_boot", type=int, default=50, help="bootstrap replicas for the chi2 stat. error")
    ap.add_argument("--pagewidth", type=float, default=14)
    ap.add_argument("--obs_order", default="pt", choices=("pt", "dr3", "dr_all"),
                    help="jet ordering defining j1, j2, ... in the plots (event weights do not depend on it; "
                         "each run gets its inputs in its own training ordering)")
    ap.add_argument("--normalize", action="store_true",
                    help="normalize all histograms to unit area (default: absolute event yields; "
                         "held-out weights are scaled to the full sample)")
    ap.add_argument("--flavour_obs", type=int, default=None, metavar="WP",
                    help="plot the flavour-split observables of flavour_observables.py instead "
                         "(two leading b / light / any jets; reco b-tag: PCBT bin >= WP)")
    args = ap.parse_args()
    if args.flavour_obs is not None:
        assert args.obs_order == "pt", "flavour observables are defined on pT-ordered jets"

    if args.group:
        palette = ["#009826", "#13b2b7", "#FFC300", "#6A4C93", "#3A86FF", "#F77F00"]
        groups = [(l, k, g, palette[i % len(palette)], "--" if k == "cls" else "-")
                  for i, (l, k, g) in enumerate(args.group)]
    else:
        groups = DEFAULT_GROUPS
    groups = [(l, k, sorted(glob.glob(g)), c, ls) for l, k, g, c, ls in groups]
    groups = [g for g in groups if g[2]]
    for l, k, runs, *_ in groups:
        print(f"{l:20s} ({k}): {len(runs)} runs")

    os.makedirs(args.out, exist_ok=True)
    cache_path = os.path.join(args.out, "predictions_cache.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}

    first_cfg = OmegaConf.load(os.path.join(groups[0][2][0], ".hydra/config.yaml"))
    heldout = HeldoutCache(first_cfg.dataset.reader)
    # observables (j1, j2, ...) are defined in this jet ordering
    raw = heldout(args.obs_order) if args.flavour_obs is None else heldout("pt", "pcbt", True)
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
                cache[key] = lw.mean(0) if lw.ndim > 1 else lw
                np.savez(cache_path, **cache)
            weights[label].append(w_sim * np.exp(cache[key]))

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
    ) if args.flavour_obs is None else (
        ("reco", flavour_observables("reco", args.flavour_obs), raw.x, "flavour_observables.pdf"),
        ("truth", flavour_observables("truth", args.flavour_obs), raw.z, "flavour_latents.pdf"),
    )
    for level, observables, feats, fname in levels:
        print(f"Plotting {level} level -> {fname}")
        with PdfPages(os.path.join(args.out, fname)) as pdf:
            for obs in observables:
                exp_vals = obs.compute(feats[dat]).numpy()
                sim_vals = obs.compute(feats[sim]).numpy()

                binned = BinnedObservable(obs, exp_vals, sim_vals, args.num_bins)
                bins = plot_bins(obs, exp_vals, sim_vals, args.num_bins, max_jets)
                centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])
                widths = np.diff(np.log(bins) if obs.log_bins else bins)

                y_dat, e_dat = hist(exp_vals, w_dat, bins, args.normalize)
                y_sim, e_sim = hist(sim_vals, w_sim, bins, args.normalize)
                chi2_sim = binned.chi2(w_dat, w_sim)
                chi2_sim_stat = chi2_stat_err(binned, w_sim)

                fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([1, 1.0]) * pw / 2, n_ratios=2)
                rax.axhline(1.0, color="gray", lw=1.0, zorder=0)
                pax.axhline(0.0, color="gray", lw=1.0, zorder=0)
                pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)

                def draw_pull(y, err, color, ls="-"):
                    # pull = (pred - data) / sqrt(err_pred^2 + err_data^2), per bin
                    pull = pa._compute_pull(y, err, y_dat, e_dat, density=False)
                    ok = np.isfinite(pull)
                    pax.plot(centers[ok], pull[ok], marker="o", ms=3, lw=1.2, ls=ls, color=color, zorder=4)

                pa._draw_data(ax, bins, y_dat, e_dat, "Herwig Pseudo-Data", zorder=6, color=COLOR_DATA)
                pa._draw_ratio_data(rax, bins, np.ones_like(y_dat),
                                    np.divide(e_dat, y_dat, out=np.zeros_like(e_dat), where=y_dat > 0),
                                    color=COLOR_DATA)
                pa._draw_mc_filled(ax, bins, y_sim, e_sim, COLOR_SIM,
                                   rf"MC Simulation Pythia, $\chi^2/N$ = {chi2_sim:.2f} $\pm$ "
                                   rf"{chi2_sim_stat:.2f} (stat.)", zorder=2)
                with np.errstate(divide="ignore", invalid="ignore"):
                    pa._draw_ratio_curve(rax, bins, y_sim / y_dat, e_sim / y_dat, COLOR_SIM, zorder=2)
                draw_pull(y_sim, e_sim, COLOR_SIM)

                n_g = len(groups)
                for gi, (label, kind, runs, color, ls) in enumerate(groups):
                    hs = [hist(sim_vals, wr, bins, args.normalize) for wr in weights[label]]
                    hists = np.array([h[0] for h in hs])
                    stat = np.mean([h[1] for h in hs], 0)  # per-bin stat. error of one repeat
                    chi2s = np.array([binned.chi2(w_dat, wr) for wr in weights[label]])
                    chi2_stat = np.mean([chi2_stat_err(binned, wr) for wr in weights[label]])
                    mean, std = hists.mean(0), hists.std(0, ddof=1) if len(hists) > 1 else np.zeros(len(bins) - 1)
                    leg = (rf"{label} ($n$={len(runs)}), $\chi^2/N$ = {chi2s.mean():.2f}"
                           + (rf" $\pm$ {chi2s.std(ddof=1):.2f} (rep.)" if len(chi2s) > 1 else "")
                           + rf" $\pm$ {chi2_stat:.2f} (stat.)")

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

                if obs.log_bins:
                    ax.semilogx()
                    rax.semilogx()
                    pax.semilogx()
                if obs.logy:
                    ax.semilogy()
                ax.set_xlim(bins[0], bins[-1])
                rax.set_ylim(0.85, 1.15)
                pax.set_ylim(-5, 5)
                pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
                ax.set_ylabel("Norm. to unit area" if args.normalize else "Events / bin",
                              fontsize=pa.AXIS_LABEL_FONTSIZE)
                rax.set_ylabel(r"$\frac{\mathrm{Pred.}}{\mathrm{Data}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
                xlabel = obs.label
                if args.obs_order != "pt":  # j1-j3 are the jets closest to the muon, not the hardest
                    for old_name, k in (("Leading jet", 1), ("Subleading jet", 2), ("3rd jet", 3)):
                        xlabel = xlabel.replace(old_name, rf"Jet {k} ($\Delta R(\mu)$-ordered)")
                pax.set_xlabel(xlabel, fontsize=pa.AXIS_LABEL_FONTSIZE)
                # legend below the ATLAS label; headroom so neither covers the curves
                pa._legend_with_data_first(
                    ax, "Herwig Pseudo-Data", loc="upper left", bbox_to_anchor=(0.02, 0.80),
                    title="repeats: mean, bars = std over repeats, band = stat.;\n"
                          r"$\chi^2/N$ compares normalized shapes; pull uses stat. $\oplus$ std",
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

    print(f"Wrote {', '.join(os.path.join(args.out, l[3]) for l in levels)}")


if __name__ == "__main__":
    main()
