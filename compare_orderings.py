"""
Show the same unfolding result with jet observables defined in two (or more)
jet orderings in ONE plot per observable, e.g. j2 pT as "2nd hardest jet"
(pT order) and as "2nd closest jet to the muon" (dr3 order).

The event weights of a run do not depend on the ordering, only the
observable definition does -- so every ordering gets its own data points,
and ratio and pull of each ordering are taken w.r.t. the data in the SAME
ordering. Per ordering: data, the mean over a group of repeats (bars: std
over repeats, band: stat.), ratio and pull (stat. + std in quadrature).

Weights are read from a plot_repeat_summary.py predictions cache (held-out
events), no inference.

Usage:
    python compare_orderings.py --runs "runs/unfens_salt_e[0-9]/*/" \
        --label "SALT AUSSIE, 5-cls. ensemble" --orders pt dr3 \
        --cache runs/heldout_eval/summary_plots_dr3/predictions_cache.npz \
        --out runs/heldout_eval/compare_orderings
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from evaluate_heldout import BinnedObservable, HeldoutCache
from src.datasets.wwbb import WWbbProcess
from src.utils.weights import event_weights
from src.utils.prediction_cache import PredictionCache, event_fingerprint
from src.utils import plotting_atlasstyle as pa
from src.utils.metrics import chi2_of_repeats, observable_bins

ORDER_NAMES = {"pt": r"$p_T$-ordered", "dr3": r"jets 1-3 by $\Delta R(\mu)$", "dr_all": r"all jets by $\Delta R(\mu)$",
               "btag": "b-tagged jets first",
               "btag4": r"b-tagged first (PCBT$\geq$4, ~85%)", "btag5": r"b-tagged first (PCBT$\geq$5, ~77%)",
               "btag6": r"b-tagged first (PCBT$\geq$6, ~70%)"}
STYLES = [  # per ordering: (prediction color, line style, data marker face)
    ("#1f5aa6", "-", "black"),
    ("#e07a1f", "--", "white"),
    ("#2a9d8f", ":", "#bbbbbb"),
]


def hist(vals, w, bins):
    y, _ = np.histogram(vals, bins=bins, weights=w)
    y2, _ = np.histogram(vals, bins=bins, weights=w**2)
    return y, np.sqrt(y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/unfens_salt_e[0-9]/*/")
    ap.add_argument("--label", default="SALT AUSSIE, 5-cls. ensemble")
    ap.add_argument("--orders", nargs="+", default=["pt", "dr3"])
    ap.add_argument("--cache", default="runs/heldout_eval/summary_plots_dr3/predictions_cache.npz")
    ap.add_argument("--out", default="runs/heldout_eval/compare_orderings")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--pagewidth", type=float, default=14)
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in glob.glob(args.runs))
    cache = PredictionCache(args.cache)
    assert runs and all(r in cache.data for r in runs), "runs missing from the predictions cache"
    print(f"{args.label}: {len(runs)} runs")

    heldout = HeldoutCache(OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml")).dataset.reader)
    raws = {o: heldout(o) for o in args.orders}
    raw = raws[args.orders[0]]
    labels = raw.labels.numpy()
    sim, dat = labels == 0, labels == 1
    w = event_weights(raw)  # signed
    w_sim, w_dat = w[sim], w[dat]
    events = event_fingerprint(raw)
    run_weights = [w_sim * np.exp(cache.lookup(r, events)) for r in runs]

    process = WWbbProcess()
    # only observables whose definition depends on the jet ordering
    jet_obs = [i for i, o in enumerate(process.observables_z) if o.name[:2] in ("j1", "j2", "j3")]

    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    pw = args.pagewidth
    for level, observables, attr, fname in (
        ("truth", process.observables_z, "z", "latents.pdf"),
        ("reco", process.observables_x, "x", "observables.pdf"),
    ):
        with PdfPages(os.path.join(args.out, fname)) as pdf:
            for i in jet_obs:
                obs = observables[i]
                vals = {o: (obs.compute(getattr(raws[o], attr)[dat]).numpy(),
                            obs.compute(getattr(raws[o], attr)[sim]).numpy()) for o in args.orders}

                # common binning over all orderings
                allv = np.hstack([np.hstack(v) for v in vals.values()])
                bins = observable_bins(allv, [], args.num_bins, obs.qlims, obs.xlims, obs.log_bins, obs.discrete)
                centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])

                fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([1, 1.0]) * pw / 2, n_ratios=2)
                rax.axhline(1.0, color="gray", lw=1.0, zorder=0)
                pax.axhline(0.0, color="gray", lw=1.0, zorder=0)
                pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)

                for k, o in enumerate(args.orders):
                    color, ls, face = STYLES[k % len(STYLES)]
                    v_dat, v_sim = vals[o]
                    y_dat, e_dat = hist(v_dat, w_dat, bins)
                    hs = [hist(v_sim, wr, bins) for wr in run_weights]
                    mean = np.mean([h[0] for h in hs], 0)
                    std = np.std([h[0] for h in hs], 0, ddof=1) if len(hs) > 1 else np.zeros_like(mean)
                    stat = np.mean([h[1] for h in hs], 0)
                    # chi2/N of the mean curve (stat. + spread over repeats) and of the single runs,
                    # absolute yields (src.utils.metrics.chi2_of_repeats)
                    chi2_mean, chi2 = chi2_of_repeats([(h[0], h[1] ** 2) for h in hs], y_dat, e_dat**2)
                    chi2_txt = f"{chi2_mean:.2f}" + (f" $\\pm$ {chi2.std(ddof=1):.2f}" if len(chi2) > 1 else "")

                    off = (k - (len(args.orders) - 1) / 2) * 0.15
                    xs = np.exp(np.log(centers) + off * np.diff(np.log(bins))) if obs.log_bins \
                        else centers + off * np.diff(bins)
                    ax.errorbar(xs, y_dat, yerr=e_dat, fmt="o", ms=4, mfc=face, mec="black", color="black",
                                elinewidth=1.0, zorder=6, label=f"Herwig Pseudo-Data, {ORDER_NAMES[o]}")
                    ax.step(bins, pa._dup_last(mean), where="post", color=color, ls=ls, lw=1.5, zorder=4,
                            label=rf"{args.label} ($n$={len(runs)}), {ORDER_NAMES[o]}, $\chi^2/N$ = {chi2_txt}")
                    ax.fill_between(bins, pa._dup_last(mean - stat), pa._dup_last(mean + stat), step="post",
                                    facecolor=color, alpha=0.18, zorder=3.5)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rax.errorbar(xs, np.ones_like(y_dat), yerr=e_dat / y_dat, fmt="o", ms=3, mfc=face,
                                     mec="black", color="black", elinewidth=1.0, zorder=5)
                        rax.step(bins, pa._dup_last(mean / y_dat), where="post", color=color, ls=ls, lw=1.5)
                        rax.fill_between(bins, pa._dup_last((mean - stat) / y_dat),
                                         pa._dup_last((mean + stat) / y_dat), step="post",
                                         facecolor=color, alpha=0.18)
                        rax.errorbar(xs, mean / y_dat, yerr=std / y_dat, fmt="none", ecolor=color,
                                     elinewidth=1.3, capsize=2)
                    pull = pa._compute_pull(mean, np.sqrt(stat**2 + std**2), y_dat, e_dat)
                    ok = np.isfinite(pull)
                    pax.plot(centers[ok], pull[ok], marker="o", ms=3, lw=1.3, ls=ls, color=color)

                if obs.log_bins:
                    for a in (ax, rax, pax):
                        a.semilogx()
                if obs.logy:
                    ax.semilogy()
                ax.set_xlim(bins[0], bins[-1])
                rax.set_ylim(0.85, 1.15)
                pax.set_ylim(-5, 5)
                ax.set_ylabel("Events / bin", fontsize=pa.AXIS_LABEL_FONTSIZE)
                rax.set_ylabel(r"$\frac{\mathrm{Pred.}}{\mathrm{Data}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
                pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
                k_jet = int(obs.name[1])
                xlabel = obs.label
                for old in ("Leading jet", "Subleading jet", "3rd jet"):
                    xlabel = xlabel.replace(old, f"Jet {k_jet}")
                pax.set_xlabel(xlabel + "  (jet index per ordering)", fontsize=pa.AXIS_LABEL_FONTSIZE)
                ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.80), title_fontsize=7,
                          title="each ordering vs. its own data; bars = std over repeats, band = stat.",
                          **{**pa.LEGEND_KWARGS, "fontsize": 7})
                ymin, ymax = ax.get_ylim()
                ax.set_ylim(ymin if obs.logy else 0.0, ymax * (3e4 if obs.logy else 2.6))
                pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress",
                                   atlas_second=f"{level} level, held-out events")
                pdf.savefig(fig)
                fig.savefig(os.path.join(args.out, "png", f"{level}_{obs.name}.png"), dpi=120)
                plt.close(fig)
    print(f"Wrote {args.out}/latents.pdf and observables.pdf")


if __name__ == "__main__":
    main()
