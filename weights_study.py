"""
What happens to the event weights in AUSSIE step 1 (classifier R_theta(x)) and step 2 (unfolder nu(z)),
on the eventNumber held-out events, from the cached predictions of plot_repeat_summary.py.

Per setup (unfolder run):
  1. weight distributions: Pythia MC weights, nu(z), Pythia MC weight x nu(z), Herwig MC weights
  2. calibration curves (true Herwig/Pythia ratio in bins of the learned weight; ideal = diagonal):
       step 1: Herwig/Pythia yield in bins of R_theta(x)                     (reco)
       step 2: Herwig/Pythia yield in bins of nu(z), nu evaluated on both     (particle level)
       step 2 vs step 1: <nu> of the Pythia events in bins of R_theta(x)      (what the step-2 loss enforces)
     A curve flatter than the diagonal = the weights are more extreme than the true ratio (over-correction);
     this is what drives the weighted AUC of the score itself below 0.5.
  3. 2D: nu(z) vs the low-level particle-level observables (Pythia, MC-weighted), with the mean nu per bin
     and the true Herwig/Pythia ratio of that observable (what a weight depending only on it would need)
and once: 2D of the Pythia MC weights vs the observables.

Usage:
    python weights_study.py --setup "40 GeV, no tracks" "runs/trk40_notracks_rep1_unf/*/" \
        --setup "40 GeV, tracks" "runs/trk40_tracks_rep1_unf/*/" \
        --cache runs/heldout_eval/summary_oct26/regtrk40/predictions_cache.npz --out runs/heldout_eval/weights40
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from omegaconf import OmegaConf

from evaluate_heldout import HeldoutCache, event_weights
from src.utils.prediction_cache import PredictionCache, event_fingerprint
from flavour_observables import lowlevel_observables
from plot_repeat_summary import weighted_auc

OBS_2D = ["mu_pt_truth", "j1_pt_truth", "j3_pt_truth", "b1_pt_truth", "b2_pt_truth", "light1_pt_truth",
          "j1_eta_truth", "met_truth", "n_jets_truth", "n_b_truth", "n_light_truth", "b1_eta_truth"]


def calib(ax, s_h, w_h, s_p, w_p, label, color, n_bins=30, lw_p=None):
    """true Herwig/Pythia yield ratio in quantile bins of the score s (log weight) vs the mean weight in the bin;
    lw_p: instead the mean exp(lw_p) of the Pythia events per bin (step 2 vs step 1)"""
    edges = np.unique(np.quantile(s_p, np.linspace(0, 1, n_bins + 1)))
    ip = np.clip(np.searchsorted(edges, s_p, side="right") - 1, 0, len(edges) - 2)
    x = np.bincount(ip, w_p * np.exp(s_p), len(edges) - 1) / np.bincount(ip, w_p, len(edges) - 1)
    if lw_p is None:
        ih = np.clip(np.searchsorted(edges, s_h, side="right") - 1, 0, len(edges) - 2)
        y = np.bincount(ih, w_h, len(edges) - 1) / np.bincount(ip, w_p, len(edges) - 1)
        e = np.sqrt(np.bincount(ih, w_h**2, len(edges) - 1)) / np.bincount(ip, w_p, len(edges) - 1)
    else:
        y = np.bincount(ip, w_p * np.exp(lw_p), len(edges) - 1) / np.bincount(ip, w_p, len(edges) - 1)
        e = None
    ax.errorbar(x, y, yerr=e, fmt="o-", ms=3, lw=1, color=color, label=label)
    return x, y


def profile(v, lw, w, edges):
    """MC-weighted mean of exp(lw) per bin of v"""
    i = np.searchsorted(edges, v, side="right") - 1
    ok = (i >= 0) & (i < len(edges) - 1) & np.isfinite(v)
    sw = np.bincount(i[ok], w[ok], len(edges) - 1)
    return np.bincount(i[ok], (w * np.exp(lw))[ok], len(edges) - 1) / np.where(sw != 0, sw, np.nan)


def obs_edges(obs, v):
    if obs.discrete:
        lo, hi = obs.xlims or (2.5, 10.5)
        return np.arange(lo, hi + 1)
    ok = np.isfinite(v) & ((v > 0) if obs.log_bins else True)
    lo, hi = obs.xlims or np.quantile(v[ok], (0.005, 0.995))
    return np.logspace(np.log10(max(lo, 1e-3)), np.log10(hi), 25) if obs.log_bins else np.linspace(lo, hi, 25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", nargs=2, action="append", metavar=("LABEL", "UNFOLDER_RUN"), required=True)
    ap.add_argument("--cache", required=True, help="plot_repeat_summary.py predictions_cache.npz with these runs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cache = PredictionCache(args.cache)
    setups = [(lab, os.path.normpath(glob.glob(g)[0])) for lab, g in args.setup]

    cfg0 = OmegaConf.load(os.path.join(setups[0][1], ".hydra/config.yaml"))
    raw = HeldoutCache(cfg0.dataset.reader)("pt", "pcbt", True)
    lab = raw.labels.numpy().astype(int)
    w = event_weights(raw)
    sim, dat = lab == 0, lab == 1
    w_p, w_h = w[sim], w[dat]
    events = event_fingerprint(raw)
    obs = {o.name: o for o in lowlevel_observables("truth")}
    vals = {n: (obs[n].compute(raw.z[sim]).numpy(), obs[n].compute(raw.z[dat]).numpy()) for n in OBS_2D}
    colors = ["#1f5aa6", "#e07a1f", "#2a9d8f", "#B22222", "#6A4C93"]

    def score_x(run):
        cls = os.path.normpath(OmegaConf.load(os.path.join(run, ".hydra/config.yaml")).model.cls_path)
        return cache.lookup(f"score_x:{cls}", events)

    with PdfPages(os.path.join(args.out, "weights.pdf")) as pdf:
        # ---- 1. weight distributions
        fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
        b = np.logspace(-3, 1.5, 80)
        neg_p, neg_h = (w_p < 0).mean(), (w_h < 0).mean()
        axs[0].hist(np.abs(w_p) / np.abs(w_p).mean(), bins=b, histtype="step", color="#B22222", lw=1.5,
                    label=f"Pythia MC weight |w| / <|w|> ({neg_p:.1%} negative)")
        axs[0].hist(np.abs(w_h) / np.abs(w_h).mean(), bins=b, histtype="step", color="black", lw=1.5,
                    label=f"Herwig MC weight |w| / <|w|> ({neg_h:.1%} negative)")
        bn = np.logspace(-9, 1.5, 100)
        for (label, run), c in zip(setups, colors):
            nu = np.exp(cache.lookup(run, events))
            ess = (w_p * nu).sum() ** 2 / ((w_p * nu) ** 2).sum() / (w_p.sum() ** 2 / (w_p**2).sum())
            axs[1].hist(nu, bins=bn, weights=w_p / w_p.sum(), histtype="step", color=c, lw=1.5,
                        label=f"{label}: $\\nu(z)$, ESS/ESS$_{{prior}}$ = {ess:.2f}")
            wn = np.abs(w_p) * nu
            axs[0].hist(wn / wn.mean(), bins=b, histtype="step", color=c, lw=1.2, ls="--",
                        label=f"{label}: Pythia |w| $\\times \\nu$ / mean")
        for a_, t in zip(axs, ("MC event weights (normalised to mean 1)", r"unfolding weights $\nu(z)$ (MC-weighted Pythia)")):
            a_.semilogx(); a_.set_title(t, fontsize=10); a_.legend(fontsize=7); a_.set_ylabel("events" if a_ is axs[0] else "fraction")
        axs[0].set_xlabel("weight / mean"); axs[1].set_xlabel(r"$\nu(z)$"); axs[1].semilogy()
        fig.tight_layout(); pdf.savefig(fig); fig.savefig(os.path.join(args.out, "weights_dist.png"), dpi=100); plt.close(fig)

        # ---- 2. calibration curves
        fig, axs = plt.subplots(1, 3, figsize=(18, 6))
        for (label, run), c in zip(setups, colors):
            sx = score_x(run)
            lw_p, lw_h = cache.lookup(run, events), cache.lookup(f"nu_dat:{run}", events)
            calib(axs[0], sx[dat], w_h, sx[sim], w_p, f"{label}: AUC(H vs R-weighted P) = "
                  f"{weighted_auc(sx[dat], w_h, sx[sim], w_p * np.exp(sx[sim])):.3f}", c)
            calib(axs[1], lw_h, w_h, lw_p, w_p, f"{label}: AUC(H vs $\\nu$-weighted P) = "
                  f"{weighted_auc(lw_h, w_h, lw_p, w_p * np.exp(lw_p)):.3f}", c)
            calib(axs[2], None, None, sx[sim], w_p, label, c, lw_p=lw_p)
        titles = (r"step 1 (reco): true Herwig/Pythia ratio in bins of $R_\theta(x)$",
                  r"step 2 (particle level): true Herwig/Pythia ratio in bins of $\nu(z)$",
                  r"step 2 vs step 1: $\langle\nu(z)\rangle$ of Pythia in bins of $R_\theta(x)$")
        xl = (r"$\langle R_\theta(x)\rangle$ in bin", r"$\langle\nu(z)\rangle$ in bin", r"$\langle R_\theta(x)\rangle$ in bin")
        yl = ("Herwig / Pythia yield in bin", "Herwig / Pythia yield in bin", r"$\langle\nu(z)\rangle$ of the Pythia events in bin")
        for a_, t, x_, y_ in zip(axs, titles, xl, yl):
            lims = (1e-3, 10)
            a_.plot(lims, lims, color="gray", ls="--", lw=1, label="ideal (diagonal)")
            a_.loglog(); a_.set_xlim(*lims); a_.set_ylim(*lims)
            a_.set_title(t, fontsize=9); a_.set_xlabel(x_); a_.set_ylabel(y_); a_.legend(fontsize=7, loc="upper left")
            a_.grid(alpha=0.3, which="both")
        fig.text(0.5, 0.005, "points flatter than the diagonal: the learned weights are more extreme than the true ratio "
                             "(over-correction) -> AUC of the score below 0.5", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 1)); pdf.savefig(fig); fig.savefig(os.path.join(args.out, "calibration.png"), dpi=100)
        plt.close(fig)

        # ---- 3. 2D: nu(z) vs observables (per setup), and the Pythia MC weights vs observables
        ybins = np.logspace(-4, 1.2, 60)
        for label, run in setups + [("Pythia MC weight", None)]:
            for page in range(0, len(OBS_2D), 6):
                fig, axs = plt.subplots(2, 3, figsize=(18, 10))
                for a_, name in zip(axs.flat, OBS_2D[page:page + 6]):
                    v_p, v_h = vals[name]
                    o = obs[name]
                    xe = obs_edges(o, v_p)
                    if run is None:
                        yv, wt = np.abs(w_p) / np.abs(w_p).mean(), np.ones_like(w_p)
                        yb = np.logspace(-2, 1.5, 60)
                    else:
                        yv, wt = np.exp(cache.lookup(run, events)), w_p
                        yb = ybins
                    ok = np.isfinite(v_p)
                    h, _, _ = np.histogram2d(v_p[ok], np.clip(yv[ok], yb[0], yb[-1]), bins=(xe, yb), weights=wt[ok])
                    h = np.where(h > 0, h, np.nan)
                    a_.pcolormesh(xe, yb, (h / np.nansum(h, 1, keepdims=True)).T, norm=LogNorm(1e-4, 1), cmap="viridis",
                                  shading="flat")
                    centers = np.sqrt(xe[1:] * xe[:-1]) if o.log_bins else 0.5 * (xe[1:] + xe[:-1])
                    if run is not None:
                        prof = profile(v_p, cache.lookup(run, events), w_p, xe)
                        a_.plot(centers, prof, "o-", color="white", ms=3, lw=1.5, label=r"$\langle\nu\rangle$ per bin")
                        # true ratio of this observable (normalised like nu: total Herwig / total Pythia yield)
                        hp = np.histogram(v_p[ok], xe, weights=w_p[ok])[0]
                        hh = np.histogram(v_h[np.isfinite(v_h)], xe, weights=w_h[np.isfinite(v_h)])[0]
                        with np.errstate(divide="ignore", invalid="ignore"):
                            a_.plot(centers, hh / hp, "s--", color="red", ms=3, lw=1.5, label="Herwig/Pythia (this observable)")
                        a_.set_ylabel(r"$\nu(z)$")
                    else:
                        a_.set_ylabel("|Pythia MC weight| / mean")
                    if o.log_bins:
                        a_.semilogx()
                    a_.semilogy(); a_.set_xlabel(o.label); a_.set_ylim(yb[0], yb[-1])
                    a_.legend(fontsize=7, loc="lower right") if run is not None else None
                fig.suptitle(f"{label}: per-column normalised distribution (colour), held-out Pythia events", fontsize=11)
                fig.tight_layout(); pdf.savefig(fig)
                fig.savefig(os.path.join(args.out, f"2d_{label.replace(' ', '_').replace(',', '')}_{page // 6}.png"), dpi=90)
                plt.close(fig)
    print(f"Wrote {args.out}/weights.pdf")


if __name__ == "__main__":
    main()
