"""
Closure test of background subtraction strategies, at particle level on the
eventNumber held-out events.

Pseudo-data = Herwig ttbar + tW (half B) [+ backgrounds (half B)]; the
background MC is split by (eventNumber // 10) % 2 into independent halves
A (sim / templates) and B (pseudo-data), weights x2 (data/bkgtest_*).
Signal = ttbar + tW; backgrounds = W+jets, Z+jets, diboson, t-/s-channel.

Methods (groups of repeated AUSSIE runs, step 2 = unfolder):
  psub    : sim = signal + backgrounds (A), pseudo-data incl. backgrounds (B);
            signal = unfolded total - nominal particle-level background (A)
  recosub : sim = signal only; pseudo-data incl. backgrounds (B) and the
            background template (A) with negated weights (reco-level subtraction)
  sigonly : sim = signal only, pseudo-data = signal only (no background at
            all; reference for the irreducible Herwig non-closure)
The truth reference is the particle-level Herwig ttbar + tW (B) pseudo-data.

Per observable: chi2/N on absolute yields = mean squared pull (stat. of estimate and
reference, repeat spread, in quadrature) and the total yield ratio.

Usage:
    python bkg_subtraction_test.py --out runs/heldout_eval/bkgsub
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from evaluate_heldout import event_weights
from evaluate_unfolding_heldout import predict_unfolder
from evaluate_heldout import predict
from flavour_observables import flavour_observables, lowlevel_observables
from plot_repeat_summary import plot_bins, score_page, weighted_auc
from src.utils.metrics import chi2_of_repeats, combine_repeats
from src.utils.prediction_cache import PredictionCache, event_fingerprint
from src.datasets.wwbb import WWbbData, WWbbProcess
from src.utils import plotting_atlasstyle as pa

SIGNAL_DSIDS = (601229, 601230, 601414, 601415, 601352, 601355)  # ttbar (Pythia, Herwig) + tW DR
METHODS = (  # key, label, run glob, colour, line style
    ("psub", "particle-level subtraction", "runs/bkgsub_unf_psub_rep*/*/", "#1f5aa6", "-"),
    ("recosub", "reco-level subtraction", "runs/bkgsub_unf_recosub_rep*/*/", "#e07a1f", "--"),
    ("sigonly", "no background (reference)", "runs/bkgsub_unf_sigonly_rep*/*/", "#2a9d8f", ":"),
)
N_FLAGS_MODEL = 7  # unfolders were trained without truth flavour: [E, px, py, pz, is_mu, is_met, is_jet]


def load(reader_cfg):
    kw = OmegaConf.to_container(reader_cfg, resolve=True)
    kw.pop("_target_")
    kw.update(holdout="only", num_sim=None, num_data=None, num=None, truth_flavour=True,
              signed_weights=True, keep_dsid=True)
    return WWbbData.read(**kw)


def hist(v, w, bins):
    ok = np.isfinite(v)
    y, _ = np.histogram(v[ok], bins=bins, weights=w[ok])
    y2, _ = np.histogram(v[ok], bins=bins, weights=w[ok] ** 2)
    return y, np.sqrt(y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/heldout_eval/bkgsub")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--patterns", nargs=3, default=None, metavar=("PSUB", "RECOSUB", "SIGONLY"),
                    help="override the run globs of the three methods (testing)")
    ap.add_argument("--obs_set", default="lowlevel", choices=("lowlevel", "all"))
    args = ap.parse_args()
    methods = METHODS if args.patterns is None else tuple(
        (k, l, p, c, ls) for (k, l, _, c, ls), p in zip(METHODS, args.patterns))
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    cache = PredictionCache(os.path.join(args.out, "predictions_cache.npz"))

    # ---- per method: held-out events of its own sim/data and the unfolded sim weights
    est, prior, ref, info = {}, None, None, {}
    for key, label, pattern, *_ in methods:
        runs = sorted(os.path.normpath(r) for r in glob.glob(pattern))
        assert runs, f"no runs for {key}"
        raw = load(OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml")).dataset.reader)
        lab, dsid, w = raw.labels.numpy(), raw.dsid.numpy(), event_weights(raw)
        sim, dat = lab == 0, lab == 1
        events = event_fingerprint(raw)  # the method's own held-out set (the cache is shared by the methods)
        sig = np.isin(dsid, SIGNAL_DSIDS)
        model_in = WWbbData(x=raw.x, z=raw.z[..., :N_FLAGS_MODEL], mask_x=raw.mask_x, mask_z=raw.mask_z,
                            batch_size=[len(raw)])
        per_run = []
        for r in runs:
            lw = cache.get(r, events, lambda r=r: predict_unfolder(r, model_in, sim, args.device))
            w_unf = w[sim] * np.exp(lw)
            # signal estimate per sim event: signal events carry their unfolded weight;
            # background events contribute (unfolded - nominal), i.e. the nominal
            # particle-level background prediction is subtracted
            w_est = np.where(sig[sim], w_unf, w_unf - w[sim])
            per_run.append(w_est)
            bkg_shift = (w_unf - w[sim])[~sig[sim]].sum()
            print(f"  {key} {os.path.basename(os.path.dirname(r))}: sum w_est {w_est.sum():.0f}, "
                  f"unfolded-minus-nominal background {bkg_shift:.0f}")
        est[key] = dict(z=raw.z[sim], w=per_run, runs=runs)
        info[key] = dict(raw=raw, model_in=model_in, sim=sim, dat=dat, w=w, events=events)
        if key == "sigonly":  # all-signal pseudo-data and sim: truth reference and the Pythia prior
            assert sig[dat].all() and sig[sim].all()
            ref = dict(z=raw.z[dat], w=w[dat])
            prior = dict(z=raw.z[sim], w=w[sim])
        print(f"{key}: {len(runs)} runs, {sim.sum()} sim ({(~sig[sim]).sum()} background) / {dat.sum()} data events")

    observables = lowlevel_observables("truth") if args.obs_set == "lowlevel" else \
        list(WWbbProcess().observables_z) + list(flavour_observables("truth", 4))
    rows = {}

    def cached(key, events, fn):
        return cache.get(key, events, fn)

    scores = {}
    ref_info = info["sigonly"]
    for key, label, _, color, ls in methods:
        i, r0 = info[key], est[key]["runs"][0]
        cls_run = os.path.normpath(OmegaConf.load(os.path.join(r0, ".hydra/config.yaml")).model.cls_path)
        scores[key] = dict(
            x=cached(f"score_x:{cls_run}", i["events"], lambda: predict(cls_run, i["raw"], args.device)),
            z_ref=cached(f"nu_ref:{r0}", ref_info["events"],
                         lambda: predict_unfolder(r0, ref_info["model_in"], ref_info["dat"], args.device)),
            z_prior=cached(f"nu_prior:{r0}", ref_info["events"],
                           lambda: predict_unfolder(r0, ref_info["model_in"], ref_info["sim"], args.device)))
    auc = {}
    with PdfPages(os.path.join(args.out, "bkg_subtraction.pdf")) as pdf:
        # overall performance: reco log R_theta(x) (the method's own pseudo-data vs its reweighted sim)
        # and particle-level log nu(z) (truth signal vs the signal estimate), first run of each method
        for key, label, _, color, ls in methods:
            i, sc = info[key], scores[key]
            lw0 = cache.get(est[key]["runs"][0], i["events"], None)
            sim, dat, w = i["sim"], i["dat"], i["w"]
            w_unf = w[sim] * np.exp(lw0)
            score_page(pdf, os.path.join(args.out, "png", f"score_x_{key}.png"), sc["x"][dat], w[dat], sc["x"][sim], w[sim],
                       [(f"{label} (run 1)", w_unf, color, ls)], r"$R_\theta(x)$ (own pseudo-data incl. background)",
                       f"{label}: reco level")
            score_page(pdf, os.path.join(args.out, "png", f"score_z_{key}.png"), sc["z_ref"], ref["w"], sc["z_prior"],
                       prior["w"], [(f"{label}: signal estimate (run 1)", est[key]["w"][0], color, ls, lw0)],
                       r"$\nu(z)$ (truth signal vs signal estimate)", f"{label}: particle level")
            auc[key] = dict(x=weighted_auc(sc["x"][dat], w[dat], sc["x"][sim], w_unf),
                            x_prior=weighted_auc(sc["x"][dat], w[dat], sc["x"][sim], w[sim]),
                            z=weighted_auc(sc["z_ref"], ref["w"], lw0, est[key]["w"][0]),
                            z_prior=weighted_auc(sc["z_ref"], ref["w"], sc["z_prior"], prior["w"]))
        for obs in observables:
            v_ref = obs.compute(ref["z"]).numpy()
            v_pri = obs.compute(prior["z"]).numpy()
            bins = plot_bins(obs, v_ref, v_pri, args.num_bins)
            centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])
            y_ref, e_ref = hist(v_ref, ref["w"], bins)

            fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([7, 7.0]), n_ratios=2)
            rax.axhline(1.0, color="gray", lw=1)
            pax.axhline(0.0, color="gray", lw=1)
            pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)
            ax.errorbar(centers, y_ref, yerr=e_ref, fmt="o", ms=4, color="black", zorder=6,
                        label="truth: Herwig ttbar + tW")
            y_pri, e_pri = hist(v_pri, prior["w"], bins)
            ax.step(bins, pa._dup_last(y_pri), where="post", color="#B22222", lw=1.2, label="Pythia prior")
            rax.step(bins, pa._dup_last(y_pri / y_ref), where="post", color="#B22222", lw=1.2)

            row = {}
            for key, label, _, color, ls in methods:
                v = obs.compute(est[key]["z"]).numpy()
                hs = [hist(v, wr, bins) for wr in est[key]["w"]]
                ys = np.array([h[0] for h in hs])
                mean, stat = ys.mean(0), np.mean([h[1] for h in hs], 0)
                std = ys.std(0, ddof=1) if len(ys) > 1 else np.zeros_like(mean)
                reps = [(h[0], h[1] ** 2) for h in hs]
                chi2_abs = chi2_of_repeats(reps, y_ref, e_ref**2)[0]
                # pull panel: the per-bin terms of that chi2 (stat. + repeat spread of the estimate, truth stat.)
                err = np.sqrt(combine_repeats(reps)[1] + e_ref**2)
                ok = (y_ref != 0) & (err > 0)
                # total yield from the unbinned weights (incl. under/overflow and NaN-free events)
                tot = np.array([wr[np.isfinite(v)].sum() for wr in est[key]["w"]])
                ratio = float(tot.mean() / ref["w"][np.isfinite(v_ref)].sum())
                row[key] = dict(chi2_abs=chi2_abs, yield_ratio=ratio)
                ax.step(bins, pa._dup_last(mean), where="post", color=color, ls=ls, lw=1.5,
                        label=rf"{label} ($n$={len(ys)}): $\chi^2/N$={chi2_abs:.2f}, yield {ratio:.3f}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    rax.step(bins, pa._dup_last(mean / y_ref), where="post", color=color, ls=ls, lw=1.5)
                    rax.errorbar(centers, mean / y_ref, yerr=np.sqrt(stat**2 + std**2) / y_ref, fmt="none",
                                 ecolor=color, elinewidth=1.2, capsize=2)
                    pull = (mean - y_ref) / err
                pax.plot(centers[ok], pull[ok], marker="o", ms=3, lw=1.2, ls=ls, color=color)
            rows[obs.name] = row

            if obs.log_bins:
                for a in (ax, rax, pax):
                    a.semilogx()
            if obs.logy:
                ax.semilogy()
            ax.set_xlim(bins[0], bins[-1])
            rax.set_ylim(0.85, 1.15)
            pax.set_ylim(-5, 5)
            ax.set_ylabel("Events / bin", fontsize=pa.AXIS_LABEL_FONTSIZE)
            rax.set_ylabel(r"$\frac{\mathrm{Signal\ est.}}{\mathrm{Truth}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
            pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
            pax.set_xlabel(obs.label, fontsize=pa.AXIS_LABEL_FONTSIZE)
            ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.80), title_fontsize=7,
                      title="absolute yields; bars = stat. (+ repeat std)", **{**pa.LEGEND_KWARGS, "fontsize": 7})
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin if obs.logy else 0.0, ymax * (3e4 if obs.logy else 2.6))
            pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress",
                               atlas_second="particle level, held-out events")
            pdf.savefig(fig)
            fig.savefig(os.path.join(args.out, "png", f"{obs.name}.png"), dpi=110)
            plt.close(fig)

    json.dump(dict(chi2=rows, auc=auc), open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps(auc, indent=1))
    keys = [m[0] for m in methods]
    print(f"\n{'observable':22s}" + "".join(f"{k + ' chi2/yield':>20s}" for k in keys))
    for name, row in rows.items():
        print(f"{name:22s}" + "".join(f"{row[k]['chi2_abs']:10.2f}{row[k]['yield_ratio']:10.4f}"
                                      for k in keys))
    print(f"\nWrote {args.out}/bkg_subtraction.pdf and summary.json")


if __name__ == "__main__":
    main()
