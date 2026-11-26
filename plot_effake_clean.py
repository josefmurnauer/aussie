"""
Cleaner version of the evaluate_effake.py plots for one pseudo-data set
(no closure): one colour per approach, from the cached predictions of
evaluate_effake.py (no inference except for missing cache entries).

  black open circles : fiducial truth (pseudo-data, matched + misses)
  black squares      : matched part of the truth
  blue, solid        : unfolded, implicit efficiency (nu(z) applied to matched + misses)
  green, dashed      : unfolded, explicit efficiency (matched x nu(z) / eps(z))
  orange, dash-dot   : unfolded, matched events only (vs the matched truth)
  grey, dotted       : prior (Pythia)
  red, thin          : unfolded without acceptance correction (optional reference run)

The PDF starts with the overall-performance pages: log R_theta(x) of the step-1 classifier on the
fiducial reconstructed events, and log nu(z) of the unfolder on the fiducial truth (Herwig vs
the Pythia prior vs the reweighted Pythia; legends with the weighted AUCs, 0.5 = indistinguishable).
Observables: the low-level set (flavour_observables.lowlevel_observables; --obs_set all for the former set).

Usage:
    python plot_effake_clean.py --run "runs/effake2_unf_herwig_acc/*/" --eff_run "runs/eff2_cls_ttbar/*/" \
        --ref_run "runs/effake2_unf_herwig_noacc/*/" --cache_dir runs/heldout_eval/effake2 \
        --out runs/heldout_eval/effake2_clean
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

from src.utils.metrics import combine_repeats
from evaluate_effake import FIDUCIAL_LABELS, N_TOK_FLAGS, chi2_abs, hist, load_fiducial
from evaluate_heldout import event_weights, predict
from evaluate_unfolding_heldout import predict_unfolder
from flavour_observables import flavour_observables, lowlevel_observables
from plot_repeat_summary import plot_bins, score_page, weighted_auc
from src.datasets.wwbb import WWbbData, WWbbProcess
from src.utils import plotting_atlasstyle as pa

C_UNF, C_EXPL, C_MATCH, C_PRIOR, C_REF = "#1f5aa6", "#2a9d8f", "#e07a1f", "#8c8c8c", "#B22222"


def runs_of(pattern):
    runs = sorted(os.path.normpath(r) for r in glob.glob(pattern))
    assert runs, f"no runs for {pattern}"
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="unfolder run(s) of the main result")
    ap.add_argument("--eff_run", default=None, help="efficiency classifier run(s) (explicit eps)")
    ap.add_argument("--ref_run", default=None, help="optional reference unfolder run(s), e.g. without acceptance")
    ap.add_argument("--label", default="Herwig, delta", help="group label of --run in the evaluate_effake.py cache")
    ap.add_argument("--ref_label", default="Herwig, no delta")
    ap.add_argument("--data_label", default="Herwig ttbar")
    ap.add_argument("--cache_dir", required=True, help="evaluate_effake.py output directory (predictions_cache.npz)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--obs_set", default="lowlevel", choices=("lowlevel", "all"))
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    cache_path = os.path.join(args.cache_dir, "predictions_cache.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}

    runs = runs_of(args.run)
    cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml"))
    fiducial = cfg.dataset.reader.get("fiducial", "b1")
    raw = load_fiducial(cfg.dataset.reader)
    lab, w, flags = raw.labels.numpy(), event_weights(raw), raw.event_flags.numpy()
    sim, dat = lab == 0, lab == 1
    n_feat = N_TOK_FLAGS + (4 if cfg.dataset.reader.get("truth_flavour", False) else 0)
    model_in = WWbbData(x=raw.x, z=raw.z[..., :n_feat], mask_x=raw.mask_x, mask_z=raw.mask_z, batch_size=[len(raw)])

    def unfolded_lw(pattern):
        out = []
        for r in runs_of(pattern):
            if r not in cache:
                print(f"  predicting {r}")
                cache[r] = predict_unfolder(r, model_in, sim, args.device)
                np.savez(cache_path, **cache)
            out.append(cache[r])
        return out

    lws = unfolded_lw(args.run)
    lws_ref = unfolded_lw(args.ref_run) if args.ref_run else None
    eps = None
    if args.eff_run:
        swapped = WWbbData(x=raw.z, z=raw.x, mask_x=raw.mask_z, mask_z=raw.mask_x, labels=raw.labels, batch_size=[len(raw)])
        lw_e = []
        for r in runs_of(args.eff_run):
            key = f"eff:{r}:{args.label}"
            if key not in cache:
                print(f"  predicting efficiency {r}")
                cache[key] = predict(r, swapped, args.device)[sim]
                np.savez(cache_path, **cache)
            lw_e.append(cache[key])
        eps = 1.0 / (1.0 + np.exp(-np.mean(lw_e, axis=0)))

    w_s, w_d = w[sim], w[dat]
    reco_s, reco_d = (flags[sim] & 1) > 0, (flags[dat] & 1) > 0
    z_s, z_d = raw.z[sim], raw.z[dat]
    observables = lowlevel_observables("truth") if args.obs_set == "lowlevel" else \
        list(WWbbProcess().observables_z) + list(flavour_observables("truth", 4))

    # overall-performance scores (cached): step-1 classifier on all events, unfolder on the Herwig truth
    def cached(key, fn):
        if key not in cache:
            print(f"  predicting {key}")
            cache[key] = fn()
            np.savez(cache_path, **cache)
        return cache[key]

    cls_run = os.path.normpath(cfg.model.cls_path)
    s_x = cached(f"score_x:{cls_run}", lambda: predict(cls_run, raw, args.device))
    s_z_dat = cached(f"nu_dat:{runs[0]}", lambda: predict_unfolder(runs[0], model_in, dat, args.device))
    w_unf = np.mean([w_s * np.exp(l) for l in lws], 0)
    summary = dict(fiducial=fiducial, runs=runs, chi2={}, yield_ratio=None,
                   auc_x=weighted_auc(s_x[dat][reco_d], w_d[reco_d], s_x[sim][reco_s], w_unf[reco_s]),
                   auc_x_prior=weighted_auc(s_x[dat][reco_d], w_d[reco_d], s_x[sim][reco_s], w_s[reco_s]),
                   auc_z=weighted_auc(s_z_dat, w_d, lws[0], w_s * np.exp(lws[0])),
                   auc_z_prior=weighted_auc(s_z_dat, w_d, lws[0], w_s))
    summary["yield_ratio"] = float(w_unf.sum() / w_d.sum())

    def mean_hist(v, weight_sets, sel=None):
        sel = np.ones(len(v), bool) if sel is None else sel
        # repeats: mean, stat. + spread (src.utils.metrics.combine_repeats)
        y, var = combine_repeats([(h[0], h[1] ** 2) for h in (hist(v[sel], ws[sel], bins) for ws in weight_sets)])
        return y, np.sqrt(var)

    with PdfPages(os.path.join(args.out, "effake.pdf")) as pdf:
        second = FIDUCIAL_LABELS.get(fiducial, fiducial) + ", held-out"
        score_page(pdf, os.path.join(args.out, "png", "score_x.png"), s_x[dat][reco_d], w_d[reco_d], s_x[sim][reco_s],
                   w_s[reco_s], [("Unfolded (fiducial reco events)", w_unf[reco_s], C_UNF, "-")],
                   r"$R_\theta(x)$ (fiducial reconstructed events)", second)
        score_page(pdf, os.path.join(args.out, "png", "score_z.png"), s_z_dat, w_d, lws[0], w_s,
                   [("Unfolded (matched + misses, run 1)", w_s * np.exp(lws[0]), C_UNF, "-")],
                   r"$\nu(z)$ (fiducial particle level)", second)
        for obs in observables:
            v_d, v_s = obs.compute(z_d).numpy(), obs.compute(z_s).numpy()
            bins = plot_bins(obs, v_d, v_s, args.num_bins)
            centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])

            y_t, e_t = hist(v_d, w_d, bins)                                      # fiducial truth
            y_tm, e_tm = hist(v_d[reco_d], w_d[reco_d], bins)                    # matched truth
            y_u, e_u = mean_hist(v_s, [w_s * np.exp(l) for l in lws])            # unfolded (implicit eff.)
            y_m, e_m = mean_hist(v_s, [w_s * np.exp(l) for l in lws], reco_s)    # matched only
            y_p, e_p = hist(v_s, w_s, bins)                                      # prior
            curves = [  # (y, err, reference y, reference err, colour, style, width, label)
                (y_u, e_u, y_t, e_t, C_UNF, "-", 1.8, "Unfolded (matched + misses)"),
            ]
            if eps is not None:
                y_x, e_x = mean_hist(v_s, [w_s * np.exp(l) / eps for l in lws], reco_s)
                curves.append((y_x, e_x, y_t, e_t, C_EXPL, "--", 1.5, r"Unfolded, explicit $\epsilon$ (matched / $\epsilon$)"))
            curves.append((y_m, e_m, y_tm, e_tm, C_MATCH, "-.", 1.5, "Unfolded, matched only (vs matched truth)"))
            curves.append((y_p, e_p, y_t, e_t, C_PRIOR, ":", 1.5, "Prior (Pythia)"))
            if lws_ref is not None:
                y_r, e_r = mean_hist(v_s, [w_s * np.exp(l) for l in lws_ref])
                curves.append((y_r, e_r, y_t, e_t, C_REF, "-", 1.0, "Unfolded without acceptance $\\delta$"))

            fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([7, 7.0]), n_ratios=2)
            rax.axhline(1.0, color="gray", lw=1); pax.axhline(0.0, color="gray", lw=1)
            pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)
            ax.errorbar(centers, y_t, yerr=e_t, fmt="o", ms=4.5, color="black", mfc="white", zorder=7,
                        label=f"{args.data_label}: fiducial truth (matched + misses)")
            ax.errorbar(centers, y_tm, yerr=e_tm, fmt="s", ms=3.5, color="black", zorder=7,
                        label=f"{args.data_label}: matched part of the truth")
            summary["chi2"][obs.name] = {}
            for y, e, yr, er, c, ls, lw, label in curves:
                a = chi2_abs(y, e, yr, er)
                summary["chi2"][obs.name][label] = dict(abs=a)
                ax.step(bins, pa._dup_last(y), where="post", color=c, ls=ls, lw=lw,
                        label=rf"{label}: $\chi^2/N$ = {a:.2f}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    rax.step(bins, pa._dup_last(y / yr), where="post", color=c, ls=ls, lw=lw)
            # pulls: the result and the matched-only comparison
            with np.errstate(divide="ignore", invalid="ignore"):
                for y, e, yr, er, c, ls, mk in ((y_u, e_u, y_t, e_t, C_UNF, "-", "o"), (y_m, e_m, y_tm, e_tm, C_MATCH, "-.", "s")):
                    pull = (y - yr) / np.sqrt(e**2 + er**2)
                    ok = np.isfinite(pull)
                    pax.plot(centers[ok], pull[ok], marker=mk, ms=3, lw=1.2, ls=ls, color=c)

            if obs.log_bins:
                for a_ in (ax, rax, pax):
                    a_.semilogx()
            if obs.logy:
                ax.semilogy()
            ax.set_xlim(bins[0], bins[-1]); rax.set_ylim(0.85, 1.15); pax.set_ylim(-5, 5)
            ax.set_ylabel("Events / bin", fontsize=pa.AXIS_LABEL_FONTSIZE)
            rax.set_ylabel(r"$\frac{\mathrm{Pred.}}{\mathrm{Truth}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
            pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
            pax.set_xlabel(obs.label, fontsize=pa.AXIS_LABEL_FONTSIZE)
            ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.80), **{**pa.LEGEND_KWARGS, "fontsize": 7})
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin if obs.logy else 0.0, ymax * (3e4 if obs.logy else 2.4))
            pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress",
                               atlas_second=FIDUCIAL_LABELS.get(fiducial, fiducial) + ", held-out")
            pdf.savefig(fig)
            fig.savefig(os.path.join(args.out, "png", f"{obs.name}.png"), dpi=110)
            plt.close(fig)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "chi2"}, indent=1))
    print(f"Wrote {args.out}/effake.pdf")


if __name__ == "__main__":
    main()
