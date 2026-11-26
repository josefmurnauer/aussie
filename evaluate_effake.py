"""
Fiducial particle-level results with acceptance and efficiency
(arXiv:2509.02708 adapted to AUSSIE), on the eventNumber held-out events.

For every unfolding run, the held-out FIDUCIAL particle-level events of its
own sim and data (event_selection fid_truth: paired + misses, particle-level
weights weight_truth_NOSYS) are loaded. The unfolded result is

    sum over fiducial sim events of  w_truth * exp(lw_unfold(z)),

i.e. the unfolder weight learned on paired events is applied to the misses
as well (implicit efficiency correction). With --eff_runs, the explicit
correction of arXiv:2509.02708 is shown too: paired fiducial sim events
weighted by w_truth * exp(lw_unfold(z)) / eps(z), with eps(z) = P(reco | z)
from efficiency classifiers (fiducial paired vs fiducial misses, particle-level
inputs via swap_levels, equal counts -> eps = sigmoid(lw)). It is compared with the fiducial
particle-level pseudo-data (truth), in absolute yields (chi2/N, src.utils.metrics.chi2_per_bin). "paired
only" applies the weights to the paired sim events only (no efficiency
correction; compared with the paired part of the truth) for reference.

Usage:
    python evaluate_effake.py --group "Herwig, delta" "runs/effake_unf_herwig/*/" \
        --group "Pythia closure" "runs/effake_unf_closure/*/" --out runs/heldout_eval/effake
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from evaluate_heldout import event_weights, predict
from evaluate_unfolding_heldout import predict_unfolder
from flavour_observables import flavour_observables
from plot_repeat_summary import plot_bins
from src.datasets.wwbb import WWbbData, WWbbProcess
from src.utils import plotting_atlasstyle as pa
from src.utils.metrics import chi2_per_bin, combine_repeats
from matplotlib.backends.backend_pdf import PdfPages

N_TOK_FLAGS = 7  # [E, px, py, pz, is_mu, is_met, is_jet]
FIDUCIAL_LABELS = {  # see src.datasets.wwbb.FIDUCIAL_DEFS
    "b1": r"particle level: $\geq$1 $\mu$, $\geq$1 b-jet",
    "reco": r"particle level = reco cuts: $p_T^{\mu}, p_T^{j1-3} \geq$ 40 GeV, $\geq$1 b ($|\eta|<2.5$)",
}


def load_fiducial(reader_cfg):
    kw = OmegaConf.to_container(reader_cfg, resolve=True)
    kw.pop("_target_")
    kw.update(holdout="only", num_sim=None, num_data=None, num=None, truth_flavour=True,
              event_selection="fid_truth", event_selection_sim="fid_truth", event_selection_data="fid_truth",
              weight_level="truth")
    return WWbbData.read(**kw)


def hist(v, w, bins):
    ok = np.isfinite(v)
    y, _ = np.histogram(v[ok], bins=bins, weights=w[ok])
    y2, _ = np.histogram(v[ok], bins=bins, weights=w[ok] ** 2)
    return y, np.sqrt(y2)


def chi2_abs(y, e, y_ref, e_ref):
    """chi2/N on absolute yields (src.utils.metrics.chi2_per_bin) from histograms and their errors"""
    return chi2_per_bin(y, e**2, y_ref, e_ref**2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", nargs=2, action="append", metavar=("LABEL", "GLOB"), required=True)
    ap.add_argument("--out", default="runs/heldout_eval/effake")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--eff_runs", nargs="*", default=None, metavar="GLOB",
                    help="efficiency classifier runs per group (same order as --group; 'none' to skip)")
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    cache_path = os.path.join(args.out, "predictions_cache.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}
    colors = ["#1f5aa6", "#e07a1f", "#2a9d8f", "#6A4C93", "#B22222"]

    results, summary = [], {}
    for gi, (label, pattern) in enumerate(args.group):
        runs = sorted(os.path.normpath(r) for r in glob.glob(pattern))
        assert runs, f"no runs for {label}"
        cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml"))
        fiducial = cfg.dataset.reader.get("fiducial", "b1")
        raw = load_fiducial(cfg.dataset.reader)
        lab, w, flags = raw.labels.numpy(), event_weights(raw), raw.event_flags.numpy()
        sim, dat = lab == 0, lab == 1
        n_feat = N_TOK_FLAGS + (4 if cfg.dataset.reader.get("truth_flavour", False) else 0)
        model_in = WWbbData(x=raw.x, z=raw.z[..., :n_feat], mask_x=raw.mask_x, mask_z=raw.mask_z, batch_size=[len(raw)])
        # explicit efficiency eps(z) for the paired sim events (classifier on particle-level inputs)
        eps = None
        if args.eff_runs and gi < len(args.eff_runs) and args.eff_runs[gi] != "none":
            eff = sorted(os.path.normpath(r) for r in glob.glob(args.eff_runs[gi]))
            swapped = WWbbData(x=raw.z, z=raw.x, mask_x=raw.mask_z, mask_z=raw.mask_x, labels=raw.labels, batch_size=[len(raw)])
            lw_e = []
            for r in eff:
                key = f"eff:{r}:{label}"
                if key not in cache:
                    print(f"  predicting efficiency {r}")
                    cache[key] = predict(r, swapped, args.device)[sim]
                    np.savez(cache_path, **cache)
                lw_e.append(cache[key])
            eps = 1.0 / (1.0 + np.exp(-np.mean(lw_e, axis=0)))
        lws = []
        for r in runs:
            if r not in cache:
                print(f"  predicting {r}")
                cache[r] = predict_unfolder(r, model_in, sim, args.device)
                np.savez(cache_path, **cache)
            lws.append(cache[r])
        reco_sim, reco_dat = (flags[sim] & 1) > 0, (flags[dat] & 1) > 0
        w_s, w_d = w[sim], w[dat]
        y_tot = np.array([(w_s * np.exp(l)).sum() for l in lws])
        summary[label] = dict(
            runs=runs, fiducial_truth=float(w_d.sum()), prior=float(w_s.sum()),
            unfolded=float(y_tot.mean()), unfolded_std=float(y_tot.std(ddof=1)) if len(lws) > 1 else 0.0,
            efficiency_truth=float(w_d[reco_dat].sum() / w_d.sum()),
            efficiency_sim=float(w_s[reco_sim].sum() / w_s.sum()),
            efficiency_unfolded=float(np.mean([(w_s * np.exp(l))[reco_sim].sum() / (w_s * np.exp(l)).sum() for l in lws])),
        )
        if eps is not None:
            y_exp = np.array([(w_s * np.exp(l) / eps)[reco_sim].sum() for l in lws])
            summary[label].update(unfolded_explicit=float(y_exp.mean()),
                                  eps_closure_sim=float((w_s / eps)[reco_sim].sum() / w_s.sum()))
        s = summary[label]
        print(f"\n== {label} ({len(runs)} run(s)): fiducial yield truth {s['fiducial_truth']:.0f}, prior {s['prior']:.0f} "
              f"({s['prior'] / s['fiducial_truth']:.4f}), unfolded {s['unfolded']:.0f} ({s['unfolded'] / s['fiducial_truth']:.4f}"
              f" +- {s['unfolded_std'] / s['fiducial_truth']:.4f})")
        print(f"   reco efficiency of the fiducial events: truth {s['efficiency_truth']:.4f}, sim {s['efficiency_sim']:.4f}, "
              f"unfolded sim {s['efficiency_unfolded']:.4f}")
        if eps is not None:
            print(f"   explicit efficiency: eps classifier closure on sim (sum_paired w/eps / sum_fiducial w) "
                  f"{s['eps_closure_sim']:.4f}; unfolded (paired / eps) {s['unfolded_explicit']:.0f} "
                  f"({s['unfolded_explicit'] / s['fiducial_truth']:.4f} of truth)")
        results.append(dict(label=label, color=colors[gi % len(colors)], z_s=raw.z[sim], z_d=raw.z[dat], w_s=w_s, w_d=w_d,
                            lws=lws, reco_s=reco_sim, reco_d=reco_dat, eps=eps))

    observables = list(WWbbProcess().observables_z) + list(flavour_observables("truth", 4))
    table = {}
    with PdfPages(os.path.join(args.out, "effake.pdf")) as pdf:
        for obs in observables:
            fig, ax, (rax, pax) = pa._make_main_ratio_axes(np.array([7, 7.0]), n_ratios=2)
            rax.axhline(1.0, color="gray", lw=1); pax.axhline(0.0, color="gray", lw=1)
            pax.axhspan(-1, 1, color="gray", alpha=0.12, zorder=0)
            table[obs.name] = {}
            for k, res in enumerate(results):
                v_d, v_s = obs.compute(res["z_d"]).numpy(), obs.compute(res["z_s"]).numpy()
                if k == 0:
                    bins = plot_bins(obs, v_d, v_s, args.num_bins)
                    centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])
                y_ref, e_ref = hist(v_d, res["w_d"], bins)
                # repeats: mean curve, stat. + spread (src.utils.metrics.combine_repeats), for plots and chi2
                rep = lambda m, w: combine_repeats([(h[0], h[1] ** 2) for h in (hist(v_s[m], (w * np.exp(l))[m], bins)
                                                                                for l in res["lws"])])
                all_s = np.ones(len(v_s), bool)
                y, var = rep(all_s, res["w_s"])
                e = np.sqrt(var)
                y_p, e_p = hist(v_s, res["w_s"], bins)
                # paired only: no efficiency correction, vs the paired part of the truth
                y_m, var_m = rep(res["reco_s"], res["w_s"])
                e_m = np.sqrt(var_m)
                y_rm, e_rm = hist(v_d[res["reco_d"]], res["w_d"][res["reco_d"]], bins)
                row = dict(abs=chi2_abs(y, e, y_ref, e_ref))
                if res["eps"] is not None:
                    rs = res["reco_s"]
                    y_x, var_x = rep(rs, res["w_s"] / res["eps"])
                    e_x = np.sqrt(var_x)
                    row["explicit_abs"] = chi2_abs(y_x, e_x, y_ref, e_ref)
                row["prior_abs"] = chi2_abs(y_p, e_p, y_ref, e_ref)
                row["paired_abs"] = chi2_abs(y_m, e_m, y_rm, e_rm)
                table[obs.name][res["label"]] = row
                c = res["color"]
                ax.errorbar(centers, y_ref, yerr=e_ref, fmt="o", ms=3.5, color=c, mfc="white", zorder=6,
                            label=f"{res['label']}: fiducial truth")
                ax.step(bins, pa._dup_last(y), where="post", color=c, lw=1.5,
                        label=rf"unfolded, $\chi^2_{{abs}}/N$={row['abs']:.2f}")
                if res["eps"] is not None:
                    ax.step(bins, pa._dup_last(y_x), where="post", color=c, lw=1.2, ls="--",
                            label=rf"unfolded, explicit $\epsilon$: $\chi^2_{{abs}}/N$={row['explicit_abs']:.2f}")
                    with np.errstate(divide="ignore", invalid="ignore"):
                        rax.step(bins, pa._dup_last(y_x / y_ref), where="post", color=c, lw=1.2, ls="--")
                ax.step(bins, pa._dup_last(y_p), where="post", color=c, lw=1.0, ls=":",
                        label=rf"prior, $\chi^2_{{abs}}/N$={row['prior_abs']:.2f}")
                # matched events only (no efficiency correction): unfolded matched sim vs matched truth
                ax.errorbar(centers, y_rm, yerr=e_rm, fmt="s", ms=2.5, color=c, zorder=6,
                            label="matched part of the truth")
                ax.step(bins, pa._dup_last(y_m), where="post", color=c, lw=1.2, ls="-.",
                        label=rf"unfolded, matched only: $\chi^2_{{abs}}/N$={row['paired_abs']:.2f}")
                with np.errstate(divide="ignore", invalid="ignore"):
                    rax.step(bins, pa._dup_last(y / y_ref), where="post", color=c, lw=1.5)
                    rax.step(bins, pa._dup_last(y_p / y_ref), where="post", color=c, lw=1.0, ls=":")
                    rax.step(bins, pa._dup_last(y_m / y_rm), where="post", color=c, lw=1.2, ls="-.")
                    pull = (y - y_ref) / np.sqrt(e**2 + e_ref**2)
                    pull_m = (y_m - y_rm) / np.sqrt(e_m**2 + e_rm**2)
                ok = np.isfinite(pull)
                pax.plot(centers[ok], pull[ok], marker="o", ms=3, lw=1.2, color=c)
                ok = np.isfinite(pull_m)
                pax.plot(centers[ok], pull_m[ok], marker="s", ms=2.5, lw=1.0, ls="-.", color=c)
            if obs.log_bins:
                for a in (ax, rax, pax):
                    a.semilogx()
            if obs.logy:
                ax.semilogy()
            ax.set_xlim(bins[0], bins[-1]); rax.set_ylim(0.85, 1.15); pax.set_ylim(-5, 5)
            ax.set_ylabel("Events / bin", fontsize=pa.AXIS_LABEL_FONTSIZE)
            rax.set_ylabel(r"$\frac{\mathrm{Pred.}}{\mathrm{Truth}}$", fontsize=pa.AXIS_LABEL_FONTSIZE)
            pax.set_ylabel("Pull", fontsize=pa.AXIS_LABEL_FONTSIZE)
            pax.set_xlabel(obs.label, fontsize=pa.AXIS_LABEL_FONTSIZE)
            ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.80), ncol=2, **{**pa.LEGEND_KWARGS, "fontsize": 5.5})
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymin if obs.logy else 0.0, ymax * (1e6 if obs.logy else 3.4))
            pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress",
                               atlas_second=FIDUCIAL_LABELS.get(fiducial, fiducial) + ", held-out")
            pdf.savefig(fig)
            fig.savefig(os.path.join(args.out, "png", f"{obs.name}.png"), dpi=110)
            plt.close(fig)

    json.dump(dict(summary=summary, chi2=table), open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    labels = [r["label"] for r in results]
    print(f"\nchi2/N per observable (absolute yields): unfolded | prior | paired-only | explicit-eps")
    print(f"{'observable':22s}" + "".join(f"{l[:48]:>50s}" for l in labels))
    for name, row in table.items():
        print(f"{name:22s}" + "".join(f"{row[l]['abs']:10.2f}{row[l]['prior_abs']:10.2f}{row[l]['paired_abs']:10.2f}"
                                      f"{row[l].get('explicit_abs', np.nan):10.2f}" for l in labels))
    print(f"\nWrote {args.out}/effake.pdf and summary.json")


if __name__ == "__main__":
    main()
