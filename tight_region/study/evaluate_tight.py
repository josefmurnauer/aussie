"""Evaluation of the tight-region data unfolding (tight_region/study/README.md).

The 2023 data are unfolded with the Pythia and with the Herwig setup in four studies:
  s1  matched sim, W+jets subtracted (negated template)       (check 1 of the handover)
  s2  matched sim, nothing subtracted                         (check 2)
  s3a fakes + misses: acceptance delta(x) on the target, implicit efficiency, W+jets subtracted
  s3b the same, nothing subtracted

Unfolded result of a run = sum over the HELD-OUT particle-level sim events of its setup (eventNumber % 10
== 0; the reader scales them to the full yield) of w_truth * exp(lw_unfold(z)):
  s1, s2   : matched events (pass_reco & pass_truth)
  s3a, s3b : all fiducial events (matched + misses): nu(z), learned on matched events, also corrects the
             misses (implicit efficiency, manual chapter "Acceptance and efficiency")
Repeats: mean curve, var = stat. (sum w^2 of the held-out MC) + spread^2 (src.utils.metrics.combine_repeats).
The statistical uncertainty of the DATA is not included (no bootstrap; uncertainty.enabled=false as in
the standard setup). chi2/N: absolute yields, src.utils.metrics.chi2_per_bin.

Outputs (--out): model.pdf (Pythia vs Herwig per study), studies.pdf (studies per setup), png/,
summary.json, summary.md (yields and chi2 tables), aussie_hists.npz (bins and curves for the binned comparison).

  python tight_region/study/evaluate_tight.py --out tight_region/study/results
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from evaluate_heldout import event_weights, predict  # noqa: E402
from evaluate_unfolding_heldout import predict_unfolder  # noqa: E402
from flavour_observables import lowlevel_observables  # noqa: E402
from plot_repeat_summary import plot_bins  # noqa: E402
from src.datasets.wwbb import WWbbData  # noqa: E402
from src.utils import plotting_atlasstyle as pa  # noqa: E402
from src.utils.metrics import chi2_per_bin, combine_repeats, weighted_hist  # noqa: E402
from src.utils.prediction_cache import PredictionCache, event_fingerprint  # noqa: E402

SETUPS = {"pythia": ("Pythia setup", "#1f5aa6"), "herwig": ("Herwig setup", "#e07a1f")}
STUDIES = {
    "s1": ("study 1: matched, W+jets subtracted", "-"),
    "s2": ("study 2: matched, no subtraction", "--"),
    "s3a": ("study 3a: fakes + misses, W+jets subtracted", "-"),
    "s3b": ("study 3b: fakes + misses, no subtraction", "--"),
}
STUDY_COLORS = {"s1": "#1f5aa6", "s2": "#7aa6e0", "s3a": "#b22222", "s3b": "#f08080"}
# --subtraction 2c: studies s1 / s3a from the two-classifier subtraction runs (run_chain_2c.sh: <prefix>_<setup>_s1c_*,
# _s3ac_*) instead of the negated-template runs; all output keys stay s1 / s3a
RUN_KEYS = {"template": {k: k for k in STUDIES}, "2c": {"s1": "s1c", "s2": "s2", "s3a": "s3ac", "s3b": "s3b"}}
LABELS_2C = {"s1": "study 1: matched, W+jets subtracted (two classifiers)",
             "s3a": "study 3a: fakes + misses, W+jets subtracted (two classifiers)"}
# the user judges only direct particle features (pT, E, eta, MET): no multiplicities, no b2_pt
SKIP = ("n_jets_truth", "n_b_truth", "n_light_truth", "b2_pt_truth")
N_TOK_FLAGS = 7  # [E, px, py, pz, is_mu, is_met, is_jet]


def reader_kwargs(run_dir, **override):
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra/config.yaml")).dataset.reader
    kw = OmegaConf.to_container(cfg, resolve=True)
    kw.pop("_target_")
    for k in ("holdout_data", "unit_weight_dsid", "event_selection_sim", "event_selection_data"):
        kw.pop(k, None)
    kw.update(num_sim=None, num_data=None, num=None, holdout="only")
    kw.update(override)
    return kw


def load_heldout_sim(run_dir, selection, weight_level):
    """held-out sim events of the run's setup (the data population is a dummy: the first sim file)"""
    kw = reader_kwargs(run_dir)
    first = sorted(glob.glob(os.path.join(kw["path_sim"], "*_reco_*.parquet")))[0]
    kw.update(path_data=first, event_selection=selection, weight_level=weight_level, truth_flavour=True)
    raw = WWbbData.read(**kw)
    sim = raw.labels.numpy() == 0
    return raw, sim


def runs_of(prefix, setup, key):
    return sorted(os.path.normpath(r) for r in glob.glob(f"runs/{prefix}_{setup}_{key}_unf_rep*/*/")
                  if os.path.exists(os.path.join(r, "model.pt")) or glob.glob(os.path.join(r, "*.pt")))


def acceptance_closure(prefix, setup, device, cache):
    """sum over held-out sim reco events (matched + fakes) of w * delta vs sum over the matched ones"""
    runs = sorted(os.path.normpath(r) for r in glob.glob(f"runs/{prefix}_{setup}_acc_cls_rep*/*/"))
    if not runs:
        return None
    raw, sim = load_heldout_sim(runs[0], "reco", "reco")
    flags, w = raw.event_flags.numpy()[sim], event_weights(raw)[sim]
    events = event_fingerprint(raw)
    lw = np.mean([cache.get(f"acc:{r}", events, lambda r=r: predict(r, raw, device)[sim]) for r in runs], axis=0)
    delta = 1.0 / (1.0 + np.exp(-lw))
    matched = (flags & 4) > 0
    return dict(runs=runs, reco_yield=float(w.sum()), matched_yield=float(w[matched].sum()),
                delta_weighted_yield=float((w * delta).sum()),
                closure=float((w * delta).sum() / w[matched].sum()),
                delta_mean_matched=float(np.average(delta[matched], weights=w[matched])),
                delta_mean_fakes=float(np.average(delta[~matched], weights=w[~matched])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tight_region/study/results")
    ap.add_argument("--prefix", default="tight", help="run-name prefix (tightsmoke for the pipeline check)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--subtraction", choices=("template", "2c"), default="template",
                    help="W+jets subtraction of s1/s3a: negated template (runs s1, s3a) or two classifiers (s1c, s3ac)")
    args = ap.parse_args()
    if args.subtraction == "2c":
        STUDIES.update({k: (lab, STUDIES[k][1]) for k, lab in LABELS_2C.items()})
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    cache = PredictionCache(os.path.join(args.out, "predictions_cache.npz"))
    observables = [o for o in lowlevel_observables("truth") if o.name not in SKIP]

    # ---- per setup: held-out fiducial sim (matched + misses) and the unfolding weights of every run
    res, summary = {}, dict(studies={}, acceptance={})
    for setup in SETUPS:
        found = {k: runs_of(args.prefix, setup, RUN_KEYS[args.subtraction][k]) for k in STUDIES}
        if not any(found.values()):
            continue
        any_run = next(r for rs in found.values() for r in rs)
        raw, sim = load_heldout_sim(any_run, "fid_truth", "truth")
        flags, w = raw.event_flags.numpy()[sim], event_weights(raw)[sim]
        matched = (flags & 1) > 0
        events = event_fingerprint(raw)
        n_feat = N_TOK_FLAGS + 4  # truth flavour one-hot
        model_in = WWbbData(x=raw.x, z=raw.z[..., :n_feat], mask_x=raw.mask_x, mask_z=raw.mask_z,
                            batch_size=[len(raw)])
        z = raw.z[sim]
        res[setup] = dict(z=z, w=w, matched=matched, studies={})
        print(f"\n== {setup}: held-out fiducial sim {sim.sum()} events (matched {matched.sum()}), "
              f"prior yield matched {w[matched].sum():.0f}, fiducial {w.sum():.0f}")
        for key, runs in found.items():
            if not runs:
                continue
            for r in runs:
                cfg_r = OmegaConf.load(os.path.join(r, ".hydra/config.yaml")).dataset.reader
                assert cfg_r.path_sim.rstrip("/").endswith(f"{setup}/signal"), f"{r}: sim of another setup"
            lws = [cache.get(r, events, lambda r=r: predict_unfolder(r, model_in, sim, args.device)) for r in runs]
            sel = np.ones(len(w), bool) if key.startswith("s3") else matched
            y_tot = np.array([(w * np.exp(l))[sel].sum() for l in lws])
            prior = float(w[sel].sum())
            d = dict(runs=runs, prior_yield=prior, unfolded_yield=float(y_tot.mean()),
                     unfolded_yield_spread=float(y_tot.std(ddof=1)) if len(lws) > 1 else 0.0,
                     unfolded_over_prior=float(y_tot.mean() / prior))
            if key.startswith("s3"):
                d["efficiency_prior"] = float(w[matched].sum() / w.sum())
                d["efficiency_unfolded"] = float(np.mean([(w * np.exp(l))[matched].sum() / (w * np.exp(l)).sum()
                                                         for l in lws]))
            res[setup]["studies"][key] = dict(lws=lws, sel=sel)
            summary["studies"][f"{setup}/{key}"] = d
            print(f"   {key} ({len(runs)} run(s)): unfolded yield {d['unfolded_yield']:.0f} "
                  f"+- {d['unfolded_yield_spread']:.0f} (spread), prior {prior:.0f}, ratio {d['unfolded_over_prior']:.4f}"
                  + (f", efficiency prior {d['efficiency_prior']:.4f} unfolded {d['efficiency_unfolded']:.4f}"
                     if key.startswith("s3") else ""))
        acc = acceptance_closure(args.prefix, setup, args.device, cache)
        if acc:
            summary["acceptance"][setup] = acc
            print(f"   acceptance closure on held-out sim: sum w*delta / sum w(matched) = {acc['closure']:.4f}; "
                  f"delta on matched {acc['delta_mean_matched']:.3f}, on fakes {acc['delta_mean_fakes']:.3f}")

    def curve(setup, key, bins_vals, bins):
        r, s = res[setup], res[setup]["studies"][key]
        v = bins_vals[setup][s["sel"]]
        y, var = combine_repeats([weighted_hist(v, (r["w"] * np.exp(l))[s["sel"]], bins) for l in s["lws"]])
        yp, varp = weighted_hist(v, r["w"][s["sel"]], bins)
        return y, var, yp, varp

    chi2, export = {}, {}
    pdf_model = PdfPages(os.path.join(args.out, "model.pdf"))
    pdf_studies = PdfPages(os.path.join(args.out, "studies.pdf"))
    for obs in observables:
        vals = {s: obs.compute(res[s]["z"]).numpy() for s in res}
        allv = np.concatenate(list(vals.values()))
        bins = plot_bins(obs, allv, allv, args.num_bins)
        centers = np.sqrt(bins[1:] * bins[:-1]) if obs.log_bins else 0.5 * (bins[1:] + bins[:-1])
        chi2[obs.name] = {}
        # export for the binned comparison (tight_region/study/binned): bins and AUSSIE curves of every setup/study
        export[f"{obs.name}/bins"] = bins
        for setup in res:
            for key in res[setup]["studies"]:
                y, var, yp, varp = curve(setup, key, vals, bins)
                for name, a in (("y", y), ("var", var), ("prior", yp), ("prior_var", varp)):
                    export[f"{obs.name}/{setup}/{key}/{name}"] = a

        # -- Pythia vs Herwig, one page per study
        for key, (slabel, _) in STUDIES.items():
            setups = [s for s in res if key in res[s]["studies"]]
            if not setups:
                continue
            fig, ax, rax = pa._make_main_ratio_axes(np.array([7, 6.0]), n_ratios=1)
            rax.axhline(1.0, color="gray", lw=1)
            curves = {s: curve(s, key, vals, bins) for s in setups}
            ref = curves[setups[0]]
            for s in setups:
                y, var, yp, varp = curves[s]
                label, c = SETUPS[s]
                ax.step(bins, pa._dup_last(y), where="post", color=c, lw=1.6, label=f"data unfolded, {label}")
                ax.fill_between(bins, pa._dup_last(y - np.sqrt(var)), pa._dup_last(y + np.sqrt(var)), step="post",
                                color=c, alpha=0.25, lw=0)
                ax.step(bins, pa._dup_last(yp), where="post", color=c, lw=1.0, ls=":", label=f"prior ({s} MC)")
                with np.errstate(divide="ignore", invalid="ignore"):
                    rax.step(bins, pa._dup_last(y / ref[0]), where="post", color=c, lw=1.6)
                    rax.fill_between(bins, pa._dup_last((y - np.sqrt(var)) / ref[0]),
                                     pa._dup_last((y + np.sqrt(var)) / ref[0]), step="post", color=c, alpha=0.25, lw=0)
                    rax.step(bins, pa._dup_last(yp / ref[0]), where="post", color=c, lw=1.0, ls=":")
            if len(setups) == 2:
                (y1, v1, _, _), (y2, v2, _, _) = curves["pythia"], curves["herwig"]
                c2 = chi2_per_bin(y2, v2, y1, v1)
                chi2[obs.name][f"{key}:herwig_vs_pythia"] = c2
                ax.plot([], [], " ", label=rf"Herwig vs Pythia: $\chi^2_{{abs}}/N$ = {c2:.2f} (MC stat. + repeats)")
            ax.set_title(slabel, fontsize=10)
            ax.set_ylabel("events / bin")
            if obs.logy:
                ax.set_yscale("log")
            if obs.log_bins:
                ax.set_xscale("log"); rax.set_xscale("log")
            rax.set_ylabel("ratio to Pythia")
            rax.set_ylim(0.8, 1.2)
            rax.set_xlabel(obs.label)
            rax.set_xlim(bins[0], bins[-1])
            ax.legend(fontsize=7, frameon=False)
            pdf_model.savefig(fig)
            fig.savefig(os.path.join(args.out, "png", f"model_{key}_{obs.name}.png"), dpi=110)
            plt.close(fig)

        # -- studies of one setup, ratio to study 1
        for setup in res:
            keys = [k for k in STUDIES if k in res[setup]["studies"]]
            if not keys:
                continue
            fig, ax, rax = pa._make_main_ratio_axes(np.array([7, 6.0]), n_ratios=1)
            rax.axhline(1.0, color="gray", lw=1)
            curves = {k: curve(setup, k, vals, bins) for k in keys}
            ref = curves[keys[0]][0]
            for k in keys:
                y, var, yp, _ = curves[k]
                c, ls = STUDY_COLORS[k], STUDIES[k][1]
                ax.step(bins, pa._dup_last(y), where="post", color=c, lw=1.5, ls=ls, label=STUDIES[k][0])
                with np.errstate(divide="ignore", invalid="ignore"):
                    rax.step(bins, pa._dup_last(y / ref), where="post", color=c, lw=1.5, ls=ls)
            for k, lab in (("s1", "prior, matched"), ("s3a", "prior, fiducial (matched + misses)")):
                if k in curves:
                    ax.step(bins, pa._dup_last(curves[k][2]), where="post", color="gray", lw=1.0,
                            ls=":" if k == "s1" else "-.", label=lab)
            for a, b in (("s2", "s1"), ("s3b", "s3a"), ("s3a", "s1")):
                if a in curves and b in curves:
                    chi2[obs.name][f"{setup}:{a}_vs_{b}"] = chi2_per_bin(curves[a][0], curves[a][1],
                                                                         curves[b][0], curves[b][1])
            ax.set_title(f"data unfolded, {SETUPS[setup][0]}", fontsize=10)
            ax.set_ylabel("events / bin")
            if obs.logy:
                ax.set_yscale("log")
            if obs.log_bins:
                ax.set_xscale("log"); rax.set_xscale("log")
            rax.set_ylabel(f"ratio to {keys[0]}")
            rax.set_ylim(0.6, 1.6)
            rax.set_xlabel(obs.label)
            rax.set_xlim(bins[0], bins[-1])
            ax.legend(fontsize=7, frameon=False)
            pdf_studies.savefig(fig)
            fig.savefig(os.path.join(args.out, "png", f"studies_{setup}_{obs.name}.png"), dpi=110)
            plt.close(fig)
    pdf_model.close()
    pdf_studies.close()
    summary["chi2"] = chi2
    # keys "<observable>/bins" and "<observable>/<setup>/<study>/{y,var,prior,prior_var}" (absolute yields,
    # var = MC stat. + repeat spread; prior = the setup's MC truth of the study's population)
    np.savez(os.path.join(args.out, "aussie_hists.npz"), **export)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    write_markdown(summary, os.path.join(args.out, "summary.md"))
    print(f"\nWrote {args.out}/model.pdf, studies.pdf, summary.json, summary.md")


def write_markdown(summary, path):
    lines = ["# Tight-region data unfolding: summary (auto-generated by evaluate_tight.py)", "",
             "## Unfolded yields (particle level, 25.77 fb^-1)", "",
             "| setup / study | unfolded | spread (repeats) | prior | unfolded / prior | efficiency prior / unfolded |",
             "|---|---|---|---|---|---|"]
    for k, d in summary["studies"].items():
        eff = (f"{d['efficiency_prior']:.4f} / {d['efficiency_unfolded']:.4f}" if "efficiency_prior" in d else "-")
        lines.append(f"| {k} | {d['unfolded_yield']:.0f} | {d['unfolded_yield_spread']:.0f} | {d['prior_yield']:.0f} | "
                     f"{d['unfolded_over_prior']:.4f} | {eff} |")
    if summary["acceptance"]:
        lines += ["", "## Acceptance classifier on held-out sim (closure)", "",
                  "| setup | sum w delta / sum w (matched) | delta on matched | delta on fakes |", "|---|---|---|---|"]
        for s, a in summary["acceptance"].items():
            lines.append(f"| {s} | {a['closure']:.4f} | {a['delta_mean_matched']:.3f} | {a['delta_mean_fakes']:.3f} |")
    keys = sorted({k for v in summary["chi2"].values() for k in v})
    lines += ["", "## chi2/N on absolute yields (MC stat. + repeat spread; data stat. not included)", "",
              "| observable | " + " | ".join(keys) + " |", "|---" * (len(keys) + 1) + "|"]
    for obs, row in summary["chi2"].items():
        lines.append(f"| {obs} | " + " | ".join(f"{row.get(k, float('nan')):.2f}" for k in keys) + " |")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
