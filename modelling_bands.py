"""
Uncertainty bands for the unfolded particle-level distributions, from existing runs (no retraining):

  stat      sqrt(sum w^2 nu^2) of the unfolded sim (held-out events)
  method    closure test with identical response (Pythia half 1 -> Pythia half 2 x R_phi, run cl_rphi):
            per observable sigma = |f - 1| * |unfolded - prior| (f: closure fraction, closure_metrics.py)
  response  same pseudo-data (Pythia half 2 x R_phi) unfolded with Pythia (cl_rphi) and with Herwig
            (cl_hwrphi) as simulation: delta = U_Herwig / U_Pythia - 1 per bin, applied as a relative
            uncertainty to the nominal result: sigma = |delta| * unfolded

The nominal result (Pythia sim, Herwig pseudo-data) is compared with the Herwig particle-level truth:
chi2/N on absolute yields with stat. only and with stat. + method + response, per observable
(pTs, eta, MET; no multiplicities, no b2_pT).

Outputs: <out>/bands.pdf (one page per observable), bands.npz (per observable: edges, truth, prior,
unfolded, sigma_stat/method/response, delta and its stat. error), bands.txt / bands.json (chi2 table).

Usage:
    python modelling_bands.py --out runs/heldout_eval/modelling_bands/tt40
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

from evaluate_heldout import MAX_JETS_EVAL, HeldoutCache, event_weights
from flavour_observables import lowlevel_observables
from plot_repeat_summary import plot_bins
from src.utils.metrics import chi2_per_bin
from src.utils.prediction_cache import PredictionCache, event_fingerprint

SKIP = ("n_", "b2_pt")


def setup(run_glob, cache_path):
    """held-out sim/data particle level, weights and log nu of a run, as in plot_repeat_summary"""
    run = sorted(glob.glob(run_glob))[-1]
    cfg = OmegaConf.load(os.path.join(run, ".hydra/config.yaml"))
    raw = HeldoutCache(cfg.dataset.reader)("pt", "pcbt", True)
    lab, w = raw.labels.numpy(), event_weights(raw)
    sim, dat = lab == 0, lab == 1
    lnu = PredictionCache(cache_path).lookup(os.path.normpath(run), event_fingerprint(raw))
    assert len(lnu) == sim.sum(), (run, len(lnu), sim.sum())
    return dict(run=run, z_sim=raw.z[np.flatnonzero(sim)], z_dat=raw.z[np.flatnonzero(dat)],
                w_sim=w[sim], w_dat=w[dat], nu=np.exp(lnu))


def h(v, w, bins):
    ok = np.isfinite(v)
    y, _ = np.histogram(v[ok], bins=bins, weights=w[ok])
    y2, _ = np.histogram(v[ok], bins=bins, weights=w[ok] ** 2)
    return y, np.sqrt(y2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nominal", default="runs/tt40_notracks_unf/*/")
    ap.add_argument("--nominal_cache", default="runs/heldout_eval/summary_oct26/tt40/predictions_cache.npz")
    ap.add_argument("--rphi", default="runs/cl_rphi_unf/*/")
    ap.add_argument("--rphi_cache", default="runs/heldout_eval/closure/rphi/predictions_cache.npz")
    ap.add_argument("--rphi_metrics", default="runs/heldout_eval/closure/rphi/closure_metrics.json")
    ap.add_argument("--rphi_label", default="AUSSIE")
    ap.add_argument("--hw", default="runs/cl_hwrphi_unf/*/")
    ap.add_argument("--hw_cache", default="runs/heldout_eval/closure/hwrphi/predictions_cache.npz")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--out", default="runs/heldout_eval/modelling_bands/tt40")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    nom = setup(args.nominal, args.nominal_cache)
    rp = setup(args.rphi, args.rphi_cache)
    hw = setup(args.hw, args.hw_cache)
    f_method = json.load(open(args.rphi_metrics))[args.rphi_label]["f"]

    observables = [o for o in lowlevel_observables("truth") if not o.name.startswith(SKIP)]
    store, rows = {}, []
    with PdfPages(os.path.join(args.out, "bands.pdf")) as pdf:
        for o in observables:
            v = {k: (o.compute(d["z_sim"]).numpy(), o.compute(d["z_dat"]).numpy()) for k, d in
                 (("nom", nom), ("rp", rp), ("hw", hw))}
            bins = plot_bins(o, v["nom"][1], v["nom"][0], args.num_bins)
            # nominal: truth (Herwig), prior (Pythia), unfolded (Pythia x nu)
            T, eT = h(v["nom"][1], nom["w_dat"], bins)
            P, eP = h(v["nom"][0], nom["w_sim"], bins)
            U, eU = h(v["nom"][0], nom["w_sim"] * nom["nu"], bins)
            # response: same pseudo-data unfolded with Pythia and with Herwig as simulation
            Up, eUp = h(v["rp"][0], rp["w_sim"] * rp["nu"], bins)
            Uh, eUh = h(v["hw"][0], hw["w_sim"] * hw["nu"], bins)
            Tr, _ = h(v["rp"][1], rp["w_dat"], bins)
            with np.errstate(divide="ignore", invalid="ignore"):
                delta = np.where(Up > 0, Uh / Up - 1, 0.0)
                e_delta = np.where(Up > 0, (Uh / Up) * np.sqrt((eUh / Uh) ** 2 + (eUp / Up) ** 2), 0.0)
            s_resp = np.abs(delta) * U
            s_meth = abs(f_method[o.name] - 1) * np.abs(U - P)
            s_stat = eU
            ok = T > 0  # filled truth bins, as in chi2_per_bin
            pull = lambda s: chi2_per_bin(U, s ** 2, T, eT ** 2)
            c_stat = pull(s_stat)
            c_meth = pull(np.sqrt(s_stat ** 2 + s_meth ** 2))
            c_all = pull(np.sqrt(s_stat ** 2 + s_meth ** 2 + s_resp ** 2))
            c_prior = chi2_per_bin(P, eP ** 2, T, eT ** 2)
            # same check on the R_phi pseudo-data: does |U_Herwig - U_Pythia| cover the Herwig-sim non-closure?
            rows.append(dict(obs=o.name, chi2_prior=c_prior, chi2_stat=c_stat, chi2_stat_method=c_meth,
                             chi2_total=c_all, f=f_method[o.name],
                             resp_rel_mean=float(np.average(np.abs(delta)[ok], weights=T[ok])),
                             nonclosure_rel_mean=float(np.average(np.abs(U / T - 1)[ok], weights=T[ok]))))
            store[o.name] = dict(edges=bins, truth=T, truth_err=eT, prior=P, unfolded=U, sigma_stat=s_stat,
                                 sigma_method=s_meth, sigma_response=s_resp, delta_response=delta,
                                 delta_response_err=e_delta, rphi_truth=Tr, rphi_unf_pythia=Up, rphi_unf_herwig=Uh)

            # plot: distribution + ratio to truth, stacked bands
            fig, (ax, rx) = plt.subplots(2, 1, figsize=(6.4, 6.4), sharex=True, gridspec_kw=dict(height_ratios=(2.2, 1), hspace=0.05))
            c = 0.5 * (bins[1:] + bins[:-1])
            s1 = s_stat
            s2 = np.sqrt(s_stat ** 2 + s_meth ** 2)
            s3 = np.sqrt(s_stat ** 2 + s_meth ** 2 + s_resp ** 2)
            for a, ref in ((ax, 1.0), (rx, np.where(T > 0, T, np.nan))):
                for s, col, lab in ((s3, "#f2c14e", "+ response modelling"), (s2, "#9ecae1", "+ method"), (s1, "#4a7fb5", "stat.")):
                    a.stairs((U + s) / ref, bins, baseline=(U - s) / ref, fill=True, color=col, alpha=0.9, label=lab if a is ax else None)
                a.stairs(U / ref, bins, color="#1f3f73", lw=1.5, label=f"Pythia x nu (AUSSIE)" if a is ax else None)
                a.stairs(P / ref, bins, color="0.45", lw=1.2, ls="--", label="Pythia (prior)" if a is ax else None)
                a.errorbar(c, T / ref, yerr=eT / ref, fmt="o", ms=3.5, color="k", label="Herwig (truth)" if a is ax else None)
            rx.axhline(1, color="k", lw=0.6)
            rx.set_ylim(0.8, 1.2)
            rx.set_ylabel("ratio to truth")
            rx.set_xlabel(o.label)
            ax.set_ylabel("events")
            if getattr(o, "log_bins", False):
                ax.set_xscale("log")
            if getattr(o, "logy", False):
                ax.set_yscale("log")
            ax.set_title(rf"$\chi^2/N$: prior {c_prior:.1f}, stat {c_stat:.1f}, +method {c_meth:.1f}, +response {c_all:.1f}", fontsize=9)
            ax.legend(fontsize=8, frameon=False)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    np.savez(os.path.join(args.out, "bands.npz"), **{f"{k}/{q}": a for k, d in store.items() for q, a in d.items()})
    hdr = f"{'observable':16s} {'prior':>7s} {'stat':>7s} {'+meth':>7s} {'+resp':>7s} {'f':>6s} {'|resp|':>7s} {'|U/T-1|':>8s}"
    lines = ["chi2/N vs Herwig truth (absolute yields); |resp| and |U/T-1|: truth-weighted mean relative size", hdr]
    for r in rows:
        lines.append(f"{r['obs']:16s} {r['chi2_prior']:7.1f} {r['chi2_stat']:7.1f} {r['chi2_stat_method']:7.1f} {r['chi2_total']:7.2f} "
                     f"{r['f']:6.2f} {100 * r['resp_rel_mean']:6.2f}% {100 * r['nonclosure_rel_mean']:7.2f}%")
    m = lambda k: np.mean([r[k] for r in rows])
    lines.append(f"{'mean':16s} {m('chi2_prior'):7.1f} {m('chi2_stat'):7.1f} {m('chi2_stat_method'):7.1f} {m('chi2_total'):7.2f} "
                 f"{'':6s} {100 * m('resp_rel_mean'):6.2f}% {100 * m('nonclosure_rel_mean'):7.2f}%")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(args.out, "bands.txt"), "w").write(txt + "\n")
    json.dump(rows, open(os.path.join(args.out, "bands.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
