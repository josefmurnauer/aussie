"""
Closure tests with a KNOWN particle-level truth (pseudo-data = Pythia x r(z), reader options
data_flatten_table / data_logw_table): compare the unfolded weight nu(z) with the exact r(z) on the
SAME held-out sim events -- no statistical fluctuation of the pseudo-data enters.

Per run:
  b           slope of log nu on log r: fraction of the per-event variation of r recovered (< 1 also
              for a correct but less informed nu = E[r | reco information])
  cal         calibration slope of log r on log nu: 1 for nu = E[r | ...]; < 1: nu spreads too far
              (per-event over-correction), > 1: too little
  corr        weighted correlation of log nu and log r
  rms         rms(log nu - log r), next to rms(log r - mean) (size of the correction to find)
Per particle-level observable (pTs, eta, MET; no multiplicities, no b2_pT):
  f           closure fraction sum (U-P)(T-P)/s^2 / sum (T-P)^2/s^2 with U = sum w nu, T = sum w r,
              P = sum w per bin, s^2 = sum w^2 r^2 (1: exact, > 1 over-, < 1 under-correction)
  chi2_same   sum (U-T)^2 / sum w^2 (nu - r)^2 / N  (same events: only the unfolding error counts)

log nu is taken from the predictions cache of plot_repeat_summary.py (same held-out set).

Usage:
    python closure_metrics.py --cache runs/heldout_eval/closure/rphi/predictions_cache.npz \
        --truth table:data/closure/rphi_reg_tt40.npz --run "AUSSIE=runs/cl_rphi_unf/*/" --out ...txt
"""

import argparse
import glob
import json
import os

import numpy as np
from omegaconf import OmegaConf

from evaluate_heldout import MAX_JETS_EVAL, BinnedObservable, event_weights
from flavour_observables import lowlevel_observables
from src.datasets.wwbb import WWbbData, flatten_logweights, lookup_logw_table
from src.utils.metrics import chi2_per_bin
from src.utils.prediction_cache import PredictionCache, event_fingerprint

SKIP = ("n_", "b2_pt")


def wmean(a, w):
    return (w * a).sum() / w.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--truth", required=True, help="flatten:<npz>, table:<npz> or none (r = 1) -- the pseudo-data r(z)")
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=GLOB")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    runs = [(l, sorted(r for p in g.split() for r in glob.glob(p))) for l, g in (s.split("=", 1) for s in args.run)]
    cfg = OmegaConf.load(os.path.join(runs[0][1][0], ".hydra/config.yaml"))
    kw = OmegaConf.to_container(cfg.dataset.reader, resolve=True)
    for k in ("_target_", "flatten_table", "max_jets_truth"):
        kw.pop(k, None)
    # identical to plot_repeat_summary's low-level held-out set (load_heldout(.., "pt", "pcbt", True))
    kw.update(max_jets=MAX_JETS_EVAL, holdout="only", num_sim=None, num_data=None, num=None, jet_order="pt",
              reco_btag="pcbt", truth_flavour=True, tracks=0, tracks_dr_jet=0.0, tracks_pt_min=0.0,
              tracks_dz0sintheta_max=0.0, keep_truth_key=True)
    raw = WWbbData.read(**kw)
    sim = raw.labels.numpy() == 0
    w = event_weights(raw)[sim]
    zs = raw.z[np.flatnonzero(sim)]
    kind, path = (args.truth.split(":", 1) + [""])[:2]
    log_r = (flatten_logweights(zs, path) if kind == "flatten" else
             lookup_logw_table(raw.truth_key.numpy()[sim], path) if kind == "table" else np.zeros(sim.sum()))
    cache = PredictionCache(args.cache)
    events = event_fingerprint(raw)
    observables = [o for o in lowlevel_observables("truth") if not o.name.startswith(SKIP)]
    vals = {o.name: o.compute(zs).numpy() for o in observables}

    res, lines = {}, []
    hdr = f"{'':28s} {'b':>6s} {'cal':>6s} {'corr':>6s} {'rms':>6s}  " + " ".join(f"{o.name.replace('_truth', ''):>9s}" for o in observables)
    lines += [f"truth: {args.truth}; rms(log r) = {np.sqrt(wmean((log_r - wmean(log_r, w)) ** 2, w)):.3f}",
              "rows: closure fraction f per observable (1 exact, >1 over-correction) / chi2_same", hdr]
    for label, rl in runs:
        per = []
        for r in rl:
            lnu = cache.lookup(os.path.normpath(r), events)
            dr, dn = log_r - wmean(log_r, w), lnu - wmean(lnu, w)
            trivial = kind == "none"  # r = 1: no slope / correlation / closure fraction
            b = np.nan if trivial else wmean(dr * dn, w) / wmean(dr * dr, w)
            cal = np.nan if trivial else wmean(dr * dn, w) / wmean(dn * dn, w)
            corr = np.nan if trivial else wmean(dr * dn, w) / np.sqrt(wmean(dr * dr, w) * wmean(dn * dn, w))
            rms = np.sqrt(wmean((lnu - log_r) ** 2, w))
            nu, rr = np.exp(lnu), np.exp(log_r)
            f, c2 = {}, {}
            for o in observables:
                v = vals[o.name]
                if trivial:  # nothing to recover: only chi2_same is defined
                    pass
                bo = BinnedObservable(o, v, v, args.num_bins)
                idx = bo.idx_sim
                ok = idx >= 0
                h = lambda x: np.bincount(idx[ok], x[ok], minlength=len(bo.bins) - 1)
                U, T, P = h(w * nu), h(w * rr), h(w)
                s2 = h(w ** 2 * rr ** 2)
                d2 = h(w ** 2 * (nu - rr) ** 2)
                m = s2 > 0
                f[o.name] = np.nan if trivial else float(((U - P) * (T - P) / s2)[m].sum() / ((T - P) ** 2 / s2)[m].sum())
                c2[o.name] = chi2_per_bin(U, d2, T, np.zeros_like(d2))  # same events: correlated variance only
            per.append(dict(b=b, cal=cal, corr=corr, rms=rms, f=f, chi2_same=c2))
        mean = lambda key: np.mean([p[key] for p in per])
        fm = {o.name: np.mean([p["f"][o.name] for p in per]) for o in observables}
        cm = {o.name: np.mean([p["chi2_same"][o.name] for p in per]) for o in observables}
        res[label] = dict(n_runs=len(per), b=mean("b"), cal=mean("cal"), corr=mean("corr"), rms=mean("rms"), f=fm, chi2_same=cm,
                          f_mean=float(np.mean(list(fm.values()))), chi2_same_mean=float(np.mean(list(cm.values()))))
        lines.append(f"{label[:28]:28s} {res[label]['b']:6.3f} {res[label]['cal']:6.3f} {res[label]['corr']:6.3f} {res[label]['rms']:6.3f}  "
                     + " ".join(f"{fm[o.name]:9.3f}" for o in observables) + f"   <f> {res[label]['f_mean']:.3f}")
        lines.append(f"{'   chi2_same':28s} {'':6s} {'':6s} {'':6s} {'':6s}  "
                     + " ".join(f"{cm[o.name]:9.1f}" for o in observables) + f"   <chi2> {res[label]['chi2_same_mean']:.1f}")
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fo:
        fo.write(txt + "\n")
    with open(args.out.replace(".txt", ".json"), "w") as fo:
        json.dump(res, fo, indent=1, default=float)


if __name__ == "__main__":
    main()
