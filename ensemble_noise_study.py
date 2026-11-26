"""
How much does classifier ensembling reduce the training-induced spread of
AUSSIE results? Compares the run-to-run spread of SINGLE trainings with
the spread of independent ENSEMBLES, on the eventNumber held-out set:

  step 1: weights exp(lw_x) of single classifiers vs disjoint
          EnsembleClassifier runs (make_ensemble.py)
  step 2: unfolders trained on single classifiers vs unfolders trained
          on the ensembles

Per group, at reco and truth level:
  - per-bin std across members of the normalized histograms, divided by
    the statistical error (sqrt(sum w^2)) -> median over bins/observables
  - std across members of the kinematic-mean chi2/N and of n_jets chi2/N
For independent members the spread of a K-ensemble should be ~1/sqrt(K)
of the single-run spread. With only a few ensembles the std itself is
uncertain (relative error ~ 1/sqrt(2(n-1))), which is printed as well.

Usage: see DEFAULT_COMPARISONS, or
    python ensemble_noise_study.py --out runs/heldout_eval/ensemble_noise
"""

import argparse
import glob
import json
import os

import numpy as np
from omegaconf import OmegaConf

from evaluate_heldout import BinnedObservable, load_heldout, predict
from evaluate_unfolding_heldout import predict_unfolder
from src.datasets.wwbb import WWbbProcess
from src.utils.weights import mean_logweight
from src.utils.weights import event_weights

DEFAULT_COMPARISONS = [
    # (title, kind, singles glob, ensembles glob, ensemble size)
    ("step 1: SALT classifier", "cls",
     "runs/rep_salt_rep*/*/", "runs/ens_salt_e[0-9]", 5),
    ("step 2: SALT AUSSIE", "unf",
     "runs/unfrep_salt_cls*_rep1/*/", "runs/unfens_salt_e[0-9]/*/", 5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/heldout_eval/ensemble_noise")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    args = ap.parse_args()

    comparisons = [(t, k, sorted(glob.glob(s)), sorted(glob.glob(e)), K)
                   for t, k, s, e, K in DEFAULT_COMPARISONS]
    comparisons = [c for c in comparisons if len(c[2]) > 1 and len(c[3]) > 1]
    for t, k, s, e, K in comparisons:
        print(f"{t}: {len(s)} singles, {len(e)} ensembles of {K}")

    os.makedirs(args.out, exist_ok=True)
    cache_path = os.path.join(args.out, "predictions_cache.npz")
    cache = dict(np.load(cache_path)) if os.path.exists(cache_path) else {}

    first = comparisons[0][2][0]
    raw = load_heldout(OmegaConf.load(os.path.join(first, ".hydra/config.yaml")).dataset.reader)
    labels = raw.labels.numpy().astype(int)
    w = event_weights(raw)  # signed
    sim, dat = labels == 0, labels == 1
    w_sim, w_dat = w[sim], w[dat]

    def weights(run, kind):
        key = os.path.normpath(run)
        if key not in cache:
            print(f"  predicting {key}")
            lw = predict(run, raw, args.device)[sim] if kind == "cls" else \
                predict_unfolder(run, raw, sim, args.device)
            cache[key] = mean_logweight(lw) if lw.ndim > 1 else lw
            np.savez(cache_path, **cache)
        return w_sim * np.exp(cache[key])

    process = WWbbProcess()
    levels = {
        "reco": (process.observables_x, raw.x),
        "truth": (process.observables_z, raw.z),
    }
    binned = {
        lvl: [BinnedObservable(o, o.compute(f[dat]).numpy(), o.compute(f[sim]).numpy(), args.num_bins)
              for o in obs]
        for lvl, (obs, f) in levels.items()
    }
    kin = np.array([not o.discrete for o in process.observables_z])

    def group_stats(ws):
        out = {}
        for lvl, bs in binned.items():
            ratios, chi2 = [], np.array([[b.chi2(w_dat, wr) for b in bs] for wr in ws])
            for b in bs:
                hs = [b._hist(b.idx_sim, wr) for wr in ws]
                norm = np.array([h[0] / h[0].sum() for h in hs])
                stat = np.mean([np.sqrt(h[1]) / h[0].sum() for h in hs], 0)
                ok = stat > 0
                ratios.append(np.median(norm.std(0, ddof=1)[ok] / stat[ok]))
            out[lvl] = {
                "bin_spread_over_stat": float(np.median(ratios)),
                "bin_spread_over_stat_per_obs": [float(r) for r in ratios],
                "chi2_kin_mean": float(np.nanmean(chi2[:, kin], 1).mean()),
                "chi2_kin_std": float(np.nanmean(chi2[:, kin], 1).std(ddof=1)),
                "chi2_njets_mean": float(chi2[:, ~kin].mean()),
                "chi2_njets_std": float(chi2[:, ~kin].std(ddof=1)),
            }
        return out

    results = {}
    for title, kind, singles, ensembles, K in comparisons:
        print(f"\n== {title}")
        s = group_stats([weights(r, kind) for r in singles])
        e = group_stats([weights(r, kind) for r in ensembles])
        results[title] = {"singles": s, "ensembles": e, "n_singles": len(singles),
                          "n_ensembles": len(ensembles), "K": K}
        rel_err = lambda n: 1 / np.sqrt(2 * (n - 1))  # relative uncertainty of a std estimate
        print(f"{'':26s} {'singles (n=%d)' % len(singles):>18s} {'ensembles of %d (n=%d)' % (K, len(ensembles)):>24s}"
              f" {'ratio':>8s}  (expected 1/sqrt({K}) = {1 / np.sqrt(K):.2f})")
        for lvl in binned:
            for key, lab in (("bin_spread_over_stat", "per-bin spread / stat"),
                             ("chi2_kin_std", "std chi2/N kinematic"),
                             ("chi2_njets_std", "std chi2/N n_jets")):
                a, b = s[lvl][key], e[lvl][key]
                print(f"{lvl + ': ' + lab:26s} {a:18.3f} {b:24.3f} {b / a:8.2f}"
                      f"  ± {b / a * np.hypot(rel_err(len(singles)), rel_err(len(ensembles))):.2f}")
            print(f"{lvl + ': mean chi2/N kin, n_jets':26s} "
                  f"{s[lvl]['chi2_kin_mean']:8.3f} {s[lvl]['chi2_njets_mean']:8.2f} "
                  f"{e[lvl]['chi2_kin_mean']:14.3f} {e[lvl]['chi2_njets_mean']:8.2f}")

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nWrote {args.out}/summary.json")


if __name__ == "__main__":
    main()
