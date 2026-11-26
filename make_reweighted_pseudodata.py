"""
Reweighted-Pythia pseudo-data (cf. arXiv:2509.02708, Sec. 4): Pythia events
whose particle-level distribution is reweighted to Herwig, keeping the Pythia
detector response. Unfolding them with Pythia separates prior dependence
from a non-universal (generator dependent) detector response in the Herwig
non-closure.

The weights come from particle-level classifiers Herwig vs Pythia (trained
with dataset.reader.swap_levels=true, on the odd Pythia files rwp_sim) and are
applied to the independent even files (rwp_data_nominal):
    weight_total_NOSYS -> weight_total_NOSYS * exp(<lw>), averaged over classifiers
(events the reader drops, i.e. without a valid particle-level muon, keep lw = 0).

Also reports how well the reweighted Pythia particle level reproduces Herwig.

Usage:
    python make_reweighted_pseudodata.py --runs "runs/rwp_truthcls_rep*/*/" \
        --src data/rwp_data_nominal --out data/rwp_data
"""

import argparse
import glob
import os

import awkward as ak
import numpy as np
from omegaconf import OmegaConf

from evaluate_heldout import BinnedObservable, predict
from flavour_observables import flavour_observables
from src.datasets.wwbb import WWbbData, WWbbProcess
from src.utils.weights import event_weights


def load(reader_cfg, path, **extra):
    kw = OmegaConf.to_container(reader_cfg, resolve=True)
    kw.pop("_target_")
    kw.update(path_sim=path, num_sim=None, num_data=None, num=None, holdout=None, keep_dsid=True,
              keep_event_number=True, **extra)
    return WWbbData.read(**kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/rwp_truthcls_rep*/*/")
    ap.add_argument("--src", default="data/rwp_data_nominal")
    ap.add_argument("--herwig", default="data/pseudodata_trk")
    ap.add_argument("--out", default="data/rwp_data")
    ap.add_argument("--device", default="cuda:6")
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in glob.glob(args.runs))
    assert runs, "no reweighting classifiers"
    cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml")).dataset.reader
    # sim = Pythia even files (all events, swapped: x = particle level), data = Herwig (for the check)
    raw = load(cfg, args.src, path_data=args.herwig)
    sim = raw.labels.numpy() == 0
    lw = np.mean([predict(r, raw, args.device)[sim] for r in runs], axis=0)
    print(f"{len(runs)} classifiers; log-weights: mean {lw.mean():.3f}, std {lw.std():.3f}, "
          f"range [{lw.min():.2f}, {lw.max():.2f}]")

    # ---- quality of the reweighting at particle level (x = particle level here)
    w = event_weights(raw)  # signed
    w_p, w_h = w[sim], w[~sim]
    print(f"\n{'particle-level observable':26s}{'chi2/N Pythia':>15s}{'reweighted':>12s}")
    for obs in list(WWbbProcess().observables_z) + list(flavour_observables("truth", 4)):
        b = BinnedObservable(obs, obs.compute(raw.x[~sim]).numpy(), obs.compute(raw.x[sim]).numpy(), 15)
        print(f"{obs.name:26s}{b.chi2(w_h, w_p):15.2f}{b.chi2(w_h, w_p * np.exp(lw)):12.2f}")

    # ---- write the reweighted copy of the source files
    key = {(int(d), int(e)): l for d, e, l in zip(raw.dsid.numpy()[sim], raw.event_number.numpy()[sim], lw)}
    os.makedirs(args.out, exist_ok=True)
    n_found = n_all = 0
    for f in sorted(glob.glob(os.path.join(args.src, "*.parquet"))):
        a = ak.from_parquet(f)
        ids = zip(ak.to_numpy(a["dsid"]).astype(int), ak.to_numpy(a["eventNumber"]).astype(int))
        l = np.array([key.get(i, np.nan) for i in ids])
        found = np.isfinite(l)
        l = np.where(found, l, 0.0)
        n_found += found.sum(); n_all += len(l)
        a = ak.with_field(a, (ak.to_numpy(a["weight_total_NOSYS"]) * np.exp(l)).astype(np.float32), "weight_total_NOSYS")
        a = ak.with_field(a, (ak.to_numpy(a["weight_total_squared_NOSYS"]) * np.exp(2 * l)).astype(np.float32),
                          "weight_total_squared_NOSYS")
        a = ak.with_field(a, l.astype(np.float32), "rw_truth_logweight")
        ak.to_parquet(a, os.path.join(args.out, os.path.basename(f)), compression="zstd")
        print(f"  {os.path.basename(f)}: {found.mean():.4f} of {len(l)} events reweighted")
    print(f"\nWrote {args.out}: {n_found}/{n_all} events reweighted (the rest have no valid particle-level muon)")


if __name__ == "__main__":
    main()
