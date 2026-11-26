"""
Per-event truth log-weights log r(z) for closure tests with a KNOWN particle-level truth:
pseudo-data = Pythia x r(z) (independent half), unfolded with Pythia (other half). The ratio
r(z) comes from a particle-level classifier run (swap_levels=true, e.g. Herwig vs Pythia R_phi),
evaluated on ALL selected events of the sample (both halves, training pool and held-out set),
and is stored per event key (wwbb.truth_keys: eventNumber x truth-muon pT bits) for the reader
option dataset.reader.data_logw_table.

Usage:
    python make_closure_weights.py --cls "runs/oracle_z_40_nt_tt_reg/*/" \
        --path data/trk_sim_ttbar --out data/closure/rphi_reg_tt40.npz --clip 4
"""

import argparse
import glob
import os

import numpy as np
from omegaconf import OmegaConf

from evaluate_heldout import predict
from src.datasets.wwbb import WWbbData


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cls", required=True, help="particle-level classifier run (glob, first match)")
    ap.add_argument("--path", default="data/trk_sim_ttbar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", type=float, default=4.0, help="|log r| clip")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    run = sorted(glob.glob(args.cls))[0]
    rcfg = OmegaConf.load(os.path.join(run, ".hydra/config.yaml")).dataset.reader
    assert rcfg.get("swap_levels", False), "needs a particle-level classifier (swap_levels=true)"
    kw = OmegaConf.to_container(rcfg, resolve=True)
    kw.pop("_target_")
    # the data population is unused: 1000 events of the classifier's own data sample
    kw.update(path_sim=args.path, num_sim=None, num_data=1000, num=None, holdout=None, keep_truth_key=True)

    raw = WWbbData.read(**kw)  # all events at once (reader shards would drop up to count-1 events)
    sim = raw.labels.numpy() == 0
    logw = predict(run, raw, args.device)[sim]
    keys = raw.truth_key.numpy()[sim]
    print(f"{sim.sum()} events, log r mean {logw.mean():.3f} sd {logw.std():.3f} "
          f"range {logw.min():.2f}..{logw.max():.2f}", flush=True)
    print(f"clipped |log r| > {args.clip}: {(np.abs(logw) > args.clip).sum()} events")
    logw = np.clip(logw, -args.clip, args.clip)
    order = np.argsort(keys, kind="stable")
    keys, logw = keys[order], logw[order]
    uniq = np.r_[True, keys[1:] != keys[:-1]]
    dup = ~uniq
    if dup.any():  # duplicated events: identical inputs, identical weights
        print(f"{dup.sum()} duplicate keys, max |dlog r| {np.abs(logw[1:][dup[1:]] - logw[:-1][dup[1:]]).max():.2e}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, keys=keys[uniq], logw=logw[uniq].astype(np.float32), source=run, clip=args.clip)
    print(f"wrote {args.out}: {uniq.sum()} events")


if __name__ == "__main__":
    main()
