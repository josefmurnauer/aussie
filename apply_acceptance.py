"""
Acceptance correction for fakes (arXiv:2509.02708, Sec. 2.2): weight the
reco events of a pseudo-data / data sample by

    delta(x) = P(fiducial particle-level event | x),

estimated on simulation by a classifier fiducial (label 1) vs non-fiducial
(fakes and paired non-fiducial, label 0) reco events, trained with equal
event counts per class (dataset.reader.num_sim == num_data), so that
delta = sigmoid(lw). Averaged over the given classifier runs.

Writes a copy of the efficiency/fake parquet files with
weight_total_NOSYS -> weight_total_NOSYS * delta(x) for reco events
(column "acceptance" added; events without reco keep their weights).

Usage:
    python apply_acceptance.py --runs "runs/acc_cls_ttbar/*/" \
        --src data/effake_pseudodata --out data/effake_pseudodata_acc
"""

import argparse
import glob
import os

import awkward as ak
import numpy as np
from omegaconf import OmegaConf

from evaluate_heldout import predict
from src.datasets.wwbb import WWbbData
from src.utils.weights import event_weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--files", default="*.parquet", help="glob of source files inside --src")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in glob.glob(args.runs))
    assert runs, "no acceptance classifiers"
    cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml")).dataset.reader
    for r in runs[1:]:
        assert OmegaConf.load(os.path.join(r, ".hydra/config.yaml")).dataset.reader.get("reco_btag") == cfg.get("reco_btag")
    files = sorted(glob.glob(os.path.join(args.src, args.files)))
    reco_files = [f for f in files if "_miss_" not in os.path.basename(f)]

    kw = OmegaConf.to_container(cfg, resolve=True)
    kw.pop("_target_")
    for k in ("event_selection_sim", "event_selection_data", "split_half_sim", "split_half_data"):
        kw.pop(k, None)
    # all reco events of the source (twice: as "sim" and "data"; only the sim copy is used)
    kw.update(path_sim=reco_files, path_data=reco_files[:1], num_sim=None, num_data=None, num=None,
              holdout=None, event_selection="reco", keep_dsid=True, keep_event_number=True)
    raw = WWbbData.read(**kw)
    sim = raw.labels.numpy() == 0
    lw = np.mean([predict(r, raw, args.device)[sim] for r in runs], axis=0)
    delta = 1.0 / (1.0 + np.exp(-lw))
    w = event_weights(raw)[sim]  # signed
    fid = (raw.event_flags.numpy()[sim] & 4) > 0
    print(f"{len(runs)} classifier(s): delta mean {delta.mean():.4f} (weighted {np.average(delta, weights=w):.4f}); "
          f"true fiducial fraction of the reco events (weighted) {np.average(fid, weights=w):.4f}")
    print(f"  delta on fiducial events {np.average(delta[fid], weights=w[fid]):.4f}, "
          f"on non-fiducial {np.average(delta[~fid], weights=w[~fid]):.4f}")

    key = {(int(d), int(e)): x for d, e, x in zip(raw.dsid.numpy()[sim], raw.event_number.numpy()[sim], delta)}
    os.makedirs(args.out, exist_ok=True)
    for f in files:
        dst = os.path.join(args.out, os.path.basename(f))
        if f not in reco_files:  # particle-level-only events: unchanged
            if not os.path.exists(dst):
                os.symlink(os.path.abspath(f), dst)
            continue
        a = ak.from_parquet(f)
        ids = zip(ak.to_numpy(a["dsid"]).astype(int), ak.to_numpy(a["eventNumber"]).astype(int))
        d = np.array([key.get(i, np.nan) for i in ids])
        missing = ~np.isfinite(d)
        # events the reader drops (no valid reco muon) keep delta = 1
        d = np.where(missing, 1.0, d)
        a = ak.with_field(a, (ak.to_numpy(a["weight_total_NOSYS"]) * d).astype(np.float32), "weight_total_NOSYS")
        a = ak.with_field(a, (ak.to_numpy(a["weight_total_squared_NOSYS"]) * d**2).astype(np.float32),
                          "weight_total_squared_NOSYS")
        a = ak.with_field(a, d.astype(np.float32), "acceptance")
        ak.to_parquet(a, dst, compression="zstd")
        print(f"  {os.path.basename(f)}: {len(d)} events, delta mean {d.mean():.4f}, without prediction {missing.sum()}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
