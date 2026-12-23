"""Acceptance correction delta(x) = P(fiducial | x) for the tight-region targets (study 3).

As apply_acceptance.py (arXiv:2509.02708, Sec. 2.2), but the per-event delta is matched to the rows
of each file by ORDER, not by (dsid, eventNumber): in real data eventNumber is unique only within a
run and dsid is 0 for every run, so that key can collide. Each file is read as its own population
(all reco events, no holdout); the reader keeps the file order and only drops rows it cannot use, so
the kept eventNumbers are a subsequence of the file's and are aligned with a two-pointer walk.

Writes copies of the target files with
    weight_total_NOSYS          -> weight_total_NOSYS * delta
    weight_total_squared_NOSYS  -> weight_total_squared_NOSYS * delta^2
    acceptance                  =  delta   (real data: the reader's unit_weight_dsid uses it as the weight)
Rows the reader drops keep delta = 1 (counted in the log).

  python tight_region/study/apply_acceptance_tight.py --runs "runs/tight_pythia_acc_cls_rep*/*/" \
      --src tight_region/study/inputs/target/data_minus_wjets_pythia \
      --out tight_region/study/inputs/target_acc/pythia/data_minus_wjets
"""
import argparse
import glob
import os
import sys

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
from omegaconf import OmegaConf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from evaluate_heldout import predict  # noqa: E402
from src.datasets.wwbb import WWbbData  # noqa: E402


def align(file_events, kept_events):
    """row index in the file of each kept event (kept_events is a subsequence of file_events)"""
    idx = np.empty(len(kept_events), dtype=np.int64)
    j = 0
    for k, ev in enumerate(kept_events):
        while file_events[j] != ev:
            j += 1
        idx[k] = j
        j += 1
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="glob of the acceptance classifier runs (averaged)")
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in glob.glob(args.runs))
    assert runs, "no acceptance classifiers"
    cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml")).dataset.reader
    kw = OmegaConf.to_container(cfg, resolve=True)
    kw.pop("_target_")
    for k in ("event_selection_sim", "event_selection_data", "split_half_sim", "split_half_data", "holdout_data",
              "unit_weight_dsid"):
        kw.pop(k, None)
    kw.update(num_sim=None, num_data=None, num=None, holdout=None, event_selection="reco",
              keep_event_number=True, signed_weights=True)

    files = sorted(glob.glob(os.path.join(args.src, "*.parquet")))
    assert files and not any("_miss_" in os.path.basename(f) for f in files)
    os.makedirs(args.out, exist_ok=True)
    print(f"{len(runs)} acceptance classifier(s): {runs}")
    for f in files:
        if pq.ParquetFile(f).metadata.num_rows == 0:  # e.g. a W+jets DSID without an event in this half
            dst = os.path.join(args.out, os.path.basename(f))
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(f), dst)
            print(f"  {os.path.basename(f)}: empty, linked unchanged")
            continue
        raw = WWbbData.read(**dict(kw, path_sim=[f], path_data=[f]))
        sim = raw.labels.numpy() == 0
        lw = np.mean([predict(r, raw, args.device)[sim] for r in runs], axis=0)
        delta_kept = 1.0 / (1.0 + np.exp(-lw))
        a = ak.from_parquet(f)
        rows = align(ak.to_numpy(a["eventNumber"]), raw.event_number.numpy()[sim])
        d = np.ones(len(a))
        d[rows] = delta_kept
        for col, power in (("weight_total_NOSYS", 1), ("weight_total_squared_NOSYS", 2)):
            if col in a.fields:  # data files may carry no weight columns (unit weights in the reader)
                a = ak.with_field(a, (ak.to_numpy(a[col]).astype(np.float64) * d**power).astype(np.float32), col)
        a = ak.with_field(a, d.astype(np.float32), "acceptance")
        ak.to_parquet(a, os.path.join(args.out, os.path.basename(f)), compression="zstd")
        print(f"  {os.path.basename(f)}: {len(d)} rows, delta mean {d[rows].mean():.4f} "
              f"(min {d[rows].min():.3f}, max {d[rows].max():.3f}), rows without prediction {len(d) - len(rows)}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
