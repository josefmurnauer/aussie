"""
Overfitting check of a step-1 classifier: the classifier-score pages of plot_repeat_summary.py
(R_theta(x) bulk, full range, raw output R / (1 + R)) on the run's own TRAINING split and,
for comparison, its test split (same events as during training: reader config of the run,
random_split with the fixed seed of TrainingExperiment.split_dataset).

The scores are the saved predictions_{train,test}.npz of the run (no inference); their
alignment with the rebuilt splits is checked by re-predicting --n_check training events.

A particle-level classifier (dataset.reader.swap_levels=true) works unchanged: its reader
already returns the particle level as x; use --symbol 'R_\phi' --var z for the labels.

Usage:
    python score_trainset.py runs/tt40_notracks_cls/2026-11-02_10-38-43 \\
        --out runs/heldout_eval/summary_oct26/tt40/trainset
"""

import argparse
import os

import numpy as np
from src.utils.weights import mean_logweight
import torch
from hydra.utils import instantiate
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf
from torch.utils.data import random_split

from evaluate_heldout import event_weights, predict
from plot_repeat_summary import score_page

SPLIT_SEED = 1729  # TrainingExperiment.split_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="classifier run directory")
    ap.add_argument("--label", default="classifier")
    ap.add_argument("--n_check", type=int, default=2000)
    ap.add_argument("--symbol", default=r"R_\theta", help=r"ratio symbol, e.g. R_\phi for a particle-level classifier")
    ap.add_argument("--var", default="x", help="input variable of the classifier (x: reco, z: particle level, swap_levels)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)

    cfg = OmegaConf.load(os.path.join(args.run, ".hydra/config.yaml"))
    dset = instantiate(cfg.dataset.reader)
    dcfg = cfg.data
    splits = dict(zip(("train", "val", "test"), random_split(
        dset, [1 - dcfg.val_frac - dcfg.test_frac, dcfg.val_frac, dcfg.test_frac],
        generator=torch.Generator().manual_seed(SPLIT_SEED))))

    with PdfPages(os.path.join(args.out, "scores_train_test.pdf")) as pdf:
        for name in ("train", "test"):
            data = dset[torch.as_tensor(splits[name].indices)]  # tensor index: much faster than Subset[:]
            lw = mean_logweight(np.load(os.path.join(args.run, f"predictions_{name}.npz"))["lw_x"]).astype(np.float64)
            assert len(lw) == len(data), f"{name}: {len(lw)} predictions for {len(data)} events"
            if name == "train":
                n = min(args.n_check, len(data))
                lw_check = predict(args.run, data[:n], "cpu")
                diff = np.abs(lw_check - lw[:n])
                print(f"alignment check on {n} training events: |log R saved - recomputed| median {np.median(diff):.1e}, "
                      f"max {diff.max():.1e} (std of log R {lw[:n].std():.2f})")
                # tolerance: training predictions in TF32 on the GPU, the check in FP32 on the CPU;
                # a shifted split gives differences of the order of the log R spread
                assert diff.max() < 0.05, "saved predictions do not match the rebuilt training split"
            labels = data.labels.numpy().astype(int)
            w = event_weights(data)
            sim, dat = labels == 0, labels == 1
            print(f"{name}: {sim.sum()} sim / {dat.sum()} data events")
            second = f"{args.label}: {name} split ({len(data)} events)"
            r_, v_ = args.symbol, args.var
            for tag, xl, kw in (("", rf"${r_}({v_})$", {}),
                                ("_full", rf"${r_}({v_})$ (full range)", dict(full=True)),
                                ("_prob", rf"classifier output ${r_} / (1 + {r_})$", dict(prob=True))):
                score_page(pdf, os.path.join(args.out, "png", f"score_{name}{tag}.png"),
                           lw[dat], w[dat], lw[sim], w[sim],
                           [(f"{args.label} ({name})", w[sim] * np.exp(lw[sim]), "#009826", "-")],
                           f"{xl}, {name} split", second, **kw)
    print(f"Wrote {args.out}/scores_train_test.pdf")


if __name__ == "__main__":
    main()
