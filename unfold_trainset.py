"""
Overfitting check of an AUSSIE unfolder: Pythia x nu(z) against Herwig at particle level on the run's
own TRAINING split and on its test split (reader config of the run, random_split with the fixed seed of
TrainingExperiment.split_dataset; the classifier of step 1 uses the same events and split).

nu(z) of the Pythia events is the saved predictions_{train,test}.npz (lw_z_sim, includes the log MC
weight; alignment checked by re-predicting --n_check events); nu(z) of the Herwig particle level
(axis of the score pages) is predicted here.

Outputs in --out:
  scores_train_test.pdf  log nu(z) pages (bulk, full range) per split: Herwig, Pythia prior, Pythia x nu
  summary.txt            chi2/N (absolute yields) of the particle-level direct observables, prior and
                         unfolded, train vs test

Usage:
    python unfold_trainset.py runs/tt40_notracks_unf/2026-11-02_12-20-49 \\
        --out runs/heldout_eval/summary_oct26/tt40/trainset_unf
"""

import argparse
import os

import numpy as np
import torch
from hydra.utils import instantiate
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf
from torch.utils.data import random_split

from evaluate_heldout import BinnedObservable, event_weights
from evaluate_unfolding_heldout import predict_unfolder
from plot_repeat_summary import score_page
from score_trainset import SPLIT_SEED
from src.datasets.wwbb import WWbbProcess
from src.utils.weights import mean_logweight

SKIP = ("n_jets", "n_b", "n_light", "b2_pt")  # not judged (multiplicities, subleading b-jet pT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="unfolder run directory")
    ap.add_argument("--label", default="AutoDiff")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_check", type=int, default=2000)
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)

    cfg = OmegaConf.load(os.path.join(args.run, ".hydra/config.yaml"))
    dset = instantiate(cfg.dataset.reader)
    dcfg = cfg.data
    splits = dict(zip(("train", "val", "test"), random_split(
        dset, [1 - dcfg.val_frac - dcfg.test_frac, dcfg.val_frac, dcfg.test_frac],
        generator=torch.Generator().manual_seed(SPLIT_SEED))))
    observables = [o for o in WWbbProcess().observables_z if not o.discrete and
                   o.name.removesuffix("_truth") not in SKIP]

    rows = {}
    with PdfPages(os.path.join(args.out, "scores_train_test.pdf")) as pdf:
        for name in ("train", "test"):
            data = dset[torch.as_tensor(splits[name].indices)]
            labels = data.labels.numpy().astype(int)
            sim, dat = labels == 0, labels == 1
            w = event_weights(data)
            lw_sim = mean_logweight(np.load(os.path.join(args.run, f"predictions_{name}.npz"))["lw_z_sim"]).astype(np.float64)
            assert len(lw_sim) == sim.sum(), f"{name}: {len(lw_sim)} predictions for {sim.sum()} sim events"
            w_nu = np.exp(lw_sim)  # MC weight x nu(z)
            lnu_sim = lw_sim - np.log(np.abs(w[sim]))
            if name == "train":
                n = min(args.n_check, len(data))
                chk = predict_unfolder(args.run, data[:n], sim[:n], "cpu")
                diff = np.abs(chk - lnu_sim[: sim[:n].sum()])
                print(f"alignment check on {sim[:n].sum()} training sim events: |log nu saved - recomputed| "
                      f"median {np.median(diff):.1e}, max {diff.max():.1e} (std of log nu {lnu_sim.std():.2f})")
                assert diff.max() < 0.05, "saved predictions do not match the rebuilt training split"
            lnu_dat = predict_unfolder(args.run, data, dat, args.device)
            print(f"{name}: {sim.sum()} sim / {dat.sum()} data events, "
                  f"yield Pythia x nu / Herwig = {w_nu.sum() / w[dat].sum():.4f}, prior {w[sim].sum() / w[dat].sum():.4f}")
            second = f"{args.label}: {name} split ({len(data)} events)"
            for tag, kw in (("", {}), ("_full", dict(full=True))):
                score_page(pdf, os.path.join(args.out, "png", f"nu_{name}{tag}.png"), lnu_dat, w[dat], lnu_sim, w[sim],
                           [(rf"Pythia $\times \nu(z)$ ({name})", w_nu, "#009826", "-")],
                           r"$\nu(z)$" + (" (full range)" if kw else "") + f", {name} split", second, **kw)
            z = data.z
            for o in observables:
                b = BinnedObservable(o, o.compute(z[dat]).numpy(), o.compute(z[sim]).numpy(), args.num_bins)
                rows.setdefault(o.name, {})[name] = (b.chi2(w[dat], w[sim]), b.chi2(w[dat], w_nu))

    lines = [f"run {args.run}", "particle level, Herwig vs Pythia; chi2/N on absolute yields", "",
             f"{'observable':18s} {'prior train':>11s} {'prior test':>10s} {'unf train':>10s} {'unf test':>9s}"]
    for o, r in rows.items():
        tr, te = r["train"], r["test"]
        lines.append(f"{o:18s} {tr[0]:11.1f} {te[0]:10.1f} {tr[1]:10.2f} {te[1]:9.2f}")
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
