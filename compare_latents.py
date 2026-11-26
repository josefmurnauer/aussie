"""
Combine the in-run truth-level plots (latents.pdf) of several unfolding
runs: per truth observable one plot with Data, unweighted Sim and the
Classifier and AUSSIE curves of every run, on the runs' common in-run
test split (same style as UnfoldingExperiment.plot).

The test split is rebuilt from the run with the most jet tokens, so
observables like n_jets are shown with full information; the per-event
weights of every run are taken from its saved predictions_test.npz
(AUSSIE) and its classifier's predictions_test.npz. All runs must share
the same events and event order (same dataset config apart from
max_jets, unchanged data files) -- checked via the test-set size.

Usage:
    python compare_latents.py --run "10 jets" runs/unfens_salt_e3/<ts> \
        --run "3 jets" runs/unfens_salt_j3/<ts> --out runs/compare_unfens_e3_j3/latents.pdf
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf
from torch.utils.data import random_split

from src.utils import plotting_atlasstyle as plotting
from src.utils.weights import mean_logweight

COLOR_DATA, COLOR_SIM = "#323232", "#B22222"
# per run: (classifier color, AUSSIE color)
PALETTE = [("#009826", "#FFC300"), ("#7FD18B", "#F7A072"), ("#13b2b7", "#6A4C93")]


def test_split(cfg, dset):
    """identical to TrainingExperiment.split_dataset"""
    dcfg = cfg.data
    return random_split(
        dset, [1 - dcfg.val_frac - dcfg.test_frac, dcfg.val_frac, dcfg.test_frac],
        generator=torch.Generator().manual_seed(1729),
    )[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--pagewidth", type=float, default=14)
    args = ap.parse_args()

    runs = [(label, d, OmegaConf.load(os.path.join(d, ".hydra/config.yaml"))) for label, d in args.run]
    ref_cfg = max((c for _, _, c in runs), key=lambda c: c.dataset.reader.max_jets)
    for label, d, c in runs:
        assert OmegaConf.masked_copy(c.dataset.reader, [k for k in c.dataset.reader if k != "max_jets"]) == \
            OmegaConf.masked_copy(ref_cfg.dataset.reader, [k for k in ref_cfg.dataset.reader if k != "max_jets"]), \
            f"{label}: different dataset configuration"

    print(f"Reading test split (max_jets={ref_cfg.dataset.reader.max_jets})")
    test = test_split(ref_cfg, instantiate(ref_cfg.dataset.reader))[:]
    mask_sim = (test.labels == 0).numpy()
    lw = test.sample_logweights.numpy()
    sim_weights, exp_weights = np.exp(lw[mask_sim]), np.exp(lw[~mask_sim])
    z_sim, z_dat = test.z[mask_sim], test.z[~mask_sim]
    process = instantiate(ref_cfg.dataset.process)

    weights_list, names_list, colors = [], [], [COLOR_DATA, COLOR_SIM]
    for i, (label, d, c) in enumerate(runs):
        lw_z = np.load(os.path.join(d, "predictions_test.npz"))["lw_z_sim"]  # incl. MC weight
        lw_x = np.load(os.path.join(c.model.cls_path, "predictions_test.npz"))["lw_x"]
        assert lw_z.shape[-1] == mask_sim.sum() and lw_x.shape[-1] == len(mask_sim), \
            f"{label}: predictions do not match the test split -- different events or data files"
        weights_list += [np.exp(mean_logweight(lw_x[..., mask_sim]) + lw[mask_sim]), np.exp(mean_logweight(lw_z))]
        names_list += [f"Classifier ({label})", f"AUSSIE ({label})"]
        colors += list(PALETTE[i % len(PALETTE)])

    pw = args.pagewidth
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with PdfPages(args.out) as pdf:
        for obs in process.observables_z:
            pages = [dict(discrete=obs.discrete, log_bins=obs.log_bins, xlims=obs.xlims)]
            if obs.log_bins:
                pages.append(dict(discrete=False, log_bins=True, logx=True, xlims=None))
            for page in pages:
                fig, _ = plotting.plot_reweighting(
                    exp=obs.compute(z_dat).numpy(), sim=obs.compute(z_sim).numpy(),
                    weights_list=weights_list, variance_list=[None] * len(weights_list),
                    names_list=names_list, xlabel=obs.label,
                    figsize=np.array([1, 5 / 6]) * pw / 2, num_bins=args.num_bins,
                    logy=obs.logy, qlims=obs.qlims, exp_weights=exp_weights,
                    sim_weights=sim_weights, colors=colors, **page,
                )
                pdf.savefig(fig)
                plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
