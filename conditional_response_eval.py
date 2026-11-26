"""
Conditional response test: is the detector response p(x|z) the same for Herwig and Pythia?

Classifiers Herwig vs Pythia x R_phi(z) (sim weights from dataset.reader.sim_logw_table; R_phi equalises
the particle level) on different inputs:
    z        particle level only    -> residual of the R_phi reweighting (control)
    x, z     reco + particle level   (dataset.reader.joint_levels=true)
    z, h / x, z, h                   with extra particle-level features h (e.g. charged particles)
The information that x adds on top of z, D(x,z) - D(z), measures the generator dependence of the response
given z; an h that reduces D(x,z,h) - D(z,h) explains part of it.

Evaluated on the fixed held-out events (eventNumber % 10 == 0) with each run's own reader settings:
    AUC          weighted ROC AUC Herwig vs Pythia x R_phi
    D [1e-3]     ln 2 - BCE (classes normalised to equal weight): Jensen-Shannon-type separation, 0 if
                 indistinguishable

Usage:
    python conditional_response_eval.py --run "z=runs/cr_z/*/" --run "x,z=runs/cr_xz/*/" --out ...txt
"""

import argparse
import glob
import json
import os

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from evaluate_heldout import event_weights
from src.datasets.wwbb import WWbbData
from src.utils.weights import mean_logweight
from src.utils.utils import load_model


def weighted_auc(s_pos, w_pos, s_neg, w_neg):
    s = np.concatenate([s_pos, s_neg])
    w = np.concatenate([w_pos / w_pos.sum(), w_neg / w_neg.sum()])
    y = np.concatenate([np.ones(len(s_pos)), np.zeros(len(s_neg))])
    o = np.argsort(s, kind="stable")
    y, w = y[o], w[o]
    cum_neg = np.cumsum(w * (1 - y))
    return float((w * y * (cum_neg - 0.5 * w * (1 - y))).sum() / (w * y).sum() / (w * (1 - y)).sum())


@torch.inference_mode()
def scores(run, device, batch_size=8192):
    cfg = OmegaConf.load(os.path.join(run, ".hydra/config.yaml"))
    kw = OmegaConf.to_container(cfg.dataset.reader, resolve=True)
    kw.pop("_target_")
    kw.update(holdout="only", num_sim=None, num_data=None, num=None)
    raw = WWbbData.read(**kw)
    data = WWbbData(x=raw.x, z=raw.z, mask_x=raw.mask_x, mask_z=raw.mask_z, batch_size=[len(raw)])
    for t in instantiate(cfg.dataset.process).transforms:
        data = t.forward(data)
    model, _ = load_model(run, device=device)
    out = []
    for i in range(0, len(data), batch_size):
        lw = model(data[i : i + batch_size].to(device)).squeeze(-1)
        out.append((mean_logweight(lw) if model.ensembled else lw).float().cpu())
    return torch.cat(out).numpy().astype(np.float64), raw.labels.numpy().astype(int), event_weights(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=GLOB")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    res, lines = {}, [f"{'input':28s} {'AUC':>8s} {'D [1e-3]':>10s}  run"]
    for spec in args.run:
        label, pattern = spec.split("=", 1)
        run = sorted(glob.glob(pattern))[-1]
        s, lab, w = scores(run, args.device)
        dat, sim = lab == 1, lab == 0
        auc = weighted_auc(s[dat], w[dat], s[sim], w[sim])
        # balanced BCE with the classifier output sigmoid(s) = P(data)
        wd, ws = w[dat] / w[dat].sum(), w[sim] / w[sim].sum()
        bce = 0.5 * (-(wd * -np.logaddexp(0, -s[dat])).sum() - (ws * -np.logaddexp(0, s[sim])).sum())
        d = (np.log(2) - bce) * 1e3
        res[label] = dict(auc=auc, D=d, run=run)
        lines.append(f"{label:28s} {auc:8.4f} {d:10.2f}  {run}")
        print(lines[-1], flush=True)
    txt = "\n".join(lines)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        f.write(txt + "\n")
    with open(args.out.replace(".txt", ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(txt)


if __name__ == "__main__":
    main()
