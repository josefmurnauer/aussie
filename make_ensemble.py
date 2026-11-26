"""
Combine independently trained classifier runs into one deep-ensemble
classifier run directory (src.models.EnsembleClassifier), usable anywhere
a classifier run is expected, e.g. as `model.cls_path` of a step-2
unfolder:

    <out>/.hydra/config.yaml       member config with model -> EnsembleClassifier
    <out>/model.pt                 members' weights under "members.<i>."
    <out>/predictions_<split>.npz  lw_x averaged over members

All members must have been trained on the identical dataset configuration.

Usage:
    python make_ensemble.py runs/rep_salt_rep{1..5}/*/ --out runs/ens_salt_e1
"""

import argparse
import os

import numpy as np
from src.utils.weights import mean_logweight
import torch
from omegaconf import OmegaConf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("members", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    members = [os.path.abspath(m) for m in args.members]
    cfgs = [OmegaConf.load(os.path.join(m, ".hydra/config.yaml")) for m in members]
    for m, c in zip(members[1:], cfgs[1:]):
        assert c.dataset == cfgs[0].dataset and c.data == cfgs[0].data, (
            f"{m} was trained on a different dataset configuration than {members[0]}"
        )

    cfg = cfgs[0].copy()
    cfg.model = OmegaConf.create({
        "_target_": "src.models.EnsembleClassifier",
        "members": [c.model for c in cfgs],
    })
    cfg.run_name = os.path.basename(os.path.normpath(args.out))
    cfg.ensemble_members = members

    os.makedirs(os.path.join(args.out, ".hydra"), exist_ok=True)
    OmegaConf.save(cfg, os.path.join(args.out, ".hydra/config.yaml"))

    state = {}
    for i, m in enumerate(members):
        sd = torch.load(os.path.join(m, "model.pt"), map_location="cpu", weights_only=False)["model"]
        state.update({f"members.{i}.{k}": v for k, v in sd.items()})
    torch.save({"model": state}, os.path.join(args.out, "model.pt"))

    for split in ("train", "val", "test"):
        files = [os.path.join(m, f"predictions_{split}.npz") for m in members]
        if all(os.path.exists(f) for f in files):
            lw = mean_logweight(np.concatenate([np.load(f)["lw_x"] for f in files], 0))[None]  # all members
            np.savez(os.path.join(args.out, f"predictions_{split}.npz"), lw_x=lw)

    print(f"Wrote {len(members)}-member ensemble to {args.out}")


if __name__ == "__main__":
    main()
