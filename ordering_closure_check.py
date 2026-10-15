"""
Does the jet ORDERING used to define j1/j2/j3 change the apparent truth-level
closure of existing AUSSIE results, and do the low-pT discrepancies come from
events with reco/truth rank swaps?

Uses cached held-out predictions (plot_repeat_summary.py predictions_cache.npz)
of a group of unfolders -- event weights do not depend on the jet order, so
only the observable definition changes:

  1. truth chi2/N of j1, j2, j3 pT (log bins) below and above 140 GeV, with
     observables defined in pT order, dr3 order and dr_all order
  2. closure split into events where reco jets 1-3 are DeltaR-matched to the
     truth jets of the same pT rank ("ranks agree") vs. events with at least
     one rank swap / unmatched jet ("ranks swapped"), defined per event in
     sim AND data from their own reco and truth jets

Usage:
    python ordering_closure_check.py --runs "runs/unfrep_salt_cls*_rep1/*/"
"""

import argparse
import glob
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from evaluate_heldout import HeldoutCache

PT_SPLIT = 140.0


def eta_phi_pt(tok):
    px, py, pz = tok[..., 1], tok[..., 2], tok[..., 3]
    pt = torch.sqrt(px**2 + py**2)
    return torch.asinh(pz / pt.clamp_min(1e-6)), torch.atan2(py, px), pt


def ranks_agree(raw, n_rank=3, dr_max=0.4):
    """per event: reco jets 1..n_rank (pT order) each have their closest truth
    jet within dr_max AND that truth jet has the same pT rank"""
    er, pr, _ = eta_phi_pt(raw.x[:, 2:])
    et, pt_, ptt = eta_phi_pt(raw.z[:, 2:])
    tmask = raw.z[:, 2:, 0] > 0
    agree = torch.ones(len(raw), dtype=torch.bool)
    for k in range(n_rank):
        dphi = (pr[:, k : k + 1] - pt_ + np.pi) % (2 * np.pi) - np.pi
        dr = torch.sqrt((er[:, k : k + 1] - et) ** 2 + dphi**2)
        dr = torch.where(tmask, dr, torch.full_like(dr, np.inf))
        best = dr.argmin(1)
        agree &= (dr.min(1).values < dr_max) & (best == k)
    return agree.numpy()


def chi2(v_e, w_e, v_s, w_s, bins):
    y_e, _ = np.histogram(v_e, bins, weights=w_e)
    s_e, _ = np.histogram(v_e, bins, weights=w_e**2)
    y_s, _ = np.histogram(v_s, bins, weights=w_s)
    s_s, _ = np.histogram(v_s, bins, weights=w_s**2)
    n_e, n_s = y_e.sum(), y_s.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        pull = (y_s / n_s - y_e / n_e) / np.sqrt(s_s / n_s**2 + s_e / n_e**2)
    ok = (y_e > 0) & (y_s > 0)
    return float((pull[ok] ** 2).sum() / ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/unfrep_salt_cls*_rep1/*/")
    ap.add_argument("--cache", default="runs/heldout_eval/summary_plots/predictions_cache.npz")
    ap.add_argument("--num_bins", type=int, default=20)
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in glob.glob(args.runs))
    cache = dict(np.load(args.cache))
    missing = [r for r in runs if r not in cache]
    assert not missing, f"no cached predictions for {missing} -- run plot_repeat_summary.py first"
    print(f"{len(runs)} runs: {[r.split('/')[1] for r in runs]}")

    heldout = HeldoutCache(OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml")).dataset.reader)
    raw_pt = heldout("pt")
    labels = raw_pt.labels.numpy()
    sim, dat = labels == 0, labels == 1
    w = raw_pt.sample_logweights.exp().numpy().astype(np.float64)
    w_sim, w_dat = w[sim], w[dat]
    weights = {"sim (unweighted)": [w_sim]}
    weights["AUSSIE"] = [w_sim * np.exp(cache[r]) for r in runs]

    def table(raw, sel_sim=None, sel_dat=None):
        out = {}
        for k in range(3):
            pt = eta_phi_pt(raw.z[:, 2 + k])[2].numpy()
            ps, pd = pt[sim], pt[dat]
            ms = np.ones(len(ps), bool) if sel_sim is None else sel_sim
            md = np.ones(len(pd), bool) if sel_dat is None else sel_dat
            lo, hi = np.quantile(np.hstack([ps, pd]), (1e-3, 1 - 1e-3))
            for region, (a, b) in (("<140", (lo, PT_SPLIT)), (">140", (PT_SPLIT, hi))):
                bins = np.logspace(np.log10(a), np.log10(b), args.num_bins // 2 + 1)
                for name, ws in weights.items():
                    vals = [chi2(pd[md], w_dat[md], ps[ms], wi[ms], bins) for wi in ws]
                    out[(k, region, name)] = (np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
        return out

    def show(title, t):
        print(f"\n{title}")
        print(f"{'':10s}" + "".join(f"{f'j{k+1} pT {r}':>22s}" for k in range(3) for r in ("<140", ">140")))
        for name in weights:
            cells = [t[(k, r, name)] for k in range(3) for r in ("<140", ">140")]
            print(f"{name[:10]:10s}" + "".join(f"{m:14.2f} ± {s:5.2f}" for m, s in cells))

    # 1. observable ordering
    for order in ("pt", "dr3", "dr_all"):
        show(f"truth chi2/N, jets ordered by '{order}' (AUSSIE: mean ± std over {len(runs)} runs)",
             table(heldout(order)))

    # 2. closure in events with / without rank swaps (pT order)
    agree = ranks_agree(raw_pt)
    print(f"\nevents where reco jets 1-3 match truth jets of the same pT rank: "
          f"sim {np.average(agree[sim], weights=w_sim):.3f}, data {np.average(agree[dat], weights=w_dat):.3f}")
    show("truth chi2/N, pT order, events with ranks AGREEING", table(raw_pt, agree[sim], agree[dat]))
    show("truth chi2/N, pT order, events with RANK SWAPS (or unmatched)", table(raw_pt, ~agree[sim], ~agree[dat]))


if __name__ == "__main__":
    main()
