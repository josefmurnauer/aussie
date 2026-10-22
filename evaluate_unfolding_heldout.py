"""
Evaluate trained wwbb step-2 unfolders (AUSSIE / OmniFold-style
Unfolder runs) on the COMMON eventNumber held-out set, see
evaluate_heldout.py for the step-1 equivalent.

Per run (unfolded weight w(z) = w_sim * exp(lw_z) on held-out sim):
  - truth chi2/N vs data truth (kinematic mean + n_jets separately)
  - reco push-forward chi2/N: sim RECO histogrammed with the unfolded
    truth-level weights must reproduce the data reco distribution if the
    unfolding is consistent
  - Kish effective sample size of the unfolded weights, relative to the
    raw sim weights
  - paired Poisson-bootstrap errors on all chi2 values

Fluctuation study, from the run naming unfrep_<arch>_cls<k>_rep<j>:
  - "cls-varied"  : unf rep 1 on each classifier k (step-1 + step-2 spread)
  - "unf-varied"  : classifier 1, unf reps j     (step-2 spread only)
  - ensembles (mean log weight) of both groups
  - per-bin relative spread of the normalized truth histograms across
    each group's members, compared to the per-bin bootstrap stat. error
    (fluctuations.pdf)

Usage:
    python evaluate_unfolding_heldout.py runs/unfrep_*/*/ --out runs/heldout_eval/unf
"""

import argparse
import json
import os
import re
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
from hydra.utils import instantiate
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from evaluate_heldout import (
    BinnedObservable, HeldoutCache, event_weights, inclusive_jet_pt, run_flatten_logweights, run_inputs,
)
from src.datasets.wwbb import WWbbData, WWbbProcess
from src.utils.utils import load_model


@torch.inference_mode()
def predict_unfolder(run_dir, raw, sim, device, batch_size=16384):
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra/config.yaml"))
    reader = cfg.dataset.reader
    assert reader.get("holdout", None) == "exclude", (
        f"{run_dir} was not trained with dataset.reader.holdout=exclude"
    )
    n_tok, n_tok_z = 2 + reader.max_jets, 2 + (reader.get("max_jets_truth", None) or reader.max_jets)
    idx = torch.from_numpy(np.flatnonzero(sim))

    data = WWbbData(
        x=raw.x[idx, :n_tok].clone(), z=raw.z[idx, :n_tok_z].clone(),
        mask_x=raw.mask_x[idx, :n_tok].clone(), mask_z=raw.mask_z[idx, :n_tok_z].clone(),
        batch_size=[len(idx)],
    )
    for t in instantiate(cfg.dataset.process).transforms:
        data = t.forward(data)

    model, _ = load_model(run_dir, device=device)
    out = []
    for i in range(0, len(data), batch_size):
        lw = model(data[i : i + batch_size].to(device)).squeeze(-1)  # Unfolder.forward -> z
        out.append(lw.float().cpu())
    lw = torch.cat(out, dim=-1).numpy().astype(np.float64)
    lw = lw.mean(0) if lw.ndim > 1 else lw

    # iterated AUSSIE/OmniFold: this run only learned the correction on top
    # of the previous iteration's weights -> chain them
    if (prev := cfg.get("prev_it_path", None)) is not None:
        lw = lw + predict_unfolder(os.path.join(prev, "unf"), raw, sim, device, batch_size)

    # trained with a flattened truth prior: final weight = f(z) x exp(lw_z)
    lw = lw + run_flatten_logweights(cfg, raw, sim)
    return lw  # (N_sim,)


def parse(run_dir):
    name = os.path.basename(os.path.dirname(os.path.normpath(run_dir)))
    m = re.match(r"unfrep_(\w+?)_cls(\d+)_rep(\d+)$", name)
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else (name, 0, 0)


def ess_fraction(w):
    return float(w.sum() ** 2 / (len(w) * (w**2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="runs/heldout_eval/unf")
    ap.add_argument("--n_boot", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    ap.add_argument("--obs_order", default="pt", choices=("pt", "dr3", "dr_all"),
                    help="jet ordering used to DEFINE the observables (j1, j2, ...); every "
                         "run still gets its inputs in its own training ordering")
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in args.runs)
    first_cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml"))

    heldout = HeldoutCache(first_cfg.dataset.reader)
    raw = heldout(args.obs_order)  # observables are defined in this jet ordering
    labels = raw.labels.numpy().astype(int)
    w = event_weights(raw)
    sim, dat = labels == 0, labels == 1
    w_sim, w_dat = w[sim], w[dat]
    print(f"  {sim.sum()} sim / {dat.sum()} data events")

    process = WWbbProcess()
    binned = {
        "truth": [BinnedObservable(o, o.compute(raw.z[dat]).numpy(), o.compute(raw.z[sim]).numpy(),
                                   args.num_bins) for o in process.observables_z],
        "reco": [BinnedObservable(o, o.compute(raw.x[dat]).numpy(), o.compute(raw.x[sim]).numpy(),
                                  args.num_bins) for o in process.observables_x],
    }
    # multi-entry observable: inclusive jet pT (one entry per jet), appended last
    for lvl in ("truth", "reco"):
        binned[lvl].append(inclusive_jet_pt(raw, sim, dat, lvl, args.num_bins))
    kin = np.array([not o.discrete for o in process.observables_z] + [False])
    nj = int(np.flatnonzero([o.discrete for o in process.observables_z])[0])
    incl = len(kin) - 1
    obs_names = [o.name for o in process.observables_z] + [binned["truth"][-1].name]

    rng = np.random.default_rng(0)
    boot = [(rng.poisson(1.0, sim.sum()), rng.poisson(1.0, dat.sum())) for _ in range(args.n_boot)]

    def norm_hist(b, w_curve):
        y, _ = b.hist_sim(w_curve)
        return y / y.sum()

    def evaluate(w_unf):
        res = {"ess_rel": ess_fraction(w_unf) / ess_fraction(w_sim)}
        for lvl in ("truth", "reco"):
            res[lvl] = np.array([b.chi2(w_dat, w_unf) for b in binned[lvl]])
            res[f"{lvl}_boot"] = np.array([[b.chi2(w_dat * md, w_unf * ms) for b in binned[lvl]]
                                           for ms, md in boot])
        res["hist"] = [norm_hist(b, w_unf) for b in binned["truth"]]
        res["hist_boot_std"] = [np.std([norm_hist(b, w_unf * ms) for ms, _ in boot[:30]], 0)
                                for b in binned["truth"]]
        return res

    results, lws = {}, {}
    for r in runs:
        print(f"Evaluating {r}")
        run_cfg = OmegaConf.load(os.path.join(r, ".hydra/config.yaml"))
        lw = predict_unfolder(r, heldout(**run_inputs(run_cfg)), sim, args.device)
        lw = lw.mean(0) if lw.ndim > 1 else lw
        lws[r] = lw
        results[r] = evaluate(w_sim * np.exp(lw))
    results["sim (unweighted)"] = evaluate(w_sim)

    # ------------------------------------------------------------------
    # groups: classifier-varied and unfolder-varied, plus ensembles
    # ------------------------------------------------------------------
    groups = defaultdict(list)
    for r in runs:
        arch, k, j = parse(r)
        if j == 1:
            groups[f"{arch} cls-varied"].append(r)
        if k == 1:
            groups[f"{arch} unf-varied"].append(r)
    for g, members in groups.items():
        if len(members) > 1:
            results[f"{g} [ensemble x{len(members)}]"] = evaluate(
                w_sim * np.exp(np.mean([lws[m] for m in members], 0)))

    # ------------------------------------------------------------------
    # report
    # ------------------------------------------------------------------
    def stat(res, lvl, sel):
        c, cb = res[lvl], res[f"{lvl}_boot"]
        if isinstance(sel, int):
            return c[sel], cb[:, sel].std()
        return np.nanmean(c[sel]), np.nanmean(cb[:, sel], 1).std()

    fmt = lambda t, p=3: f"{t[0]:8.{p}f} ± {t[1]:<6.{p}f}"
    print(f"\nchi2/N on held-out (± paired-bootstrap stat. error); kinematic = mean over {kin.sum()} obs.; "
          f"observables in jet ordering '{args.obs_order}'")
    print(f"{'run':52s} {'truth kin':>17s} {'truth n_jets':>17s} {'truth incl. pT':>17s} "
          f"{'reco kin':>17s} {'reco n_jets':>17s} {'reco incl. pT':>17s} {'ESS/ESS_sim':>12s}")
    rows = []
    for name, res in results.items():
        cols = [stat(res, "truth", kin), stat(res, "truth", nj), stat(res, "truth", incl),
                stat(res, "reco", kin), stat(res, "reco", nj), stat(res, "reco", incl)]
        print(f"{name:52s} {fmt(cols[0])} {fmt(cols[1], 2)} {fmt(cols[2])} {fmt(cols[3])} {fmt(cols[4], 2)} "
              f"{fmt(cols[5])} {res['ess_rel']:12.3f}")
        rows.append({"run": name, "truth_kin": cols[0], "truth_njets": cols[1], "truth_incl_pt": cols[2],
                     "reco_kin": cols[3], "reco_njets": cols[4], "reco_incl_pt": cols[5],
                     "ess_rel": res["ess_rel"], "obs_order": args.obs_order,
                     "chi2_truth": res["truth"].tolist(), "chi2_reco": res["reco"].tolist()})

    print(f"\n{'group: mean ± std over members (training spread)':52s} {'truth kin':>17s} {'truth n_jets':>17s} {'reco kin':>17s} {'reco n_jets':>17s}")
    for g, members in groups.items():
        if len(members) < 2:
            continue
        ms = lambda vals: (np.mean(vals), np.std(vals, ddof=1))
        cols = [ms([stat(results[m], lvl, sel)[0] for m in members])
                for lvl, sel in (("truth", kin), ("truth", nj), ("reco", kin), ("reco", nj))]
        print(f"{g + f' (n={len(members)})':52s} {fmt(cols[0])} {fmt(cols[1], 2)} {fmt(cols[2])} {fmt(cols[3], 2)}")

    # per-bin fluctuations: spread across members vs bootstrap stat. error
    print("\nPer-bin truth-level fluctuations: median over bins of "
          "(std across members) / (bootstrap stat. error of one member)")
    print(f"{'group':30s}" + "".join(f"{n[:11]:>12s}" for n in obs_names))
    fluct = {}
    for g, members in groups.items():
        if len(members) < 2:
            continue
        ratios = []
        for o in range(len(obs_names)):
            h = np.array([results[m]["hist"][o] for m in members])
            stat_err = np.mean([results[m]["hist_boot_std"][o] for m in members], 0)
            ok = stat_err > 0
            ratios.append(np.median(h.std(0, ddof=1)[ok] / stat_err[ok]))
        fluct[g] = ratios
        print(f"{g:30s}" + "".join(f"{v:12.2f}" for v in ratios))

    # ------------------------------------------------------------------
    # outputs
    # ------------------------------------------------------------------
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"observables_z": obs_names,
                   "observables_x": [o.name for o in process.observables_x] + [binned["reco"][-1].name],
                   "rows": rows, "fluctuation_ratio": fluct,
                   "groups": groups}, f, indent=1, default=float)
    np.savez(os.path.join(args.out, "bootstrap.npz"),
             **{f"{k}/{lvl}": v[f"{lvl}_boot"] for k, v in results.items() for lvl in ("truth", "reco")})

    with PdfPages(os.path.join(args.out, "fluctuations.pdf")) as pdf:
        for o, name in enumerate(obs_names):
            fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
            ref = results["sim (unweighted)"]["hist"][o]
            x = np.arange(len(ref))
            for gi, (g, members) in enumerate(groups.items()):
                if len(members) < 2:
                    continue
                h = np.array([results[m]["hist"][o] for m in members])
                stat_err = np.mean([results[m]["hist_boot_std"][o] for m in members], 0)
                for hm in h:
                    axes[0].step(x, hm / ref, where="mid", color=f"C{gi}", alpha=0.5, lw=1)
                axes[0].step([], [], color=f"C{gi}", label=g)
                with np.errstate(divide="ignore", invalid="ignore"):
                    axes[1].step(x, h.std(0, ddof=1) / h.mean(0), where="mid", color=f"C{gi}",
                                 label=f"{g}: spread")
                    axes[1].step(x, stat_err / h.mean(0), where="mid", color=f"C{gi}", ls=":",
                                 label=f"{g}: stat.")
            axes[0].set_ylabel("unfolded / sim (norm.)")
            axes[0].legend(fontsize=7, frameon=False)
            axes[0].set_title(f"Truth-level member spread: {name}")
            axes[1].set_ylabel("relative std")
            axes[1].set_xlabel("truth bin")
            axes[1].legend(fontsize=6, frameon=False, ncol=2)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f"\nWrote {args.out}/summary.json, bootstrap.npz, fluctuations.pdf")


if __name__ == "__main__":
    main()
