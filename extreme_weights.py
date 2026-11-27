"""
Events where the step-1 classifier ratio R(x) = exp(log R) is extreme
(R -> 0: sim-only region, R -> infinity: data-only region), on the common
held-out set.

Takes the classifier scores log R(x) from the predictions_cache.npz of a
plot_repeat_summary.py output (key score_x:<run>, all held-out events in
held-out order), so no inference is needed. Optionally the particle-level
judge log R(z) (key judge:<run>) of the same events, to tell whether an
extreme reco ratio comes with an extreme particle-level ratio (generator
difference) or not (detector response / acceptance).

Outputs in --out:
  extreme_weights.pdf
    1. log R distribution of sim and data events (absolute yields)
    2. calibration: per log R bin, sum w_data / sum w_sim against the mean
       predicted R of the sim events in the bin
    3. effect of the tails on the sim weights (cumulative share of sum wR,
       Kish effective sample size)
    4+ per tail region (sim low tail, bulk, sim high tail): reco and
       particle-level observables of sim, sim x R and data, ABSOLUTE yields
  summary.txt  tail thresholds, yields, tW / negative-weight fractions,
               and the most extreme sim events (event dump)

Usage:
    python extreme_weights.py runs/heldout_eval/summary_oct26/trk40 \\
        --run runs/trk40_notracks_rep1_cls/2026-10-24_19-19-27 \\
        --judge runs/oracle_z_40_nt/2026-10-26_13-09-20 \\
        --out runs/heldout_eval/extreme_weights/trk40_notracks
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from omegaconf import OmegaConf

from evaluate_heldout import MAX_JETS_EVAL, event_weights, run_inputs
from src.datasets.wwbb import PCBT_BINS, WWbbData
from src.utils.prediction_cache import PredictionCache, event_fingerprint

TW_DSIDS = (601352, 601355)
PCBT_TAGGED = (5, 6)  # PCBT bins counted as b-tagged (77% WP)
C_SIM, C_RW, C_DAT = "#13b2b7", "#E5383B", "black"


def load(run_dir):
    """held-out set in the input configuration of the run, with dsid and eventNumber"""
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra/config.yaml"))
    kw = OmegaConf.to_container(cfg.dataset.reader, resolve=True)
    for k in ("_target_", "flatten_table", "max_jets_truth"):
        kw.pop(k, None)
    kw.update(max_jets=MAX_JETS_EVAL, holdout="only", num_sim=None, num_data=None, num=None,
              keep_dsid=True, keep_event_number=True, **run_inputs(cfg))
    return WWbbData.read(**kw)


def kinematics(x, mask, btag_col=None):
    """per-event direct observables from tokens [mu, met, jets...] x [E, px, py, pz, flags, extras]"""
    pt = np.hypot(x[..., 1], x[..., 2])
    p = np.sqrt(pt ** 2 + x[..., 3] ** 2)
    eta = np.arcsinh(np.divide(x[..., 3], pt, out=np.zeros_like(pt), where=pt > 0))
    jets = mask[:, 2:]
    jpt = np.where(jets, pt[:, 2:], 0.0)
    out = {"mu_pt": pt[:, 0], "mu_eta": eta[:, 0], "mu_e": x[:, 0, 0], "met": pt[:, 1],
           "n_jets": jets.sum(1)}
    for i in range(4):
        out[f"j{i + 1}_pt"] = jpt[:, i]
    out["j1_eta"] = eta[:, 2]
    out["j1_e"] = x[:, 2, 0]
    out["ht"] = jpt.sum(1)
    if btag_col is not None:
        tagged = jets & btag_col
        first = np.argmax(tagged, 1)
        has = tagged.any(1)
        out["n_b"] = tagged.sum(1)
        out["b1_pt"] = np.where(has, jpt[np.arange(len(jpt)), first], np.nan)
    return out


def wquantile(v, w, q):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return np.interp(q, c / c[-1], v[o])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("summary", help="plot_repeat_summary.py output dir with predictions_cache.npz")
    ap.add_argument("--run", required=True, help="classifier run whose score_x is used")
    ap.add_argument("--judge", default=None, help="particle-level judge run (cache key judge:<run>)")
    ap.add_argument("--tail", type=float, default=1e-3, help="tail fraction of sim events (unweighted) per side")
    ap.add_argument("--n_dump", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    raw = load(args.run)
    events = event_fingerprint(raw)
    cache = PredictionCache(os.path.join(args.summary, "predictions_cache.npz"))
    key = next(k for k in cache.data if k.startswith("score_x:") and
               os.path.normpath(k[8:]).endswith(os.path.normpath(args.run)))
    lw = cache.lookup(key, events).astype(np.float64)
    lz = None
    if args.judge:
        lz = cache.lookup(next(k for k in cache.data if k.startswith("judge:") and
                               os.path.normpath(k[6:]).endswith(os.path.normpath(args.judge))), events).astype(np.float64)
    assert len(raw) == len(lw), f"held-out set ({len(raw)}) does not match the cached scores ({len(lw)})"
    labels = raw.labels.numpy().astype(int)
    sim, dat = labels == 0, labels == 1
    w = event_weights(raw)
    dsid = raw.dsid.numpy()
    evn = raw.event_number.numpy()
    x, z = raw.x.numpy(), raw.z.numpy()
    mx, mz = raw.mask_x.numpy(), raw.mask_z.numpy()
    tag = np.isin(np.argmax(x[:, 2:, 7:7 + len(PCBT_BINS)], -1), [PCBT_BINS.index(b) for b in PCBT_TAGGED]) & \
        (x[:, 2:, 7:7 + len(PCBT_BINS)].sum(-1) > 0)
    ghost_b = z[:, 2:, 7] > 0.5
    kx = kinematics(x, mx, tag)
    kz = kinematics(z, mz, ghost_b)
    R = np.exp(lw)

    # ---------------- tails (defined on the sim events) ----------------
    lo, hi = np.quantile(lw[sim], [args.tail, 1 - args.tail])
    regions = {f"sim low tail (log R < {lo:.2f})": lw < lo,
               "bulk": (lw >= lo) & (lw <= hi),
               f"sim high tail (log R > {hi:.2f})": lw > hi}

    lines = [f"run   {args.run}", f"cache {args.summary}", f"held-out: {sim.sum()} sim / {dat.sum()} data events",
             f"log R on sim: min {lw[sim].min():.2f}, max {lw[sim].max():.2f}, "
             f"quantiles {args.tail:g} / {1 - args.tail:g}: {lo:.3f} / {hi:.3f}  (R = {np.exp(lo):.3f} / {np.exp(hi):.3f})",
             f"log R on data: min {lw[dat].min():.2f}, max {lw[dat].max():.2f}", ""]
    ess = lambda v: v.sum() ** 2 / (v ** 2).sum()
    lines.append(f"Kish ESS of sim: weights w {ess(w[sim]):.0f}, weights wR {ess(w[sim] * R[sim]):.0f} "
                 f"(ratio {ess(w[sim] * R[sim]) / ess(w[sim]):.3f})")
    for thr in (2, 3, 5, 10):
        f_hi = (R[sim] > thr).mean()
        f_lo = (R[sim] < 1 / thr).mean()
        lines.append(f"  sim events with R > {thr:>2}: {f_hi:.2e}   R < 1/{thr}: {f_lo:.2e}")
    lines += ["", f"{'region':34s} {'N sim':>8s} {'N data':>8s} {'Sw sim':>10s} {'SwR sim':>10s} {'Sw data':>10s} "
                  f"{'data/sim':>9s} {'<R>sim':>7s} {'tW frac':>8s} {'w<0 sim':>8s} {'w<0 data':>8s}"]
    for name, m in regions.items():
        s, d = m & sim, m & dat
        lines.append(f"{name:34s} {s.sum():8d} {d.sum():8d} {w[s].sum():10.2f} {(w * R)[s].sum():10.2f} {w[d].sum():10.2f} "
                     f"{w[d].sum() / w[s].sum():9.3f} {(w * R)[s].sum() / w[s].sum():7.3f} "
                     f"{w[s & np.isin(dsid, TW_DSIDS)].sum() / w[s].sum():8.3f} "
                     f"{(w[s] < 0).mean():8.4f} {(w[d] < 0).mean():8.4f}")
    lines.append(f"{'all':34s} {'':8s} {'':8s} {w[sim].sum():10.2f} {(w * R)[sim].sum():10.2f} {w[dat].sum():10.2f} "
                 f"{w[dat].sum() / w[sim].sum():9.3f}   tW frac {w[sim & np.isin(dsid, TW_DSIDS)].sum() / w[sim].sum():.3f}")

    # ---------------- PDF ----------------
    pdf = PdfPages(os.path.join(args.out, "extreme_weights.pdf"))

    # 1. log R distributions
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    bins = np.linspace(min(lw.min(), -3), max(lw.max(), 3), 121)
    for ax, wt, title in ((axs[0], w, "weighted (absolute yield)"), (axs[1], np.ones_like(w), "unweighted (event counts)")):
        ax.hist(lw[sim], bins, weights=wt[sim], histtype="step", color=C_SIM, lw=1.5, label="Pythia (sim)")
        ax.hist(lw[dat], bins, weights=wt[dat], histtype="step", color=C_DAT, lw=1.5, label="Herwig (data)")
        if lz is not None:
            ax.hist(lz[sim], bins, weights=wt[sim], histtype="step", color="#6A4C93", lw=1.2, ls="--",
                    label="judge log R(z), Pythia")
        for t in (lo, hi):
            ax.axvline(t, color="gray", ls=":", lw=1)
        ax.set_yscale("log"), ax.set_xlabel(r"classifier $\log R(x)$"), ax.set_title(title, fontsize=10)
        ax.set_ylabel("Events" if ax is axs[0] else "Entries")
    axs[0].legend(fontsize=8, frameon=False)
    fig.tight_layout(), pdf.savefig(fig), plt.close(fig)

    # 2. calibration: is an extreme prediction backed by the data?
    edges = np.unique(np.concatenate([np.quantile(lw[sim], np.linspace(0, 1, 41)),
                                      np.quantile(lw[sim], [1e-4, 1e-3, 1 - 1e-3, 1 - 1e-4])]))
    ib = np.clip(np.digitize(lw, edges) - 1, 0, len(edges) - 2)
    pred, emp, err, cen = [], [], [], []
    for b in range(len(edges) - 1):
        s, d = sim & (ib == b), dat & (ib == b)
        if w[s].sum() <= 0 or d.sum() == 0:
            continue
        ws, wd = w[s].sum(), w[d].sum()
        pred.append((w * R)[s].sum() / ws)
        emp.append(wd / ws)
        err.append(wd / ws * np.sqrt((w[d] ** 2).sum() / wd ** 2 + (w[s] ** 2).sum() / ws ** 2))
        cen.append(np.average(lw[s], weights=np.abs(w[s])))
    pred, emp, err = map(np.array, (pred, emp, err))
    fig, axs = plt.subplots(2, 1, figsize=(6, 6.5), sharex=True, gridspec_kw=dict(height_ratios=(3, 1.3)))
    axs[0].errorbar(np.log(pred), np.log(np.clip(emp, 1e-3, None)), yerr=err / np.clip(emp, 1e-3, None),
                    fmt="o", ms=4, color=C_DAT, label=r"$\sum w_\mathrm{data} / \sum w_\mathrm{sim}$ per bin")
    t = np.linspace(np.log(pred).min(), np.log(pred).max(), 2)
    axs[0].plot(t, t, color=C_RW, lw=1.5, label="perfect calibration")
    axs[0].set_ylabel(r"$\log$ (empirical ratio)"), axs[0].legend(fontsize=8, frameon=False)
    axs[0].set_title("calibration on the held-out set (40 bins in sim quantiles + 1e-3/1e-4 tails)", fontsize=9)
    axs[1].errorbar(np.log(pred), emp / pred, yerr=err / pred, fmt="o", ms=4, color=C_DAT)
    axs[1].axhline(1, color=C_RW, lw=1.2), axs[1].set_ylim(0.5, 1.5)
    axs[1].set_xlabel(r"$\log \langle R \rangle$ predicted (sim events in bin)"), axs[1].set_ylabel("empirical / predicted")
    for t in (lo, hi):
        for ax in axs:
            ax.axvline(t, color="gray", ls=":", lw=1)
    fig.tight_layout(), pdf.savefig(fig), plt.close(fig)
    lines += ["", "calibration (per log R bin): <log R>  predicted <R>  empirical Sw_data/Sw_sim  +- err   emp/pred"]
    lines += [f"  {c:7.3f}  {p:8.4f}  {e:8.4f} +- {s:.4f}  {e / p:6.3f}" for c, p, e, s in zip(cen, pred, emp, err)]

    # 3. how much of the reweighted sim sits in the tails
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    o = np.argsort(lw[sim])
    ws, wrs = w[sim][o], (w * R)[sim][o]
    frac = np.arange(1, len(o) + 1) / len(o)
    axs[0].plot(lw[sim][o], np.cumsum(ws) / ws.sum(), color=C_SIM, label=r"$\sum w$ (sim)")
    axs[0].plot(lw[sim][o], np.cumsum(wrs) / wrs.sum(), color=C_RW, label=r"$\sum w R$ (reweighted sim)")
    axs[0].plot(lw[sim][o], frac, color="gray", ls="--", label="event count")
    axs[0].set_xlabel(r"$\log R(x)$"), axs[0].set_ylabel("cumulative fraction"), axs[0].legend(fontsize=8, frameon=False)
    axs[1].hist(np.log10(np.abs(w[sim] * R[sim])), 100, histtype="step", color=C_RW, label=r"$|wR|$ sim")
    axs[1].hist(np.log10(np.abs(w[sim])), 100, histtype="step", color=C_SIM, label=r"$|w|$ sim")
    axs[1].hist(np.log10(np.abs(w[dat])), 100, histtype="step", color=C_DAT, label=r"$|w|$ data")
    axs[1].set_yscale("log"), axs[1].set_xlabel(r"$\log_{10}$ |event weight|"), axs[1].set_ylabel("Entries")
    axs[1].legend(fontsize=8, frameon=False)
    fig.tight_layout(), pdf.savefig(fig), plt.close(fig)

    # 4+. what the tail events look like (absolute yields: sim, sim x R, data)
    obs = [("mu_pt", r"$p_{T,\mu}$ [GeV]", True), ("mu_eta", r"$\eta_\mu$", False), ("mu_e", r"$E_\mu$ [GeV]", True),
           ("j1_pt", r"$p_{T,j1}$ [GeV]", True), ("j2_pt", r"$p_{T,j2}$ [GeV]", True), ("j3_pt", r"$p_{T,j3}$ [GeV]", True),
           ("j4_pt", r"$p_{T,j4}$ [GeV]", True), ("j1_eta", r"$\eta_{j1}$", False), ("j1_e", r"$E_{j1}$ [GeV]", True),
           ("b1_pt", r"$p_{T,b1}$ [GeV]", True), ("met", r"$E_T^\mathrm{miss}$ [GeV]", True),
           ("ht", r"$H_T$ (jets) [GeV]", True), ("n_jets", r"$N_\mathrm{jets}$ (diagnostic)", False),
           ("n_b", r"$N_b$ (diagnostic)", False)]
    for level, k in (("reco", kx), ("particle level", kz)):
        for name, m in regions.items():
            fig, axs = plt.subplots(3, 5, figsize=(17, 9.5))
            for ax, (o_, lab, logb) in zip(axs.flat, obs):
                v = k[o_]
                ok_all = np.isfinite(v) & ((v > 0) if logb else True)
                if o_ in ("n_jets", "n_b"):
                    b = np.arange(-0.5, 11.5)
                elif logb:
                    b = np.geomspace(*np.quantile(v[ok_all], [1e-3, 1 - 1e-3]), 31)
                else:
                    b = np.linspace(*np.quantile(v[ok_all], [1e-3, 1 - 1e-3]), 31)
                s, d = m & sim & ok_all, m & dat & ok_all
                ax.hist(v[s], b, weights=w[s], histtype="step", color=C_SIM, lw=1.4, label="Pythia (sim)")
                ax.hist(v[s], b, weights=(w * R)[s], histtype="step", color=C_RW, lw=1.4, label=r"Pythia $\times R$")
                hd, _ = np.histogram(v[d], b, weights=w[d])
                ed = np.sqrt(np.histogram(v[d], b, weights=w[d] ** 2)[0])
                c = 0.5 * (b[1:] + b[:-1]) if not logb else np.sqrt(b[1:] * b[:-1])
                ax.errorbar(c, hd, yerr=ed, fmt="o", ms=2.5, color=C_DAT, label="Herwig (data)")
                if logb:
                    ax.set_xscale("log")
                ax.set_xlabel(lab, fontsize=9), ax.set_ylabel("Events", fontsize=8), ax.tick_params(labelsize=7)
            # last panel: tW share / judge score of the region
            ax = axs.flat[len(obs)]
            if lz is not None and level == "particle level":
                bz = np.linspace(-1.5, 1.5, 61)
                ax.hist(lz[m & sim], bz, weights=w[m & sim], histtype="step", color=C_SIM, lw=1.4)
                ax.hist(lz[m & dat], bz, weights=w[m & dat], histtype="step", color=C_DAT, lw=1.4)
                ax.set_xlabel(r"judge $\log R(z)$ (sim / data)", fontsize=9)
            else:
                tw = m & sim & np.isin(dsid, TW_DSIDS)
                ax.bar([0, 1], [w[m & sim & ~np.isin(dsid, TW_DSIDS)].sum(), w[tw].sum()], color=C_SIM)
                ax.set_xticks([0, 1], [r"$t\bar t$", "tW"]), ax.set_ylabel("Events (sim)", fontsize=8)
            axs.flat[0].legend(fontsize=7, frameon=False)
            fig.suptitle(f"{level}: {name}   ({(m & sim).sum()} sim / {(m & dat).sum()} data events)", fontsize=11)
            fig.tight_layout(), pdf.savefig(fig), plt.close(fig)

    # response near the thresholds: reco/particle-level ratio of the muon and leading jets
    fig, axs = plt.subplots(1, 4, figsize=(17, 4))
    for ax, (o_, lab) in zip(axs, (("mu_pt", r"$\mu$"), ("j1_pt", "j1"), ("j3_pt", "j3"), ("met", "MET"))):
        r_ = np.divide(kx[o_], kz[o_], out=np.full_like(kx[o_], np.nan), where=kz[o_] > 0)
        b = np.linspace(0.3, 2.0, 69)
        for (name, m), col in zip(regions.items(), ("#3A86FF", "gray", C_RW)):
            s = m & sim & np.isfinite(r_)
            ax.hist(r_[s], b, weights=np.abs(w[s]) / np.abs(w[s]).sum(), histtype="step", lw=1.4, color=col,
                    label=name.split(" (")[0])
        ax.set_xlabel(f"{lab}: reco / particle-level $p_T$ (sim)", fontsize=9), ax.set_ylabel("fraction (unit area, shape only)", fontsize=8)
        ax.set_yscale("log")
    axs[0].legend(fontsize=8, frameon=False)
    fig.suptitle("detector response of the tail events (pT-ordered objects, not matched)", fontsize=10)
    fig.tight_layout(), pdf.savefig(fig), plt.close(fig)
    pdf.close()

    # ---------------- event dump ----------------
    def dump(idx, title):
        out = ["", title, f"{'log R':>7s} {'judge':>6s} {'w':>9s} {'dsid':>6s} {'eventNumber':>12s} | reco: mu pt/eta, MET, "
                          f"jets pt/eta[b]  ||  particle level: mu pt, MET, jets pt[b]"]
        for i in idx:
            jr = " ".join(f"{np.hypot(*x[i, 2 + j, 1:3]):.0f}/{np.arcsinh(x[i, 2 + j, 3] / np.hypot(*x[i, 2 + j, 1:3])):+.1f}"
                          f"{'b' if tag[i, j] else ''}" for j in range(mx[i, 2:].sum()))
            jz = " ".join(f"{np.hypot(*z[i, 2 + j, 1:3]):.0f}{'b' if ghost_b[i, j] else ''}" for j in range(mz[i, 2:].sum()))
            out.append(f"{lw[i]:7.2f} {lz[i] if lz is not None else np.nan:6.2f} {w[i]:9.3g} {dsid[i]:6d} {evn[i]:12d} | "
                       f"{kx['mu_pt'][i]:.0f}/{kx['mu_eta'][i]:+.1f}, {kx['met'][i]:.0f}, {jr}  ||  "
                       f"{kz['mu_pt'][i]:.0f}, {kz['met'][i]:.0f}, {jz}")
        return out

    isim = np.flatnonzero(sim)
    o = isim[np.argsort(lw[sim])]
    lines += dump(o[: args.n_dump], f"--- {args.n_dump} sim events with the SMALLEST R ---")
    lines += dump(o[::-1][: args.n_dump], f"--- {args.n_dump} sim events with the LARGEST R ---")
    idat = np.flatnonzero(dat)
    lines += dump(idat[np.argsort(lw[dat])[::-1][: args.n_dump]], f"--- {args.n_dump} data events with the LARGEST R ---")
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print(f"\nWrote {args.out}/extreme_weights.pdf and summary.txt")


if __name__ == "__main__":
    main()
