"""
Jet response Pythia vs Herwig, per truth flavour (b / c / light+gluon).

Every particle-level jet (|eta| < 2.5) is matched to its closest reco jet
within DeltaR < 0.4. Per truth-pT bin:
  - reco efficiency : fraction of truth jets with a matched reco jet
                      (reco pT >= 20 GeV threshold included)
  - response        : median of pT_reco / pT_truth of matched jets
  - resolution      : half the 16-84% interval of pT_reco / pT_truth, / median
  - b-tag efficiency: fraction of matched jets with PCBT >= --wp
Weighted with weight_total_NOSYS. Only ttbar files by default, since the
Herwig pseudodata is ttbar only.

Usage:
    python b_response_study.py --num 3000000 --out runs/heldout_eval/b_response
"""

import argparse
import glob
import os

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from jet_matching_study import delta_r, jets_and_muon
from src.datasets.wwbb import (
    PARTICLE_BRANCHES, RECO_BRANCHES, RECO_BTAG_BRANCHES, TRUTH_FLAVOUR_BRANCHES,
    _load_arrays, _needed_columns,
)
from src.utils import plotting_atlasstyle as pa

PT_BINS = np.array([20, 25, 30, 40, 50, 70, 100, 150, 250, 500])
FLAVOURS = ("b", "c", "light")
SAMPLES = (("Pythia", "data/sim_trk/ttbar_pythia_*.parquet", "#B22222"),
           ("Herwig", "data/pseudodata_trk/ttbar_herwig_*.parquet", "black"))


def wquantile(v, w, qs):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    return np.interp(np.asarray(qs) * c[-1], c, v[o])


def load(pattern, num):
    cols = list(dict.fromkeys(
        _needed_columns(RECO_BRANCHES, include_weight=True) + _needed_columns(PARTICLE_BRANCHES)
        + [RECO_BTAG_BRANCHES["quantile"]] + list(TRUTH_FLAVOUR_BRANCHES.values())))
    a, _ = _load_arrays(sorted(glob.glob(pattern)), cols, num=num)
    reco, _ = jets_and_muon(a, RECO_BRANCHES)
    truth, mu_t = jets_and_muon(a, PARTICLE_BRANCHES)
    ok = np.ma.filled(np.isfinite(mu_t["eta"]), False)  # plain bool mask (muon eta can be masked)
    reco = {k: v[ok] for k, v in reco.items()}
    truth = {k: v[ok] for k, v in truth.items()}
    a = a[ok]
    reco["q"] = a[RECO_BTAG_BRANCHES["quantile"]]

    # closest reco jet for every truth jet
    pairs = ak.cartesian({"t": ak.zip(truth), "r": ak.zip(reco)}, axis=1, nested=True)
    dr = delta_r(pairs.t.eta, pairs.t.phi, pairs.r.eta, pairs.r.phi)
    best = ak.argmin(dr, axis=2, keepdims=True)
    matched = ak.fill_none(ak.firsts(dr[best], axis=2) < 0.4, False)
    r_pt = ak.fill_none(ak.firsts(pairs.r.pt[best], axis=2), np.nan)
    r_q = ak.fill_none(ak.firsts(pairs.r.q[best], axis=2), -9)

    is_b = a[TRUTH_FLAVOUR_BRANCHES["nghost_b"]] > 0
    lab = abs(a[TRUTH_FLAVOUR_BRANCHES["parton"]])
    flav = ak.where(is_b, 0, ak.where(lab == 4, 1, 2))
    w = ak.broadcast_arrays(a[RECO_BRANCHES["weight"]], truth["pt"])[0]
    f = lambda x: ak.to_numpy(ak.flatten(x))
    out = dict(pt=f(truth["pt"]), eta=f(truth["eta"]), flav=f(flav), matched=f(matched),
               r_pt=f(r_pt), q=f(r_q), w=f(w).astype(np.float64))
    central = np.abs(out["eta"]) < 2.5
    return {k: v[central] for k, v in out.items()}


def binned(d, fl, wp):
    rows = []
    for lo, hi in zip(PT_BINS[:-1], PT_BINS[1:]):
        s = (d["flav"] == fl) & (d["pt"] >= lo) & (d["pt"] < hi)
        m = s & d["matched"]
        if m.sum() < 100:
            rows.append({k: np.nan for k in ("eff", "eff_err", "resp", "resp_err", "res", "res_err", "btag", "btag_err",
                                             "tail", "tail_err")}
                        | {"n": int(s.sum())})
            continue
        w, wm = d["w"][s], d["w"][m]
        neff = wm.sum() ** 2 / max((wm**2).sum(), 1e-12)
        eff = wm.sum() / w.sum()
        r = d["r_pt"][m] / d["pt"][m]
        q16, q50, q84 = wquantile(r, wm, (0.16, 0.5, 0.84))
        sigma = 0.5 * (q84 - q16)
        btag = wm[d["q"][m] >= wp].sum() / wm.sum()
        n_eff_all = w.sum() ** 2 / (w**2).sum()
        tail = wm[r < 0.7].sum() / wm.sum()  # low-response tail (e.g. neutrinos from semileptonic b decays)
        rows.append(dict(
            eff=eff, eff_err=np.sqrt(eff * (1 - eff) / n_eff_all),
            resp=q50, resp_err=1.2533 * sigma / np.sqrt(neff),
            res=sigma / q50, res_err=sigma / q50 / np.sqrt(2 * neff),
            btag=btag, btag_err=np.sqrt(btag * (1 - btag) / neff),
            tail=tail, tail_err=np.sqrt(tail * (1 - tail) / neff), n=int(s.sum())))
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=3_000_000)
    ap.add_argument("--wp", type=int, default=4, help="b-tag: PCBT bin >= wp")
    ap.add_argument("--out", default="runs/heldout_eval/b_response")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {name: load(pat, args.num) for name, pat, _ in SAMPLES}
    res = {name: {fl: binned(d, i, args.wp) for i, fl in enumerate(FLAVOURS)} for name, d in data.items()}

    centers = np.sqrt(PT_BINS[1:] * PT_BINS[:-1])
    quantities = (("eff", "reco efficiency (matched, $p_T^{reco}\\geq$20 GeV)"),
                  ("resp", "median $p_T^{reco}/p_T^{truth}$"),
                  ("res", "resolution $\\sigma/\\mathrm{median}$"),
                  ("tail", "fraction with $p_T^{reco}/p_T^{truth} < 0.7$"),
                  ("btag", f"b-tag efficiency (PCBT$\\geq${args.wp})"))
    for fl in FLAVOURS:
        print(f"\n=== truth {fl} jets, |eta| < 2.5 (H - P differences in units of the combined stat. error)")
        print(f"{'pT bin':>10s}" + "".join(f"{q:>26s}" for q, _ in quantities))
        for i, (lo, hi) in enumerate(zip(PT_BINS[:-1], PT_BINS[1:])):
            cells = []
            for q, _ in quantities:
                p, h = res["Pythia"][fl][q][i], res["Herwig"][fl][q][i]
                e = np.hypot(res["Pythia"][fl][q + "_err"][i], res["Herwig"][fl][q + "_err"][i])
                cells.append(f"P {p:.3f} H {h:.3f} ({(h - p) / e:+5.1f})")
            print(f"{lo:4.0f}-{hi:<5.0f}" + "".join(f"{c:>26s}" for c in cells))

    with PdfPages(os.path.join(args.out, "b_response.pdf")) as pdf:
        for q, ylabel in quantities:
            for fl in FLAVOURS:
                fig, ax, rax = pa._make_main_ratio_axes(np.array([7, 7.0]), n_ratios=1)
                for name, _, color in SAMPLES:
                    r = res[name][fl]
                    ax.errorbar(centers, r[q], yerr=r[q + "_err"], fmt="o-", ms=4, lw=1.5, color=color,
                                label=f"{name} ttbar")
                p, h = res["Pythia"][fl], res["Herwig"][fl]
                ratio = h[q] / p[q]
                rerr = ratio * np.hypot(h[q + "_err"] / h[q], p[q + "_err"] / p[q])
                rax.axhline(1.0, color="gray", lw=1)
                rax.errorbar(centers, ratio, yerr=rerr, fmt="o-", ms=3, color="black")
                for a in (ax, rax):
                    a.semilogx()
                    a.set_xlim(PT_BINS[0], PT_BINS[-1])
                    for edge in (20,):
                        a.axvline(edge, color="gray", ls=":", lw=1)
                ax.set_ylabel(ylabel, fontsize=pa.AXIS_LABEL_FONTSIZE)
                rax.set_ylabel("Herwig / Pythia", fontsize=pa.AXIS_LABEL_FONTSIZE)
                lo, hi = np.nanmin(ratio - rerr), np.nanmax(ratio + rerr)
                pad = max(0.01, 0.15 * (hi - lo))
                rax.set_ylim(min(0.98, lo - pad), max(1.02, hi + pad))
                rax.set_xlabel(rf"truth {fl}-jet $p_T$ [GeV]", fontsize=pa.AXIS_LABEL_FONTSIZE)
                ymin, ymax = ax.get_ylim()
                ax.set_ylim(ymin, ymin + (ymax - ymin) * 1.6)
                ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, prune="lower"))
                ax.legend(loc="upper right", **pa.LEGEND_KWARGS)
                pa.add_atlas_label(ax, atlas_label="Simulation", subtext="Work in progress",
                                   atlas_second=rf"truth {fl} jets, $|\eta|<2.5$")
                pdf.savefig(fig)
                fig.savefig(os.path.join(args.out, f"{q}_{fl}.png"), dpi=110)
                plt.close(fig)
    print(f"\nWrote {args.out}/b_response.pdf")


if __name__ == "__main__":
    main()
