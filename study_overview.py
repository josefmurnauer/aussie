"""
One-PDF overview of the recent studies from their summary.json files (runs/heldout_eval/summary_oct26):

  selection cuts / acceptance + efficiency : plot_effake_clean.py outputs sel40, sel35, sel30, sel25, sel25_tttw
  background subtraction                   : bkg_subtraction_test.py output bkg
  track studies                            : plot_repeat_summary.py outputs trk25, trk40

Per study: heatmap of the particle-level chi2/N per low-level observable (absolute-yield chi2 = mean squared pull for the
acceptance/efficiency and background studies; chi2 of plot_repeat_summary.py for the track studies)
and a panel with the overall-performance numbers (weighted AUCs Herwig vs reweighted Pythia, 0.5 =
indistinguishable; yields). chi2 values are only comparable within a study (different held-out sets).

Usage:
    python study_overview.py --dir runs/heldout_eval/summary_oct26
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

from flavour_observables import lowlevel_observables

OBS = [o.name for o in lowlevel_observables("truth")]
SEL = [("sel40", "40 GeV"), ("sel35", "35 GeV"), ("sel30", "30 GeV"), ("sel25", "25 GeV"), ("sel25_tttw", "25 GeV, ttbar + tW")]
UNF = "Unfolded (matched + misses)"
BKG = [("psub", "particle-level sub."), ("recosub", "reco-level sub."), ("sigonly", "no background")]


def load(d, name):
    p = os.path.join(d, name, "summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def heatmap(ax, values, cols, title):
    v = np.array([[values[c].get(o, np.nan) for c in cols] for o in OBS], dtype=float)
    im = ax.imshow(v, aspect="auto", cmap="RdYlGn_r", norm=LogNorm(vmin=0.5, vmax=max(np.nanmax(v), 10)))
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                ax.text(j, i, f"{v[i, j]:.1f}", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(OBS)), [o.replace("_truth", "") for o in OBS], fontsize=8)
    ax.set_title(title, fontsize=10)
    plt.colorbar(im, ax=ax, label=r"$\chi^2/N$", fraction=0.04)


def bars(ax, rows, cols, title, ref=0.5, xlabel="weighted AUC"):
    """rows: {series label: {col: value}}"""
    y = np.arange(len(cols))
    h = 0.8 / max(len(rows), 1)
    for k, (lab, vals) in enumerate(rows.items()):
        x = [vals.get(c, np.nan) for c in cols]
        ax.barh(y + (k - (len(rows) - 1) / 2) * h, np.array(x) - ref, left=ref, height=h, label=lab)
        for yi, xi in zip(y + (k - (len(rows) - 1) / 2) * h, x):
            if np.isfinite(xi):
                ax.text(xi, yi, f" {xi:.4f}", va="center", fontsize=6)
    ax.axvline(ref, color="gray", lw=1)
    ax.set_yticks(y, cols, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/heldout_eval/summary_oct26")
    args = ap.parse_args()
    out = os.path.join(args.dir, "overview.pdf")
    with PdfPages(out) as pdf:
        def save(fig):
            pdf.savefig(fig)
            fig.savefig(os.path.join(args.dir, f"overview_{pdf.get_pagecount()}.png"), dpi=100)
        # ---- selection cuts with acceptance + efficiency
        sel = {lab: load(args.dir, k) for k, lab in SEL}
        sel = {k: v for k, v in sel.items() if v}
        if sel:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw=dict(width_ratios=[1.3, 1]))
            cols = list(sel)
            vals = {c: {o: sel[c]["chi2"][o][UNF]["abs"] for o in OBS if o in sel[c]["chi2"]} for c in cols}
            vals_prior = {c + " prior": {o: sel[c]["chi2"][o]["Prior (Pythia)"]["abs"] for o in OBS if o in sel[c]["chi2"]}
                          for c in cols}
            heatmap(a1, {**vals, **vals_prior}, cols + [c + " prior" for c in cols],
                    "Selection cuts (acceptance + efficiency, Herwig ttbar):\n$\\chi^2/N$ (absolute yields), unfolded (matched + misses) and prior")
            bars(a2, {"reco log $R_\\theta(x)$, prior": {c: sel[c]["auc_x_prior"] for c in cols},
                      "reco log $R_\\theta(x)$, unfolded": {c: sel[c]["auc_x"] for c in cols},
                      "log $\\nu(z)$, prior": {c: sel[c]["auc_z_prior"] for c in cols},
                      "log $\\nu(z)$, unfolded": {c: sel[c]["auc_z"] for c in cols}},
                 cols, "AUC Herwig vs Pythia")
            a2.set_yticks(range(len(cols)), [f"{c}\nyield ratio {sel[c]['yield_ratio']:.4f}" for c in cols], fontsize=8)
            fig.tight_layout()
            save(fig)
            plt.close(fig)

        # ---- background subtraction
        bkg = load(args.dir, "bkg")
        if bkg:
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 8), gridspec_kw=dict(width_ratios=[1, 1]))
            cols = [lab for k, lab in BKG]
            vals = {lab: {o: bkg["chi2"][o][k]["chi2_abs"] for o in OBS if o in bkg["chi2"]} for k, lab in BKG}
            heatmap(a1, vals, cols, "Background subtraction (signal estimate vs truth):\n$\\chi^2/N$ (absolute yields)")
            y_any = next(o for o in OBS if o in bkg["chi2"])
            bars(a2, {"reco log $R_\\theta(x)$, prior": {lab: bkg["auc"][k]["x_prior"] for k, lab in BKG},
                      "reco log $R_\\theta(x)$, unfolded": {lab: bkg["auc"][k]["x"] for k, lab in BKG},
                      "log $\\nu(z)$, prior": {lab: bkg["auc"][k]["z_prior"] for k, lab in BKG},
                      "log $\\nu(z)$, signal estimate": {lab: bkg["auc"][k]["z"] for k, lab in BKG}},
                 cols, "AUC Herwig vs Pythia")
            a2.set_yticks(range(len(cols)), [f"{lab}\nyield ratio {bkg['chi2'][y_any][k]['yield_ratio']:.4f}"
                                             for k, lab in BKG], fontsize=8)
            fig.tight_layout()
            save(fig)
            plt.close(fig)

        # ---- track studies
        for name, title in (("trk25_fid", "Track studies, 25 GeV, same fiducial definition as 40 GeV (matched)"),
                            ("trk25", "Track studies, 25 GeV, matched WITHOUT the particle-level b-jet requirement (superseded)"),
                            ("trk40", "Track studies, 40 GeV selection (matched)"),
                            ("trkcut40", "Tightened tracks (pT > 10 GeV, |z0 sin theta| < 3 mm), 40 GeV (matched)"),
                            ("reg40", "Unfolder regularisation, 40 GeV, no tracks (matched)"),
                            ("regtrk40", "Unfolder regularisation, 40 GeV, with tracks (matched)"),
                            ("regcv40", "Targeted regularisation Var(log nu | R_theta), 40 GeV (matched)"),
                            ("swap40", "Swap test: Herwig reweighted to Pythia, 40 GeV (matched)")):
            t = load(args.dir, name)
            if not t:
                continue
            cols = [c for c in t["chi2"][OBS[0]] if c != "prior"] + ["prior"]
            vals = {c: {o: t["chi2"][o][c] for o in OBS if o in t["chi2"]} for c in cols}
            fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 8), gridspec_kw=dict(width_ratios=[1.4, 1]))
            heatmap(a1, vals, cols, f"{title}:\n$\\chi^2/N$ particle level (mean over repeats)")
            groups = cols[:-1]
            rows = {"reco log $R_\\theta(x)$ (own classifier)": t["auc_x"], "log $\\nu(z)$ (own unfolder)": t["auc_z"]}
            for jname, aucs in (t.get("auc_judges") or ({"judge": t["auc_judge"]} if t.get("auc_judge") else {})).items():
                rows[f"judge log $R(z)$, {jname} (common)"] = aucs
            bars(a2, rows, groups + (["prior"] if t.get("auc_judge") else []), "AUC Herwig vs reweighted Pythia")
            fig.tight_layout()
            save(fig)
            plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
