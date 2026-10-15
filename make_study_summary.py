"""
Summary figures of the SALT / LGATr classifier and AUSSIE studies
(Oct 2026), built only from saved outputs (no inference):

  1  SALT hyperparameter sweep (2M events, 3 jets; in-run test split)
  2  data size x jet multiplicity scan (held-out set)
  3  step 1: SALT vs LGATr classifiers, 5 repeats + ensembles (held-out)
  4  step 2: SALT vs LGATr AUSSIE unfolding (held-out)
  5  origin of the training-induced fluctuations (step 1 vs step 2)
  6  noise reduction by classifier ensembling
  7  ttbar-only simulation test of the n_jets non-closure
  8  training cost

Inputs: runs/heldout_eval/{scan,reps,unf,unf_ens,ensemble_noise,
unf_ttbar,cls_ttbar}/summary.json, run checkpoints and aussie.log files.

Usage:
    python make_study_summary.py --out runs/heldout_eval/study_summary
"""

import argparse
import glob
import json
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_pdf import PdfPages

EVAL = "runs/heldout_eval"
C = {  # consistent colors across all figures
    "salt": "#009826", "lgatr": "#13b2b7", "salt_unf": "#E0A800", "lgatr_unf": "#6A4C93",
    "salt_ens": "#3A86FF", "sim": "#B22222", "ref": "#555555",
}


def load(name):
    path = os.path.join(EVAL, name, "summary.json")
    return json.load(open(path)) if os.path.exists(path) else None


def rows_matching(summary, pattern):
    return [r for r in summary["rows"] if re.search(pattern, r["run"])]


def val(r, key):
    """(value, stat. error) of a row entry"""
    v = r[key]
    return (v[0], v[1]) if isinstance(v, list) else (v, 0.0)


def train_hours(run_glob):
    hours = []
    for log in glob.glob(os.path.join(run_glob, "aussie.log")):
        m = re.findall(r"Finished training \d+ epochs after (?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", open(log, errors="ignore").read())
        if m:
            h, mi, s = (int(x or 0) for x in m[-1])
            hours.append(h + mi / 60 + s / 3600)
    return hours


def finish(fig, pdf, out, name, title, takeaway):
    fig.suptitle(title, fontsize=13, fontweight="bold", x=0.02, ha="left", y=0.995)
    fig.text(0.02, 0.945, takeaway, fontsize=9, ha="left", va="top", style="italic", color="#333333", wrap=True)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    pdf.savefig(fig)
    fig.savefig(os.path.join(out, "png", f"{name}.png"), dpi=130)
    plt.close(fig)


def scatter_group(ax, x, rows, key, color, marker="o", label=None, jitter=0.06):
    vals = np.array([val(r, key) for r in rows])
    xs = x + np.linspace(-jitter * (len(rows) - 1) / 2, jitter * (len(rows) - 1) / 2, len(rows))
    ax.errorbar(xs, vals[:, 0], yerr=vals[:, 1], fmt=marker, color=color, ms=5, capsize=2,
                lw=1, label=label, alpha=0.9)
    return vals[:, 0]


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------

def fig_sweep(pdf, out):
    runs = {"LGATr\n(pretrained)": "runs/classify_wwbb/2026-09-21_10-48-40",
            "first SALT\nattempt": "runs/classify_wwbb/2026-10-01_14-22-02",
            "run A": "runs/cls_wwbb_salt_edges/2026-10-01_14-45-46"}
    for d in sorted(glob.glob("runs/sweep_salt_*/*/")):
        if "pretrain/" not in d:
            runs[d.split("/")[1].replace("sweep_salt_", "")] = d.rstrip("/")
    names, vloss, chi2 = [], [], []
    for n, d in runs.items():
        try:
            v = torch.load(os.path.join(d, "model.pt"), weights_only=False, map_location="cpu")["val_losses"]
            m = np.load(os.path.join(d, "plots/metrics.npz"), allow_pickle=True)
        except FileNotFoundError:
            continue
        names.append(n)
        vloss.append(v.min())
        chi2.append(np.nanmean(m["observables_x/chi2/Classifier"]))
    names, vloss, chi2 = np.array(names), np.array(vloss), np.array(chi2)
    colors = [C["lgatr"] if "LGATr" in n else "#999999" if "first" in n else C["salt"] for n in names]

    noise = abs(vloss[names == "base"][0] - vloss[names == "run A"][0]) if "base" in names else None
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    x = np.arange(len(names))
    dv = (vloss - vloss.min()) * 1e5
    ymax = 20
    axes[0].scatter(x, np.minimum(dv, ymax * 0.95), c=colors, s=40, zorder=3)
    for xi, d in zip(x, dv):
        if d > ymax:
            axes[0].annotate(f"{d:.0f} (off scale)", (xi, ymax * 0.95), xytext=(6, -12),
                             textcoords="offset points", fontsize=7, color="#666666")
    axes[0].set_ylim(-1, ymax)
    if noise is not None:
        axes[0].axhspan(0, noise * 1e5, color="#cccccc", alpha=0.5, label="run-to-run noise (run A vs. base)")
        axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_ylabel(r"best val. loss $-$ min  [$10^{-5}$]")
    axes[1].bar(x, chi2, color=colors)
    axes[1].axhline(1, color="k", ls="--", lw=1)
    axes[1].set_ylabel(r"reco $\chi^2/N$ (mean over 13 obs., in-run test split)")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    finish(fig, pdf, out, "1_sweep", "1  SALT hyperparameter sweep (2M events, 3 jets)",
           "All SALT variants (lr, dropout, size, edges, batch, pretraining) lie within ~2x the run-to-run noise "
           "(estimated from only two identical runs); the reworked SALT clearly beats the first attempt and is "
           "close to pretrained LGATr. Pretraining gives the best SALT run.")


def fig_scan(pdf, out):
    s = load("scan")
    if s is None:
        return
    cfg = {(n, j): rows_matching(s, f"n{n}M_j{j}/")[0] for n in (2, 10) for j in (3, 10)}
    ref = rows_matching(s, r"sim \(unweighted\)")[0]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, key, lab in ((axes[0], "bce", "held-out BCE (offset-calibrated)"), (axes[1], "auc", "held-out AUC")):
        for i, j in enumerate((3, 10)):
            ys = [val(cfg[(n, j)], key)[0] for n in (2, 10)]
            ax.bar(np.arange(2) + (i - 0.5) * 0.35, ys, 0.35, label=f"{j} jets",
                   color=["#9ccf9c", C["salt"]][i])
        ax.set_xticks(range(2))
        ax.set_xticklabels(["2M events", "10M events"])
        ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].axhline(val(ref, "bce")[0], color=C["sim"], ls="--", lw=1, label="no reweighting")
    axes[0].set_ylim(min(val(cfg[(10, 10)], "bce")[0], 0.2624) - 2e-4, val(ref, "bce")[0] + 2e-4)
    axes[1].set_ylim(0.5, 0.565)
    labels, ys, es = [], [], []
    for (n, j), r in cfg.items():
        labels.append(f"{n}M, {j} jets")
        v, e = val(r, "reco_njets")
        ys.append(v), es.append(e)
    labels.append("unweighted sim")
    v, e = val(ref, "reco_njets")
    ys.append(v), es.append(e)
    axes[2].bar(range(len(ys)), ys, yerr=es, capsize=3,
                color=["#9ccf9c", C["salt"], "#9ccf9c", C["salt"], C["sim"]])
    axes[2].set_yscale("log")
    axes[2].axhline(1, color="k", ls="--", lw=1)
    axes[2].set_xticks(range(len(ys)))
    axes[2].set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    axes[2].set_ylabel(r"reco $N_\mathrm{jets}$ $\chi^2/N$")
    finish(fig, pdf, out, "2_scan", "2  Data size x jet multiplicity (SALT, held-out set)",
           "Using 10 instead of 3 jets lets the classifier see jet multiplicity (chi2 216 -> 1-3); "
           "10M instead of 2M events improves BCE/AUC further. Both are kept for all later studies.")


def fig_step1(pdf, out):
    s = load("reps")
    if s is None:
        return
    groups = {"SALT": (rows_matching(s, r"rep_salt_rep\d"), rows_matching(s, r"rep_salt \[ens"), C["salt"]),
              "LGATr": (rows_matching(s, r"rep_lgatr_rep\d"), rows_matching(s, r"rep_lgatr \[ens"), C["lgatr"])}
    panels = [("bce", "held-out BCE (offset-cal.)"), ("auc", "held-out AUC"),
              ("reco_kin", r"reco $\chi^2/N$ (13 kin. obs.)"), ("truth_kin", r"truth $\chi^2/N$ (13 kin. obs.)"),
              ("truth_njets", r"truth $N_\mathrm{jets}$ $\chi^2/N$")]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 4.6))
    for ax, (key, lab) in zip(axes, panels):
        for i, (g, (singles, ens, col)) in enumerate(groups.items()):
            v = scatter_group(ax, i, singles, key, col, label="single runs" if i == 0 else None)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=col, lw=2)
            if ens:
                ax.errorbar(i + 0.32, val(ens[0], key)[0], yerr=val(ens[0], key)[1], fmt="*", ms=12,
                            color=col, mec="k", capsize=2, label="ensemble of 5" if i == 0 else None)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(list(groups))
        ax.set_xlim(-0.6, 1.7)
        ax.set_title(lab, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    finish(fig, pdf, out, "3_step1", "3  Step 1: SALT vs LGATr classifiers (10M events, 10 jets, 5 repeats each)",
           "Every SALT repeat beats every LGATr repeat in BCE/AUC; SALT repeats scatter 2-3x less. "
           "Ensembling (stars) improves both. Bars: paired-bootstrap stat. error; lines: mean.")


def fig_step2(pdf, out):
    s, se, sr = load("unf"), load("unf_ens"), load("reps")
    if s is None:
        return
    groups = [
        ("SALT AUSSIE\n(single cls.)", rows_matching(s, r"unfrep_salt_cls\d_rep1"), C["salt_unf"]),
        ("LGATr AUSSIE\n(single cls.)", rows_matching(s, r"unfrep_lgatr_cls\d_rep1"), C["lgatr_unf"]),
        ("SALT AUSSIE\n(5-cls. ensemble)", rows_matching(se, r"unfens_salt_e\d") if se else [], C["salt_ens"]),
    ]
    ref_cls = {k: np.mean([val(r, k)[0] for r in rows_matching(sr, r"rep_salt_rep\d")]) for k in
               ("truth_kin", "truth_njets")} if sr else {}
    sim = rows_matching(s, r"sim \(unweighted\)")[0]
    panels = [("truth_kin", r"truth $\chi^2/N$ (13 kin. obs.)"), ("truth_njets", r"truth $N_\mathrm{jets}$ $\chi^2/N$"),
              ("reco_kin", r"reco push-forward $\chi^2/N$ (kin.)"), ("reco_njets", r"reco push-forward $N_\mathrm{jets}$ $\chi^2/N$")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (key, lab) in zip(axes, panels):
        for i, (g, rows, col) in enumerate(groups):
            if not rows:
                continue
            v = scatter_group(ax, i, rows, key, col)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=col, lw=2)
        if key in ref_cls:
            ax.axhline(ref_cls[key], color=C["salt"], ls=":", lw=1.5, label="SALT classifier weights (step 1 only)")
        ax.axhline(1, color="k", ls="--", lw=0.8)
        ax.text(0.98, 0.98, f"unweighted sim: {val(sim, key)[0]:.3g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color=C["sim"])
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels([g[0] for g in groups], fontsize=7)
        ax.set_title(lab, fontsize=9)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False, loc="lower left")
    finish(fig, pdf, out, "4_step2", "4  Step 2: AUSSIE unfolding, SALT vs LGATr (held-out set, Herwig truth as target)",
           "SALT unfolds the kinematic observables better, LGATr the jet multiplicity. N_jets is over-corrected by all "
           "variants (truth chi2 65-92 vs 16 for plain classifier weights) and does not close at reco level either. "
           "Ensembled classifiers improve SALT AUSSIE and shrink its spread.")


def fig_fluct(pdf, out):
    s = load("unf")
    if s is None:
        return
    fr, obs = s["fluctuation_ratio"], [o.replace("_truth", "") for o in s["observables_z"]]
    order = [("salt unf-varied", "SALT: unfolder retrained", "#f3d27a"),
             ("salt cls-varied", "SALT: classifier retrained", C["salt_unf"]),
             ("lgatr unf-varied", "LGATr: unfolder retrained", "#b9a6d3"),
             ("lgatr cls-varied", "LGATr: classifier retrained", C["lgatr_unf"])]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    x = np.arange(len(obs))
    for i, (k, lab, col) in enumerate(order):
        ax.bar(x + (i - 1.5) * 0.2, fr[k], 0.2, label=lab, color=col)
    ax.axhline(1, color="k", ls="--", lw=1, label="= statistical error")
    ax.set_xticks(x)
    ax.set_xticklabels(obs, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("per-bin spread across repeats / stat. error\n(median over truth bins)")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    finish(fig, pdf, out, "5_fluctuations", "5  Where does the training-induced spread of AUSSIE come from?",
           "Retraining only the unfolder (light bars) moves the result by ~0.1-0.4 stat. errors; retraining the "
           "classifier (dark bars) by ~0.5-2 stat. errors. The step-1 classifier dominates the training uncertainty.")


def fig_ensemble(pdf, out):
    s = load("ensemble_noise")
    if s is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1.1, 1]})
    metrics = [("bin_spread_over_stat", "per-bin spread"), ("chi2_kin_std", r"std $\chi^2$ kin."),
               ("chi2_njets_std", r"std $\chi^2$ $N_\mathrm{jets}$")]
    labels, ratios, errs, cols = [], [], [], []
    for title, col in (("step 1: SALT classifier", C["salt"]), ("step 2: SALT AUSSIE", C["salt_unf"])):
        d = s[title]
        rel = np.hypot(1 / np.sqrt(2 * (d["n_singles"] - 1)), 1 / np.sqrt(2 * (d["n_ensembles"] - 1)))
        for lvl in ("truth", "reco"):
            for key, lab in metrics:
                r = d["ensembles"][lvl][key] / d["singles"][lvl][key]
                labels.append(f"{title.split(':')[0]}, {lvl}: {lab}")
                ratios.append(r), errs.append(r * rel), cols.append(col)
    y = np.arange(len(labels))[::-1]
    axes[0].errorbar(ratios, y, xerr=errs, fmt="none", ecolor="#777777", capsize=2)
    axes[0].scatter(ratios, y, c=cols, s=40, zorder=3)
    axes[0].axvline(1 / np.sqrt(5), color="k", ls="--", lw=1, label=r"$1/\sqrt{5}$ (independent members)")
    axes[0].axvline(1, color=C["sim"], ls=":", lw=1, label="no reduction")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7)
    axes[0].set_xlabel("spread of 5-member ensembles / spread of single runs")
    axes[0].set_xlim(0, 1.4)
    axes[0].legend(fontsize=7, frameon=False, loc="lower right")
    axes[0].grid(axis="x", alpha=0.3)

    d = s["step 2: SALT AUSSIE"]
    obs = [o.replace("_truth", "") for o in (load("unf") or {}).get("observables_z", [])] or \
        [str(i) for i in range(len(d["singles"]["truth"]["bin_spread_over_stat_per_obs"]))]
    x = np.arange(len(obs))
    axes[1].bar(x - 0.2, d["singles"]["truth"]["bin_spread_over_stat_per_obs"], 0.4,
                color=C["salt_unf"], label="AUSSIE on single classifiers (n=5)")
    axes[1].bar(x + 0.2, d["ensembles"]["truth"]["bin_spread_over_stat_per_obs"], 0.4,
                color=C["salt_ens"], label="AUSSIE on 5-cls. ensembles (n=3)")
    axes[1].axhline(1, color="k", ls="--", lw=1)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(obs, rotation=40, ha="right", fontsize=7)
    axes[1].set_ylabel("truth per-bin spread / stat. error")
    axes[1].legend(fontsize=7, frameon=False)
    axes[1].grid(axis="y", alpha=0.3)
    finish(fig, pdf, out, "6_ensembling", "6  Reducing the step-1 noise: classifier ensembles (SALT, K=5)",
           "Ensembling reduces the run-to-run spread to ~0.2-0.5x, consistent with 1/sqrt(5). The training "
           "spread of the final AUSSIE result drops from ~0.9 to ~0.3 statistical errors per bin.")


def fig_ttbar(pdf, out):
    su, sc, sr, s = load("unf_ttbar"), load("cls_ttbar"), load("reps"), load("unf")
    if su is None or sc is None:
        return
    nom_sim = rows_matching(s, r"sim \(unweighted\)")[0]
    tt_sim = rows_matching(su, r"sim \(unweighted\)")[0]
    nom_cls = rows_matching(sr, r"rep_salt_rep\d")
    nom_unf = rows_matching(s, r"unfrep_salt_cls\d_rep1")
    tt_cls = rows_matching(sc, r"tt_salt_cls")[0]
    tt_unf = rows_matching(su, r"unftt_salt")[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, key, lab in ((axes[0], "truth_njets", r"truth $N_\mathrm{jets}$ $\chi^2/N$"),
                         (axes[1], "reco_njets", r"reco $N_\mathrm{jets}$ $\chi^2/N$ (push-forward for AUSSIE)")):
        stages = ["unweighted sim", "classifier weights", "AUSSIE"]
        nom = [val(nom_sim, key)[0], np.mean([val(r, key)[0] for r in nom_cls]), np.mean([val(r, key)[0] for r in nom_unf])]
        nom_e = [val(nom_sim, key)[1], np.std([val(r, key)[0] for r in nom_cls], ddof=1),
                 np.std([val(r, key)[0] for r in nom_unf], ddof=1)]
        tt = [val(tt_sim, key)[0], val(tt_cls, key)[0], val(tt_unf, key)[0]]
        tt_e = [val(tt_sim, key)[1], val(tt_cls, key)[1], val(tt_unf, key)[1]]
        x = np.arange(3)
        ax.bar(x - 0.18, nom, 0.36, yerr=nom_e, capsize=3, color=C["salt_unf"],
               label=r"sim = Pythia $t\bar{t}$ + single top (5 runs: mean $\pm$ std)")
        ax.bar(x + 0.18, tt, 0.36, yerr=tt_e, capsize=3, color="#7a5c00",
               label=r"sim = Pythia $t\bar{t}$ only (1 run, $\pm$ stat.)")
        ax.set_yscale("log")
        ax.axhline(1, color="k", ls="--", lw=1)
        ax.set_xticks(x)
        ax.set_xticklabels(stages)
        ax.set_ylabel(lab)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    finish(fig, pdf, out, "7_ttbar", "7  Is the N_jets over-correction caused by single top in the simulation?",
           "No: removing single top reduces the initial Pythia/Herwig N_jets mismatch (391 -> 237) but the AUSSIE "
           "result is unchanged (90 vs 92). The non-closure persists at reco level -> points to step-2 optimisation.")


def fig_cost(pdf, out):
    items = [("SALT classifier", "runs/rep_salt_rep*/*", C["salt"]),
             ("LGATr classifier", "runs/rep_lgatr_rep*/*", C["lgatr"]),
             ("SALT AUSSIE\n(single cls.)", "runs/unfrep_salt_cls*/*", C["salt_unf"]),
             ("LGATr AUSSIE\n(single cls.)", "runs/unfrep_lgatr_cls*/*", C["lgatr_unf"]),
             ("SALT AUSSIE\n(5-cls. ensemble)", "runs/unfens_salt_e*/*", C["salt_ens"])]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    mean_h = {}
    for i, (lab, g, col) in enumerate(items):
        h = train_hours(g)
        if h:
            mean_h[lab] = np.mean(h)
            ax.scatter(np.full(len(h), i) + np.linspace(-0.12, 0.12, len(h)), h, color=col, s=30, zorder=3)
            ax.hlines(np.mean(h), i - 0.25, i + 0.25, color=col, lw=2)
            ax.text(i + 0.3, np.mean(h), f"{np.mean(h):.1f} h", va="center", fontsize=8)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels([x[0] for x in items], fontsize=8)
    ax.set_ylabel("training time per run [h]  (1 H200, partly shared)")
    ax.grid(axis="y", alpha=0.3)
    r = lambda a, b: mean_h.get(a, np.nan) / mean_h.get(b, np.nan)
    finish(fig, pdf, out, "8_cost", "8  Training cost (10M events, 10 jets)",
           f"SALT is ~{r('LGATr classifier', 'SALT classifier'):.0f}x cheaper than LGATr in step 1 and "
           f"~{r(items[3][0], items[2][0]):.0f}x in step 2. An ensemble-based SALT AUSSIE costs 5 classifier "
           f"trainings (in parallel) + one ~{mean_h.get(items[4][0], np.nan):.0f} h unfolder.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(EVAL, "study_summary"))
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, "png"), exist_ok=True)
    plt.rcParams.update({"font.size": 9})
    with PdfPages(os.path.join(args.out, "study_summary.pdf")) as pdf:
        for f in (fig_sweep, fig_scan, fig_step1, fig_step2, fig_fluct, fig_ensemble, fig_ttbar, fig_cost):
            print(f"  {f.__name__}")
            f(pdf, args.out)
    print(f"Wrote {args.out}/study_summary.pdf and png/")


if __name__ == "__main__":
    main()
