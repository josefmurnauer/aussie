"""Plots and summary of the binned unfolding (binned_tight.py) against AUSSIE (evaluate_tight.py).

  compare_<study>.pdf : per observable and setup: AUSSIE (band = its var: MC stat. of the held-out sim + repeat
                        spread), IBU and TUnfold (error bars = data statistics), prior; ratio to IBU
  model_binned.pdf    : Pythia vs Herwig unfolded with IBU and with TUnfold, per study
  generators_<study>.pdf : AUSSIE, IBU and TUnfold with both setups in one plot; ratios to Pythia IBU and
                        Herwig / Pythia per method (generator dependence); collapsed AUSSIE results left out
  summary.md          : total yields, chi2/N (absolute yields, src.utils.metrics.chi2_per_bin), tau, IBU convergence,
                        MC closure, prior cross-check

  python compare_binned.py --aussie ../results_prelim/aussie_hists.npz
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from binned_tight import IBU_DEFAULT, SETUPS, STUDIES, observable_pairs  # noqa: E402
from src.utils import plotting_atlasstyle as pa  # noqa: E402
from src.utils.metrics import chi2_per_bin  # noqa: E402

STUDY_LABEL = {"s1": "study 1: matched, W+jets subtracted", "s2": "study 2: matched, no subtraction",
               "s3a": "study 3a: fakes + misses, W+jets subtracted", "s3b": "study 3b: fakes + misses, no subtraction"}
SETUP_LABEL = {"pythia": "Pythia setup", "herwig": "Herwig setup"}
SETUP_COLOR = {"pythia": "#1f5aa6", "herwig": "#e07a1f"}
C_AUSSIE, C_IBU, C_TUN, C_TUNF = "#2a9d4b", "black", "#c0392b", "#8e44ad"
C_UTU = "#0e8a8a"  # utunfold (unbinned, tau = 0)


def centers(bins, log):
    return np.sqrt(bins[1:] * bins[:-1]) if log else 0.5 * (bins[1:] + bins[:-1])


def get(npz, key):
    return np.asarray(npz[key]) if npz is not None and key in npz else None


def finish(ax, rax, obs, bins, title, rlabel, rlim):
    ax.set_title(title, fontsize=9)
    ax.set_ylabel("events / bin (25.77 fb$^{-1}$)")
    if obs.logy:
        ax.set_yscale("log")
    if obs.log_bins:
        ax.set_xscale("log")
        rax.set_xscale("log")
    rax.axhline(1.0, color="gray", lw=0.8)
    rax.set_ylabel(rlabel, fontsize=8)
    rax.set_ylim(*rlim)
    rax.set_xlabel(obs.label)
    rax.set_xlim(bins[0], bins[-1])
    ax.legend(fontsize=6, frameon=False, loc="best")


def page_study(b, a, obs, setup, study, chi2, a_sum=None, u=None):
    key = f"{obs.name}/{setup}/{study}"
    bins = b[f"{obs.name}/bins"]
    c = centers(bins, obs.log_bins)
    w = np.diff(np.log(bins)) if obs.log_bins else np.diff(bins)
    xi, Vi = b[f"{key}/ibu/x"], b[f"{key}/ibu/V"]
    xt, Vt = b[f"{key}/tunfold/x"], b[f"{key}/tunfold/V"]
    ei, et = np.sqrt(np.diag(Vi)), np.sqrt(np.diag(Vt))
    prior = b[f"{key}/prior"]
    tau = float(b[f"{key}/tunfold_tau"])
    fig, ax, rax = pa._make_main_ratio_axes(np.array([7, 6.0]), n_ratios=1)
    ya, va = get(a, f"{key}/y"), get(a, f"{key}/var")
    off = lambda s: (c * np.exp(s * w)) if obs.log_bins else c + s * np.diff(bins)  # noqa: E731
    with np.errstate(divide="ignore", invalid="ignore"):
        if ya is not None:
            sa = np.sqrt(va)
            ax.step(bins, pa._dup_last(ya), where="post", color=C_AUSSIE, lw=1.5, label="AUSSIE (band: MC stat. + repeats)")
            ax.fill_between(bins, pa._dup_last(ya - sa), pa._dup_last(ya + sa), step="post", color=C_AUSSIE, alpha=0.25, lw=0)
            rax.step(bins, pa._dup_last(ya / xi), where="post", color=C_AUSSIE, lw=1.5)
            rax.fill_between(bins, pa._dup_last((ya - sa) / xi), pa._dup_last((ya + sa) / xi), step="post",
                             color=C_AUSSIE, alpha=0.25, lw=0)
            chi2[f"{key}:aussie_vs_ibu"] = chi2_per_bin(ya, va, xi, ei ** 2)
        chi2[f"{key}:tunfold_vs_ibu"] = chi2_per_bin(xt, et ** 2, xi, ei ** 2)
        ax.step(bins, pa._dup_last(prior), where="post", color="gray", lw=1.0, ls=":", label=f"prior ({setup} MC truth)")
        ax.errorbar(off(-0.12), xi, ei, fmt="o", ms=3, color=C_IBU, label=f"IBU, {IBU_DEFAULT} it. (data stat.)")
        ax.errorbar(off(0.12), xt, et, fmt="s", ms=3, color=C_TUN, mfc="none",
                    label=rf"TUnfold, $f_b$ = 1, L-curve $\tau$ = {tau:.2g} (data stat.)")
        rax.fill_between(bins, pa._dup_last(1 - ei / xi), pa._dup_last(1 + ei / xi), step="post", color="gray",
                         alpha=0.3, lw=0)
        rax.errorbar(off(0.12), xt / xi, et / xi, fmt="s", ms=3, color=C_TUN, mfc="none")
        xf = b[f"{key}/tunfold_fbnorm/x"]
        ef = np.sqrt(np.diag(b[f"{key}/tunfold_fbnorm/V"]))
        tf = float(b[f"{key}/tunfold_fbnorm_tau"])
        ax.errorbar(off(0.3), xf, ef, fmt="D", ms=2.5, color=C_TUNF, mfc="none",
                    label=rf"TUnfold, bias at data norm. ($f_b$ = {float(b[f'{key}/tunfold_fbnorm_fb']):.2f}, $\tau$ = {tf:.2g})")
        rax.errorbar(off(0.3), xf / xi, ef / xi, fmt="D", ms=2.5, color=C_TUNF, mfc="none")
        chi2[f"{key}:tunfold_fbnorm_vs_ibu"] = chi2_per_bin(xf, ef ** 2, xi, ei ** 2)
        rax.step(bins, pa._dup_last(prior / xi), where="post", color="gray", lw=1.0, ls=":")
        xu = get(u, f"{key}/utunfold/x")
        if xu is not None:
            eu = np.sqrt(np.diag(u[f"{key}/utunfold/V"]))
            ax.errorbar(off(-0.3), xu, eu, fmt="v", ms=3, color=C_UTU, mfc="none",
                        label=r"utunfold (unbinned), $\tau$ = 0 (data stat.)")
            rax.errorbar(off(-0.3), xu / xi, eu / xi, fmt="v", ms=3, color=C_UTU, mfc="none")
            chi2[f"{key}:utunfold_vs_ibu"] = chi2_per_bin(xu, eu ** 2, xi, ei ** 2)
    txt = [rf"TUnfold vs IBU: $\chi^2/N$ = {chi2[f'{key}:tunfold_vs_ibu']:.2f}"]
    if f"{key}:utunfold_vs_ibu" in chi2:
        txt.append(rf"utunfold vs IBU: $\chi^2/N$ = {chi2[f'{key}:utunfold_vs_ibu']:.2f}")
    if ya is not None:
        txt.insert(0, rf"AUSSIE vs IBU: $\chi^2/N$ = {chi2[f'{key}:aussie_vs_ibu']:.2f}")
    for t in txt:
        ax.plot([], [], " ", label=t)
    if ya is not None and aussie_broken(a_sum, setup, study):
        ax.plot([], [], " ", label="AUSSIE collapsed (repeats disagree / yield << prior): no conclusions")
    finish(ax, rax, obs, bins, f"data unfolded, {SETUP_LABEL[setup]}, {STUDY_LABEL[study]}", "ratio to IBU", (0.7, 1.3))
    return fig


def page_model(b, a, obs, study, chi2):
    bins = b[f"{obs.name}/bins"]
    c = centers(bins, obs.log_bins)
    w = np.diff(np.log(bins)) if obs.log_bins else np.diff(bins)
    off = lambda s: (c * np.exp(s * w)) if obs.log_bins else c + s * np.diff(bins)  # noqa: E731
    fig, ax, rax = pa._make_main_ratio_axes(np.array([7, 6.0]), n_ratios=1)
    ref = b[f"{obs.name}/pythia/{study}/ibu/x"]
    shifts = {("pythia", "ibu"): -0.18, ("pythia", "tunfold"): -0.06, ("herwig", "ibu"): 0.06, ("herwig", "tunfold"): 0.18}
    with np.errstate(divide="ignore", invalid="ignore"):
        for setup in SETUPS:
            col = SETUP_COLOR[setup]
            for meth, mk in (("ibu", "o"), ("tunfold", "s")):
                key = f"{obs.name}/{setup}/{study}/{meth}"
                x, e = b[f"{key}/x"], np.sqrt(np.diag(b[f"{key}/V"]))
                lab = f"{SETUP_LABEL[setup]}, {'IBU' if meth == 'ibu' else 'TUnfold'}"
                ax.errorbar(off(shifts[setup, meth]), x, e, fmt=mk, ms=3, color=col, mfc=col if meth == "ibu" else "none",
                            label=lab)
                rax.errorbar(off(shifts[setup, meth]), x / ref, e / ref, fmt=mk, ms=3, color=col,
                             mfc=col if meth == "ibu" else "none")
            ax.step(bins, pa._dup_last(b[f"{obs.name}/{setup}/{study}/prior"]), where="post", color=col, lw=0.9, ls=":",
                    label=f"prior ({setup} MC)")
        for meth in ("ibu", "tunfold"):
            kp, kh = f"{obs.name}/pythia/{study}/{meth}", f"{obs.name}/herwig/{study}/{meth}"
            c2 = chi2_per_bin(b[f"{kh}/x"], np.diag(b[f"{kh}/V"]), b[f"{kp}/x"], np.diag(b[f"{kp}/V"]))
            chi2[f"{obs.name}/{study}:herwig_vs_pythia:{meth}"] = c2
            ax.plot([], [], " ", label=rf"Herwig vs Pythia, {meth}: $\chi^2/N$ = {c2:.2f} (data stat. counted twice)")
        ya_p, va_p = get(a, f"{obs.name}/pythia/{study}/y"), get(a, f"{obs.name}/pythia/{study}/var")
        ya_h, va_h = get(a, f"{obs.name}/herwig/{study}/y"), get(a, f"{obs.name}/herwig/{study}/var")
        if ya_p is not None and ya_h is not None:
            chi2[f"{obs.name}/{study}:herwig_vs_pythia:aussie"] = chi2_per_bin(ya_h, va_h, ya_p, va_p)
    finish(ax, rax, obs, bins, f"data unfolded, binned: {STUDY_LABEL[study]}", "ratio to Pythia IBU", (0.8, 1.2))
    return fig


def aussie_broken(a_sum, setup, study):
    """AUSSIE result unusable: repeats disagree by > 20 % or the yield fell below half the prior (the negative-weight
    collapse of the reco-level W+jets subtraction, s1 and Pythia s3a in the 2026-12-17 runs)."""
    if a_sum is None:
        return False
    r = a_sum["studies"][f"{setup}/{study}"]
    y, sp, pr = r["unfolded_yield"], r["unfolded_yield_spread"], r["prior_yield"]
    return not (np.isfinite(y) and y > 0.5 * pr and sp < 0.2 * y)


def page_generator(b, a, a_sum, obs, study, chi2, u=None):
    """AUSSIE, IBU and TUnfold with the Pythia and the Herwig setup in one plot. Colour = setup, style = method.
    Ratio 1: everything / Pythia IBU. Ratio 2: Herwig / Pythia per method (the generator dependence of each method).
    In ratio 2 the binned methods carry no error bars: both setups unfold the same data, so the data statistics are
    almost fully correlated between them; the grey band shows the relative data statistics of Pythia IBU for scale.
    The AUSSIE band in ratio 2 combines both setups' bands (MC stat. + repeat spread, independent between setups)."""
    bins = b[f"{obs.name}/bins"]
    c = centers(bins, obs.log_bins)
    w = np.diff(np.log(bins)) if obs.log_bins else np.diff(bins)
    off = lambda s: (c * np.exp(s * w)) if obs.log_bins else c + s * np.diff(bins)  # noqa: E731
    fig, ax, (r1, r2) = pa._make_main_ratio_axes(np.array([7, 7.2]), n_ratios=2)
    ref = b[f"{obs.name}/pythia/{study}/ibu/x"]
    eref = np.sqrt(np.diag(b[f"{obs.name}/pythia/{study}/ibu/V"]))
    shifts = {("pythia", "ibu"): -0.18, ("pythia", "tunfold"): -0.06, ("herwig", "ibu"): 0.06, ("herwig", "tunfold"): 0.18}
    mlabel = {"ibu": f"IBU {IBU_DEFAULT} it.", "tunfold": "TUnfold"}
    x, e, ya, va, broken = {}, {}, {}, {}, []
    with np.errstate(divide="ignore", invalid="ignore"):
        for setup in SETUPS:
            col = SETUP_COLOR[setup]
            y_, v_ = get(a, f"{obs.name}/{setup}/{study}/y"), get(a, f"{obs.name}/{setup}/{study}/var")
            if y_ is not None and aussie_broken(a_sum, setup, study):
                broken.append(setup)
            elif y_ is not None:
                ya[setup], va[setup] = y_, v_
                sa = np.sqrt(v_)
                ax.step(bins, pa._dup_last(y_), where="post", color=col, lw=1.5, label=f"{SETUP_LABEL[setup]}, AUSSIE")
                ax.fill_between(bins, pa._dup_last(y_ - sa), pa._dup_last(y_ + sa), step="post", color=col, alpha=0.2, lw=0)
                r1.step(bins, pa._dup_last(y_ / ref), where="post", color=col, lw=1.5)
                r1.fill_between(bins, pa._dup_last((y_ - sa) / ref), pa._dup_last((y_ + sa) / ref), step="post",
                                color=col, alpha=0.2, lw=0)
            for meth, mk in (("ibu", "o"), ("tunfold", "s")):
                key = f"{obs.name}/{setup}/{study}/{meth}"
                x[setup, meth], e[setup, meth] = b[f"{key}/x"], np.sqrt(np.diag(b[f"{key}/V"]))
                mfc = col if meth == "ibu" else "none"
                ax.errorbar(off(shifts[setup, meth]), x[setup, meth], e[setup, meth], fmt=mk, ms=3, color=col, mfc=mfc,
                            label=f"{SETUP_LABEL[setup]}, {mlabel[meth]} (data stat.)")
                r1.errorbar(off(shifts[setup, meth]), x[setup, meth] / ref, e[setup, meth] / ref, fmt=mk, ms=3,
                            color=col, mfc=mfc)
            xu = get(u, f"{obs.name}/{setup}/{study}/utunfold/x")
            if xu is not None:
                x[setup, "utunfold"] = xu
                e[setup, "utunfold"] = np.sqrt(np.diag(u[f"{obs.name}/{setup}/{study}/utunfold/V"]))
                su = -0.3 if setup == "pythia" else 0.3
                ax.errorbar(off(su), xu, e[setup, "utunfold"], fmt="v", ms=3, color=col, mfc="none",
                            label=f"{SETUP_LABEL[setup]}, utunfold " + r"$\tau$ = 0 (data stat.)")
                r1.errorbar(off(su), xu / ref, e[setup, "utunfold"] / ref, fmt="v", ms=3, color=col, mfc="none")
            ax.step(bins, pa._dup_last(b[f"{obs.name}/{setup}/{study}/prior"]), where="post", color=col, lw=0.9,
                    ls=":", label=f"prior ({setup} MC truth)")
        r1.fill_between(bins, pa._dup_last(1 - eref / ref), pa._dup_last(1 + eref / ref), step="post", color="gray",
                        alpha=0.3, lw=0)
        # ratio 2: Herwig / Pythia per method
        r2.fill_between(bins, pa._dup_last(1 - eref / ref), pa._dup_last(1 + eref / ref), step="post", color="gray",
                        alpha=0.3, lw=0, label="data stat. (Pythia IBU)")
        if len(ya) == 2:
            q = ya["herwig"] / ya["pythia"]
            dq = q * np.sqrt(va["herwig"] / ya["herwig"] ** 2 + va["pythia"] / ya["pythia"] ** 2)
            r2.step(bins, pa._dup_last(q), where="post", color=C_AUSSIE, lw=1.5, label="AUSSIE")
            r2.fill_between(bins, pa._dup_last(q - dq), pa._dup_last(q + dq), step="post", color=C_AUSSIE, alpha=0.25, lw=0)
            c2 = chi2_per_bin(ya["herwig"], va["herwig"], ya["pythia"], va["pythia"])
            chi2[f"{obs.name}/{study}:herwig_vs_pythia:aussie"] = c2
            ax.plot([], [], " ", label=rf"Herwig vs Pythia, AUSSIE: $\chi^2/N$ = {c2:.2f} (MC stat. + repeats)")
        mlabel["utunfold"] = "utunfold"
        meths = [("ibu", "o", C_IBU), ("tunfold", "s", C_TUN)] + \
            ([("utunfold", "v", C_UTU)] if ("herwig", "utunfold") in x and ("pythia", "utunfold") in x else [])
        for meth, mk, col in meths:
            r2.plot(c, x["herwig", meth] / x["pythia", meth], mk, ms=3.5, color=col, mfc=col if meth == "ibu" else "none",
                    label=mlabel[meth])
            c2 = chi2_per_bin(x["herwig", meth], e["herwig", meth] ** 2, x["pythia", meth], e["pythia", meth] ** 2)
            if meth == "utunfold":
                chi2[f"{obs.name}/{study}:herwig_vs_pythia:utunfold"] = c2
            ax.plot([], [], " ", label=rf"Herwig vs Pythia, {mlabel[meth]}: $\chi^2/N$ = {c2:.2f} (data stat. twice)")
    for setup in broken:
        ax.plot([], [], " ", label=f"AUSSIE {SETUP_LABEL[setup]} not shown: collapsed (neg. weights)")
    for rr in (r1, r2):
        rr.axhline(1.0, color="gray", lw=0.8)
        if obs.log_bins:
            rr.set_xscale("log")
    r1.set_ylabel("ratio to\nPythia IBU", fontsize=8)
    r1.set_ylim(0.7, 1.3)
    r1.tick_params(labelbottom=False)
    r2.set_ylabel("Herwig /\nPythia", fontsize=8)
    r2.set_ylim(0.85, 1.15)
    r2.legend(fontsize=6, frameon=False, ncol=4, loc="upper left")
    r2.set_xlabel(obs.label)
    r2.set_xlim(bins[0], bins[-1])
    ax.set_title(f"data unfolded with both setups: {STUDY_LABEL[study]}", fontsize=9)
    ax.set_ylabel("events / bin (25.77 fb$^{-1}$)")
    if obs.logy:
        ax.set_yscale("log")
    if obs.log_bins:
        ax.set_xscale("log")
    lo, hi = ax.get_ylim()  # room for the legend above the curves
    ax.set_ylim(lo if obs.logy else 0.0, hi * 300 if obs.logy else hi * 1.7)
    ax.legend(fontsize=5.5, frameon=False, loc="upper center", ncol=2)
    return fig


def fmt(v, f="{:.2f}"):
    return "-" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def utu_cells(US, setup, study, obs_names, ibu_all):
    """totals of utunfold (all truth bins incl. flow, mean over the observables [min, max]) and the ratio to IBU"""
    if not US:
        return "- | - |"
    var = "f" if study.startswith("s3") else "m"
    t = [US[setup]["variants"][var]["obs"][o][study]["total_all"] for o in obs_names]
    return f"{np.mean(t):.0f} [{min(t):.0f}, {max(t):.0f}] | {np.mean(t) / ibu_all:.4f} |"


def write_summary(path, b, a, s, a_sum, chi2, obs_names):
    R = s["results"]
    L = ["# Binned unfolding (IBU, TUnfold) of the 2023 tight-region data vs AUSSIE",
         "", "Auto-generated by `compare_binned.py` from `binned_hists.npz` / `binned_summary.json` "
         f"(`binned_tight.py`) and the AUSSIE file `{s['aussie_file']}`"
         + ("" if a is not None else " (NOT FOUND: no AUSSIE curves; truth bins recomputed with the evaluate_tight.py rule)")
         + ".", "",
         "## Setup", "",
         "- Response from ALL events of the setup's S/signal (ttbar + tW, reader settings of the AUSSIE runs, holdout=None); "
         "W+jets of the setup with `weight_total_NOSYS` as stored (raw Sherpa); data with unit weights "
         f"({s['n_data']} reco events).",
         "- Truth bins = the AUSSIE bins (`<obs>/bins`) + underflow, overflow and a NaN bin (observable undefined), "
         "unfolded but not reported. Reco bins: every truth bin split in two + reco under/overflow/NaN; for b1_eta and "
         "b2_eta split in three (reco b-tagging only within |eta| < 2.5 leaves half of the reco bins empty, and TUnfold needs "
         "more filled reco than truth bins). Reported truth bins without MC (eta beyond the acceptance) are 0 with variance 0.",
         "- s1/s2: A = M(w_reco) / matched truth (w_truth), prior = matched MC truth. s3a/s3b: y -> (1 - f)(y - b), "
         "A = M(w_reco) / fiducial truth (matched + misses, w_truth), prior = fiducial MC truth.",
         f"- IBU: utunfold `ibu`, started at the prior, {IBU_DEFAULT} iterations. TUnfold: utunfold `tunfold`, curvature "
         "regularisation of the reported bins (flow bins unregularised), f_b = 1, x0 = prior, Vyy = diag(corrected data "
         f"variance), tau from `scan_lcurve` ({s['lcurve_points']} points) over [1e-4, 10] x s, "
         "s = sqrt(tr(A^T Vyy^-1 A) / tr(L^T L)). TUnfold's automatic range (tau_max from chi2A(0) and chi2L(0)) is NOT used: "
         "the unregularised solution oscillates (chi2L(0) ~ 1e10-1e12), so that range ends far below the corner and returns "
         "tau ~ 1e-6 (effectively unregularised); its tau is listed in the tau table for the record.",
         "- Extra TUnfold variant (not in the specification): bias f_b x0 at the data normalisation, f_b = sum y / sum A x0. "
         "With f_b = 1 the penalty pulls towards the MC normalisation, which in s1/s2 is ~1.65 x below the data (fakes are "
         "not corrected there), so strong tau biases the f_b = 1 result towards the prior.",
         "- Uncertainties of IBU / TUnfold: data statistics only (analytic, incl. the W+jets sum w^2 in s1/s3a). "
         "**MC statistics of the response, fake fraction and W+jets are not included.** AUSSIE band: MC statistics of "
         "the held-out sim + repeat spread, no data statistics.",
         "- chi2/N: `src.utils.metrics.chi2_per_bin` on absolute yields, variances added. Both methods unfold the SAME "
         "data, so their data-statistical errors are fully correlated; adding them makes the chi2 small "
         "(conservative). Herwig vs Pythia likewise counts the data statistics twice: values << 1 are expected "
         "when the two agree.",
         ""]
    broken = [f"{st}/{sd}" for st in SETUPS for sd in STUDIES if aussie_broken(a_sum, st, sd)]
    if broken:
        L += [f"**Caveat: AUSSIE collapsed in {', '.join(broken)}** (repeats disagree by > 20 % or yield < half the "
              "prior: negative-weight instability of the reco-level W+jets subtraction). No conclusions from these AUSSIE "
              "results; the binned ones are fine.", ""]
    if s.get("utunfold_summary"):
        L += ["- utunfold (`utunfold_tight.py`): unbinned maximum likelihood (utunfold-tau at tau = 0) with a multi-head MLP "
              "classifier (one head per observable; inputs: the 13 reco observables), same truth bins incl. flow bins; "
              "s1/s2 matched MC only, s3a/s3b with a fake class (MC expectation at the data normalisation) and the "
              "efficiency in n_k; W+jets as negative-weight data events in s1/s3a. Data statistics only.", ""]
    # ---- diagnostics
    L += ["## Diagnostics", "",
          "| study | tau (median, range) | TUnfold chi2_A/ndf (median, max) | IBU max pull 3->4 (median) | 4->5 (median) | "
          "4->10 (median, max) |", "|---|---|---|---|---|---|"]
    for study in STUDIES:
        rs = [R[f"{o}/{st}/{study}"] for o in obs_names for st in SETUPS]
        t = [r["tau"] for r in rs]
        ch = [r["tunfold_chi2A"] / r["tunfold_ndf_A"] for r in rs]
        L.append(f"| {study} | {np.median(t):.2g} ({min(t):.2g}-{max(t):.2g}) | {np.median(ch):.1f}, {max(ch):.1f} | "
                 f"{np.median([r['ibu_conv_3to4_max_pull'] for r in rs]):.2f} | "
                 f"{np.median([r['ibu_conv_4to5_max_pull'] for r in rs]):.2f} | "
                 f"{np.median([r['ibu_conv_4to10_max_pull'] for r in rs]):.1f}, {max(r['ibu_conv_4to10_max_pull'] for r in rs):.1f} |")
    neg = [k for k, r in R.items() if r["tunfold_min_reported"] < 0]
    L += ["", "IBU pulls: max over the reported bins of |x(n) - x(m)| / sigma_stat(IBU, 4 it.). In s1/s2 the data contain the "
          "fakes (not corrected), so the data shape is far from the prior and IBU at 4 iterations is not converged "
          "(still moving by several sigma); in s3a/s3b it moves by ~0.5 sigma per iteration.",
          "",
          f"TUnfold (f_b = 1) with a negative reported bin ({len(neg)} of {len(R)}): " + ", ".join(neg) + ". The L-curve has no "
          "unique corner here: the chosen tau jumps between ~3e-5 (nearly unregularised, oscillating) and ~1e-2 (strong) "
          "between neighbouring cases, so the TUnfold results are much less stable than IBU. IBU is the binned reference.",
          "",
          "b1_eta / b2_eta: reported truth bins at |eta| > 2.5 hold b-jets outside the b-tagging "
          "acceptance; the data do not constrain them, IBU returns the scaled prior there with a data-statistical variance of "
          "~0 (MC statistics not included), and these few bins dominate chi2_per_bin (e.g. Herwig vs Pythia, IBU, ~100-400). "
          "Read these chi2 values as 'edge bins with no data information', not as a shape difference.", ""]
    # ---- yields
    L += ["## Unfolded total yields (particle level, 25.77 fb^-1)", "",
          "Binned totals: all truth bins incl. under/overflow/NaN (the full unfolded population), mean over the "
          f"{len(obs_names)} observables [min, max]; AUSSIE: `unfolded_yield` of its summary.json (all events, mean of the repeats).", "",
          "| setup / study | data reco | after bkg / fake corr. | prior | AUSSIE | IBU | TUnfold (f_b = 1) | TUnfold / IBU | TUnfold (f_b norm.) / IBU | IBU / prior | utunfold | utunfold / IBU |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    US = s.get("utunfold_summary")
    for setup in SETUPS:
        for study in STUDIES:
            rows = [R[f"{o}/{setup}/{study}"] for o in obs_names]
            m = lambda k: np.mean([r[k] for r in rows])  # noqa: E731
            rng = lambda k: f"{m(k):.0f} [{min(r[k] for r in rows):.0f}, {max(r[k] for r in rows):.0f}]"  # noqa: E731
            au = a_sum.get("studies", {}).get(f"{setup}/{study}") if a_sum else None
            au_s = f"{au['unfolded_yield']:.0f} +- {au['unfolded_yield_spread']:.0f}" if au else "-"
            L.append(f"| {setup}/{study} | {m('data_reco_total'):.0f} | {m('corrected_reco_total'):.0f} | {m('prior_all'):.0f} "
                     f"| {au_s} | {rng('ibu_all')} | {rng('tunfold_all')} | {m('tunfold_all') / m('ibu_all'):.4f} | "
                     f"{m('tunfold_fbnorm_all') / m('ibu_all'):.4f} | "
                     f"{m('ibu_all') / m('prior_all'):.4f} | " + utu_cells(US, setup, study, obs_names, m('ibu_all')))
    L += ["", "Data-statistical uncertainty of the IBU total in the reported bins: "
          + ", ".join(f"{k}: {np.mean([R[f'{o}/{k}']['ibu_err_reported'] for o in obs_names]):.0f}"
                      for k in [f"{st}/{sd}" for st in SETUPS for sd in STUDIES]) + ".", ""]
    # ---- chi2 tables
    for study in STUDIES:
        cols = [f"{st}:aussie_vs_ibu" for st in SETUPS] + [f"{st}:tunfold_vs_ibu" for st in SETUPS] + \
               [f"{st}:tunfold_fbnorm_vs_ibu" for st in SETUPS] + \
               ["H vs P: ibu", "H vs P: tunfold", "H vs P: aussie"]
        L += [f"## chi2/N, {STUDY_LABEL[study]}", "", "| observable | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for o in obs_names:
            vals = [chi2.get(f"{o}/{st}/{study}:aussie_vs_ibu") for st in SETUPS] + \
                   [chi2.get(f"{o}/{st}/{study}:tunfold_vs_ibu") for st in SETUPS] + \
                   [chi2.get(f"{o}/{st}/{study}:tunfold_fbnorm_vs_ibu") for st in SETUPS] + \
                   [chi2.get(f"{o}/{study}:herwig_vs_pythia:{mm}") for mm in ("ibu", "tunfold", "aussie")]
            L.append(f"| {o} | " + " | ".join(fmt(v) for v in vals) + " |")
        L.append("")
    # ---- tau, convergence
    L += ["## TUnfold tau (L-curve) and IBU convergence", "",
          "Max over the reported bins of |x(n) - x(m)| / sigma_stat(IBU 4 it.).", "",
          "| observable / setup / study | tau | tau (TUnfold auto range) | chi2_A / ndf | eff. ndf | min. bin | tau (f_b norm.) | chi2_A (f_b norm.) | IBU 3->4 | IBU 4->5 | IBU 4->10 | IBU 9->10 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in obs_names:
        for setup in SETUPS:
            for study in STUDIES:
                r = R[f"{o}/{setup}/{study}"]
                L.append(f"| {o} / {setup} / {study} | {r['tau']:.3g} | {r['tau_auto_range']:.2g} | {r['tunfold_chi2A']:.1f} / {r['tunfold_ndf_A']} | "
                         f"{r['tunfold_ndf_eff']:.1f} | {r['tunfold_min_reported']:.0f} | {r['tau_fbnorm']:.3g} | {r['fbnorm_chi2A']:.1f} | {r['ibu_conv_3to4_max_pull']:.3f} | {r['ibu_conv_4to5_max_pull']:.3f} | "
                         f"{r['ibu_conv_4to10_max_pull']:.3f} | {r['ibu_conv_9to10_max_pull']:.3f} |")
    # ---- closure, prior check
    C = s["closure"]
    L += ["", "## MC closure (S signal MC reco histogram unfolded with its own response)", "",
          "Max over all truth bins (incl. flow) of |x / x_MC - 1|; s1s2 = matched reco, s3a3b = matched + fakes "
          "with the (1 - f) correction.", "", "| observable / setup / variant | IBU 4 it. | TUnfold tau = 0 |", "|---|---|---|"]
    for k, v in C.items():
        L.append(f"| {k} | {v['max_rel_dev_ibu4']:.1e} | {v['max_rel_dev_tunfold_tau0']:.1e} |")
    L += ["", f"Overall max: IBU {max(v['max_rel_dev_ibu4'] for v in C.values()):.1e}, "
          f"TUnfold(tau=0) {max(v['max_rel_dev_tunfold_tau0'] for v in C.values()):.1e}.", ""]
    P = s["prior_check"]
    L += ["## Prior cross-check (reported bins): binned prior (all MC) vs the AUSSIE prior (10 % held-out, scaled)", "",
          "| observable / setup / study | binned | AUSSIE | AUSSIE / binned | chi2/N AUSSIE vs binned | own held-out / binned | chi2/N own held-out |",
          "|---|---|---|---|---|---|---|"]
    for k, v in P.items():
        L.append(f"| {k} | {v['binned']:.0f} | {fmt(v.get('aussie'), '{:.0f}')} | {fmt(v.get('aussie_over_binned'), '{:.4f}')} | "
                 f"{fmt(v.get('chi2_aussie_vs_binned'))} | {v['heldout_own'] / v['binned']:.4f} | {fmt(v['chi2_heldout_vs_binned'])} |")
    with open(path, "w") as fh:
        fh.write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--aussie", default=os.path.join(REPO, "tight_region/study/results_prelim/aussie_hists.npz"))
    ap.add_argument("--out", default=None, help="output folder of the plots and summary (default: --results)")
    ap.add_argument("--utunfold", default=os.path.join(HERE, "results", "utunfold_hists.npz"),
                    help="utunfold_tight.py results (added to the plots if the file exists)")
    a_ = ap.parse_args()
    out = a_.out or a_.results
    os.makedirs(out, exist_ok=True)
    b = dict(np.load(os.path.join(a_.results, "binned_hists.npz")))
    with open(os.path.join(a_.results, "binned_summary.json")) as fh:
        s = json.load(fh)
    a = dict(np.load(a_.aussie)) if os.path.exists(a_.aussie) else None
    u = dict(np.load(a_.utunfold)) if a_.utunfold and os.path.exists(a_.utunfold) else None
    us = os.path.join(os.path.dirname(a_.utunfold), "utunfold_summary.json") if u is not None else None
    s["utunfold_summary"] = json.load(open(us)) if us and os.path.exists(us) else None
    sj = os.path.join(os.path.dirname(a_.aussie), "summary.json")
    a_sum = json.load(open(sj)) if os.path.exists(sj) else None
    s["aussie_file"] = a_.aussie
    if a is not None:
        for k in b:
            if k.endswith("/bins"):
                assert np.allclose(a[k], b[k]), f"{k}: binned and AUSSIE bins differ (rerun binned_tight.py unfold)"
    obs = [t for t, _ in observable_pairs()]
    chi2 = {}
    for study in STUDIES:
        with PdfPages(os.path.join(out, f"compare_{study}.pdf")) as pdf:
            for o in obs:
                for setup in SETUPS:
                    fig = page_study(b, a, o, setup, study, chi2, a_sum, u)
                    pdf.savefig(fig)
                    plt.close(fig)
    with PdfPages(os.path.join(out, "model_binned.pdf")) as pdf:
        for study in STUDIES:
            for o in obs:
                fig = page_model(b, a, o, study, chi2)
                pdf.savefig(fig)
                plt.close(fig)
    for study in STUDIES:
        with PdfPages(os.path.join(out, f"generators_{study}.pdf")) as pdf:
            for o in obs:
                fig = page_generator(b, a, a_sum, o, study, chi2, u)
                pdf.savefig(fig)
                plt.close(fig)
    with open(os.path.join(out, "chi2.json"), "w") as fh:
        json.dump(chi2, fh, indent=1)
    write_summary(os.path.join(out, "summary.md"), b, a, s, a_sum, chi2, [o.name for o in obs])
    print(f"wrote {out}/compare_*.pdf, model_binned.pdf, generators_*.pdf, summary.md, chi2.json")


if __name__ == "__main__":
    main()
