"""Pythia <-> Herwig cross-closure of the binned unfolding (IBU, TUnfold), MC only (no data are read).

Pseudo-data = the reco histogram of one setup's ttbar + tW simulation; it is unfolded with the corrections of the
OTHER setup (response, prior, fake fraction, efficiency: binned_tight.study_inputs) and compared with the pseudo-data
setup's own particle-level truth. The difference is the model bias of each binned method from the ttbar parton shower
(tW is the same Pythia8 sample in both setups, statistically independent halves).

  s2  : pseudo-data = matched reco events; target = matched truth (study 2 corrections, no fakes, efficiency 1)
  s3b : pseudo-data = matched + fake reco events; target = fiducial truth (matched + misses), study 3b corrections
        (1 - f fake fraction, response with efficiency). W+jets plays no role in an MC-only test (s1 = s2, s3a = s3b).

Normalisation: pseudo-data and their truth are scaled by k = (data reco events) / (pseudo-data setup's reco yield,
matched + fakes), so the pseudo-data have the statistics of the data: V_y = y (Poisson of the scaled histogram).
The prior keeps the MC normalisation of the response setup, as in the data unfolding.
Bins: truth and reco bins of the data unfolding (results/binned_hists.npz: "<obs>/bins", "<obs>/reco_bins").
Methods: IBU 1..10 iterations (default 4), TUnfold with the L-curve tau of binned_tight.unfold, TUnfold tau = 0.
Reference "no unfolding": the response setup's prior scaled to the pseudo-data normalisation (what one gets if the
unfolding did nothing but normalise).
chi2/N (absolute yields, src.utils.metrics.chi2_per_bin): unfolded (data-stat. covariance diagonal) vs target
(MC stat. of the target); bins with zero unfolded variance (b-jet eta beyond the tagging acceptance) are left out.

  python cross_closure.py [--results results] [--out results/cross_closure]
Outputs: cross_closure.pdf (per study, observable and direction: target, IBU, TUnfold, prior; ratio to target with
the data-stat. band; IBU 1 and 10 iterations in the ratio), cross_closure.json, summary.md.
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
from binned_tight import (IBU_DEFAULT, IBU_ITS, load_cache, mc_histograms, observable_pairs,  # noqa: E402
                          study_inputs, unfold)
from compare_binned import SETUP_LABEL, centers  # noqa: E402
from src.utils import plotting_atlasstyle as pa  # noqa: E402
from src.utils.metrics import chi2_per_bin  # noqa: E402

DIRECTIONS = (("pythia", "herwig"), ("herwig", "pythia"))  # (response setup, pseudo-data setup)
STUDIES = {"s2": "study 2 corrections: matched only", "s3b": "study 3b corrections: fakes (1 - f) + efficiency"}
C_IBU, C_TUN, C_TUN0, C_PRIOR = "black", "#c0392b", "#8e44ad", "gray"


def chi2_masked(x, var_x, t, var_t):
    ok = var_x > 0
    return chi2_per_bin(x[ok], var_x[ok], t[ok], var_t[ok]), int((~ok).sum())


def closure_one(h_resp, h_pseudo, study, k, K):
    """unfold the scaled pseudo-data histogram of h_pseudo with the study corrections of h_resp"""
    s3 = study == "s3b"
    if s3:
        y = k * (h_pseudo["reco_matched"] + h_pseudo["fakes"])
        t, t_var = k * h_pseudo["T_fid"], k ** 2 * h_pseudo["T_fid_var"]
    else:
        y = k * h_pseudo["reco_matched"]
        t, t_var = k * h_pseudo["T_matched"], k ** 2 * h_pseudo["T_matched_var"]
    yc, vc, A, x0, _, _ = study_inputs(h_resp, study, y, y.copy())   # no background (s2 / s3b)
    res = unfold(yc, vc, A, x0, K)
    rep = slice(1, K + 1)
    prior = x0[rep] * t[rep].sum() / x0[rep].sum()
    out = dict(target=t[rep], target_var=t_var[rep], prior=prior, tau=res["tau"],
               ibu_niter=res["ibu_niter_x"], ibu_niter_var=res["ibu_niter_var"])
    for meth in ("ibu", "tunfold", "tunfold_tau0"):
        out[meth], out[f"{meth}_var"] = res[meth]["x"], np.diag(res[meth]["V"])
    return out


def metrics(o):
    t, tv = o["target"], o["target_var"]
    m = {}
    cands = {"ibu4": (o["ibu"], o["ibu_var"]), "ibu1": (o["ibu_niter"][0], o["ibu_niter_var"][0]),
             "ibu10": (o["ibu_niter"][-1], o["ibu_niter_var"][-1]), "tunfold": (o["tunfold"], o["tunfold_var"]),
             "tunfold_tau0": (o["tunfold_tau0"], o["tunfold_tau0_var"])}
    ref_var = o["ibu_var"]
    for name, (x, v) in cands.items():
        c2, nskip = chi2_masked(x, v, t, tv)
        ok = (v > 0) & (t > 0)
        m[name] = dict(chi2=c2, n_skipped=nskip, total_bias=float(x.sum() / t.sum() - 1),
                       max_abs_rel_bias=float(np.max(np.abs(x[ok] / t[ok] - 1))),
                       max_abs_pull=float(np.max(np.abs(x[ok] - t[ok]) / np.sqrt(v[ok]))))
    ok = (ref_var > 0) & (t > 0)  # no unfolding: prior shape at the pseudo-data normalisation, IBU-4 data stat.
    c2, nskip = chi2_masked(o["prior"], ref_var, t, tv)
    m["prior"] = dict(chi2=c2, n_skipped=nskip, total_bias=float(o["prior"].sum() / t.sum() - 1),
                      max_abs_rel_bias=float(np.max(np.abs(o["prior"][ok] / t[ok] - 1))),
                      max_abs_pull=float(np.max(np.abs(o["prior"][ok] - t[ok]) / np.sqrt(ref_var[ok]))))
    m["tau"] = o["tau"]
    return m


def page(obs, bins, o, m, resp, pseudo, study):
    c = centers(bins, obs.log_bins)
    w = np.diff(np.log(bins)) if obs.log_bins else np.diff(bins)
    off = lambda s: (c * np.exp(s * w)) if obs.log_bins else c + s * np.diff(bins)  # noqa: E731
    fig, ax, rax = pa._make_main_ratio_axes(np.array([7, 6.0]), n_ratios=1)
    t = o["target"]
    with np.errstate(divide="ignore", invalid="ignore"):
        ax.step(bins, pa._dup_last(t), where="post", color="#e07a1f" if pseudo == "herwig" else "#1f5aa6", lw=1.6,
                label=f"target: {pseudo} particle level (truth)")
        ax.step(bins, pa._dup_last(o["prior"]), where="post", color=C_PRIOR, lw=1.0, ls=":",
                label=rf"{resp} prior (scaled), $\chi^2/N$ = {m['prior']['chi2']:.2f}")
        ei, et, e0 = np.sqrt(o["ibu_var"]), np.sqrt(o["tunfold_var"]), np.sqrt(o["tunfold_tau0_var"])
        ax.errorbar(off(-0.15), o["ibu"], ei, fmt="o", ms=3, color=C_IBU,
                    label=rf"IBU {IBU_DEFAULT} it., $\chi^2/N$ = {m['ibu4']['chi2']:.2f}")
        ax.errorbar(off(0.0), o["tunfold"], et, fmt="s", ms=3, color=C_TUN, mfc="none",
                    label=rf"TUnfold L-curve $\tau$ = {o['tau']:.2g}, $\chi^2/N$ = {m['tunfold']['chi2']:.2f}")
        ax.errorbar(off(0.15), o["tunfold_tau0"], e0, fmt="D", ms=2.5, color=C_TUN0, mfc="none",
                    label=rf"TUnfold $\tau$ = 0, $\chi^2/N$ = {m['tunfold_tau0']['chi2']:.2f}")
        rax.fill_between(bins, pa._dup_last(1 - ei / t), pa._dup_last(1 + ei / t), step="post", color="gray",
                         alpha=0.3, lw=0)
        rax.step(bins, pa._dup_last(o["prior"] / t), where="post", color=C_PRIOR, lw=1.0, ls=":")
        for n, ls in ((1, "--"), (10, "-.")):
            rax.step(bins, pa._dup_last(o["ibu_niter"][IBU_ITS.index(n)] / t), where="post", color=C_IBU, lw=0.8,
                     ls=ls, alpha=0.7)
            ax.plot([], [], color=C_IBU, lw=0.8, ls=ls, alpha=0.7,
                    label=rf"IBU {n} it. (ratio only), $\chi^2/N$ = {m[f'ibu{n}']['chi2']:.2f}")
        rax.errorbar(off(-0.15), o["ibu"] / t, ei / t, fmt="o", ms=3, color=C_IBU)
        rax.errorbar(off(0.0), o["tunfold"] / t, et / t, fmt="s", ms=3, color=C_TUN, mfc="none")
        rax.errorbar(off(0.15), o["tunfold_tau0"] / t, e0 / t, fmt="D", ms=2.5, color=C_TUN0, mfc="none")
    ax.set_title(f"cross-closure: {pseudo} pseudo-data unfolded with {SETUP_LABEL[resp]}\n{STUDIES[study]}",
                 fontsize=8)
    ax.set_ylabel("events / bin (data statistics)")
    if obs.logy:
        ax.set_yscale("log")
    if obs.log_bins:
        ax.set_xscale("log")
        rax.set_xscale("log")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo if obs.logy else 0.0, hi * 300 if obs.logy else hi * 1.7)
    ax.legend(fontsize=6, frameon=False, loc="upper center", ncol=2)
    rax.axhline(1.0, color="gray", lw=0.8)
    rax.set_ylabel("unfolded / target", fontsize=8)
    rax.set_ylim(0.85, 1.15)
    rax.set_xlabel(obs.label)
    rax.set_xlim(bins[0], bins[-1])
    return fig


def write_summary(path, res, k_used):
    L = ["# Binned Pythia <-> Herwig cross-closure (auto-generated by cross_closure.py)", "",
         "Pseudo-data = reco histogram of one setup's ttbar + tW MC, scaled to the data statistics; unfolded with the "
         "other setup's corrections; compared with the pseudo-data setup's truth. chi2/N on absolute yields "
         "(src.utils.metrics.chi2_per_bin): unfolded with its data-stat. variance vs target with its MC-stat. "
         "variance. 'prior' = the response setup's MC truth scaled to the target normalisation (no unfolding), with "
         "the IBU-4 data-stat. variance. Bins with zero unfolded variance are left out (b-jet eta beyond the tagging "
         "acceptance). Response MC statistics are not included.", "",
         "Scale factors k (data reco events / pseudo-data reco yield): "
         + ", ".join(f"{s}: {v:.4f}" for s, v in k_used.items()), ""]
    skip_note = []
    for study in STUDIES:
        for resp, pseudo in DIRECTIONS:
            L += [f"## {study}: {pseudo} pseudo-data, {resp} corrections", "",
                  "| observable | chi2/N prior | IBU 1 | IBU 4 | IBU 10 | TUnfold (tau) | TUnfold tau=0 | total bias IBU 4 "
                  "| max abs bias IBU 4 | max pull IBU 4 | max abs bias TUnfold |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for obs, r in res[study][f"{resp}->{pseudo}"].items():
                L.append(f"| {obs} | {r['prior']['chi2']:.2f} | {r['ibu1']['chi2']:.2f} | {r['ibu4']['chi2']:.2f} "
                         f"| {r['ibu10']['chi2']:.2f} | {r['tunfold']['chi2']:.2f} ({r['tau']:.2g}) "
                         f"| {r['tunfold_tau0']['chi2']:.2f} | {100 * r['ibu4']['total_bias']:+.2f} % "
                         f"| {100 * r['ibu4']['max_abs_rel_bias']:.1f} % | {r['ibu4']['max_abs_pull']:.1f} "
                         f"| {100 * r['tunfold']['max_abs_rel_bias']:.1f} % |")
                if r["ibu4"]["n_skipped"]:
                    skip_note.append(f"{study} {resp}->{pseudo} {obs}: {r['ibu4']['n_skipped']} bins")
            L.append("")
    if skip_note:
        L += ["Bins left out (zero unfolded variance): " + "; ".join(skip_note), ""]
    with open(path, "w") as fh:
        fh.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "cross_closure"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    bh = np.load(os.path.join(a.results, "binned_hists.npz"))
    with open(os.path.join(a.results, "binned_summary.json")) as fh:
        n_data = json.load(fh)["n_data"]   # number of selected data events (count only)
    caches = {s: load_cache(s) for s in ("pythia", "herwig")}
    k_used = {s: n_data / float(c["reco/w"].sum()) for s, c in caches.items()}
    res = {st: {f"{r}->{p}": {} for r, p in DIRECTIONS} for st in STUDIES}
    pages = []
    for j, (t_obs, _) in enumerate(observable_pairs()):
        name = t_obs.name
        edges, r_edges = np.asarray(bh[f"{name}/bins"], float), np.asarray(bh[f"{name}/reco_bins"], float)
        K = len(edges) - 1
        h = {s: mc_histograms(edges, r_edges, c["reco/obs"][:, j], c["reco/flags"], c["reco/w"],
                              c["matched/obs"][:, j], c["matched/w"], c["miss/obs"][:, j], c["miss/w"])
             for s, c in caches.items()}
        for study in STUDIES:
            for resp, pseudo in DIRECTIONS:
                o = closure_one(h[resp], h[pseudo], study, k_used[pseudo], K)
                m = metrics(o)
                res[study][f"{resp}->{pseudo}"][name] = m
                pages.append((study, name, resp, pseudo, t_obs, edges, o, m))
        r = res["s3b"]
        print(f"{name}: s3b chi2/N IBU4 " + ", ".join(f"{d} {r[d][name]['ibu4']['chi2']:.2f} (prior "
                                                       f"{r[d][name]['prior']['chi2']:.2f})" for d in r), flush=True)
    order = {s: i for i, s in enumerate(STUDIES)}
    with PdfPages(os.path.join(a.out, "cross_closure.pdf")) as pdf:
        for study, name, resp, pseudo, t_obs, edges, o, m in sorted(pages, key=lambda p: order[p[0]]):
            fig = page(t_obs, edges, o, m, resp, pseudo, study)
            pdf.savefig(fig)
            plt.close(fig)
    with open(os.path.join(a.out, "cross_closure.json"), "w") as fh:
        json.dump(dict(k=k_used, n_data=n_data, results=res), fh, indent=1, default=float)
    write_summary(os.path.join(a.out, "summary.md"), res, k_used)
    print(f"wrote {a.out}/cross_closure.pdf, cross_closure.json, summary.md", flush=True)


if __name__ == "__main__":
    main()
