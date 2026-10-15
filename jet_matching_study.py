"""
How often does rank-based jet matching (the k-th reco jet <-> the k-th
truth jet) agree with geometric matching (each reco jet <-> its closest
particle-level jet in DeltaR, matched if DeltaR < dr_max)?

For the three leading reco jets, in two orderings applied identically at
both levels:
  "pt"     : jets ordered by pT (current default)
  "dr_muon": jets ordered by DeltaR to the (reco resp. truth) muon
reports, per rank k:
  - fraction with a DeltaR-matched truth jet at all
  - fraction where the DeltaR-matched truth jet has the SAME rank k
    (= rank matching is correct), split by reco jet pT
  - where the matched truth jet sits otherwise (other rank / beyond)
  - how often two reco jets share the same closest truth jet

Usage:
    python jet_matching_study.py --path data/sim --num 2000000
"""

import argparse

import awkward as ak
import numpy as np

from src.datasets.wwbb import (
    MEV_TO_GEV, PARTICLE_BRANCHES, RECO_BRANCHES, _get_object_field, _load_arrays,
    _needed_columns, _resolve_paths,
)

PT_BINS = [0, 40, 60, 80, 100, 140, 200, np.inf]


def jets_and_muon(arrays, bm):
    jets = {k: arrays[bm[f"jet_{k}"]] for k in ("pt", "eta", "phi")}
    jets["pt"] = jets["pt"] * MEV_TO_GEV
    mu = {k: _get_object_field(arrays, bm[f"mu_{k}"]) for k in ("eta", "phi")}
    return jets, mu


def delta_r(eta1, phi1, eta2, phi2):
    dphi = (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi
    return np.sqrt((eta1 - eta2) ** 2 + dphi**2)


def order(jets, mu, how):
    if how == "pt":
        return jets
    dr = delta_r(jets["eta"], jets["phi"], ak.Array(mu["eta"]), ak.Array(mu["phi"]))
    idx = ak.argsort(ak.fill_none(ak.nan_to_none(dr), np.inf), axis=1, stable=True)
    return {k: v[idx] for k, v in jets.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/sim")
    ap.add_argument("--num", type=int, default=2_000_000)
    ap.add_argument("--dr_max", type=float, default=0.4)
    ap.add_argument("--n_rank", type=int, default=3)
    ap.add_argument("--out", default=None, help="write summary plots to this PDF")
    args = ap.parse_args()
    collected = {}

    cols = list(dict.fromkeys(_needed_columns(RECO_BRANCHES) + _needed_columns(PARTICLE_BRANCHES)))
    arrays, _ = _load_arrays(_resolve_paths(args.path), cols, num=args.num)
    reco, mu_r = jets_and_muon(arrays, RECO_BRANCHES)
    truth, mu_t = jets_and_muon(arrays, PARTICLE_BRANCHES)
    ok = np.isfinite(mu_t["eta"]) & (ak.to_numpy(ak.num(truth["pt"])) > 0)
    print(f"{ok.sum()} events with valid truth muon and >= 1 truth jet\n")

    for how in ("pt", "dr_muon"):
        r = {k: v[ok] for k, v in order(reco, mu_r, how).items()}
        t = {k: v[ok] for k, v in order(truth, mu_t, how).items()}

        # closest truth jet for every reco jet (all pairs per event)
        pairs = ak.cartesian({"r": ak.zip(r), "t": ak.zip(t)}, axis=1, nested=True)
        dr = delta_r(pairs.r.eta, pairs.r.phi, pairs.t.eta, pairs.t.phi)
        best = ak.argmin(dr, axis=2)            # truth index (= truth rank) per reco jet
        best_dr = ak.min(dr, axis=2)
        matched = best_dr < args.dr_max

        print(f"=== ordering: {how}  (match: closest truth jet with DeltaR < {args.dr_max})")
        for k in range(args.n_rank):
            has = ak.to_numpy(ak.num(r["pt"])) > k
            m = ak.to_numpy(ak.fill_none(ak.pad_none(matched, k + 1)[:, k], False))[has]
            b = ak.to_numpy(ak.fill_none(ak.pad_none(best, k + 1)[:, k], -1))[has]
            pt = ak.to_numpy(ak.pad_none(r["pt"], k + 1)[:, k])[has]
            same = m & (b == k)
            collected[(how, k)] = (pt, m, b)
            # shared match: another reco jet of the same event has the same closest truth jet
            bb = ak.mask(best, matched)
            share = ak.to_numpy(ak.fill_none(ak.sum(bb == ak.pad_none(bb, k + 1)[:, k], axis=1), 0))[has] > 1
            print(f"  reco jet {k + 1}: matched {m.mean():.3f} | rank matching correct {same.mean():.3f} "
                  f"({same[m].mean():.3f} of matched) | matched to other rank {(m & (b != k)).mean():.3f} "
                  f"[rank+1: {(m & (b == k + 1)).mean():.3f}, rank-1: {(m & (b == k - 1)).mean():.3f}, "
                  f">rank+1: {(m & (b > k + 1)).mean():.3f}] | unmatched {(~m).mean():.3f} | "
                  f"shares truth jet {share.mean():.3f}")
            line = "      rank matching correct vs reco pT: "
            for lo, hi in zip(PT_BINS[:-1], PT_BINS[1:]):
                sel = (pt >= lo) & (pt < hi)
                if sel.sum() > 1000:
                    line += f"[{lo:.0f}-{hi:.0f}) {same[sel].mean():.2f}  "
            print(line)
        print()

    if args.out:
        plot(collected, args)


def plot(collected, args, n_truth_cols=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    labels = {"pt": "jets ordered by $p_T$", "dr_muon": r"jets ordered by $\Delta R$ to the muon"}
    styles = {"pt": "-", "dr_muon": "--"}
    colors = ["#1B2A4A", "#E07A1F", "#2A9D8F"]
    bins = np.logspace(np.log10(25), np.log10(500), 21)
    centers = np.sqrt(bins[1:] * bins[:-1])

    def frac_vs_pt(pt, sel):
        num = np.histogram(pt[sel], bins)[0]
        den = np.histogram(pt, bins)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = num / den
            e = np.sqrt(f * (1 - f) / den)
        ok = den > 200
        return f[ok], e[ok], centers[ok]

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with PdfPages(args.out) as pdf:
        for title, select, where in (
            ("Rank matching correct (k-th reco jet matched to k-th truth jet)", lambda m, b, k: m & (b == k), "lower"),
            (rf"Reco jet without truth jet within $\Delta R < {args.dr_max}$", lambda m, b, k: ~m, "upper"),
        ):
            fig, ax = plt.subplots(figsize=(8, 5))
            for how in ("pt", "dr_muon"):
                for k in range(args.n_rank):
                    pt, m, b = collected[(how, k)]
                    f, e, x = frac_vs_pt(pt, select(m, b, k))
                    ax.errorbar(x, f, yerr=e, ls=styles[how], color=colors[k], marker="o", ms=3)
            # two legends: color = jet rank, line style = ordering
            from matplotlib.lines import Line2D
            leg_rank = ax.legend(
                [Line2D([], [], color=c, lw=2) for c in colors[: args.n_rank]],
                [f"reco jet {k + 1}" for k in range(args.n_rank)],
                loc=f"{where} left", fontsize=8, frameon=False, title="color", title_fontsize=8,
            )
            ax.add_artist(leg_rank)
            ax.legend(
                [Line2D([], [], color="black", ls=styles[h], lw=1.5) for h in ("pt", "dr_muon")],
                [labels[h] for h in ("pt", "dr_muon")],
                loc=f"{where} right", fontsize=8, frameon=False, handlelength=3.5,
                title="line style", title_fontsize=8,
            )
            ax.axvline(140, color="gray", ls=":", lw=1)
            ax.text(142, 0.02, "140 GeV", color="gray", fontsize=8)
            ax.set_xscale("log")
            ax.set_xlabel(r"reco jet $p_T$ [GeV]")
            ax.set_ylabel("fraction")
            ax.set_ylim(0, 1.02)
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # where does the k-th reco jet go? (rows normalized)
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        cols = [f"truth {i + 1}" for i in range(n_truth_cols)] + [f"truth >{n_truth_cols}", "no match"]
        for ax, how in zip(axes, ("pt", "dr_muon")):
            mat = np.zeros((args.n_rank, len(cols)))
            for k in range(args.n_rank):
                pt, m, b = collected[(how, k)]
                for i in range(n_truth_cols):
                    mat[k, i] = np.mean(m & (b == i))
                mat[k, n_truth_cols] = np.mean(m & (b >= n_truth_cols))
                mat[k, -1] = np.mean(~m)
            im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            for (i, j), v in np.ndenumerate(mat):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 else "black")
            ax.set_xticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=8)
            ax.set_yticks(range(args.n_rank))
            ax.set_yticklabels([f"reco jet {k + 1}" for k in range(args.n_rank)], fontsize=8)
            ax.set_title(f"Closest truth jet, {labels[how]}", fontsize=10)
        fig.colorbar(im, ax=axes, fraction=0.025, label="fraction of reco jets")
        pdf.savefig(fig)
        plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
