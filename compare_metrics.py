"""
Combine the in-run metrics (plots/metrics.npz) of several unfolding runs
into one metrics.pdf: per observable, the unweighted sim bar plus the
Classifier and AUSSIE bars of every run (chi2/N and Wasserstein distance,
log y-axis), for reco and truth level.

Only meaningful if the runs were evaluated on the same test events (same
dataset config / seeds); this is checked via the unweighted-sim chi2.

Usage:
    python compare_metrics.py --run "10 jets" runs/unfens_salt_e3/<ts> \
        --run "3 jets" runs/unfens_salt_j3/<ts> --out runs/compare_unfens_e3_j3/metrics.pdf
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from src.utils.metrics import plot_metric_bars

SIM = "MC Simulation Pythia"
# per run: (classifier color, AUSSIE color); sim is always red
PALETTE = [("#009826", "#FFC300"), ("#7FD18B", "#F7A072"), ("#13b2b7", "#6A4C93")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs=2, action="append", metavar=("LABEL", "DIR"), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = [(label, np.load(os.path.join(d, "plots/metrics.npz"), allow_pickle=True))
            for label, d in args.run]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with PdfPages(args.out) as pdf:
        for level, prefix in (("observables_x", "Reco-level"), ("observables_z", "Truth-level")):
            names = list(data[0][1][f"{level}/names"])
            sim_ref = data[0][1][f"{level}/chi2/{SIM}"]
            for label, m in data[1:]:
                assert list(m[f"{level}/names"]) == names, f"{label}: different observables"
                if not np.allclose(m[f"{level}/chi2/{SIM}"], sim_ref, equal_nan=True):
                    print(f"WARNING: {label} was evaluated on different test events ({level})")

            for metric, ylabel, title, hline in (
                ("chi2", r"$\chi^2/N$", "Chi-squared per observable", 1.0),
                ("wasserstein", "Wasserstein distance", "Wasserstein distance per observable", None),
            ):
                curves = {SIM: data[0][1][f"{level}/{metric}/{SIM}"]}
                colors = ["#B22222"]
                for i, (label, m) in enumerate(data):
                    for curve, color in zip(("Classifier", "AUSSIE"), PALETTE[i % len(PALETTE)]):
                        curves[f"{curve} ({label})"] = m[f"{level}/{metric}/{curve}"]
                        colors.append(color)
                fig, ax = plot_metric_bars(
                    curves, names, ylabel=ylabel, title=f"{prefix}: {title}",
                    colors=colors, logy=True, hline=hline, figsize=(13, 5),
                )
                pdf.savefig(fig)
                plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
