"""
Diagnostic: check whether the per-event weight fluctuation ACROSS
REPLICAS (from a K-way ensembled classifier/unfolder trained with
replica_bootstrap.enabled=true) is well-described by a log-normal
distribution, and whether the fluctuation SIZE depends on the event's
own mean weight.

Uses predictions_test.npz["lw_z_sim"] (AUSSIE/unfolder) and, if
available, the classifier's own predictions_test.npz["lw_x"] -- both of
shape (K, N), i.e. K independently-trained replica networks evaluated
on the SAME fixed population.

For each event i, the K replica weights w_1(i), ..., w_K(i) are
standardized by that event's own across-replica mean, so all events'
fluctuation SHAPES can be pooled together regardless of their very
different absolute weight scales:

    standardized[k, i] = w_k(i) / mean_k(w_k(i))

This gives a pooled sample of size K*N (typically hundreds of
thousands), large enough to make a real distributional statement,
unlike looking at a single event's K=60-ish values in isolation.

Produces:
  - a pooled histogram of standardized weights, with an overlaid
    log-normal reference curve (variance-matched)
  - a pooled QQ-plot of log(standardized weight) against a Normal
    reference (equivalent to testing standardized weight vs log-normal)
  - a histogram of the per-event relative std (how much each event's
    weight wobbles across replicas)
  - a scatter of per-event relative std vs. per-event mean weight, to
    check whether fluctuation size depends on the weight scale

Usage:
    python check_replica_lognormality.py \
        --exp_dir runs/unfold_wwbb_multi/<timestamp> \
        --curve aussie
    python check_replica_lognormality.py \
        --exp_dir runs/classify_wwbb_multi/<timestamp> \
        --curve classifier
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def load_replica_weights(exp_dir, curve):
    """
    curve="aussie"     -> loads exp_dir/predictions_test.npz["lw_z_sim"], shape (K, N_sim)
    curve="classifier" -> loads exp_dir/predictions_test.npz["lw_x"],     shape (K, N_all)
                          (no sim/data split applied here -- pass a classifier
                          exp_dir directly if you want the full reco population,
                          or pre-filter externally if you only want sim events)
    """
    record = np.load(os.path.join(exp_dir, "predictions_test.npz"))

    if curve == "aussie":
        lw = record["lw_z_sim"]
    elif curve == "classifier":
        lw = record["lw_x"]
    else:
        raise ValueError(f"Unknown curve '{curve}', expected 'aussie' or 'classifier'")

    if lw.ndim != 2 or lw.shape[0] <= 1:
        raise RuntimeError(
            f"Loaded array has shape {lw.shape} -- expected (K, N) with K>1. "
            f"This run was likely not trained with replica_bootstrap.enabled=true "
            f"and model.net.ensembled=K>1."
        )

    return np.exp(lw)  # (K, N)


def standardize_by_event_mean(weights):
    """weights: (K, N) -> standardized: (K, N), each column divided by
    its own across-replica mean, so mean over K of standardized[:, i] == 1
    for every event i."""
    event_means = weights.mean(axis=0, keepdims=True)  # (1, N)
    # guard against any exactly-zero event means (shouldn't normally occur)
    event_means = np.where(event_means > 0, event_means, 1.0)
    return weights / event_means, event_means.ravel()


def main(exp_dir, curve, out_path, max_events_for_scatter=20000, seed=0):

    print(f"Loading replica weights from: {exp_dir} [{curve}]")
    weights = load_replica_weights(exp_dir, curve)
    K, N = weights.shape
    print(f"K={K} replicas, N={N:,} events -> pooled sample size = {K * N:,}")

    standardized, event_means = standardize_by_event_mean(weights)
    pooled = standardized.ravel()

    print(f"Pooled mean (expect ~1.0): {pooled.mean():.4f}")
    print(f"Pooled std:                {pooled.std():.4f}")
    print(f"Pooled min / max:          {pooled.min():.4f} / {pooled.max():.4f}")

    # ------------------------------------------------------------------
    # 1. Pooled histogram + log-normal reference (variance-matched)
    # ------------------------------------------------------------------
    var_pooled = pooled.var()
    sigma_matched = np.sqrt(np.log(1 + var_pooled))
    mu_matched = -0.5 * sigma_matched ** 2
    print(f"Matched log-normal params: mu={mu_matched:.4f}, sigma={sigma_matched:.4f}")

    fig1, ax1 = plt.subplots(figsize=(6.5, 4.5))
    ax1.hist(
        pooled, bins=150, density=True, color="#1B2A4A", alpha=0.65,
        label=f"Pooled (event, replica) weights\n(K={K}, N={N:,}, total={K*N:,})",
    )
    x = np.linspace(max(pooled.min(), 1e-4), np.quantile(pooled, 0.999), 500)
    ax1.plot(
        x, stats.lognorm.pdf(x, s=sigma_matched, scale=np.exp(mu_matched)),
        color="#B22222", lw=2,
        label=f"Log-normal reference\n(variance-matched, $\\sigma$={sigma_matched:.3f})",
    )
    ax1.set_xlabel("Weight / (event's own mean across replicas)", fontsize=10)
    ax1.set_ylabel("Density", fontsize=10)
    ax1.legend(frameon=False, fontsize=8)
    ax1.set_title(f"Pooled standardized replica-weight distribution [{curve}]", fontsize=11)
    ax1.tick_params(axis="both", direction="in", top=True, right=True)
    fig1.tight_layout()

    # ------------------------------------------------------------------
    # 2. Pooled QQ-plot: log(standardized weight) vs Normal
    #    (equivalent to testing standardized weight vs log-normal)
    # ------------------------------------------------------------------
    log_pooled = np.log(np.clip(pooled, 1e-12, None))

    fig2, ax2 = plt.subplots(figsize=(5.5, 5.5))
    (osm, osr), (slope, intercept, r) = stats.probplot(log_pooled, dist="norm", fit=True)
    ax2.scatter(osm, osr, s=1, alpha=0.15, color="#1B2A4A", rasterized=True)
    ax2.plot(osm, slope * osm + intercept, color="#B22222", lw=1.5,
             label=f"Normal fit ($R^2$={r**2:.4f})")
    ax2.set_xlabel("Theoretical Normal quantiles", fontsize=10)
    ax2.set_ylabel("log(weight / event mean) quantiles", fontsize=10)
    ax2.legend(frameon=False, fontsize=9)
    ax2.set_title(
        f"QQ-plot: log(standardized weight) vs Normal [{curve}]\n"
        f"(pooled over all {N:,} events x {K} replicas)",
        fontsize=10,
    )
    ax2.tick_params(axis="both", direction="in", top=True, right=True)
    fig2.tight_layout()

    # ------------------------------------------------------------------
    # 3. Per-event relative std -- how much does EACH event fluctuate
    # ------------------------------------------------------------------
    event_rel_std = standardized.std(axis=0, ddof=1)  # (N,)

    fig3, ax3 = plt.subplots(figsize=(6.5, 4.5))
    ax3.hist(event_rel_std, bins=80, color="#009826", alpha=0.75)
    ax3.axvline(event_rel_std.mean(), color="black", ls="--", lw=1.2,
                label=f"Mean = {event_rel_std.mean():.3f}")
    ax3.set_xlabel("Per-event relative std of weight across replicas", fontsize=10)
    ax3.set_ylabel("Number of events", fontsize=10)
    ax3.legend(frameon=False, fontsize=9)
    ax3.set_title(f"Per-event replica fluctuation size [{curve}]", fontsize=11)
    ax3.tick_params(axis="both", direction="in", top=True, right=True)
    fig3.tight_layout()

    # ------------------------------------------------------------------
    # 4. Does fluctuation size depend on the event's mean weight?
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    if N > max_events_for_scatter:
        idx = rng.choice(N, size=max_events_for_scatter, replace=False)
    else:
        idx = np.arange(N)

    fig4, ax4 = plt.subplots(figsize=(6.5, 4.5))
    ax4.scatter(event_means[idx], event_rel_std[idx], s=3, alpha=0.25, color="#1B2A4A", rasterized=True)
    ax4.set_xscale("log")
    ax4.set_xlabel("Event mean weight (across replicas)", fontsize=10)
    ax4.set_ylabel("Event relative std (across replicas)", fontsize=10)
    ax4.set_title(
        f"Fluctuation size vs. weight scale [{curve}]\n"
        f"({len(idx):,} of {N:,} events shown)",
        fontsize=10,
    )
    ax4.tick_params(axis="both", direction="in", top=True, right=True)

    # simple trend line in log-x space, to make any dependence visible
    log_means = np.log10(np.clip(event_means[idx], 1e-8, None))
    if len(idx) > 2:
        coeffs = np.polyfit(log_means, event_rel_std[idx], 1)
        xs = np.linspace(log_means.min(), log_means.max(), 100)
        ax4.plot(10 ** xs, np.polyval(coeffs, xs), color="#B22222", lw=1.5,
                 label=f"Linear trend (slope={coeffs[0]:.4f})")
        ax4.legend(frameon=False, fontsize=9)

    fig4.tight_layout()

    # ------------------------------------------------------------------
    # Save all four figures into one PDF
    # ------------------------------------------------------------------
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(out_path) as pdf:
        for fig in (fig1, fig2, fig3, fig4):
            pdf.savefig(fig)
            plt.close(fig)

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True,
                         help="Experiment directory containing predictions_test.npz "
                              "(e.g. a K-replica-ensembled unf or cls run)")
    parser.add_argument("--curve", choices=["aussie", "classifier"], default="aussie")
    parser.add_argument("--out", default="check_replica_lognormality.pdf")
    parser.add_argument("--max_events_for_scatter", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.exp_dir, args.curve, args.out, args.max_events_for_scatter, args.seed)