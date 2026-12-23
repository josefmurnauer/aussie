import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance, binned_statistic


# ---------------------------------------------------------------------------
# Per-observable metric computation
# ---------------------------------------------------------------------------

def _filter_finite(exp, curve, exp_weights, curve_weights):
    exp = np.asarray(exp)
    curve = np.asarray(curve)

    mask_exp = np.isfinite(exp)
    mask_curve = np.isfinite(curve)
    exp = exp[mask_exp]
    curve = curve[mask_curve]

    if exp_weights is not None:
        exp_weights = np.asarray(exp_weights)[mask_exp]
    if curve_weights is not None:
        curve_weights = np.asarray(curve_weights)[mask_curve]

    return exp, curve, exp_weights, curve_weights


# ---------------------------------------------------------------------------
# The one chi2 definition of this repository (also used by the plots, evaluate_heldout.py and the
# study scripts): ABSOLUTE yields, never normalised to unit area, stat. errors sqrt(sum w^2) of both
# histograms (plus any extra variance of the prediction, e.g. the spread over repeats), and
#     chi2/N = mean over the bins with filled reference (data) of pull^2,
#     pull   = (y - y_ref) / sqrt(var + var_ref),
# in the bins of observable_bins (log bins / unit-width integer bins where the observable asks).
# ---------------------------------------------------------------------------

def observable_bins(exp, sim, num_bins, qlims=None, xlims=None, log_bins=False, discrete=False):
    """bin edges of an observable, used for its plots AND its chi2 (the one binning rule):
    - continuous: `num_bins` edges between xlims or the qlims quantiles of both samples (positive
      values only for log bins);
    - discrete (True = width 1, or an integer width w): bins of width w centred on the multiples
      of w; xlims are then the OUTER EDGES (e.g. (-0.5, 4.5) for 0..4), without xlims the bins
      cover the qlims quantile range of both samples (rounded to the nearest centre)"""
    vals = np.hstack([np.asarray(exp, dtype=float).ravel(), np.asarray(sim, dtype=float).ravel()])
    vals = vals[np.isfinite(vals) & ((vals > 0) if log_bins else True)]
    if discrete:
        w = 1 if discrete is True else discrete
        if xlims:
            lo, hi = xlims
        elif len(vals) == 0:
            return None
        else:
            q_lo, q_hi = np.quantile(vals, qlims or (0.0, 1.0))
            lo, hi = w * np.round(q_lo / w) - w / 2, w * np.round(q_hi / w) + w / 2
        return np.linspace(lo, hi, int(round((hi - lo) / w)) + 1)
    if xlims:
        lo, hi = xlims
    elif len(vals) == 0:
        return None
    else:
        lo, hi = np.quantile(vals, qlims or (0.005, 0.995))
    if hi <= lo:
        return None
    if log_bins:
        return np.logspace(np.log10(max(lo, 1e-10)), np.log10(hi), num_bins)
    return np.linspace(lo, hi, num_bins)


def weighted_hist(vals, weights, bins):
    """(sum w, sum w^2) per bin; NaN values and entries outside the bins are dropped"""
    vals = np.asarray(vals)
    w = np.ones(len(vals)) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(vals)
    return (np.histogram(vals[ok], bins=bins, weights=w[ok])[0],
            np.histogram(vals[ok], bins=bins, weights=w[ok] ** 2)[0])


def chi2_per_bin(y, var, y_ref, var_ref):
    """chi2/N of a predicted histogram (y, var) against the reference (y_ref, var_ref), absolute
    yields: mean of the squared pulls over the bins where the reference is filled and the pull is
    defined (NaN if there is none, or if either histogram has no positive yield)"""
    y, var, y_ref, var_ref = (np.asarray(a, dtype=np.float64) for a in (y, var, y_ref, var_ref))
    if y.sum() <= 0 or y_ref.sum() <= 0:
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        pull = (y - y_ref) / np.sqrt(var + var_ref)
    ok = (y_ref != 0) & np.isfinite(pull)
    return float((pull[ok] ** 2).mean()) if ok.any() else np.nan


def combine_repeats(hists):
    """(y, var) of a prediction made of several repeats (independent trainings, ensemble members or
    posterior samples on the SAME events), each given as (y, var = sum w^2):
      y   = mean over the repeats,
      var = that of ONE repeat: mean stat. variance + spread^2 over the repeats (ddof=1; the stat.
            part does not average down, the repeats share the events)."""
    ys = np.array([h[0] for h in hists], dtype=np.float64)
    var_stat = np.mean([h[1] for h in hists], 0)
    spread2 = ys.var(0, ddof=1) if len(ys) > 1 else np.zeros(ys.shape[1])
    return ys.mean(0), var_stat + spread2


def prediction_hist(vals, weights, bins):
    """(y, var) of a prediction: per-event weights [N] -> weighted_hist (stat. only); weights of
    several repeats [K, N] -> combine_repeats of the K histograms"""
    weights = np.asarray(weights)
    if weights.ndim == 1:
        return weighted_hist(vals, weights, bins)
    return combine_repeats([weighted_hist(vals, w, bins) for w in weights])


def chi2_of_repeats(hists, y_ref, var_ref):
    """(chi2/N of the repeat-combined prediction (combine_repeats), array of the single-repeat chi2/N
    with stat. errors only) against the reference (y_ref, var_ref)"""
    return (chi2_per_bin(*combine_repeats(hists), y_ref, var_ref),
            np.array([chi2_per_bin(y, v, y_ref, var_ref) for y, v in hists]))


def compute_chi2(exp, curve, exp_weights=None, curve_weights=None,
                 num_bins=45, qlims=(0.005, 0.995), xlims=None, log_bins=False, discrete=False):
    """chi2/N (chi2_per_bin) of the weighted `curve` sample against the `exp` (data) sample;
    curve_weights [K, N] are repeats (prediction_hist)"""
    bins = observable_bins(exp, curve, num_bins, qlims, xlims, log_bins, discrete)
    if bins is None:
        return np.nan
    if curve_weights is None:
        curve_weights = np.ones(len(curve))
    return chi2_per_bin(*prediction_hist(curve, curve_weights, bins), *weighted_hist(exp, exp_weights, bins))


def compute_wasserstein(exp, curve, exp_weights=None, curve_weights=None):
    exp, curve, exp_weights, curve_weights = _filter_finite(
        exp, curve, exp_weights, curve_weights
    )
    if len(exp) == 0 or len(curve) == 0:
        return np.nan
    # not defined for signed weights (negative MC weights, negated background templates)
    if any(w is not None and (np.asarray(w) < 0).any() for w in (exp_weights, curve_weights)):
        return np.nan

    return float(
        wasserstein_distance(
            curve, exp, u_weights=curve_weights, v_weights=exp_weights
        )
    )


def compute_mse(exp, curve, exp_weights=None, curve_weights=None,
                num_bins=45, qlims=(0.005, 0.995), xlims=None, log_bins=False, discrete=False):
    """mean squared bin difference relative to the total data yield, absolute yields, chi2 bins"""
    bins = observable_bins(exp, curve, num_bins, qlims, xlims, log_bins, discrete)
    if bins is None:
        return np.nan
    y_exp = weighted_hist(exp, exp_weights, bins)[0]
    y_curve = weighted_hist(curve, curve_weights, bins)[0]
    if y_exp.sum() <= 0 or y_curve.sum() <= 0:
        return np.nan
    return float(np.mean(((y_curve - y_exp) / y_exp.sum()) ** 2))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def compute_observable_metrics(
    observables,
    exp_data,
    sim_data,
    exp_weights,
    sim_weights,
    weights_list,
    names_list,
    num_bins=45,
    name_sim="MC Simulation Pythia",
):
    obs_names = []
    curve_names = [name_sim] + list(names_list)

    metrics = {
        "chi2": {name: [] for name in curve_names},
        "wasserstein": {name: [] for name in curve_names},
        "mse": {name: [] for name in curve_names},
    }

    for obs in observables:
        exp_vals = obs.compute(exp_data).numpy()
        sim_vals = obs.compute(sim_data).numpy()
        obs_names.append(obs.name)

        curves = [(name_sim, sim_vals, sim_weights)]
        for ws, name in zip(weights_list, names_list):
            curves.append((name, sim_vals, ws))  # [K, N] repeats: combined in compute_chi2

        for name, curve_vals, curve_weights in curves:
            mean_weights = curve_weights.mean(0) if np.ndim(curve_weights) > 1 else curve_weights
            metrics["chi2"][name].append(
                compute_chi2(
                    exp_vals, curve_vals, exp_weights, curve_weights,
                    num_bins=num_bins, qlims=obs.qlims, xlims=obs.xlims,
                    log_bins=obs.log_bins, discrete=obs.discrete,
                )
            )
            metrics["wasserstein"][name].append(
                compute_wasserstein(exp_vals, curve_vals, exp_weights, mean_weights)
            )
            metrics["mse"][name].append(
                compute_mse(
                    exp_vals, curve_vals, exp_weights, mean_weights,
                    num_bins=num_bins, qlims=obs.qlims, xlims=obs.xlims,
                    log_bins=obs.log_bins, discrete=obs.discrete,
                )
            )

    return obs_names, metrics


def _flatten_metrics_dict(metrics_to_save):
    """Flatten the nested {level: {"names": [...], metric: {curve: [...]}}}
    structure into a flat dict of numpy arrays suitable for np.savez,
    using '/'-joined keys, e.g. 'observables_x/chi2/Classifier'."""
    flat = {}
    for level, level_dict in metrics_to_save.items():
        names = level_dict["names"]
        flat[f"{level}/names"] = np.array(names, dtype=object)
        for metric_name in ("chi2", "wasserstein", "mse"):
            if metric_name not in level_dict:
                continue
            for curve_name, values in level_dict[metric_name].items():
                key = f"{level}/{metric_name}/{curve_name}"
                flat[key] = np.array(values, dtype=float)
    return flat


# ---------------------------------------------------------------------------
# Bar plot
# ---------------------------------------------------------------------------

def plot_metric_bars(
    metric_values,
    obs_names,
    ylabel,
    figsize=(10, 5),
    title=None,
    colors=None,
    logy=False,
    hline=None,
):
    fig, ax = plt.subplots(figsize=figsize)

    curve_names = list(metric_values.keys())
    n_curves = len(curve_names)
    n_obs = len(obs_names)

    x = np.arange(n_obs)
    width = 0.8 / max(n_curves, 1)

    colors = colors or ["#B22222", "#009826", "C1", "C3", "#13b2b7"]

    for i, name in enumerate(curve_names):
        vals = np.array(metric_values[name], dtype=float)
        offset = (i - (n_curves - 1) / 2) * width
        ax.bar(
            x + offset, np.nan_to_num(vals, nan=0.0), width=width,
            label=name, color=colors[i % len(colors)],
        )

    if hline is not None:
        ax.axhline(
            hline, color="black", linestyle="--", linewidth=1.2,
            zorder=10, label=f"Optimum ({hline:g})",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(obs_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=11)
    if logy:
        ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title, fontsize=12)

    ax.tick_params(axis="both", direction="in", top=True, right=True)
    fig.tight_layout()

    return fig, ax


def save_metrics_pdf(pdf, obs_names, metrics, prefix=""):
    fig, ax = plot_metric_bars(
        metrics["chi2"], obs_names,
        ylabel=r"$\chi^2/N$",
        title=f"{prefix}Chi-squared per observable",
        hline=1.0,
        logy=True,
    )
    pdf.savefig(fig)
    plt.close(fig)

    fig, ax = plot_metric_bars(
        metrics["wasserstein"], obs_names,
        ylabel="Wasserstein distance",
        title=f"{prefix}Wasserstein distance per observable",
        logy=True,
    )
    pdf.savefig(fig)
    plt.close(fig)

def weighted_auc(labels, scores, weights):
    """ROC AUC = P(score of a label-1 event > score of a label-0 event) with per-event weights, ties
    counting 1/2. Equal to sklearn's roc_auc_score(sample_weight=...) for positive weights, and defined for
    SIGNED weights too (negative MC weights, negated background templates), where sklearn refuses the
    non-monotonic ROC curve."""
    s = np.asarray(scores, dtype=np.float64)
    pos = np.asarray(labels).astype(bool)
    w = np.asarray(weights, dtype=np.float64)
    u, inv = np.unique(s, return_inverse=True)
    w_pos = np.bincount(inv, weights=np.where(pos, w, 0.0), minlength=len(u))
    w_neg = np.bincount(inv, weights=np.where(pos, 0.0, w), minlength=len(u))
    neg_below = np.cumsum(w_neg) - w_neg
    return float(((neg_below + 0.5 * w_neg) * w_pos).sum() / (w_pos.sum() * w_neg.sum()))
