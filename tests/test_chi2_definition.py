"""The repository's one chi2 definition (src/utils/metrics.py), checked through its users:
absolute yields, the observable's binning rule, and the same number in the plot legends, in
metrics.pdf (compute_chi2) and in the repeat summaries (chi2_of_repeats).

Run:  python -m pytest tests/test_chi2_definition.py -q
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.utils import plotting, plotting_atlasstyle
from src.utils.metrics import (chi2_of_repeats, chi2_per_bin, compute_chi2, observable_bins,
                               prediction_hist, weighted_hist)

RNG = np.random.default_rng(1)
N = 200_000


def _sample(shift=0.0, n=N):
    return RNG.exponential(50.0, n) + 20.0 + shift


def test_chi2_is_on_absolute_yields():
    """a prediction with the right shape but a 5 % wrong yield must fail; normalising would hide it"""
    data, sim = _sample(), _sample()
    w = np.ones(N)
    good, scaled = compute_chi2(data, sim, None, w), compute_chi2(data, sim, None, 1.05 * w)
    # expected for the scaled one: mean over bins of (0.05 y)^2 / (2 y) ~ 0.00125 <y> ~ 6 here; ~1 if normalised
    assert good < 2.0 and scaled > 3 * good


def test_discrete_bins_are_centred_on_the_values():
    centres = lambda b: 0.5 * (b[1:] + b[:-1])
    # xlims are the outer edges (flavour N_b: 0..4)
    assert np.allclose(centres(observable_bins([], [], 45, xlims=(-0.5, 4.5), discrete=True)), np.arange(5))
    # width-2 bins (zjet multiplicities: 0, 2, .., 60)
    assert np.allclose(centres(observable_bins([], [], 45, xlims=(-1, 61), discrete=2)), np.arange(0, 61, 2))
    # no xlims: the data range (n_jets 3..10)
    n_jets = RNG.integers(3, 11, 1000)
    assert np.allclose(centres(observable_bins(n_jets, n_jets, 45, qlims=(0, 1), discrete=True)), np.arange(3, 11))


def _legend_chi2(fig):
    """the chi2 values printed in the legend labels, in legend order"""
    texts = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    return [float(m.group(1)) for t in texts if (m := re.search(r"(?:=|\()(\d+\.\d+)\)", t))]


@pytest.mark.parametrize("module", [plotting, plotting_atlasstyle])
@pytest.mark.parametrize("kind", ["linear", "log", "discrete"])
def test_plot_legend_chi2_equals_compute_chi2(module, kind):
    """the chi2 in a plot legend is the chi2 of metrics.pdf for the same inputs, incl. a curve of
    several repeats [K, N]"""
    n = 20_000
    if kind == "discrete":
        data, sim = RNG.integers(3, 11, n).astype(float), RNG.integers(3, 12, n).astype(float)
        opts = dict(discrete=True, qlims=(0, 1))
    else:
        data, sim = _sample(0.0, n), _sample(1.0, n)
        opts = dict(log_bins=kind == "log", qlims=(0.005, 0.995))
    w_data = RNG.uniform(0.5, 1.5, n)
    w_sim = RNG.uniform(0.5, 1.5, n)
    w_rep = w_sim * RNG.normal(1.0, 0.05, (4, n))
    fig, _ = module.plot_reweighting(data, sim, [w_rep], [None], ["AUSSIE"], "x", (5, 5),
                                     exp_weights=w_data, sim_weights=w_sim, **opts)
    shown = _legend_chi2(fig)
    plt.close(fig)
    expected = [compute_chi2(data, sim, w_data, w, **opts) for w in (w_sim, w_rep)]
    assert shown == pytest.approx(expected, abs=0.006)  # legends print 2 decimals


def test_signed_weights_give_finite_plot_curves():
    """lognormal-moment curves (weights with log-variance) must survive negative MC weights"""
    n = 5000
    data, sim = _sample(0.0, n), _sample(0.0, n)
    w = np.where(RNG.uniform(size=n) < 0.1, -1.0, 1.0)
    fig, _ = plotting.plot_reweighting(data, sim, [w], [np.full(n, 0.01)], ["TUnfold"], "x", (5, 5))
    shown = _legend_chi2(fig)
    plt.close(fig)
    assert all(np.isfinite(shown))


def test_repeats_combine_mean_with_stat_plus_spread():
    bins = observable_bins(_sample(), _sample(), 30)
    data = weighted_hist(_sample(), None, bins)
    w = RNG.normal(1.0, 0.05, (5, N))
    sim = _sample()
    hists = [weighted_hist(sim, wk, bins) for wk in w]
    chi2_mean, singles = chi2_of_repeats(hists, *data)
    # one repeat: the plain stat.-only chi2
    assert chi2_of_repeats(hists[:1], *data)[0] == pytest.approx(singles[0])
    # the combined prediction is the same as prediction_hist of the [K, N] weights
    assert chi2_mean == pytest.approx(chi2_per_bin(*prediction_hist(sim, w, bins), *data))
