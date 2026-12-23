"""src.utils.metrics.weighted_auc: equals sklearn for positive weights, defined for signed weights.

Run:  python -m pytest tests/test_weighted_auc.py -q
"""
import numpy as np
from sklearn.metrics import roc_auc_score

from src.utils.metrics import weighted_auc


def test_matches_sklearn_for_positive_weights_with_ties():
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, 5000)
    scores = np.round(rng.normal(labels * 0.4, 1.0), 1)  # rounded: many ties
    w = rng.uniform(0.1, 2.0, 5000)
    assert np.isclose(weighted_auc(labels, scores, w), roc_auc_score(labels, scores, sample_weight=w))


def test_negated_template_cancels_its_copy():
    """data = signal + background, minus the same background with negated weights -> AUC of signal alone"""
    rng = np.random.default_rng(2)
    sig, sim, bkg = rng.normal(0.5, 1, 3000), rng.normal(0.0, 1, 3000), rng.normal(2.0, 1, 500)
    ref = weighted_auc(np.r_[np.ones(3000), np.zeros(3000)], np.r_[sig, sim], np.ones(6000))
    labels = np.r_[np.ones(3000 + 1000), np.zeros(3000)]
    scores = np.r_[sig, bkg, bkg, sim]
    w = np.r_[np.ones(3000), np.ones(500), -np.ones(500), np.ones(3000)]
    assert np.isclose(weighted_auc(labels, scores, w), ref)


def test_wasserstein_is_nan_for_signed_weights():
    from src.utils.metrics import compute_wasserstein
    x = np.linspace(0, 1, 50)
    assert np.isnan(compute_wasserstein(x, x, exp_weights=np.r_[np.ones(49), -1.0]))
    assert compute_wasserstein(x, x + 0.1) > 0
