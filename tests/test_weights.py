"""Weight conventions (src/utils/weights.py): signed MC weights, and members combined by the
arithmetic mean of their weights.

Run:  python -m pytest tests/test_weights.py -q
"""
import numpy as np
import torch

from src.datasets import UnfoldingData
from src.utils.weights import event_weights, mean_logweight


def test_event_weights_carry_the_sign():
    w = np.array([2.0, -0.5, 1.0])
    d = UnfoldingData(sample_logweights=torch.tensor(np.log(np.abs(w))).float(),
                      sample_sign=torch.tensor(np.sign(w)).float(), batch_size=[3])
    assert np.allclose(event_weights(d), w, rtol=1e-6)
    unsigned = UnfoldingData(sample_logweights=torch.tensor(np.log(np.abs(w))).float(), batch_size=[3])
    assert np.allclose(event_weights(unsigned), np.abs(w), rtol=1e-6)


def test_members_keep_their_mean_yield():
    rng = np.random.default_rng(0)
    lw = rng.normal(0.0, 0.3, (5, 10_000))
    combined = np.exp(mean_logweight(lw))
    assert np.isclose(combined.sum(), np.exp(lw).sum(1).mean())
    # one member: unchanged; torch and numpy agree
    assert np.allclose(mean_logweight(lw[:1]), lw[0])
    assert np.allclose(mean_logweight(torch.tensor(lw)).numpy(), mean_logweight(lw))
