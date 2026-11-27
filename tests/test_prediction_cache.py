"""Per-event prediction caches (src.utils.prediction_cache): a cached array is reused only for the
event set it was computed on; for another set it is recomputed (writers) or refused (readers).

Run:  python -m pytest tests/test_prediction_cache.py -q
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.utils.prediction_cache import PredictionCache, event_fingerprint


def heldout(n=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return SimpleNamespace(labels=(torch.arange(n) % 2).float(), sample_logweights=torch.randn(n, generator=g),
                           x=torch.randn(n, 6, 7, generator=g), z=torch.randn(n, 6, 7, generator=g))


class Counter:
    def __init__(self, value):
        self.value, self.calls = value, 0

    def __call__(self):
        self.calls += 1
        return self.value


def test_reused_for_the_same_events_also_after_reopening(tmp_path):
    path, ev = tmp_path / "c.npz", event_fingerprint(heldout())
    f = Counter(np.arange(25.0))
    PredictionCache(path).get("run", ev, f)
    np.testing.assert_array_equal(PredictionCache(path).get("run", ev, f), np.arange(25.0))
    assert f.calls == 1


def test_recomputed_for_other_events(tmp_path):
    path = tmp_path / "c.npz"
    PredictionCache(path).get("run", event_fingerprint(heldout(seed=0)), lambda: np.zeros(25))
    other = event_fingerprint(heldout(seed=1))  # same length, other events
    np.testing.assert_array_equal(PredictionCache(path).get("run", other, lambda: np.ones(25)), np.ones(25))
    # and the stored entry now belongs to the new set
    np.testing.assert_array_equal(PredictionCache(path).lookup("run", other), np.ones(25))


def test_reader_refuses_other_events(tmp_path):
    path = tmp_path / "c.npz"
    PredictionCache(path).get("run", event_fingerprint(heldout(seed=0)), lambda: np.zeros(25))
    with pytest.raises(ValueError, match="other events"):
        PredictionCache(path).lookup("run", event_fingerprint(heldout(seed=1)))


def test_older_cache_without_fingerprints_is_used_with_a_warning(tmp_path, capsys):
    path = tmp_path / "c.npz"
    np.savez(path, run=np.arange(3.0))
    np.testing.assert_array_equal(PredictionCache(path).lookup("run", "anything"), np.arange(3.0))
    assert "unverified" in capsys.readouterr().out


def test_fingerprint_is_the_event_identity():
    raw = heldout()
    fp = event_fingerprint(raw)
    # other jet ordering / inputs of the same events: same fingerprint
    jets = SimpleNamespace(**vars(raw))
    jets.x = raw.x.clone(); jets.x[:, 2:] = jets.x[:, 2:].flip(1)
    jets.x = torch.cat([jets.x, torch.zeros(len(raw.labels), 6, 7)], 1)  # e.g. appended track tokens
    assert event_fingerprint(jets) == fp
    # other order of the events, or other weights: other fingerprint
    perm = torch.randperm(len(raw.labels), generator=torch.Generator().manual_seed(3))
    shuffled = SimpleNamespace(**{k: v[perm] for k, v in vars(raw).items()})
    assert event_fingerprint(shuffled) != fp
    reweighted = SimpleNamespace(**vars(raw)); reweighted.sample_logweights = raw.sample_logweights + 0.1
    assert event_fingerprint(reweighted) != fp
