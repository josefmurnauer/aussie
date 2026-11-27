"""Per-event prediction caches of the evaluation scripts (predictions_cache.npz).

A cached array (log nu(z), a classifier score, ...) is one value per event of a held-out set,
in that set's order. Its key (the run path) does not say WHICH events: that depends on the
reader the script built the held-out set with (path_sim, event_selection, split_half,
holdout_mod, the group or method it belongs to). A cache reused with another set of the same
length would silently attach the weights to other events.

Every entry therefore stores the fingerprint of its event set, and an entry made for other
events is recomputed. The fingerprint is the event identity that evaluate_heldout.HeldoutCache
already checks: labels, MC weights and the muon four-vectors at both levels (token 0), which
do not depend on the jet ordering, b-tagging or track inputs a run was trained with.
"""
import hashlib
import os

import numpy as np

FINGERPRINT_PREFIX = "events::"


def event_fingerprint(raw):
    """sha1 of the identity and order of the events of a WWbbData held-out set"""
    parts = [raw.labels, raw.sample_logweights, raw.x[:, 0, :4], raw.z[:, 0, :4]]
    if getattr(raw, "sample_sign", None) is not None:
        parts.append(raw.sample_sign)
    h = hashlib.sha1()
    for p in parts:
        h.update(np.ascontiguousarray(p.detach().cpu().numpy(), dtype=np.float32).tobytes())
    return h.hexdigest()


class PredictionCache:
    """npz file of per-event predictions; each entry is valid for the event set it was computed on"""

    def __init__(self, path):
        self.path = path
        self.data = dict(np.load(path)) if os.path.exists(path) else {}
        self._warned = set()

    def _fingerprint_of(self, key):
        fp = self.data.get(FINGERPRINT_PREFIX + key)
        return None if fp is None else str(fp)

    def get(self, key, events, compute):
        """the cached predictions `key` for the event set with fingerprint `events`;
        computed with compute() (and stored) when absent or made for other events"""
        if key in self.data:
            stored = self._fingerprint_of(key)
            if stored == events:
                return self.data[key]
            if stored is None:
                self._warn_unverified(key)
                return self.data[key]
            print(f"  {key}: cached for other events, recomputing")
        else:
            print(f"  predicting {key}")
        self.data[key] = compute()
        self.data[FINGERPRINT_PREFIX + key] = np.array(events)
        np.savez(self.path, **self.data)
        return self.data[key]

    def lookup(self, key, events):
        """read-only access (scripts that only use another script's cache): the entry must have
        been computed on the event set `events`"""
        stored = self._fingerprint_of(key)
        if stored is None:
            self._warn_unverified(key)
        elif stored != events:
            raise ValueError(f"{self.path}: '{key}' was computed on other events than this held-out set")
        return self.data[key]

    def _warn_unverified(self, key):
        # entries written before the fingerprints (2026-11-27) cannot be checked without inference
        if key not in self._warned:
            self._warned.add(key)
            print(f"  WARNING {key}: cached without an event fingerprint (older cache), used unverified")
