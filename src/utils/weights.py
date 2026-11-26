"""Per-event weight conventions of the repository (one owner each):

- event_weights: the signed MC weight of each event. The datasets store log|w| in
  `sample_logweights` and the sign separately in `sample_sign` (None = all positive); every
  yield, histogram and chi2 uses the SIGNED weight.
- mean_logweight: the combination of several members (ensemble members, repeats, posterior
  samples) of a log-weight prediction: the log of the ARITHMETIC mean of the weights,
  log(mean_k exp(lw_k)). The arithmetic mean keeps the members' mean yield (a histogram of the
  mean weights is the mean of the members' histograms, as src.utils.metrics.combine_repeats
  assumes); the geometric mean exp(mean_k lw_k) is lower by ~exp(-Var_k(lw)/2) per event
  (measured 2026-11-26 on 7 members of r40_path_epochs: -0.074 % total yield, up to -0.4 % per
  event). Identical to the member itself for K = 1.
"""
import math

import numpy as np
import torch
from scipy.special import logsumexp


def event_weights(data):
    """signed per-event MC weights sign * exp(sample_logweights) of a dataset / batch (float64
    numpy); ones if it has no weights"""
    if data.sample_logweights is None:
        return np.ones(len(data), dtype=np.float64)
    w = data.sample_logweights.detach().cpu().numpy().astype(np.float64)
    w = np.exp(w)
    sign = getattr(data, "sample_sign", None)
    return w if sign is None else w * sign.detach().cpu().numpy()


def event_sign(data, mask=None):
    """sign (+-1) of the event weights as float64 numpy (ones if unsigned), optionally masked"""
    sign = getattr(data, "sample_sign", None)
    n = len(data) if mask is None else int(np.asarray(mask).sum())
    if sign is None:
        return np.ones(n, dtype=np.float64)
    s = sign.detach().cpu().numpy().astype(np.float64)
    return s if mask is None else s[np.asarray(mask)]


def mean_logweight(lw, axis=0):
    """log of the arithmetic mean of exp(lw) over the member axis (numpy or torch)"""
    if isinstance(lw, torch.Tensor):
        return torch.logsumexp(lw, dim=axis) - math.log(lw.shape[axis])
    lw = np.asarray(lw)
    return logsumexp(lw, axis=axis) - np.log(lw.shape[axis])
