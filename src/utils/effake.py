"""
Helpers for efficiency/fake samples (converter.py effake_* / lowpt_* / trk_*):
consistent particle-level references in the in-training plots.
"""

import numpy as np
import torch


def particle_level_reference(event_flags, acceptance, mask_sim, mask_dat, z_dat, exp_weights, log=None):
    """
    Particle-level reference of the data population for the in-training plots.

    With acceptance/efficiency setups the data population holds all reco events
    (incl. fakes, whose particle-level tokens are empty), weighted by the
    acceptance delta(x) (apply_acceptance.py), while the reweighted sim holds
    the paired fiducial events. The comparable particle-level reference is the
    data events that are reconstructed AND fiducial, with delta divided out.

    Returns (z_dat, exp_weights) restricted accordingly; unchanged for samples
    without event flags or without fakes / acceptance weights (matched-only runs).
    """
    if z_dat is None or event_flags is None:
        return z_dat, exp_weights
    f_dat = event_flags[mask_dat].numpy()
    acc_dat = acceptance[mask_dat].numpy().astype(np.float64) if acceptance is not None else np.ones(len(f_dat))
    has_fakes = bool(((f_dat & 2) == 0).any())
    if not has_fakes and np.allclose(acc_dat, 1.0):
        return z_dat, exp_weights
    keep = ((f_dat & 1) > 0) & ((f_dat & 4) > 0)  # reconstructed and fiducial
    f_sim = event_flags[mask_sim].numpy()
    if log is not None:
        if not ((f_sim & 5) == 5).all():
            log.warning("particle-level plots: the sim population also contains non-fiducial or "
                        "unreconstructed events -- the comparison is not like-for-like")
        log.info(f"particle-level plots: data reference = {keep.sum()} / {len(keep)} reconstructed fiducial "
                 f"events, acceptance weight divided out (mean delta {acc_dat.mean():.4f})")
    w = None if exp_weights is None else exp_weights[keep] / acc_dat[keep]
    return z_dat[torch.from_numpy(keep)], w
