import glob
import logging
import os

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import torch
from collections import defaultdict
from dataclasses import dataclass
from tensordict import tensorclass
from typing import Callable, List, Tuple, Optional, Union

from src.datasets.base_dataset import UnfoldingData
from src.utils.observable import Observable
from src.utils.transforms import LorentzTransform

log = logging.getLogger("WWbbData")


# ----------------------------------------------------------------------------
# Branch name mapping
# ----------------------------------------------------------------------------

RECO_BRANCHES = {
    "mu_pt":  "mu_pt_NOSYS",
    "mu_eta": "mu_eta",
    "mu_phi": "mu_phi",
    "mu_e":   "mu_e_NOSYS",

    "met_met": "met_met_NOSYS",
    "met_phi": "met_phi_NOSYS",

    "jet_pt":  "jet_pt_NOSYS",
    "jet_eta": "jet_eta",
    "jet_phi": "jet_phi",
    "jet_e":   "jet_e_NOSYS",

    "jet_gn2_pb":   "jet_GN2v01_pb",
    "jet_gn2_pc":   "jet_GN2v01_pc",
    "jet_gn2_pu":   "jet_GN2v01_pu",
    "jet_gn2_ptau": "jet_GN2v01_ptau",

    "weight": "weight_total_NOSYS",
}

PARTICLE_BRANCHES = {
    "mu_pt":  "particleLevel_PL_mu_pt",
    "mu_eta": "particleLevel_PL_mu_eta",
    "mu_phi": "particleLevel_PL_mu_phi",
    "mu_e":   "particleLevel_PL_mu_e",

    "met_met": "particleLevel_PL_met_met",
    "met_phi": "particleLevel_PL_met_phi",

    "jet_pt":  "particleLevel_PL_jet_pt",
    "jet_eta": "particleLevel_PL_jet_eta",
    "jet_phi": "particleLevel_PL_jet_phi",
    "jet_e":   "particleLevel_PL_jet_e",
}

N_JET_TAGGING_SCORES = 4  # pb, pc, pu, ptau

MEV_TO_GEV = 1e-3


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

def _resolve_paths(path):
    """Accept a single parquet file, a directory of parquet chunks, or a
    list/tuple mixing either, and return a flat sorted list of file paths.
    """
    if isinstance(path, (list, tuple)):
        resolved = []
        for p in path:
            resolved.extend(_resolve_paths(p))
        return resolved
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.parquet")))
        if not files:
            raise FileNotFoundError(f"No parquet files found in directory {path}")
        return files
    return [path]


def _available_columns(paths):
    """Return the set of column names available in the parquet file(s) for
    a given population, by inspecting the schema of the first file."""
    return set(pq.ParquetFile(paths[0]).schema_arrow.names)


def _get_object_field(arrays, field, scale=1.0):
    """Extract a per-event value for a *single-object* branch (muon, MET).

    Handles the inconsistent ATLAS ntuple convention where some single-object
    branches round-trip through Parquet as length-1 nested lists while
    others are plain per-event scalars. Rather than relying on `.ndim` alone,
    we unconditionally squeeze any leftover extra dimension after converting
    to NumPy.
    """
    x = arrays[field]
    if x.ndim > 1:
        x = ak.firsts(x)
    arr = ak.to_numpy(x).astype(np.float32)

    if arr.ndim > 1:
        assert arr.shape[1] == 1, (
            f"Expected single-object branch '{field}' to squeeze to 1D, "
            f"but got shape {arr.shape}. This branch may actually contain "
            f"more than one value per event -- check the source ntuple."
        )
        arr = arr.reshape(arr.shape[0])

    return arr * scale


def _pad(arr, max_len, scale=1.0):
    padded = ak.to_numpy(ak.fill_none(ak.pad_none(arr, max_len, clip=True), 0.0))
    return padded.astype(np.float32) * scale


def _to_cartesian(pt, eta, phi, e):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    return np.stack([e, px, py, pz], axis=-1)


def _met_to_cartesian(met, met_phi):
    px = met * np.cos(met_phi)
    py = met * np.sin(met_phi)
    return np.stack([met, px, py, np.zeros_like(met)], axis=-1)


JET_ORDERS = ("pt", "dr3", "dr_all", "btag", "btag4", "btag5", "btag6")

# optional per-jet branches (only read when requested, so files without them still work)
RECO_BTAG_BRANCHES = {
    "pb": "jet_GN2v01_pb", "pc": "jet_GN2v01_pc", "pu": "jet_GN2v01_pu", "ptau": "jet_GN2v01_ptau",
    "quantile": "jet_GN2v01_Continuous_quantile",
}
TRUTH_FLAVOUR_BRANCHES = {
    "nghost_b": "particleLevel_PL_jet_nGhosts_bHadron",
    "parton": "particleLevel_PL_jet_PartonTruthLabelID",
}
PCBT_BINS = (-1, 1, 2, 3, 4, 5, 6)  # -1: |eta| > 2.5 (not taggable), 1: untagged ... 6: tightest WP
# jet_order="btag": reco jets count as b-tagged for PCBT bin >= PCBT_TAG_MIN
# (bin >= 5 gives ~76% b-efficiency in the ttbar sample, i.e. ~ the 77% WP)
PCBT_TAG_MIN = 5
# reco_btag="wp77": hard per-jet tag decision, passes the calibrated 77% GN2v01 WP (PCBT bin >= 4:
# bins 2..6 = passes 90/85/77/70/65%; ~86% b-efficiency in the 40 GeV ttbar sample)
PCBT_WP77_MIN = 4
# GN2v01 b-discriminant D_b = ln(pb / (fc pc + ftau ptau + (1 - fc - ftau) pu)); the PCBT bins
# are exact cuts on it (checked on sim_trk) at these edges, bins 2..5 lie between them
DB_FC, DB_FTAU = 0.2, 0.01
PCBT_DB_EDGES = (-1.340, -0.378, 0.844, 1.892, 2.669)

# extra per-jet scalar channels, appended after [is_mu, is_met, is_jet]
JET_EXTRA_DIMS = {
    None: 0,
    "btag_probs": 5,     # log pb, log pc, log pu, log ptau (scaled, 0 if not taggable), taggable
    "btag_pcbt": len(PCBT_BINS),  # one-hot PCBT bin (calibratable)
    "btag_wp77": 1,      # 1 if the jet passes the 77% WP, else 0 (incl. |eta| > 2.5)
    # one-hot PCBT bin + position u in [0, 1] of D_b inside the closed bins 2..5 (0 in the open
    # bins 1 and 6, whose D_b tails are generator dependent). The PCBT SFs in the event weight
    # calibrate the bin populations; u is the uncalibrated within-bin shape
    "btag_pcbt_u": len(PCBT_BINS) + 1,
    "truth_flavour": 4,  # one-hot b (ghost B hadron), c, light (u/d/s/other), gluon
    "truth_flavour_b": 1,  # only the b flag (ghost B hadron): no generator-dependent parton labels
}


def _jet_extra_fields(arrays, jet_extra):
    """jagged per-jet branches needed for a jet_extra option"""
    if jet_extra is None:
        return {}
    bm = TRUTH_FLAVOUR_BRANCHES if jet_extra in ("truth_flavour", "truth_flavour_b") else RECO_BTAG_BRANCHES
    keys = {"btag_probs": ("pb", "pc", "pu", "ptau", "quantile"), "btag_pcbt": ("quantile",), "btag_wp77": ("quantile",),
            "btag_pcbt_u": ("pb", "pc", "pu", "ptau", "quantile"),
            "truth_flavour": ("nghost_b", "parton"), "truth_flavour_b": ("nghost_b",)}[jet_extra]
    return {f"x_{k}": arrays[bm[k]] for k in keys}


def _jet_extra_features(padded, jet_extra):
    """(n_events, max_jets, JET_EXTRA_DIMS[jet_extra]) from padded per-jet fields"""
    if jet_extra == "btag_probs":
        taggable = (padded["x_quantile"] > 0).astype(np.float32)
        logp = [np.log(np.clip(padded[f"x_{k}"], 1e-6, 1.0)) / 5.0 for k in ("pb", "pc", "pu", "ptau")]
        return np.stack([lp * taggable for lp in logp] + [taggable], axis=-1)
    if jet_extra == "btag_wp77":
        return (padded["x_quantile"] >= PCBT_WP77_MIN).astype(np.float32)[..., None]
    if jet_extra in ("btag_pcbt", "btag_pcbt_u"):
        q = padded["x_quantile"]
        onehot = np.stack([(q == b).astype(np.float32) for b in PCBT_BINS], axis=-1)
        if jet_extra == "btag_pcbt":
            return onehot
        with np.errstate(divide="ignore", invalid="ignore"):
            db = np.log(padded["x_pb"] / (DB_FC * padded["x_pc"] + DB_FTAU * padded["x_ptau"]
                                          + (1 - DB_FC - DB_FTAU) * padded["x_pu"]))
        u = np.zeros_like(db, dtype=np.float32)
        for b, lo, hi in zip((2, 3, 4, 5), PCBT_DB_EDGES[:-1], PCBT_DB_EDGES[1:]):
            inside = q == b
            u[inside] = np.clip((db[inside] - lo) / (hi - lo), 0.0, 1.0)
        return np.concatenate([onehot, np.nan_to_num(u)[..., None]], axis=-1)
    if jet_extra == "truth_flavour_b":
        return (padded["x_nghost_b"] > 0).astype(np.float32)[..., None]
    if jet_extra == "truth_flavour":
        is_b = padded["x_nghost_b"] > 0
        lab = np.abs(padded["x_parton"])
        is_c = (lab == 4) & ~is_b
        is_g = (lab == 21) & ~is_b
        is_l = ~(is_b | is_c | is_g)
        return np.stack([is_b, is_c, is_l, is_g], axis=-1).astype(np.float32)
    raise ValueError(f"unknown jet_extra '{jet_extra}'")


def _ordered_jets(arrays, branch_map, mu_eta, mu_phi, jet_order="pt", extra=None, btag_key=None, eta_max=0.0):
    """Jagged jet collection (pt, eta, phi, e) in the requested order:
        "pt"     : as stored (pT-ordered)
        "dr3"    : the three pT-leading jets ordered by DeltaR to the muon,
                   all further jets kept in pT order behind them
        "dr_all" : all jets ordered by DeltaR to the muon (applied before
                   padding/truncation, so the max_jets CLOSEST jets are kept)
        "btag"   : b-jets first, each group pT-ordered -- reco: PCBT bin
                   >= PCBT_TAG_MIN (calibratable), truth: ghost-associated
                   b hadron; `btag_key` is the per-jet tag decision.
                   "btag4"/"btag5"/"btag6": same with reco PCBT bin >= 4/5/6
    Applied separately per level (reco jets vs. reco muon, truth jets vs.
    truth muon). eta_max > 0 keeps only jets with |eta| < eta_max (before the ordering)."""
    assert jet_order in JET_ORDERS, f"unknown jet_order '{jet_order}'"
    jets = {k: arrays[branch_map[f"jet_{k}"]] for k in ("pt", "eta", "phi", "e")}
    jets.update(extra or {})  # optional per-jet fields, reordered alongside
    if eta_max:
        central = abs(jets["eta"]) < eta_max
        jets = {k: v[central] for k, v in jets.items()}
        btag_key = None if btag_key is None else btag_key[central]
    if jet_order == "pt":
        return jets

    if jet_order.startswith("btag"):
        # tagged jets first; within each group the stored pT order is kept
        idx = ak.argsort(-ak.values_astype(btag_key, np.int8), axis=1, stable=True)
        return {k: v[idx] for k, v in jets.items()}

    dphi = jets["phi"] - ak.Array(mu_phi)
    dphi = (dphi + np.pi) % (2 * np.pi) - np.pi
    dr = np.sqrt((jets["eta"] - ak.Array(mu_eta)) ** 2 + dphi**2)
    dr = ak.fill_none(ak.nan_to_none(dr), np.inf)  # invalid muon -> keep order

    if jet_order == "dr_all":
        idx = ak.argsort(dr, axis=1, stable=True)
        return {k: v[idx] for k, v in jets.items()}

    idx3 = ak.argsort(dr[:, :3], axis=1, stable=True)
    return {k: ak.concatenate([v[:, :3][idx3], v[:, 3:]], axis=1) for k, v in jets.items()}


# Track tokens (track ntuples, converter.py trk_*): reco tracks / particle-level charged particles
# (already selected at conversion: pT >= 1 GeV, |eta| < 2.5; reco: tight, from the estimated
# primary vertex), appended after the jet tokens. Two channels are appended to the scalars of
# ALL tokens: [..., is_track, charge] (0 for muon, MET and jets), so existing channel positions
# do not change. 4-vectors with the charged-pion mass.
TRACK_BRANCHES = {
    "reco": ("trk_pt_NOSYS", "trk_eta", "trk_phi", "trk_charge"),
    "truth": ("particleLevel_PL_part_pt", "particleLevel_PL_part_eta", "particleLevel_PL_part_phi", "particleLevel_PL_part_charge"),
}
PION_MASS = 139.57  # MeV
N_TRACK_FLAGS = 2
# auxiliary task: reco track origin (trk_ftagTruthOriginLabel: 0 pileup, 1 fake, 2 primary, 3 from B,
# 4 from B->C, 5 from C, 6 from tau, 7 other secondary) -> pileup/fake, primary, from b, from c, other
TRACK_ORIGIN_BRANCH = "trk_ftagTruthOriginLabel"
TRACK_DZ0_BRANCH = "trk_dz0sintheta"  # |z0 sin(theta)| w.r.t. the primary vertex [mm] (< 0.5 at conversion)
TRACK_ORIGIN_CLASSES = np.array([0, 0, 1, 2, 2, 3, 4, 4])
N_TRACK_ORIGIN_CLASSES = 5


def _tracks_near_jets(arrays, level, r_max, chunk=500_000):
    """per track (or particle): min DeltaR to a jet of the same level < r_max (jagged bool)"""
    eta_k, phi_k = TRACK_BRANCHES[level][1], TRACK_BRANCHES[level][2]
    bm = RECO_BRANCHES if level == "reco" else PARTICLE_BRANCHES
    out = []
    for i in range(0, len(arrays), chunk):
        a = arrays[i:i + chunk]
        t = ak.zip({"eta": a[eta_k], "phi": a[phi_k]})
        j = ak.zip({"eta": a[bm["jet_eta"]], "phi": a[bm["jet_phi"]]})
        pairs = ak.cartesian({"t": t, "j": j}, axis=1, nested=True)
        dphi = (pairs.t.phi - pairs.j.phi + np.pi) % (2 * np.pi) - np.pi
        dr2 = (pairs.t.eta - pairs.j.eta) ** 2 + dphi**2
        out.append(ak.fill_none(ak.min(dr2, axis=2), np.inf) < r_max**2)
    return ak.concatenate(out) if len(out) > 1 else out[0]


def _append_tracks(features, mask, arrays, level, n_tracks, dr_jet=0.0, with_labels=False, pt_min=0.0, dz0_max=0.0):
    """append the n_tracks highest-pT tracks (or charged particles) as tokens
    (float32, written in place: these arrays are (events x n_tracks) large).
    dr_jet > 0: only tracks within DeltaR < dr_jet of a jet of the same level.
    pt_min > 0: only tracks / charged particles with pT > pt_min [GeV].
    dz0_max > 0: only reco tracks with |z0 sin(theta)| < dz0_max [mm] (pileup suppression).
    with_labels: also return per-token track-origin classes (reco; -1 for non-track tokens)."""
    pt_k, eta_k, phi_k, q_k = TRACK_BRANCHES[level]
    n_ev, _, n_feat = features.shape
    keep = _tracks_near_jets(arrays, level, dr_jet) if dr_jet else None
    cuts = []
    if pt_min:
        cuts.append(arrays[pt_k] * MEV_TO_GEV > pt_min)
    if dz0_max and level == "reco":
        cuts.append(abs(arrays[TRACK_DZ0_BRANCH]) < dz0_max)
    for c in cuts:
        keep = c if keep is None else keep & c
    pick = (lambda v: v[keep]) if keep is not None else (lambda v: v)
    order = ak.argsort(pick(arrays[pt_k]), axis=1, ascending=False)
    n = np.minimum(ak.to_numpy(ak.num(pick(arrays[pt_k]))), n_tracks)
    valid = np.arange(n_tracks)[None, :] < n[:, None]

    def pad(key, fill=0.0, dtype=np.float32):
        return ak.to_numpy(ak.fill_none(ak.pad_none(pick(arrays[key])[order], n_tracks, clip=True), fill)).astype(dtype)

    trk = np.zeros((n_ev, n_tracks, n_feat + N_TRACK_FLAGS), dtype=np.float32)
    pt, phi = pad(pt_k) * np.float32(MEV_TO_GEV), pad(phi_k)
    trk[..., 1] = pt * np.cos(phi)
    trk[..., 2] = pt * np.sin(phi)
    del phi
    trk[..., 3] = pt * np.sinh(pad(eta_k))
    del pt
    trk[..., 0] = np.sqrt(trk[..., 1] ** 2 + trk[..., 2] ** 2 + trk[..., 3] ** 2 + np.float32((PION_MASS * MEV_TO_GEV) ** 2))
    trk[..., 0] *= valid
    trk[..., -2] = valid
    trk[..., -1] = pad(q_k) * valid
    out = torch.zeros(n_ev, features.shape[1] + n_tracks, n_feat + N_TRACK_FLAGS)
    out[:, :features.shape[1], :n_feat] = features
    out[:, features.shape[1]:] = torch.from_numpy(trk)
    del trk
    labels = None
    if with_labels:
        labels = torch.full((n_ev, features.shape[1] + n_tracks), -1, dtype=torch.int8)
        if TRACK_ORIGIN_BRANCH in arrays.fields:
            origin = pad(TRACK_ORIGIN_BRANCH, fill=-1, dtype=np.int64)
            cls = np.where(valid & (origin >= 0), TRACK_ORIGIN_CLASSES[np.clip(origin, 0, 7)], -1)
            labels[:, features.shape[1]:] = torch.from_numpy(cls.astype(np.int8))
    return out, torch.cat([mask, torch.from_numpy(valid)], dim=1), labels


def _build_tokens(arrays, branch_map, max_jets, n_events, include_tagging=False, drop_invalid=False,
                  jet_order="pt", jet_extra=None, jet_eta_max=0.0):
    """Build (features, mask, valid) for one event collection at one
    level (reco/truth).

    Token layout: [muon, met, jet_0, ..., jet_{max_jets-1}]
    Feature layout: [E, px, py, pz, is_mu, is_met, is_jet]

    Only the one-hot token-TYPE flags are kept as scalar auxiliary
    channels. No pT scalar and no GN2 tagging scores are included --
    `include_tagging` is accepted for call-site backward compatibility
    but is IGNORED.

    All pt/energy quantities are converted from MeV (raw ntuple units)
    to GeV.

    Some branches (most notably particle-level muon kinematics) can
    contain NaN for a small fraction of events -- e.g. when the
    truth-level lepton isn't actually a muon. `valid` marks events where
    ALL features are finite.
    """
    n_tokens = 2 + max_jets
    n_scalars = 3 + JET_EXTRA_DIMS[jet_extra]  # is_mu, is_met, is_jet [+ per-jet extras]

    mu_pt  = _get_object_field(arrays, branch_map["mu_pt"], scale=MEV_TO_GEV)
    mu_eta = _get_object_field(arrays, branch_map["mu_eta"])
    mu_phi = _get_object_field(arrays, branch_map["mu_phi"])
    mu_e   = _get_object_field(arrays, branch_map["mu_e"], scale=MEV_TO_GEV)
    mu_4vec = _to_cartesian(mu_pt, mu_eta, mu_phi, mu_e)
    assert mu_4vec.shape == (n_events, 4), f"mu_4vec shape mismatch: {mu_4vec.shape}"

    met     = _get_object_field(arrays, branch_map["met_met"], scale=MEV_TO_GEV)
    met_phi = _get_object_field(arrays, branch_map["met_phi"])
    met_4vec = _met_to_cartesian(met, met_phi)
    assert met_4vec.shape == (n_events, 4), f"met_4vec shape mismatch: {met_4vec.shape}"

    btag_key = None
    if jet_order.startswith("btag"):
        if branch_map is PARTICLE_BRANCHES:
            btag_key = arrays[TRUTH_FLAVOUR_BRANCHES["nghost_b"]] > 0
        else:
            tag_min = int(jet_order[4:]) if len(jet_order) > 4 else PCBT_TAG_MIN
            btag_key = arrays[RECO_BTAG_BRANCHES["quantile"]] >= tag_min
    jets = _ordered_jets(arrays, branch_map, mu_eta, mu_phi, jet_order,
                         extra=_jet_extra_fields(arrays, jet_extra), btag_key=btag_key, eta_max=jet_eta_max)
    n_jets = ak.num(jets["pt"]).to_numpy()
    jets_4vec = _to_cartesian(
        _pad(jets["pt"], max_jets, scale=MEV_TO_GEV),
        _pad(jets["eta"], max_jets),
        _pad(jets["phi"], max_jets),
        _pad(jets["e"], max_jets, scale=MEV_TO_GEV),
    )
    assert jets_4vec.shape == (n_events, max_jets, 4), (
        f"jets_4vec shape mismatch: {jets_4vec.shape}"
    )

    momenta = np.zeros((n_events, n_tokens, 4), dtype=np.float32)
    momenta[:, 0] = mu_4vec
    momenta[:, 1] = met_4vec
    momenta[:, 2:] = jets_4vec

    # scalar layout: [is_mu, is_met, is_jet]
    scalars = np.zeros((n_events, n_tokens, n_scalars), dtype=np.float32)
    scalars[:, 0, 0] = 1.0
    scalars[:, 1, 1] = 1.0
    scalars[:, 2:, 2] = 1.0
    if jet_extra is not None:
        padded = {k: _pad(v, max_jets) for k, v in jets.items() if k.startswith("x_")}
        real_jet = (np.arange(max_jets)[None, :] < n_jets[:, None])[..., None]
        scalars[:, 2:, 3:] = _jet_extra_features(padded, jet_extra) * real_jet

    features = np.concatenate([momenta, scalars], axis=-1)

    # ---- NaN handling ----
    valid = np.isfinite(features).reshape(n_events, -1).all(axis=1)
    n_invalid = (~valid).sum()

    if n_invalid > 0:
        if drop_invalid:
            log.warning(
                f"{n_invalid} / {n_events} events have non-finite features "
                f"(likely non-muon truth lepton) -- will be dropped"
            )
        else:
            log.warning(f"Replacing {n_invalid} non-finite event(s) with 0.0")
            features = np.nan_to_num(features, nan=0.0)

    mask = np.zeros((n_events, n_tokens), dtype=bool)
    mask[:, :2] = True
    mask[:, 2:] = np.arange(max_jets)[None, :] < n_jets[:, None]

    return (
        torch.from_numpy(features).float(),
        torch.from_numpy(mask),
        torch.from_numpy(valid),
    )


def _needed_columns(branch_map, include_weight=False):
    cols = [v for k, v in branch_map.items() if k != "weight"]
    if include_weight and "weight" in branch_map:
        cols.append(branch_map["weight"])
    return cols


# ----------------------------------------------------------------------------
# Truth-level prior flattening of the simulation
#
# A flattening table defines an event weight f(z) on the RAW truth tokens
# [E, px, py, pz, flags] (GeV, pT-ordered jets). WWbbData.read(flatten_table=...)
# multiplies the SIM event weights by f, i.e. both AUSSIE steps are trained
# with a flattened truth prior; the final unfolded weight of a sim event is
# f(z) x exp(lw_z). Tables are computed once with compute_flatten_table, so
# training and held-out evaluation use exactly the same f.
# ----------------------------------------------------------------------------

FLATTEN_MODES = ("n_jets", "jet_pt")


def _truth_njets(z):
    return (z[:, 2:, 0] > 0).sum(1).cpu().numpy()


def _truth_jet_pts(z, n=3):
    return torch.sqrt(z[:, 2 : 2 + n, 1] ** 2 + z[:, 2 : 2 + n, 2] ** 2).cpu().numpy()


def _bin_index(values, edges):
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)


def _flatten_raw_factor(z, table):
    if str(table["mode"]) == "n_jets":
        n = _truth_njets(z)
        return table["factors"][_bin_index(n, table["edges"])]
    pts = _truth_jet_pts(z)
    f = np.ones(len(pts))
    for k in range(3):
        f *= table[f"G{k}"][_bin_index(pts[:, k], table[f"edges{k}"])]
    return f


def flatten_logweights(z, table):
    """log f(z) for raw truth tokens z (n_events, n_tokens, 7); `table` is a
    path or the loaded npz of compute_flatten_table."""
    if isinstance(table, str):
        table = np.load(table)
    f = np.minimum(_flatten_raw_factor(z, table), float(table["clip_value"])) * float(table["norm"])
    return np.log(f)


def truth_keys(event_number, mu_pt):
    """int64 event key from eventNumber and the raw truth-muon pT (float32 bits); eventNumber alone is
    not unique in the Pythia ntuples (duplicated events across files)."""
    ev = np.asarray(event_number).astype(np.uint64).reshape(-1)
    bits = np.asarray(mu_pt, dtype=np.float32).reshape(-1).view(np.uint32).astype(np.uint64)
    assert len(ev) == len(bits), (len(ev), len(bits))
    with np.errstate(over="ignore"):
        return (ev * np.uint64(1000003) + bits).view(np.int64)


def _first_value(col):
    """per-event scalar of a (possibly jagged) column: first entry, 0 if missing"""
    if col.ndim > 1:
        col = ak.firsts(col, axis=1)
    return ak.to_numpy(ak.fill_none(col, 0.0)).astype(np.float32)


def lookup_logw_table(keys, table):
    """log r per event from a table (npz: sorted int64 'keys', 'logw') written by make_closure_weights.py"""
    if isinstance(table, str):
        table = np.load(table)
    tk, tl = table["keys"], table["logw"]
    idx = np.clip(np.searchsorted(tk, keys), 0, len(tk) - 1)
    found = tk[idx] == keys
    assert found.all(), f"{(~found).sum()} of {len(keys)} events missing in the log-weight table"
    return tl[idx].astype(np.float64)


def compute_flatten_table(path_sim, mode, out, max_jets=10, clip=20.0, n_bins=25, n_iter=30,
                          num=None, seed=42):
    """
    Compute a truth-level flattening table on the sim sample and save it to
    `out` (.npz).

      mode="n_jets" : f = 1 / p(n_jets^truth), flat over 3..max_jets
      mode="jet_pt" : iterative raking of the truth pT of jets 1, 2, 3, giving
                      a separable f = G1(pT1) G2(pT2) G3(pT3) under which all
                      three marginals are ~flat in log-spaced bins (0.1-99.9%
                      quantile range; outside it the edge bins' factors apply)

    Per-event factors are clipped at `clip` x their median, then normalized so
    the total sim weight is unchanged.

    Usage:
        python -c "
        from src.datasets.wwbb import compute_flatten_table
        compute_flatten_table('data/sim', 'n_jets', 'data/flatten/n_jets.npz')
        "
    """
    assert mode in FLATTEN_MODES, f"unknown flatten mode '{mode}'"
    paths = _resolve_paths(path_sim)
    columns = list(dict.fromkeys(_needed_columns(PARTICLE_BRANCHES) + [RECO_BRANCHES["weight"]]))
    arrays, _ = _load_arrays(paths, columns, num=num, seed=seed)
    z, _, valid = _build_tokens(arrays, PARTICLE_BRANCHES, max_jets, len(arrays), drop_invalid=True)
    z = torch.nan_to_num(z[valid], nan=0.0)
    w = ak.to_numpy(arrays[RECO_BRANCHES["weight"]]).astype(np.float64)[valid.numpy()]

    table = {"mode": mode, "max_jets": max_jets, "clip": clip}
    if mode == "n_jets":
        n = _truth_njets(z)
        edges = np.arange(n.min(), max_jets + 2, dtype=float)
        h = np.bincount(_bin_index(n, edges), weights=w, minlength=len(edges) - 1)
        table.update(edges=edges, factors=np.where(h > 0, h.sum() / (len(h) * h), 1.0))
    else:
        pts = _truth_jet_pts(z)
        idx = []
        for k in range(3):
            lo, hi = np.quantile(pts[:, k][pts[:, k] > 0], (0.001, 0.999))
            edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
            table[f"edges{k}"], table[f"G{k}"] = edges, np.ones(n_bins)
            idx.append(_bin_index(pts[:, k], edges))
        for _ in range(n_iter):
            for k in range(3):
                f = np.prod([table[f"G{j}"][idx[j]] for j in range(3)], axis=0)
                h = np.bincount(idx[k], weights=w * f, minlength=n_bins)
                table[f"G{k}"] = table[f"G{k}"] * np.where(h > 0, h.sum() / (n_bins * h), 1.0)

    f_raw = _flatten_raw_factor(z, table)
    table["clip_value"] = clip * np.median(f_raw)
    f = np.minimum(f_raw, table["clip_value"])
    table["norm"] = w.sum() / (w * f).sum()
    f = f * table["norm"]

    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    np.savez(out, **table)

    # report flatness and the statistical cost
    ess = lambda x: x.sum() ** 2 / (x**2).sum()
    print(f"{mode}: {len(w)} events, clipped {np.mean(f_raw > table['clip_value']):.4f}, "
          f"ESS/ESS(unflattened) = {ess(w * f) / ess(w):.3f}")
    if mode == "n_jets":
        n = _truth_njets(z)
        for v in np.unique(n):
            m = n == v
            print(f"   n_jets={v:2d}: share before {w[m].sum() / w.sum():.4f}, after {(w * f)[m].sum() / (w * f).sum():.4f}")
    else:
        pts = _truth_jet_pts(z)
        for k in range(3):
            e = table[f"edges{k}"]
            h = np.histogram(pts[:, k], bins=e, weights=w * f)[0]
            print(f"   jet {k + 1}: pT {e[0]:.0f}-{e[-1]:.0f} GeV, flattened bin contents max/min = {h.max() / h.min():.2f}")
    return table


HOLDOUT_BRANCH = "eventNumber"


# requirements (pass_reco, pass_truth, fiducial) per event_selection, see
# convert_to_parquet.convert_effake_to_parquet; fiducial implies pass_truth
EVENT_SELECTIONS = {
    "matched": (True, True, None),       # paired events (default, as for the old files)
    "reco": (True, None, None),          # paired + fakes
    "truth": (None, True, None),         # paired + misses
    "all": (None, None, None),
    "fid_reco": (True, None, True),      # reco events of the fiducial region (paired)
    "nonfid_reco": (True, None, False),  # reco events outside it (fakes, paired non-fiducial)
    "fid_truth": (None, None, True),     # fiducial particle-level events (paired + misses)
    "fid_miss": (False, None, True),     # fiducial particle-level events without reco (misses)
}
# fiducial particle-level regions (on top of the particle-level selection of the
# ntuples: >= 1 muon with pT > 25 GeV and |eta| < 2.5, >= 3 jets with pT > 20 GeV, |eta| < 4.5)
#   "b1"   : >= 1 muon and >= 1 jet with a ghost-matched B hadron
#   "reco" : the reco selection mirrored at particle level: mu+jets channel, muon pT >= 40 GeV,
#            the three leading jets pT >= 40 GeV, >= 1 ghost-B jet with |eta| < 2.5 (b-tagging
#            acceptance; reco: >= 1 b-tag at the 77% WP)
#   "lowpt": the same with muon pT >= 10 GeV and jets >= 20 GeV (signal-only lowpt ntuples, whose
#            ntuple selection applies the same cuts at reco level; effective thresholds 25 / 20 GeV)
FIDUCIAL_DEFS = {
    "b1": dict(mujets=False, mu_pt=0.0, n_lead=0, lead_jet_pt=0.0, b_eta=np.inf),
    "reco": dict(mujets=True, mu_pt=40.0, n_lead=3, lead_jet_pt=40.0, b_eta=2.5),
    "lowpt": dict(mujets=True, mu_pt=10.0, n_lead=3, lead_jet_pt=20.0, b_eta=2.5),
    # jet-threshold scan on the lowpt samples (reco: the same cut via reco_jet_pt_min)
    "j30": dict(mujets=True, mu_pt=10.0, n_lead=3, lead_jet_pt=30.0, b_eta=2.5),
    "j35": dict(mujets=True, mu_pt=10.0, n_lead=3, lead_jet_pt=35.0, b_eta=2.5),
}
# "pass_truth": the particle-level selection of the converter itself (pass_truth), e.g. the tight-region
# files (tight_region/convert), whose particle-level tree holds fiducial events only; it needs no
# particle-level columns, so it also works for data and background files (pass_truth = False)
PASS_TRUTH_FIDUCIAL = "pass_truth"
FIDUCIAL_COLUMNS = ("particleLevel_PL_mu_pt", "particleLevel_PL_jet_pt", "particleLevel_PL_jet_eta",
                    "particleLevel_PL_jet_nGhosts_bHadron", "particleLevel_PL_pass_mujets_NOSYS")
FLAG_COLUMNS = ("pass_reco", "pass_truth", "fiducial")


def fiducial_mask(arrays, definition="b1", jet_eta_max=0.0):
    """particle-level fiducial region per event (FIDUCIAL_DEFS); needs pass_truth and FIDUCIAL_COLUMNS.
    jet_eta_max > 0: the leading-jet thresholds count only jets with |eta| < jet_eta_max.
    definition "pass_truth" (PASS_TRUTH_FIDUCIAL): fiducial = pass_truth, needs no other column"""
    if definition == PASS_TRUTH_FIDUCIAL:
        return ak.to_numpy(arrays["pass_truth"]).astype(bool)
    d = FIDUCIAL_DEFS[definition]
    mu_pt = arrays["particleLevel_PL_mu_pt"] * MEV_TO_GEV
    jet_pt = arrays["particleLevel_PL_jet_pt"] * MEV_TO_GEV
    if jet_eta_max:
        jet_pt = jet_pt[abs(arrays["particleLevel_PL_jet_eta"]) < jet_eta_max]
    jet_pt = ak.sort(jet_pt, ascending=False)
    is_b = (arrays["particleLevel_PL_jet_nGhosts_bHadron"] > 0) & (abs(arrays["particleLevel_PL_jet_eta"]) < d["b_eta"])
    ok = ak.to_numpy(arrays["pass_truth"]).astype(bool)
    ok &= ak.to_numpy(ak.sum(mu_pt >= d["mu_pt"], axis=1) >= 1)
    ok &= ak.to_numpy(ak.sum(is_b, axis=1) >= 1)
    if d["n_lead"]:
        ok &= ak.to_numpy(ak.fill_none(ak.pad_none(jet_pt, d["n_lead"])[:, d["n_lead"] - 1], -1.0) >= d["lead_jet_pt"])
    if d["mujets"]:
        ok &= ak.to_numpy(arrays["particleLevel_PL_pass_mujets_NOSYS"]).astype(bool)
    return ok


# columns that only some files of a population carry, with the value for the others
# (acceptance: apply_acceptance.py rewrites the reco files, the particle-level-only files are linked unchanged)
# (weight_total_NOSYS: a population that mixes weighted MC with files without weights, e.g. data plus a
# negated background template; see unit_weight_dsid for data whose files do carry the column)
OPTIONAL_COLUMNS = {"acceptance": 1.0, "weight_total_NOSYS": 1.0}


def _any_file_has(paths, column):
    return any(column in pq.ParquetFile(p).schema_arrow.names for p in paths)


def _read_parquet(path, columns):
    """ak.from_parquet, filling OPTIONAL_COLUMNS that this file does not carry"""
    names = set(pq.ParquetFile(path).schema_arrow.names)
    missing = [c for c in columns if c not in names and c in OPTIONAL_COLUMNS]
    arrays = ak.from_parquet(path, columns=[c for c in columns if c not in missing])
    for c in missing:
        arrays = ak.with_field(arrays, np.full(len(arrays), OPTIONAL_COLUMNS[c], dtype=np.float32), c)
    return arrays[columns]


def _reco_jet_cut(arrays, pt_min, eta_max=0.0):
    """three leading reco jets with pT >= pt_min (GeV) [among the jets with |eta| < eta_max]"""
    pt = arrays[RECO_BRANCHES["jet_pt"]] * MEV_TO_GEV
    if eta_max:
        pt = pt[abs(arrays[RECO_BRANCHES["jet_eta"]]) < eta_max]
    pt = ak.sort(pt, ascending=False)
    return ak.to_numpy(ak.fill_none(ak.pad_none(pt, 3)[:, 2], -1.0) >= pt_min)


def _reco_cut(arrays, jet_pt_min, mu_pt_min, jet_eta_max=0.0):
    """tighter reco selection: three leading jets >= jet_pt_min and the muon >= mu_pt_min (GeV)"""
    ok = np.ones(len(arrays), dtype=bool)
    if jet_pt_min:
        ok &= _reco_jet_cut(arrays, jet_pt_min, jet_eta_max)
    if mu_pt_min:
        ok &= ak.to_numpy(ak.fill_none(ak.max(arrays[RECO_BRANCHES["mu_pt"]] * MEV_TO_GEV, axis=1), -1.0) >= mu_pt_min)
    return ok


def _population_holdout(holdout, override):
    """holdout of one population: the override if given ("none" -> no holdout), else holdout"""
    if override is None:
        return holdout
    assert override in ("none", "exclude", "only"), f"unknown holdout override '{override}'"
    return None if override == "none" else override


def _load_arrays(paths, columns, num=None, seed=42, holdout=None, holdout_mod=10, event_selection="matched",
                 split_half=None, fiducial="b1", reco_jet_pt_min=0.0, reco_mu_pt_min=0.0, shard=None,
                 jet_eta_max=0.0):
    """Load one or more parquet files as a single Awkward Array,
    optionally drawing a random subset of `num` events uniformly
    across ALL files rather than taking the first `num` events.

    `holdout` reserves the events with eventNumber % holdout_mod == 0 as
    a fixed evaluation set, independent of `num`/`seed` (and of the
    DSID mix, unlike holding out whole files):
        None      : use all events
        "exclude" : drop the held-out events (training pool)
        "only"    : keep only the held-out events (evaluation set)

    `event_selection` (see EVENT_SELECTIONS) applies to files with
    pass_reco / pass_truth flags (efficiency/fake ntuples; files without
    them contain paired events only) and is applied before holdout and
    subsampling. For such files the returned array also has the per-event
    flags pass_reco, pass_truth and fiducial.

    `split_half` (0 / 1) keeps only the events with
    (eventNumber // holdout_mod) % 2 == split_half, e.g. for closure tests
    with statistically independent halves (both halves keep held-out events);
    compensated in weight_scale like the subsampling.

    Returns
    -------
    arrays : ak.Array
    weight_scale : float
        Compensation factor (total / num_kept) intended to be
        multiplied onto the event weight branch so that the SUM of
        weights in the subsample remains an unbiased estimator of the
        full-sample weight sum (total counted before any holdout split).
    """
    has_flags = {"pass_reco", "pass_truth"} <= _available_columns(paths)
    if not has_flags and event_selection != "matched":
        raise ValueError(f"event_selection='{event_selection}' needs files with pass_reco/pass_truth flags "
                         f"(converter.py effake_sim / effake_pseudodata)")
    need_reco, need_truth, need_fid = EVENT_SELECTIONS[event_selection]
    flag_inputs = ["pass_reco", "pass_truth"] + list(FIDUCIAL_COLUMNS) * (fiducial != PASS_TRUTH_FIDUCIAL)
    tighter_reco = bool(reco_jet_pt_min or reco_mu_pt_min)
    if tighter_reco:
        assert has_flags, "reco_jet_pt_min / reco_mu_pt_min need efficiency/fake files (pass_reco / pass_truth flags)"
        flag_inputs += [RECO_BRANCHES["jet_pt"], RECO_BRANCHES["mu_pt"]] + [RECO_BRANCHES["jet_eta"]] * bool(jet_eta_max)
    need_event_number = holdout is not None or split_half is not None
    light_columns = list(dict.fromkeys([HOLDOUT_BRANCH] * need_event_number + flag_inputs * has_flags))
    read_columns = list(dict.fromkeys(columns + light_columns))
    out_columns = list(dict.fromkeys(list(columns) + (list(FLAG_COLUMNS) if has_flags else [])))

    # ---- pass 1: per file, decide on the light columns which rows are used (event selection,
    # split half, holdout), so that pass 2 reads the full columns only for the selected rows --
    # the memory then scales with the selected events, not with the files
    sel_masks, pool_masks = [], []
    for path in paths:
        if light_columns:
            light = _read_parquet(path, light_columns)
            n = len(light)
        else:
            light, n = None, pq.ParquetFile(path).metadata.num_rows
        sel = np.ones(n, dtype=bool)
        if has_flags:
            if tighter_reco:  # tighter reco selection: failing reco events become misses (or drop out)
                light = ak.with_field(light, ak.to_numpy(light["pass_reco"]).astype(bool)
                                      & _reco_cut(light, reco_jet_pt_min, reco_mu_pt_min, jet_eta_max), "pass_reco")
            light = ak.with_field(light, fiducial_mask(light, fiducial, jet_eta_max), "fiducial")
            sel &= ak.to_numpy(light["pass_reco"]).astype(bool) | ak.to_numpy(light["fiducial"]).astype(bool) | \
                (ak.to_numpy(light["pass_truth"]).astype(bool) & (not tighter_reco))
            for flag, need in (("pass_reco", need_reco), ("pass_truth", need_truth), ("fiducial", need_fid)):
                if need is not None:
                    sel &= ak.to_numpy(light[flag]).astype(bool) == need
        pool_mask = sel.copy()
        if need_event_number:
            ev = ak.to_numpy(light[HOLDOUT_BRANCH])
            if split_half is not None:
                pool_mask &= (ev // holdout_mod) % 2 == split_half
            if holdout is not None:
                match holdout:
                    case "exclude":
                        pool_mask &= ev % holdout_mod != 0
                    case "only":
                        pool_mask &= ev % holdout_mod == 0
                    case _:
                        raise ValueError(f"Unknown holdout mode '{holdout}'")
        sel_masks.append(sel)
        pool_masks.append(pool_mask)

    n_all = sum(len(m) for m in sel_masks)
    total = int(sum(m.sum() for m in sel_masks))     # after the event selection, before split / holdout
    pool_sizes = [int(m.sum()) for m in pool_masks]
    pool = sum(pool_sizes)
    if has_flags:
        log.info(f"  event_selection='{event_selection}': {total} / {n_all} events")
    if split_half is not None or holdout is not None:
        log.info(f"  split_half={split_half}, holdout='{holdout}' (eventNumber % {holdout_mod}): {pool} / {total} events")

    # random subsample over all files (same choice as the former one-pass loading)
    if num is not None and num < pool:
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(pool, size=num, replace=False))
        weight_scale = total / num
        log.info(
            f"  randomly sampled {num} / {pool} events "
            f"(seed={seed}, weight compensation factor={weight_scale:.4f})"
        )
    else:
        chosen = None
        weight_scale = total / pool
        if num is not None:
            log.info(f"  requested {num} events but only {pool} available -- using all events")

    # multi-GPU training with the data on each GPU: keep only this rank's disjoint, equal-sized shard
    # of the chosen events (shard = (rank, count)); compensated in weight_scale like the subsampling
    if shard is not None and shard[1] > 1:
        rank, count = shard
        chosen = np.arange(pool) if chosen is None else chosen
        chosen = chosen[rank::count][: len(chosen) // count]
        weight_scale *= count
        log.info(f"  shard {rank} / {count}: {len(chosen)} events")

    # ---- pass 2: full columns, only the chosen rows of each file
    parts, offset = [], 0
    for path, pool_mask, size in zip(paths, pool_masks, pool_sizes):
        rows = np.flatnonzero(pool_mask)
        if chosen is not None:
            lo, hi = np.searchsorted(chosen, [offset, offset + size])
            rows = rows[chosen[lo:hi] - offset]
        offset += size
        if len(rows) == 0:
            continue
        arr = _read_parquet(path, read_columns)[rows]
        if has_flags:
            if tighter_reco:
                arr = ak.with_field(arr, ak.to_numpy(arr["pass_reco"]).astype(bool)
                                    & _reco_cut(arr, reco_jet_pt_min, reco_mu_pt_min, jet_eta_max), "pass_reco")
            arr = ak.with_field(arr, fiducial_mask(arr, fiducial, jet_eta_max), "fiducial")
        # to_packed: copy the selected rows into compact buffers (indexing alone keeps the
        # full-file buffers alive, i.e. all files in memory)
        parts.append(ak.to_packed(arr[out_columns]))
    arrays = parts[0] if len(parts) == 1 else ak.concatenate(parts)

    return arrays, weight_scale


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------

@tensorclass
class WWbbData(UnfoldingData):

    @classmethod
    def read(
        cls,
        path_sim: Union[str, List[str]],
        path_data: Union[str, List[str]],
        max_jets: int = 6,
        device: Optional[torch.device] = None,
        num_sim: Optional[int] = None,
        num_data: Optional[int] = None,
        num: Optional[int] = None,
        normalize: bool = False,
        seed: int = 42,
        include_tagging: bool = True,
        holdout: Optional[str] = None,
        holdout_mod: int = 10,
        holdout_data: Optional[str] = None,
        unit_weight_dsid: Optional[int] = None,
        jet_order: str = "pt",
        flatten_table: Optional[str] = None,
        reco_btag: Optional[str] = None,
        truth_flavour: Union[bool, str] = False,
        max_jets_truth: Optional[int] = None,
        signed_weights: bool = False,
        keep_dsid: bool = False,
        event_selection: str = "matched",
        keep_event_number: bool = False,
        swap_levels: bool = False,
        event_selection_sim: Optional[str] = None,
        event_selection_data: Optional[str] = None,
        split_half_sim: Optional[int] = None,
        split_half_data: Optional[int] = None,
        weight_level: str = "reco",
        fiducial: str = "b1",
        tracks: int = 0,
        reco_jet_pt_min: float = 0.0,
        reco_mu_pt_min: float = 0.0,
        jet_eta_max: float = 0.0,
        tracks_dr_jet: float = 0.0,
        tracks_pt_min: float = 0.0,
        tracks_dz0sintheta_max: float = 0.0,
        track_labels: bool = False,
        shard: Optional[Tuple[int, int]] = None,
        data_flatten_table: Optional[str] = None,
        data_logw_table: Optional[str] = None,
        keep_truth_key: bool = False,
        sim_logw_table: Optional[str] = None,
        joint_levels: bool = False,
        joint_reco_tracks: bool = True,
    ):
        """
        path_data may point at either Herwig pseudodata (MC, has truth +
        weight_total_NOSYS) or real collision data (has neither).
        Availability is detected automatically per population by
        inspecting the parquet schema.

        holdout / holdout_mod: see _load_arrays -- reserve a fixed,
        eventNumber-based evaluation set shared by runs with different
        num_sim/num_data.
        holdout_data: overrides holdout for the data population ("none" = use all its events,
        e.g. real data with a background template, while the sim keeps holdout="exclude").
        unit_weight_dsid: events with this dsid get weight 1 (real data, dsid 0, mixed with a
        weighted background template in one population); times the "acceptance" column if the
        files carry one (apply_acceptance: delta(x) of the data events).

        jet_order: "pt" (default), "dr3" or "dr_all" -- see _ordered_jets;
        applied to reco and truth jets alike.

        reco_btag: None, "probs" (raw GN2 pb/pc/pu/ptau, uncalibrated) or
        "pcbt" (one-hot PCBT bins, calibratable) or "pcbt_u" (PCBT one-hot + D_b
        position inside the closed bins 2..5) or "wp77" (hard 0/1 tag at the 77% WP)
        as extra per-jet reco inputs.
        truth_flavour: per-jet truth flavour one-hot (b/c/light/gluon from
        nGhosts_bHadron and PartonTruthLabelID) in the particle-level tokens;
        "b": only the b flag (ghost B hadron), without the parton labels.
        max_jets_truth: number of particle-level jet tokens (default: max_jets),
        e.g. 3 reco jets but 10 particle-level jets.
        signed_weights: keep the sign of negative MC weights (sample_sign);
        otherwise |w| is used (sample_logweights always hold log|w|).
        keep_dsid: also return the per-event MC sample id (field dsid).
        event_selection: which events of efficiency/fake files to use (see
        EVENT_SELECTIONS / _load_arrays); event_selection_sim / _data override
        it per population. Fakes get empty particle-level tokens (mask_z False),
        misses empty reco tokens (mask_x False); flags in event_flags.
        split_half_sim / _data: (eventNumber // holdout_mod) % 2 half (closure tests).
        weight_level: "reco" (weight_total_NOSYS) or "truth" (weight_truth_NOSYS,
        the particle-level weight of the efficiency/fake files; MC only). One level for all
        events: a selection with events that do not exist at that level (misses at "reco",
        fakes at "truth"; their weight there is 0) raises a ValueError.
        fiducial: particle-level fiducial region of the fid_* selections (FIDUCIAL_DEFS).
        reco_jet_pt_min: tighter reco selection (three leading reco jets >= this pT in GeV) on
        efficiency/fake files; reco events failing it count as not reconstructed.
        reco_mu_pt_min: the same for the reco muon pT (GeV).
        jet_eta_max: keep only jets with |eta| < this at both levels (0 = all); also the jets
        counted by the reco_jet_pt_min cut and the leading-jet thresholds of the fiducial region.
        tracks_dr_jet: only tracks / charged particles within DeltaR < this of a jet (0 = all).
        tracks_pt_min: only tracks / charged particles with pT > this [GeV] (0 = all, >= 1 GeV at conversion).
        tracks_dz0sintheta_max: only reco tracks with |z0 sin(theta)| < this [mm] (0 = no cut; < 0.5 mm at conversion).
        track_labels: per-token reco track-origin classes in track_labels, one per token of x (auxiliary
        task; with joint_levels -1 for the particle-level tokens; not with swap_levels; -1 for
        non-track tokens and files without truth labels).
        tracks: number of track tokens (reco tracks / particle-level charged particles,
        highest pT first, see _append_tracks) appended after the jets; 0 = none. Adds the
        flag channels [is_track, charge] to all tokens (num_flags + 2).
        keep_event_number: also return eventNumber per event (field event_number).
        swap_levels: exchange reco and particle level (x <-> z), e.g. to train a
        classifier on particle-level events (Herwig vs Pythia prior reweighting).

        flatten_table: optional .npz from compute_flatten_table; multiplies
        the SIM event weights by the truth-level flattening factor f(z)
        (data/pseudodata unchanged).
        data_flatten_table / data_logw_table: closure tests with a KNOWN particle-level truth --
        multiply the DATA (pseudo-data from MC) weights by r(z) = f(z) of a flattening table, or by
        exp(logw) looked up per event (truth_keys) in a table of make_closure_weights.py.
        keep_truth_key: also return truth_key (truth_keys) per event (MC only).
        sim_logw_table: multiply the SIM weights by exp(logw) of such a table (e.g. Pythia x R_phi(z) for the
        conditional response test).
        joint_levels: classifier input x = reco AND particle-level tokens in one set, common layout
        [E, px, py, pz, is_mu, is_met, is_jet, reco extras, truth extras, (is_track, charge), is_truth]
        (missing channels 0); z unchanged. joint_reco_tracks=False: no reco track tokens in x (particle-level
        charged particles only).
        """
        assert weight_level in ("reco", "truth"), weight_level
        if track_labels and swap_levels:
            # x would be the particle level, for whose tokens there are no reco track-origin labels
            raise ValueError("track_labels label reco tracks; with swap_levels x is the particle level")
        if flatten_table is not None:
            assert jet_order == "pt", "flattening tables are defined for pT-ordered jets"
        assert reco_btag in (None, "probs", "pcbt", "pcbt_u", "wp77"), f"unknown reco_btag '{reco_btag}'"
        reco_extra = None if reco_btag is None else f"btag_{reco_btag}"
        truth_extra = "truth_flavour_b" if truth_flavour == "b" else ("truth_flavour" if truth_flavour else None)
        if num is not None:
            if num_sim is None:
                num_sim = num
            if num_data is None:
                num_data = num

        if max_jets_truth is None:
            max_jets_truth = max_jets
        batch_size = 0
        tensor_kwargs = defaultdict(list)
        n_tokens_z = 2 + max_jets_truth
        raw_weights = []
        flatten_logw = [0.0, 0.0]

        for i, (path, num_i) in enumerate(
            ((path_sim, num_sim), (path_data, num_data))
        ):
            paths = _resolve_paths(path)
            label = "sim" if i == 0 else "data"
            log.info(f"[{label}] reading {len(paths)} parquet file(s) from {path}")

            available = _available_columns(paths)
            # any file: the first one decides the other columns, but a data file first must not hide the
            # weights of a background template behind it
            has_weight = _any_file_has(paths, RECO_BRANCHES["weight"])
            has_truth = all(b in available for b in PARTICLE_BRANCHES.values())
            log.info(f"[{label}] has_weight={has_weight}, has_truth={has_truth}")

            columns = _needed_columns(RECO_BRANCHES, include_weight=has_weight)
            if reco_btag is not None or jet_order.startswith("btag"):
                columns += list(RECO_BTAG_BRANCHES.values())
            if has_truth:
                columns += _needed_columns(PARTICLE_BRANCHES)
                if truth_flavour or jet_order.startswith("btag"):
                    columns += list(TRUTH_FLAVOUR_BRANCHES.values())
            if keep_dsid or unit_weight_dsid is not None:
                columns.append("dsid")
            need_key = keep_truth_key or (data_logw_table is not None and i == 1) or (sim_logw_table is not None and i == 0)
            if keep_event_number or need_key:
                columns.append("eventNumber")
            if need_key:
                assert has_truth, "truth keys need particle-level truth"
            if tracks:
                columns += list(TRACK_BRANCHES["reco"]) + (list(TRACK_BRANCHES["truth"]) if has_truth else [])
                if track_labels and TRACK_ORIGIN_BRANCH in available:
                    columns.append(TRACK_ORIGIN_BRANCH)
                if tracks_dz0sintheta_max:
                    columns.append(TRACK_DZ0_BRANCH)
            has_acceptance = _any_file_has(paths, "acceptance")
            if has_acceptance:
                columns.append("acceptance")
            columns = list(dict.fromkeys(columns))

            sel_i = (event_selection_sim if i == 0 else event_selection_data) or event_selection
            if weight_level == "truth" and has_weight:
                columns.append("weight_truth_NOSYS")
            arrays, weight_scale = _load_arrays(
                paths, columns, num=num_i, seed=seed,
                holdout=_population_holdout(holdout, holdout_data if i == 1 else None),
                holdout_mod=holdout_mod, event_selection=sel_i,
                split_half=split_half_sim if i == 0 else split_half_data, fiducial=fiducial,
                reco_jet_pt_min=reco_jet_pt_min, reco_mu_pt_min=reco_mu_pt_min, shard=shard,
                jet_eta_max=jet_eta_max,
            )
            flags = None
            if "pass_reco" in arrays.fields:
                flags = {k: ak.to_numpy(arrays[k]).astype(bool) for k in FLAG_COLUMNS}
                # an event has a weight only at the levels where it exists: misses carry
                # weight_total_NOSYS = 0, fakes weight_truth_NOSYS = 0 (measured 2026-11-26), which
                # would silently remove them from the training (log|w| = log 1e-12)
                absent = ~flags["pass_reco" if weight_level == "reco" else "pass_truth"]
                if has_weight and absent.any():
                    raise ValueError(
                        f"[{label}] event_selection '{sel_i}' keeps {absent.sum()} events without a "
                        f"{weight_level}-level event ({'misses' if weight_level == 'reco' else 'fakes'}), whose "
                        f"{weight_level}-level weight is 0; use a selection without them or the other weight_level")
            n_events = len(arrays)
            log.info(f"[{label}] loaded {n_events} events")

            # ---------------- RECO LEVEL ----------------
            features_x, mask_x, _ = _build_tokens(
                arrays, RECO_BRANCHES, max_jets, n_events,
                include_tagging=include_tagging, drop_invalid=False,
                jet_order=jet_order, jet_extra=reco_extra, jet_eta_max=jet_eta_max,
            )

            labels_x = None
            if tracks:
                features_x, mask_x, labels_x = _append_tracks(features_x, mask_x, arrays, "reco", tracks,
                                                              dr_jet=tracks_dr_jet, with_labels=track_labels,
                                                              pt_min=tracks_pt_min, dz0_max=tracks_dz0sintheta_max)

            # ---------------- PARTICLE LEVEL ----------------
            if has_truth:
                features_z, mask_z, valid_z = _build_tokens(
                    arrays, PARTICLE_BRANCHES, max_jets_truth, n_events,
                    include_tagging=False, drop_invalid=True,
                    jet_order=jet_order, jet_extra=truth_extra, jet_eta_max=jet_eta_max,
                )
                if tracks:
                    features_z, mask_z, _ = _append_tracks(features_z, mask_z, arrays, "truth", tracks, dr_jet=tracks_dr_jet,
                                                         pt_min=tracks_pt_min)
                keep_mask = valid_z
            else:
                # 4-vec + is_mu/is_met/is_jet (+ per-jet extras)
                features_z = torch.zeros((n_events, n_tokens_z + tracks,
                                          4 + 3 + JET_EXTRA_DIMS[truth_extra] + N_TRACK_FLAGS * bool(tracks)))
                mask_z = torch.zeros((n_events, n_tokens_z + tracks), dtype=torch.bool)
                keep_mask = torch.ones(n_events, dtype=torch.bool)

            if flags is not None:
                # fakes: no particle-level event, misses: no reco event -> empty tokens
                fake = torch.from_numpy(~flags["pass_truth"])
                miss = torch.from_numpy(~flags["pass_reco"])
                if has_truth:
                    keep_mask = keep_mask | fake
                mask_z[fake] = False
                mask_x[miss] = False

            n_kept = keep_mask.sum().item()
            if n_kept < n_events:
                log.info(
                    f"[{label}] dropping {n_events - n_kept} events "
                    f"with invalid truth muon"
                )

            features_x = features_x[keep_mask]
            mask_x = mask_x[keep_mask]
            features_z = torch.nan_to_num(features_z[keep_mask], nan=0.0)
            mask_z = mask_z[keep_mask]

            if flatten_table is not None and i == 0:
                assert has_truth, "flattening needs particle-level truth in sim"
                flatten_logw[0] = flatten_logweights(features_z, flatten_table)
                log.info(f"[{label}] truth prior flattened with {flatten_table}: "
                         f"factors {np.exp(flatten_logw[0]).min():.3f}-{np.exp(flatten_logw[0]).max():.3f}")

            tensor_kwargs["x"].append(features_x)
            tensor_kwargs["mask_x"].append(mask_x)
            tensor_kwargs["z"].append(features_z)
            tensor_kwargs["mask_z"].append(mask_z)
            if labels_x is not None:
                tensor_kwargs["track_labels"].append(labels_x[keep_mask])
            if keep_dsid:
                tensor_kwargs["dsid"].append(torch.from_numpy(ak.to_numpy(arrays["dsid"]).astype(np.int64))[keep_mask])
            if flags is not None:
                acc = ak.to_numpy(arrays["acceptance"]).astype(np.float32) if has_acceptance else np.ones(len(arrays), np.float32)
                tensor_kwargs["acceptance"].append(torch.from_numpy(acc)[keep_mask])
                bits = flags["pass_reco"] * 1 + flags["pass_truth"] * 2 + flags["fiducial"] * 4
                tensor_kwargs["event_flags"].append(torch.from_numpy(bits.astype(np.int64))[keep_mask])
            if need_key:
                keys = truth_keys(ak.to_numpy(arrays["eventNumber"]),
                                  _first_value(arrays[PARTICLE_BRANCHES["mu_pt"]]))[keep_mask.numpy()]
                if keep_truth_key:
                    tensor_kwargs["truth_key"].append(torch.from_numpy(keys))
            if i == 0 and sim_logw_table is not None:
                ls = lookup_logw_table(keys, sim_logw_table)
                ls[~mask_z.any(1).numpy()] = 0.0
                flatten_logw[0] = flatten_logw[0] + ls
                log.info(f"[{label}] sim reweighted with {sim_logw_table}: log w mean {ls.mean():.3f}, sd {ls.std():.3f}")
            if i == 1 and (data_flatten_table is not None or data_logw_table is not None):
                assert has_truth, "a known pseudo-data truth reweighting needs particle-level truth in data"
                lr = np.zeros(n_kept)
                if data_flatten_table is not None:
                    lr += flatten_logweights(features_z, data_flatten_table)
                if data_logw_table is not None:
                    lr += lookup_logw_table(keys, data_logw_table)
                lr[~mask_z.any(1).numpy()] = 0.0  # fakes (no particle-level event) keep their weight
                flatten_logw[1] = lr
                log.info(f"[{label}] pseudo-data truth reweighted (flatten={data_flatten_table}, table={data_logw_table}): "
                         f"log r mean {lr.mean():.3f}, sd {lr.std():.3f}, range {lr.min():.2f}..{lr.max():.2f}")
            if keep_event_number:
                tensor_kwargs["event_number"].append(
                    torch.from_numpy(ak.to_numpy(arrays["eventNumber"]).astype(np.int64))[keep_mask])

            if has_weight:
                w_branch = "weight_truth_NOSYS" if weight_level == "truth" else RECO_BRANCHES["weight"]
                w = ak.to_numpy(arrays[w_branch]).astype(np.float32)
                if unit_weight_dsid is not None:  # data events: w = 1 (x acceptance delta), whatever the file holds
                    unit = ak.to_numpy(arrays["acceptance"]).astype(np.float32) if has_acceptance else np.float32(1.0)
                    w = np.where(ak.to_numpy(arrays["dsid"]) == unit_weight_dsid, unit, w)
            else:
                w = np.ones(n_events, dtype=np.float32)
            w = w[keep_mask.numpy()]
            w = w * weight_scale
            raw_weights.append(w)

            n_events = n_kept
            tensor_kwargs["labels"].append(
                torch.full((n_events,), i, dtype=torch.float32)
            )

            batch_size += n_events

        if normalize:
            w_sim_raw, w_data_raw = raw_weights[0], raw_weights[1]
            # the yields as they are stored: signed if the sign is kept, |w| otherwise
            yield_of = (lambda w: w.sum()) if signed_weights else (lambda w: np.abs(w).sum())
            sum_sim  = yield_of(w_sim_raw)
            sum_data = yield_of(w_data_raw)
            target   = batch_size / 2.0
            scale_sim  = target / sum_sim
            scale_data = target / sum_data

            log.info(
                f"Normalizing weights: "
                f"sim scale={scale_sim:.4f} "
                f"(sum: {sum_sim:.1f} -> {sum_sim * scale_sim:.1f}), "
                f"data scale={scale_data:.4f} "
                f"(sum: {sum_data:.1f} -> {sum_data * scale_data:.1f})"
            )

            normalized_weights = [w_sim_raw * scale_sim, w_data_raw * scale_data]
        else:
            log.info("Skipping weight normalization (normalize=False)")
            normalized_weights = raw_weights

        for w, lf in zip(normalized_weights, flatten_logw):
            logw = np.log(np.abs(w) + 1e-12) + lf
            tensor_kwargs["sample_logweights"].append(torch.from_numpy(logw).float())
            if signed_weights:
                tensor_kwargs["sample_sign"].append(torch.from_numpy(np.where(w < 0, -1.0, 1.0)).float())

        for k in tensor_kwargs:
            tensor_kwargs[k] = torch.cat(tensor_kwargs[k], dim=0)
        if joint_levels:
            assert not swap_levels, "joint_levels and swap_levels exclude each other"
            nx, nz, nt = JET_EXTRA_DIMS[reco_extra], JET_EXTRA_DIMS[truth_extra], N_TRACK_FLAGS * bool(tracks)
            x, z, mx, mz = (tensor_kwargs[k] for k in ("x", "z", "mask_x", "mask_z"))
            if tracks and not joint_reco_tracks:
                x, mx = x[:, : x.shape[1] - tracks], mx[:, : mx.shape[1] - tracks]
            B, Tx, Tz = len(x), x.shape[1], z.shape[1]
            zeros = lambda T, n: torch.zeros((B, T, n), dtype=x.dtype)
            xr = torch.cat([x[..., :7], x[..., 7 : 7 + nx], zeros(Tx, nz), x[..., 7 + nx : 7 + nx + nt], zeros(Tx, 1)], -1)
            zt = torch.cat([z[..., :7], zeros(Tz, nx), z[..., 7 : 7 + nz], z[..., 7 + nz : 7 + nz + nt],
                            torch.ones((B, Tz, 1), dtype=z.dtype)], -1)
            tensor_kwargs["x"] = torch.cat([xr, zt], 1)
            tensor_kwargs["mask_x"] = torch.cat([mx, mz], 1)
            if "track_labels" in tensor_kwargs:  # labels follow the tokens of x: none for the particle level
                lab = tensor_kwargs["track_labels"][:, :Tx]
                tensor_kwargs["track_labels"] = torch.cat([lab, torch.full((B, Tz), -1, dtype=lab.dtype)], 1)
            log.info(f"joint reco + particle-level input: {Tx} + {Tz} tokens, {xr.shape[-1] - 4} flag channels")
        if swap_levels:
            tensor_kwargs["x"], tensor_kwargs["z"] = tensor_kwargs["z"], tensor_kwargs["x"]
            tensor_kwargs["mask_x"], tensor_kwargs["mask_z"] = tensor_kwargs["mask_z"], tensor_kwargs["mask_x"]
        if "track_labels" in tensor_kwargs:
            # one label per token of x (the classifier's auxiliary loss takes the last len(labels) outputs)
            assert tensor_kwargs["track_labels"].shape[1] == tensor_kwargs["x"].shape[1], "track_labels misaligned with x"

        return cls(batch_size=[batch_size], device=device, **tensor_kwargs)


@tensorclass
class WWbbTransform:
    """
    Preprocessing for the token-based WWbb features with a minimal
    scalar block: [E, px, py, pz, is_mu, is_met, is_jet].

    Applies a GLOBAL EQUIVARIANT RESCALE of the four-momenta
    (E, px, py, pz) by a single scalar `scale_p`. Dividing all four
    components by the SAME constant preserves Lorentz-covariance
    exactly (a Lorentz boost/rotation commutes with scalar
    multiplication: Lambda(x / s) = (Lambda x) / s), while bringing raw
    GeV-scale momenta down to an O(1) numerical range -- matching the
    O(1) scale of the fixed beam spurions injected by LorentzTransform.

    The one-hot type flags (is_mu, is_met, is_jet) are already {0, 1}
    and need no further standardization.

    NOTE: scale_p below is a PLACEHOLDER. Run compute_shift_scale() once
    on your sim data and paste the printed value into WWbbProcess before
    training.
    """

    scale_p: float = 50.0

    def forward(self, batch):

        # global equivariant rescale of four-momenta
        batch.x[..., :4] = batch.x[..., :4] / self.scale_p
        batch.z[..., :4] = batch.z[..., :4] / self.scale_p

        batch.x, batch.mask_x = LorentzTransform.forward(batch.x, mask=batch.mask_x)
        batch.z, batch.mask_z = LorentzTransform.forward(batch.z, mask=batch.mask_z)

        return batch

    def reverse(self, batch):
        raise NotImplementedError

# ----------------------------------------------------------------------------
# Utility: compute scale_p / shift / scale from your sim data
# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Utility: compute scale_p from your sim data
# ----------------------------------------------------------------------------

def compute_shift_scale(
    path_sim: str,
    max_jets: int = 3,
    num: Optional[int] = None,
    seed: int = 42,
):
    """
    Compute, from the sim parquet files, the RMS four-momentum-component
    magnitude over all valid (non-padded) tokens -- used as the global
    equivariant rescale `scale_p` of (E, px, py, pz).

    Usage:
        python -c "
        from src.datasets.wwbb import compute_shift_scale
        compute_shift_scale('/scratch/mjosef/Unfolding/aussie/data/sim', num=2_000_000)
        "
    """
    paths = _resolve_paths(path_sim)
    available = _available_columns(paths)
    has_truth = all(b in available for b in PARTICLE_BRANCHES.values())
    assert has_truth, "compute_shift_scale requires a sim sample with particle-level truth"

    columns = _needed_columns(RECO_BRANCHES, include_weight=False)
    columns += _needed_columns(PARTICLE_BRANCHES)
    columns = list(dict.fromkeys(columns))

    arrays, _ = _load_arrays(paths, columns, num=num, seed=seed)
    n_events = len(arrays)

    features_x, mask_x, _ = _build_tokens(
        arrays, RECO_BRANCHES, max_jets, n_events, drop_invalid=False,
    )
    features_z, mask_z, valid_z = _build_tokens(
        arrays, PARTICLE_BRANCHES, max_jets, n_events, drop_invalid=True,
    )

    n_dropped = (~valid_z).sum().item()
    if n_dropped > 0:
        print(f"Dropping {n_dropped} / {n_events} events with invalid truth muon "
              f"before computing statistics")

    features_x = features_x[valid_z]
    mask_x = mask_x[valid_z]
    features_z = torch.nan_to_num(features_z[valid_z], nan=0.0)
    mask_z = mask_z[valid_z]

    vec_x = features_x[..., :4][mask_x]
    vec_z = features_z[..., :4][mask_z]
    scale_p = torch.sqrt(torch.cat([vec_x, vec_z]).pow(2).mean()).item()

    print("Paste into WWbbProcess:\n")
    print(f"  scale_p={scale_p:.4f},")

    return scale_p

@dataclass
class WWbbProcess:
    num_features: int = 12   # reco: 4 (4-vec) + 8 (scalars); NOTE: not used
                              # for functional network sizing here -- L-GATr
                              # in_v_channels/in_s_channels are set explicitly
                              # in the model config, unlike WWbbMultiProcess
                              # where this field drives the MLP's dim_in via
                              # interpolation
    transforms: Tuple[Callable] = (
        WWbbTransform(
            scale_p=226.4290,
        ),
    )

    observables_x: Tuple[Observable] = (
        # ================================================================
        # BENCHMARK CROSS-CHECK OBSERVABLES -- identical name/definition/
        # binning to WWbbMultiProcess's observables_x, so observables.pdf/
        # metrics.pdf/iteration chi2-summary can be compared page-for-page
        # between the L-GATr (wwbb) and MLP+Kernel (wwbb_multi) pipelines.
        # ================================================================
        Observable(
            name="mu_pt",
            compute=lambda x: torch.sqrt(x[..., 0, 1] ** 2 + x[..., 0, 2] ** 2),
            label=r"$p_{T,\mu}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="mu_e",
            compute=lambda x: x[..., 0, 0],
            label=r"$E_{\mu}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j1_pt",
            compute=lambda x: torch.sqrt(x[..., 2, 1] ** 2 + x[..., 2, 2] ** 2),
            label=r"Leading jet $p_T$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j1_e",
            compute=lambda x: x[..., 2, 0],
            label=r"Leading jet $E$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j2_pt",
            compute=lambda x: torch.sqrt(x[..., 3, 1] ** 2 + x[..., 3, 2] ** 2),
            label=r"Subleading jet $p_T$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j2_e",
            compute=lambda x: x[..., 3, 0],
            label=r"Subleading jet $E$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j3_pt",
            compute=lambda x: torch.sqrt(x[..., 4, 1] ** 2 + x[..., 4, 2] ** 2),
            label=r"3rd jet $p_T$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j3_e",
            compute=lambda x: x[..., 4, 0],
            label=r"3rd jet $E$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),

        # ================================================================
        # EXISTING DIAGNOSTIC OBSERVABLES
        # ================================================================
        Observable(
            name="mu_eta",
            compute=lambda x: torch.arctanh(
                x[..., 0, 3] / torch.sqrt(x[..., 0, 1] ** 2 + x[..., 0, 2] ** 2 + x[..., 0, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"$\eta_{\mu}$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="j1_eta",
            compute=lambda x: torch.arctanh(
                x[..., 2, 3] / torch.sqrt(x[..., 2, 1] ** 2 + x[..., 2, 2] ** 2 + x[..., 2, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"Leading jet $\eta$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="j2_eta",
            compute=lambda x: torch.arctanh(
                x[..., 3, 3] / torch.sqrt(x[..., 3, 1] ** 2 + x[..., 3, 2] ** 2 + x[..., 3, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"Subleading jet $\eta$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="j3_eta",
            compute=lambda x: torch.arctanh(
                x[..., 4, 3] / torch.sqrt(x[..., 4, 1] ** 2 + x[..., 4, 2] ** 2 + x[..., 4, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"3rd jet $\eta$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="met",
            compute=lambda x: x[..., 1, 0],
            label=r"$E_T^{\text{miss}}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), log_bins=True,
        ),
        # jet multiplicity (capped at max_jets by the token padding);
        # padded jet slots have E == 0
        Observable(
            name="n_jets",
            compute=lambda x: ((x[..., 2:, 0] > 0) & (x[..., 2:, 6] > 0)).sum(-1).float(),
            label=r"$N_{\text{jets}}$",
            qlims=(0, 1), discrete=True,
        ),
    )

    observables_z: Tuple[Observable] = (
        # ================================================================
        # BENCHMARK CROSS-CHECK OBSERVABLES (truth level)
        # ================================================================
        Observable(
            name="mu_pt_truth",
            compute=lambda z: torch.sqrt(z[..., 0, 1] ** 2 + z[..., 0, 2] ** 2),
            label=r"$p_{T,\mu}^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="mu_e_truth",
            compute=lambda z: z[..., 0, 0],
            label=r"$E_{\mu}^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j1_pt_truth",
            compute=lambda z: torch.sqrt(z[..., 2, 1] ** 2 + z[..., 2, 2] ** 2),
            label=r"Leading jet $p_T^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j1_e_truth",
            compute=lambda z: z[..., 2, 0],
            label=r"Leading jet $E^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j2_pt_truth",
            compute=lambda z: torch.sqrt(z[..., 3, 1] ** 2 + z[..., 3, 2] ** 2),
            label=r"Subleading jet $p_T^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j2_e_truth",
            compute=lambda z: z[..., 3, 0],
            label=r"Subleading jet $E^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j3_pt_truth",
            compute=lambda z: torch.sqrt(z[..., 4, 1] ** 2 + z[..., 4, 2] ** 2),
            label=r"3rd jet $p_T^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),
        Observable(
            name="j3_e_truth",
            compute=lambda z: z[..., 4, 0],
            label=r"3rd jet $E^{\rm truth}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True,
        ),

        # ================================================================
        # EXISTING DIAGNOSTIC OBSERVABLES (truth level)
        # ================================================================
        Observable(
            name="mu_eta_truth",
            compute=lambda z: torch.arctanh(
                z[..., 0, 3] / torch.sqrt(z[..., 0, 1] ** 2 + z[..., 0, 2] ** 2 + z[..., 0, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"$\eta_{\mu}^{\text{truth}}$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="j1_eta_truth",
            compute=lambda z: torch.arctanh(
                z[..., 2, 3] / torch.sqrt(z[..., 2, 1] ** 2 + z[..., 2, 2] ** 2 + z[..., 2, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"Leading jet $\eta^{\text{truth}}$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="j2_eta_truth",
            compute=lambda z: torch.arctanh(
                z[..., 3, 3] / torch.sqrt(z[..., 3, 1] ** 2 + z[..., 3, 2] ** 2 + z[..., 3, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"Subleading jet $\eta^{\text{truth}}$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="j3_eta_truth",
            compute=lambda z: torch.arctanh(
                z[..., 4, 3] / torch.sqrt(z[..., 4, 1] ** 2 + z[..., 4, 2] ** 2 + z[..., 4, 3] ** 2).clamp(min=1e-8)
            ),
            label=r"3rd jet $\eta^{\text{truth}}$",
            xlims=(-5, 5), log_bins=False,
        ),
        Observable(
            name="met_truth",
            compute=lambda z: z[..., 1, 0],
            label=r"$E_T^{\text{miss,truth}}$ [GeV]",
            qlims=(1e-3, 1 - 1e-3), log_bins=True,
        ),
        Observable(
            name="n_jets_truth",
            compute=lambda z: ((z[..., 2:, 0] > 0) & (z[..., 2:, 6] > 0)).sum(-1).float(),
            label=r"$N_{\text{jets}}^{\text{truth}}$",
            qlims=(0, 1), discrete=True,
        ),
    )