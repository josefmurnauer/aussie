"""Response / fake / efficiency construction of the binned tight-region unfolding
(tight_region/study/binned/binned_tight.py) on a toy with known content."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tight_region", "study", "binned"))
bt = pytest.importorskip("binned_tight")


def toy(seed=1, n=20000):
    rng = np.random.default_rng(seed)
    edges = np.linspace(0.0, 10.0, 6)                       # 5 reported truth bins
    t = rng.uniform(-1.0, 11.0, n)                          # some events in the truth under/overflow
    t[rng.random(n) < 0.02] = np.nan                        # observable undefined
    r = t + rng.normal(0.0, 0.7, n)
    passed = rng.random(n) < 0.6                            # reconstructed (matched) vs miss
    w_truth = rng.uniform(0.5, 1.5, n) * np.where(rng.random(n) < 0.05, -1.0, 1.0)
    w_reco = w_truth * rng.uniform(0.9, 1.1, n)             # reco scale factors
    nf = 4000
    r_fake = rng.uniform(-1.0, 11.0, nf)
    w_fake = rng.uniform(0.5, 1.5, nf)
    reco_obs = np.concatenate([r[passed], r_fake])
    flags = np.concatenate([np.full(passed.sum(), 7), np.full(nf, 1)]).astype(np.int8)
    w_reco_all = np.concatenate([w_reco[passed], w_fake])
    r_edges = bt.reco_edges(edges, False)
    h = bt.mc_histograms(edges, r_edges, reco_obs, flags, w_reco_all, t[passed], w_truth[passed],
                         t[~passed], w_truth[~passed], r_fake[:500], np.full(500, 0.3))
    return dict(edges=edges, r_edges=r_edges, t=t, r=r, passed=passed, w_truth=w_truth, w_reco=w_reco,
                r_fake=r_fake, w_fake=w_fake, h=h)


def test_flow_index_matches_histogram():
    edges = np.array([0.0, 1.0, 2.0, 4.0])
    v = np.array([-1.0, 0.0, 0.5, 1.0, 3.999, 4.0, 4.5, np.nan])
    assert bt.flow_index(v, edges).tolist() == [0, 1, 1, 2, 3, 3, 4, 5]
    inside = bt.flow_index(v, edges)
    np.testing.assert_array_equal(np.bincount(inside, minlength=6)[1:4], np.histogram(v[np.isfinite(v)], edges)[0])


def test_reco_bins_split_every_truth_bin():
    e = np.array([1.0, 4.0, 16.0])
    np.testing.assert_allclose(bt.reco_edges(e, True), [1.0, 2.0, 4.0, 8.0, 16.0])
    np.testing.assert_allclose(bt.reco_edges(e, False), [1.0, 2.5, 4.0, 10.0, 16.0])
    np.testing.assert_allclose(bt.reco_edges(np.array([0.0, 3.0, 6.0]), False, 3), [0, 1, 2, 3, 4, 5, 6])


def test_response_columns_and_fakes():
    d = toy()
    h, t, passed = d["h"], d["t"], d["passed"]
    # s3: columns sum to the efficiency sum_matched w_reco / sum_fiducial w_truth per truth bin (incl. flow and NaN)
    _, _, A, x0, _, f = bt.study_inputs(h, "s3a", np.ones(len(d["r_edges"]) + 2), np.ones(len(d["r_edges"]) + 2))
    it = bt.flow_index(t, d["edges"])
    for j in range(len(x0)):
        sel = it == j
        np.testing.assert_allclose(A[:, j].sum(), d["w_reco"][sel & passed].sum() / d["w_truth"][sel].sum())
        np.testing.assert_allclose(x0[j], d["w_truth"][sel].sum())
    # fake fraction per reco bin
    ir_f = bt.flow_index(d["r_fake"], d["r_edges"])
    ir_m = bt.flow_index(d["r"][passed], d["r_edges"])
    for i in range(len(f)):
        fk, mt = d["w_fake"][ir_f == i].sum(), d["w_reco"][passed][ir_m == i].sum()
        np.testing.assert_allclose(f[i], fk / (fk + mt) if fk + mt else 0.0)
    # s1: normalised to the matched truth, prior = matched truth
    _, _, A1, x01, _, f1 = bt.study_inputs(h, "s1", np.ones(len(f)), np.ones(len(f)))
    assert not f1.any()
    for j in range(len(x01)):
        sel = (it == j) & passed
        np.testing.assert_allclose(x01[j], d["w_truth"][sel].sum())
        np.testing.assert_allclose(A1[:, j].sum(), d["w_reco"][sel].sum() / d["w_truth"][sel].sum())


def test_background_and_fake_correction_of_the_data():
    d = toy()
    h = d["h"]
    n = len(d["r_edges"]) + 2
    y = np.arange(n, dtype=float) + 100.0
    for study, sub, fake in (("s1", True, False), ("s2", False, False), ("s3a", True, True), ("s3b", False, True)):
        yc, vc, _, _, _, f = bt.study_inputs(h, study, y, y)
        b, vb = (h["bkg"], h["bkg_var"]) if sub else (0.0, 0.0)
        g = (1.0 - f) if fake else 1.0
        np.testing.assert_allclose(yc, g * (y - b))
        np.testing.assert_allclose(vc, g ** 2 * (y + vb))


@pytest.mark.parametrize("study", ["s1", "s3a"])
def test_mc_closure(study):
    d = toy()
    y, v, A, x0, _, _ = bt.study_inputs(d["h"], study)
    res = bt.unfold(y, v, A, x0, len(d["edges"]) - 1, closure=True)
    for meth in ("ibu", "tunfold_tau0"):
        np.testing.assert_allclose(res[meth]["x_all"], res["x0_all"], rtol=1e-9)
