"""Reader options for the tight-region data unfolding (tight_region/study):

- fiducial="pass_truth": fiducial = the converter's particle-level selection; works for files without
  particle-level columns (data, W+jets: pass_reco only, pass_truth False).
- holdout_data="none": the data population (data + negated background template) keeps ALL its events,
  while the sim keeps holdout="exclude".
- reco-level background subtraction: data (w = 1) + template with negated weights -> the signed data
  yield is N_data - sum w_bkg (signed_weights=True).

Synthetic files only. Run:  python -m pytest tests/test_tight_region_reader.py -q
"""
import math

import awkward as ak
import numpy as np
import pytest

from src.datasets.wwbb import PARTICLE_BRANCHES, RECO_BRANCHES, RECO_BTAG_BRANCHES, WWbbData

GEV = 1000.0
N = 40  # events per file; eventNumber 0..N-1 -> 4 of them are held out (eventNumber % 10 == 0)


def objects(bm, n, scale=1.0):
    pts = [[(120 - 5 * k) * GEV * scale for k in range(4)] for _ in range(n)]
    f = {bm["jet_pt"]: pts,
         bm["jet_eta"]: [[0.1 * k for k in range(4)]] * n,
         bm["jet_phi"]: [[0.5 * k for k in range(4)]] * n,
         bm["jet_e"]: [[p * math.cosh(0.1 * k) for k, p in enumerate(ev)] for ev in pts],
         bm["mu_pt"]: [[50 * GEV]] * n, bm["mu_eta"]: [[-1.0]] * n, bm["mu_phi"]: [[0.3]] * n,
         bm["mu_e"]: [[50 * GEV * math.cosh(1.0)]] * n,
         bm["met_met"]: [40 * GEV] * n, bm["met_phi"]: [1.0] * n}
    return f


def write(path, n, pass_reco, pass_truth, weight, truth=True, dsid=601229):
    f = objects(RECO_BRANCHES, n)
    f[RECO_BTAG_BRANCHES["quantile"]] = [[6, 1, 1, 5]] * n
    for k in ("pb", "pc", "pu", "ptau"):
        f[RECO_BTAG_BRANCHES[k]] = [[0.25] * 4] * n
    if truth:
        f.update(objects(PARTICLE_BRANCHES, n, scale=1.1))
    f.update(pass_reco=np.asarray(pass_reco, bool), pass_truth=np.asarray(pass_truth, bool),
             weight_total_NOSYS=np.asarray(weight, np.float32),
             eventNumber=np.arange(n, dtype=np.int64), runNumber=np.full(n, 456000, np.int64),
             dsid=np.full(n, dsid, np.int64))
    ak.to_parquet(ak.Array(f), path)


@pytest.fixture(scope="module")
def dirs(tmp_path_factory):
    root = tmp_path_factory.mktemp("tight")
    sim, data, sub = root / "sim", root / "data", root / "data_minus_bkg"
    for d in (sim, data, sub):
        d.mkdir()
    # sim: 20 matched, 10 fakes (pass_reco only), 10 misses (pass_truth only, weight 0)
    pr = [True] * 30 + [False] * 10
    pt = [True] * 20 + [False] * 10 + [True] * 10
    write(sim / "ttbar_pythia_601229_reco_00000.parquet", N, pr, pt, [0.5] * 30 + [0.0] * 10)
    # data: reco only, no particle-level columns, unit weights
    write(data / "data_0_reco_00000.parquet", N, [True] * N, [False] * N, [1.0] * N, truth=False, dsid=0)
    write(sub / "data_0_reco_00000.parquet", N, [True] * N, [False] * N, [1.0] * N, truth=False, dsid=0)
    # negated W+jets template (signed weights incl. a negative MC weight -> +0.2 after negation)
    write(sub / "wjets_700780_reco_00000.parquet", 10, [True] * 10, [False] * 10,
          [-0.3] * 9 + [0.2], truth=False, dsid=700780)
    return dict(sim=str(sim), data=str(data), sub=str(sub))


def read(sim, data, **kw):
    base = dict(max_jets=10, reco_btag="pcbt", truth_flavour=False, fiducial="pass_truth",
                event_selection_sim="fid_reco", event_selection_data="reco", signed_weights=True)
    base.update(kw)
    return WWbbData.read(path_sim=sim, path_data=data, **base)


def split(d):
    sim = d.labels.numpy() == 0
    w = d.sample_logweights.exp().numpy() * d.sample_sign.numpy()
    return sim, w


def test_pass_truth_fiducial_selects_matched_sim_and_reads_data_without_truth_columns(dirs):
    d = read(dirs["sim"], dirs["data"], holdout=None)
    sim, w = split(d)
    assert sim.sum() == 20                       # fid_reco = pass_reco & pass_truth
    assert (~sim).sum() == N                     # every data event, no particle-level columns needed
    assert np.allclose(w[sim], 0.5) and np.allclose(w[~sim], 1.0)


def test_holdout_data_none_keeps_all_data_while_sim_is_held_out(dirs):
    d = read(dirs["sim"], dirs["data"], holdout="exclude", holdout_data="none")
    sim, w = split(d)
    assert sim.sum() == 18                       # eventNumber 0, 10 of the matched held out
    assert (~sim).sum() == N and np.allclose(w[~sim], 1.0)   # data untouched, weight scale 1
    assert np.isclose(w[sim].sum(), 20 * 0.5)    # sim yield compensated for the holdout
    default = read(dirs["sim"], dirs["data"], holdout="exclude")
    assert (default.labels.numpy() == 1).sum() == N - 4      # without the override data lose 10 %


def test_negated_template_subtracts_the_background_yield(dirs):
    d = read(dirs["sim"], dirs["sub"], holdout="exclude", holdout_data="none")
    sim, w = split(d)
    assert (~sim).sum() == N + 10
    assert np.isclose(w[~sim].sum(), N - (9 * 0.3 - 0.2))   # N_data - sum w_bkg (signed)
    assert (w[~sim] < 0).sum() == 9


def test_unknown_holdout_override_is_refused(dirs):
    with pytest.raises(AssertionError):
        read(dirs["sim"], dirs["data"], holdout="exclude", holdout_data="all")


def test_data_file_without_weight_column_does_not_hide_the_template_weights(tmp_path):
    """the first file (data, no weight column) must not switch the population to unit weights"""
    sim = tmp_path / "sim"
    sub = tmp_path / "sub"
    sim.mkdir(), sub.mkdir()
    write(sim / "ttbar_pythia_601229_reco_00000.parquet", N, [True] * N, [True] * N, [0.5] * N)
    write(sub / "data_0_reco_00000.parquet", N, [True] * N, [False] * N, [1.0] * N, truth=False, dsid=0)
    t = ak.from_parquet(sub / "data_0_reco_00000.parquet")
    ak.to_parquet(t[[f for f in t.fields if f != "weight_total_NOSYS"]], sub / "data_0_reco_00000.parquet")
    write(sub / "wjets_700780_reco_00000.parquet", 10, [True] * 10, [False] * 10, [-0.3] * 10,
          truth=False, dsid=700780)
    d = read(str(sim), str(sub), holdout=None)
    _, w = split(d)
    dat = d.labels.numpy() == 1
    assert np.isclose(w[dat].sum(), N - 3.0) and (w[dat] < 0).sum() == 10


def test_unit_weight_dsid_sets_data_weights_to_one(tmp_path):
    sim, sub = tmp_path / "sim", tmp_path / "sub"
    sim.mkdir(), sub.mkdir()
    write(sim / "ttbar_pythia_601229_reco_00000.parquet", N, [True] * N, [True] * N, [0.5] * N)
    write(sub / "data_0_reco_00000.parquet", N, [True] * N, [False] * N, [7.0] * N, truth=False, dsid=0)
    write(sub / "wjets_700780_reco_00000.parquet", 10, [True] * 10, [False] * 10, [-0.3] * 10,
          truth=False, dsid=700780)
    _, w = split(read(str(sim), str(sub), holdout=None))
    _, w1 = split(read(str(sim), str(sub), holdout=None, unit_weight_dsid=0))
    sim_part = slice(0, N)
    assert np.allclose(w1[sim_part], 0.5)                       # sim untouched
    assert np.isclose(w[N:].sum(), 7.0 * N - 3.0)               # without: the file's weight
    assert np.isclose(w1[N:].sum(), N - 3.0)                    # with: data w = 1, template kept


def test_unit_weight_data_keep_their_acceptance_weight(tmp_path):
    """study 3: the data events carry delta(x) in the acceptance column; unit_weight_dsid must keep it"""
    sim, sub = tmp_path / "sim", tmp_path / "sub"
    sim.mkdir(), sub.mkdir()
    write(sim / "ttbar_pythia_601229_reco_00000.parquet", N, [True] * N, [True] * N, [0.5] * N)
    for name, n, w, dsid in (("data_0", N, 1.0, 0), ("wjets_700780", 10, -0.3, 700780)):
        f = sub / f"{name}_reco_00000.parquet"
        write(f, n, [True] * n, [False] * n, [w] * n, truth=False, dsid=dsid)
        t = ak.from_parquet(f)
        t = ak.with_field(t, np.full(n, 0.8, np.float32), "acceptance")
        t = ak.with_field(t, ak.to_numpy(t["weight_total_NOSYS"]) * np.float32(0.8), "weight_total_NOSYS")
        ak.to_parquet(t, f)
    _, w = split(read(str(sim), str(sub), holdout=None, unit_weight_dsid=0))
    assert np.allclose(w[N:2 * N], 0.8)                   # data: 1 x delta
    assert np.allclose(w[2 * N:], -0.3 * 0.8)             # template: w x delta from the file
