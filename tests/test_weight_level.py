"""Efficiency/fake samples: an event has a weight only at the levels where it exists (misses have
weight_total_NOSYS = 0, fakes weight_truth_NOSYS = 0). A selection that keeps events without an
event at `weight_level` must stop with an error instead of silently giving them w = 1e-12.

The sample is cut from the real efficiency/fake ntuples (not committed); skipped without them.

Run:  python -m pytest tests/test_weight_level.py -q
"""
import os

import pyarrow.parquet as pq
import pytest

from src.datasets.wwbb import WWbbData

SOURCE = os.path.join(os.path.dirname(__file__), "..", "data", "effake_sim", "ttbar_pythia_601229_{}_00000.parquet")


@pytest.fixture(scope="module")
def effake_dir(tmp_path_factory):
    if not all(os.path.exists(SOURCE.format(k)) for k in ("reco", "miss")):
        pytest.skip("efficiency/fake ntuples (data/effake_sim) not available")
    out = tmp_path_factory.mktemp("effake")
    for kind in ("reco", "miss"):
        t = pq.ParquetFile(SOURCE.format(kind)).read_row_group(0).slice(0, 400)
        if kind == "reco":
            assert not t.column("pass_truth").to_numpy().all(), "the sample needs fakes"
        pq.write_table(t, out / f"ttbar_pythia_601229_{kind}_00000.parquet")
    return str(out)


def read(path, **kw):
    return WWbbData.read(path_sim=path, path_data=path, holdout=None, **kw)


@pytest.mark.parametrize("selection, level", [
    ("all", "reco"), ("truth", "reco"), ("fid_truth", "reco"), ("fid_miss", "reco"),  # misses at reco level
    ("all", "truth"), ("reco", "truth"), ("nonfid_reco", "truth"),                    # fakes at truth level
])
def test_events_without_the_weight_level_are_refused(effake_dir, selection, level):
    with pytest.raises(ValueError, match="without a"):
        read(effake_dir, event_selection=selection, weight_level=level)


@pytest.mark.parametrize("sel_sim, sel_data, level", [
    ("matched", "matched", "reco"),
    ("reco", "reco", "reco"),
    ("fid_reco", "fid_reco", "reco"),
    ("nonfid_reco", "fid_reco", "reco"),       # acceptance classifier
    ("fid_miss", "fid_reco", "truth"),         # efficiency classifier
    ("fid_truth", "fid_truth", "truth"),       # evaluate_effake.load_fiducial
    ("truth", "truth", "truth"),
])
def test_selections_whose_events_all_have_the_weight_are_read(effake_dir, sel_sim, sel_data, level):
    d = read(effake_dir, event_selection_sim=sel_sim, event_selection_data=sel_data, weight_level=level)
    assert len(d) > 0
