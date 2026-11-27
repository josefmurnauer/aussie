"""Auxiliary track-origin labels are one per token of x (the classifier's auxiliary loss takes the
last len(labels) encoder outputs). With joint_levels the reco tokens keep their labels and the
appended particle-level tokens get -1; with swap_levels (x = particle level) they are refused.

The sample is cut from the real track ntuples (not committed); skipped without them.

Run:  python -m pytest tests/test_track_labels.py -q
"""
import glob
import os

import pyarrow.parquet as pq
import pytest
import torch

from src.datasets.wwbb import WWbbData

SOURCE = os.path.join(os.path.dirname(__file__), "..", "data", "trk_sim_tt", "*_reco_*.parquet")
TRACKS = 8


@pytest.fixture(scope="module")
def trk_dir(tmp_path_factory):
    files = sorted(glob.glob(SOURCE))
    if not files:
        pytest.skip("track ntuples (data/trk_sim_tt) not available")
    out = tmp_path_factory.mktemp("trk")
    t = pq.ParquetFile(files[0]).read_row_group(0).slice(0, 300)
    pq.write_table(t, out / os.path.basename(files[0]))
    return str(out)


def read(path, **kw):
    return WWbbData.read(path_sim=path, path_data=path, holdout=None, tracks=TRACKS, track_labels=True, **kw)


def test_plain_labels_cover_x(trk_dir):
    d = read(trk_dir)
    assert d.track_labels.shape == d.x.shape[:2]
    assert (d.track_labels[:, -TRACKS:] >= 0).any(), "the sample needs labelled tracks"


@pytest.mark.parametrize("joint_reco_tracks", [True, False])
def test_joint_levels_labels_follow_x(trk_dir, joint_reco_tracks):
    plain = read(trk_dir)
    joint = read(trk_dir, joint_levels=True, joint_reco_tracks=joint_reco_tracks)
    n_reco = plain.x.shape[1] - (0 if joint_reco_tracks else TRACKS)
    assert joint.track_labels.shape == joint.x.shape[:2]
    # reco tokens keep their labels, particle-level tokens have none
    assert torch.equal(joint.track_labels[:, :n_reco], plain.track_labels[:, :n_reco])
    assert (joint.track_labels[:, n_reco:] == -1).all()


def test_swap_levels_refused(trk_dir):
    with pytest.raises(ValueError, match="swap_levels"):
        read(trk_dir, swap_levels=True)
