"""Inputs of the tight-region data unfolding (tight_region/study/README.md).

  inputs/wjets_neg/<setup>/       W+jets half of the setup with every linear weight x (-1)
                                  (make_split_parts.scaled; weight_total_squared stays positive)
  inputs/target/data/                         data only                          (studies 2, 3b)
  inputs/target/data_minus_wjets_<setup>/     data + negated W+jets of <setup>   (studies 1, 3a)

The target directories hold symlinks only; the data file is never opened here.

  python tight_region/study/make_inputs.py
"""
import glob
import os

import pyarrow.parquet as pq

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from make_split_parts import scaled  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CONVERT = os.path.normpath(os.path.join(HERE, "..", "convert"))
INPUTS = os.path.join(HERE, "inputs")
SETUPS = ("pythia", "herwig")


def link(src, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src))
    if os.path.lexists(dst):
        assert os.path.realpath(dst) == os.path.realpath(src), f"{dst} points elsewhere"
        return
    os.symlink(os.path.abspath(src), dst)


def main():
    data_files = sorted(glob.glob(os.path.join(CONVERT, "data", "*.parquet")))
    assert data_files, "no data files"
    for f in data_files:
        link(f, os.path.join(INPUTS, "target", "data"))
    for setup in SETUPS:
        out = os.path.join(INPUTS, "wjets_neg", setup)
        os.makedirs(out, exist_ok=True)
        src_files = sorted(glob.glob(os.path.join(CONVERT, setup, "wjets", "*.parquet")))
        assert len(src_files) == 6, src_files
        for f in src_files:
            dst = os.path.join(out, os.path.basename(f))
            if not os.path.exists(dst):
                t = scaled(pq.read_table(f), -1.0)
                pq.write_table(t, dst, compression="zstd")
            link(dst, os.path.join(INPUTS, "target", f"data_minus_wjets_{setup}"))
        for f in data_files:
            link(f, os.path.join(INPUTS, "target", f"data_minus_wjets_{setup}"))
        print(f"{setup}: {len(src_files)} negated W+jets files -> {out}")
    print(f"targets in {INPUTS}/target")


if __name__ == "__main__":
    main()
