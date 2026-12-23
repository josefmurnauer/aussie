"""Inputs of the two-classifier W+jets subtraction (tight_region/study/README.md, studies s1c and s3ac).

The negated-template subtraction (studies s1, s3a) puts negative weights into the classifier's data population; the
loss is then unbounded below and the classifier collapses. Here every population has positive weights only:

  D - W = (D + W-) - W+      W+ = W+jets events with reco weight > 0, W- = those with reco weight < 0 (|w|)
  classifier 1: (data + |W-|) vs sim  -> r1 = (D + W-) / S
  classifier 2: W+             vs sim  -> r2 = W+ / S              r1 - r2 = (D - W) / S

  inputs/wjets_pos/<setup>/         W+jets rows with weight_total_NOSYS > 0 (unchanged)
  inputs/wjets_negabs/<setup>/      W+jets rows with weight_total_NOSYS < 0, linear weights x (-1) (make_split_parts.scaled)
  inputs/target/data_plus_wjneg_<setup>/   data + wjets_negabs   (classifier 1, study s1c)
  inputs/target/wjets_pos_<setup>/         wjets_pos             (classifier 2, study s1c)
The acceptance-weighted copies for s3ac are made by apply_acceptance_tight.py (run_chain_2c.sh).
Only the W+jets MC is read; the data files are symlinked, never opened.

  python tight_region/study/make_inputs_2c.py
"""
import glob
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..")))
from make_split_parts import scaled  # noqa: E402
from make_inputs import CONVERT, INPUTS, SETUPS, link  # noqa: E402

WEIGHT = "weight_total_NOSYS"


def main():
    data_files = sorted(glob.glob(os.path.join(CONVERT, "data", "*.parquet")))
    assert data_files, "no data files"
    for setup in SETUPS:
        src_files = sorted(glob.glob(os.path.join(CONVERT, setup, "wjets", "*.parquet")))
        assert len(src_files) == 6, src_files
        pos_dir, neg_dir = (os.path.join(INPUTS, d, setup) for d in ("wjets_pos", "wjets_negabs"))
        os.makedirs(pos_dir, exist_ok=True)
        os.makedirs(neg_dir, exist_ok=True)
        tot = dict(all=0.0, pos=0.0, neg=0.0, n_pos=0, n_neg=0, n_zero=0)
        for f in src_files:
            name = os.path.basename(f)
            t = pq.read_table(f)
            w = np.asarray(t.column(WEIGHT), dtype=float)
            tot["all"] += w.sum()
            tot["n_zero"] += int((w == 0).sum())
            parts = {pos_dir: t.filter(pa.array(w > 0)), neg_dir: scaled(t.filter(pa.array(w < 0)), -1.0)}
            for d, part in parts.items():
                dst = os.path.join(d, name)
                if not os.path.exists(dst):
                    pq.write_table(part, dst, compression="zstd")
                pw = np.asarray(pq.read_table(dst, columns=[WEIGHT]).column(WEIGHT), dtype=float)
                assert (pw > 0).all(), f"{dst}: non-positive weights"
                key = "pos" if d == pos_dir else "neg"
                tot[key] += pw.sum()
                tot[f"n_{key}"] += len(pw)
            link(os.path.join(pos_dir, name), os.path.join(INPUTS, "target", f"wjets_pos_{setup}"))
            link(os.path.join(neg_dir, name), os.path.join(INPUTS, "target", f"data_plus_wjneg_{setup}"))
        for f in data_files:
            link(f, os.path.join(INPUTS, "target", f"data_plus_wjneg_{setup}"))
        # W = W+ - W-: the split must reproduce the template's sum exactly
        assert abs(tot["pos"] - tot["neg"] - tot["all"]) < 1e-6 * tot["pos"], tot
        print(f"{setup}: W+ {tot['n_pos']} events sum {tot['pos']:.1f}; W- {tot['n_neg']} events sum |w| "
              f"{tot['neg']:.1f}; W+ - W- = {tot['pos'] - tot['neg']:.1f} (template {tot['all']:.1f}); "
              f"zero-weight rows dropped: {tot['n_zero']}")


if __name__ == "__main__":
    main()
