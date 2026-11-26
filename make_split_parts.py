"""
Split parquet samples into two independent halves A / B for closure and background-subtraction
tests (sim built from half A, pseudo-data from half B), optionally with a negated copy of A for
reco-level background subtraction (pseudo-data + background template with weights x -1).

Rule (the reader's split_half convention, measured 2026-11-26 on the surviving
data/bkgtest_parts/{A,B}/singletop_601352_00000.parquet against the full sample):
  half A: (eventNumber // 10) % 2 == 0,  half B: == 1
  each half carries the FULL yield: weight_total, weight_truth and the particle-level MC weight
  x 2, weight_total_squared x 4; all other columns unchanged.
  Aneg: half A with the (signed) weights negated; the squared weight stays positive.
Output files keep the source file name; consumer directories link to them with an A_ / B_ prefix.

  python make_split_parts.py --out_a data/bkgtest_parts/A --out_b data/bkgtest_parts/B \
      --out_aneg data/bkgtest_parts/Aneg data/bck_sim/wjets_700777_00000.parquet ...
"""
import argparse
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HOLDOUT_MOD = 10
LINEAR_WEIGHTS = ("weight_total_NOSYS", "weight_truth_NOSYS", "particleLevel_PL_weight_mc_NOSYS")
SQUARED_WEIGHTS = ("weight_total_squared_NOSYS",)


def scaled(table, factor):
    """table with the linear weights x factor and the squared weights x factor^2"""
    for names, f in ((LINEAR_WEIGHTS, factor), (SQUARED_WEIGHTS, factor ** 2)):
        for name in names:
            if name in table.column_names:
                i = table.column_names.index(name)
                col = table.column(name)
                table = table.set_column(i, name, pa.array(np.asarray(col) * f, type=col.type))
    return table


def split(path, out_a, out_b, out_aneg=None):
    table = pq.read_table(path)
    half = (np.asarray(table.column("eventNumber")) // HOLDOUT_MOD) % 2
    name = os.path.basename(path)
    a = scaled(table.filter(pa.array(half == 0)), 2.0)
    b = scaled(table.filter(pa.array(half == 1)), 2.0)
    pq.write_table(a, os.path.join(out_a, name))
    pq.write_table(b, os.path.join(out_b, name))
    if out_aneg:
        pq.write_table(scaled(a, -1.0), os.path.join(out_aneg, name))
    print(f"{name}: {table.num_rows} -> A {a.num_rows}, B {b.num_rows}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sources", nargs="+")
    ap.add_argument("--out_a", required=True)
    ap.add_argument("--out_b", required=True)
    ap.add_argument("--out_aneg", default=None)
    args = ap.parse_args()
    for d in (args.out_a, args.out_b, args.out_aneg):
        if d:
            os.makedirs(d, exist_ok=True)
    for p in args.sources:
        split(p, args.out_a, args.out_b, args.out_aneg)
