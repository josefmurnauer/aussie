"""
Copy parquet files without the reco track columns (trk_*), e.g. to share the no-track training data.
All other columns, the file names and the ZSTD compression are kept; the row counts and the remaining
schema are checked against the source.

Usage:
    python strip_track_columns.py --out data/share_lowpt_ttbar/pythia data/lowpt_sim/ttbar_pythia_*.parquet
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq

DROP_PREFIX = "trk_"


def strip(src, out_dir):
    dst = os.path.join(out_dir, os.path.basename(src))
    pf = pq.ParquetFile(src)
    keep = [c for c in pf.schema_arrow.names if not c.startswith(DROP_PREFIX)]
    table = pq.read_table(src, columns=keep)
    pq.write_table(table, dst + ".tmp", compression="zstd", row_group_size=max(len(table), 1))
    out = pq.ParquetFile(dst + ".tmp")
    assert out.metadata.num_rows == pf.metadata.num_rows, f"{src}: row count changed"
    assert out.schema_arrow.names == keep, f"{src}: schema changed"
    os.replace(dst + ".tmp", dst)
    return src, pf.metadata.num_rows, len(pf.schema_arrow.names) - len(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    total = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for src, n, dropped in ex.map(strip, sorted(args.files), [args.out] * len(args.files)):
            total += n
            print(f"{os.path.basename(src)}: {n} events, {dropped} track columns dropped", flush=True)
    print(f"done: {len(args.files)} files, {total} events -> {args.out}")


if __name__ == "__main__":
    main()
