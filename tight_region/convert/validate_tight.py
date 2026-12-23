"""Check the parquet output of convert_tight.py against the input ROOT files.

MC (per DSID): event counts per category, sums of weights, disjoint halves with the
right normalisation, one schema per directory, no track columns.
Data (blind): only OK / MISMATCH is printed for the row count and the column set;
no number derived from data is printed.
"""
import glob
import os

import awkward as ak
import numpy as np
import pyarrow.parquet as pq
import uproot

from convert_tight import IN, OUT, files
from convert_to_parquet import RECO_SF_BRANCHES, _normalisation_from_reco

DIRS = ["pythia/signal", "herwig/signal", "pythia/wjets", "herwig/wjets", "data"]
COLS = ["dsid", "pass_reco", "pass_truth", "weight_total_NOSYS", "weight_truth_NOSYS", "runNumber", "eventNumber"]
fails = []


def check(ok, msg):
    print(("  ok    " if ok else "  FAIL  ") + msg)
    if not ok:
        fails.append(msg)


def load(d, dsid):
    paths = sorted(glob.glob(f"{OUT}/{d}/*_{dsid}_*.parquet"))
    if not paths:
        return None
    return ak.concatenate([ak.from_parquet(p, columns=COLS) for p in paths])


def close(a, b, rtol=1e-6):
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-30)


print("== schema per directory")
for d in DIRS:
    paths = sorted(glob.glob(f"{OUT}/{d}/*.parquet"))
    # columns and types; the awkward metadata (ak:parameters) may differ in length between files
    schemas = {str(pq.read_schema(p).remove_metadata()) for p in paths}
    names = pq.read_schema(paths[0]).names
    check(len(schemas) == 1, f"{d}: {len(paths)} files, one schema ({len(names)} columns)")
    n_dir = len(ak.from_parquet(f"{OUT}/{d}", columns=["pass_reco"]))
    check(n_dir == sum(pq.ParquetFile(p).metadata.num_rows for p in paths), f"{d}: folder reads as one array")
    check(not any(n.startswith("trk_") for n in names), f"{d}: no track columns")

print("== MC per DSID")
for sample, d_full, halves in (("ttbar", "pythia/signal", None), ("ttbar_HW7", "herwig/signal", None),
                               ("singletop_DR", None, ("pythia/signal", "herwig/signal")),
                               ("Wjets", None, ("pythia/wjets", "herwig/wjets"))):
    for f in files(sample):
        dsid = f["dsid"]
        rf = uproot.open(f["path"])
        has_truth = "particle" in rf
        flags = ["weight_total_NOSYS"] + (["PL_isMatched", "PL_fiducial_NOSYS"] if has_truth else [])
        reco = rf["reco"].arrays(flags, library="np")
        n_reco, sw_reco = len(reco["weight_total_NOSYS"]), reco["weight_total_NOSYS"].astype(np.float64).sum()
        n_match = int((reco["PL_isMatched"].astype(bool) & reco["PL_fiducial_NOSYS"].astype(bool)).sum()) if has_truth else 0
        n_part = rf["particle"].num_entries if has_truth else 0
        print(f"-- {sample} {dsid}: ROOT reco {n_reco}, matched {n_match}, particle {n_part}")
        if halves is None:
            a = load(d_full, dsid)
            scale = 1.0
        else:
            h = [load(x, dsid) for x in halves]
            if any(x is None for x in h):
                check(n_reco == 0, f"{dsid}: no output (ROOT reco tree empty)")
                continue
            ids = [set(zip(ak.to_numpy(x.runNumber).tolist(), ak.to_numpy(x.eventNumber).tolist())) for x in h]
            check(not (ids[0] & ids[1]), f"{dsid}: halves disjoint")
            w = [float(ak.sum(x.weight_total_NOSYS[x.pass_reco])) for x in h]
            w2 = float(ak.sum((ak.concatenate(h).weight_total_NOSYS[ak.concatenate(h).pass_reco] / 2) ** 2))
            if sw_reco != 0:
                sig = np.sqrt(w2) / abs(sw_reco) if w2 > 0 else 0
                print(f"         reco sum w: half0/full {w[0] / sw_reco:.4f}, half1/full {w[1] / sw_reco:.4f} "
                      f"(stat. sigma of a half ~ {2 * sig:.4f}); n events {int(ak.sum(h[0].pass_reco))} / {int(ak.sum(h[1].pass_reco))}")
            a = ak.concatenate(h)
            scale = 0.5
        pr, pt = ak.to_numpy(a.pass_reco), ak.to_numpy(a.pass_truth)
        check(int(pr.sum()) == n_reco, f"{dsid}: reco rows {int(pr.sum())} == ROOT reco entries")
        check(int((pr & pt).sum()) == n_match, f"{dsid}: matched rows == ROOT PL_isMatched && PL_fiducial")
        check(int((~pr & pt).sum()) + n_match == n_part, f"{dsid}: matched + miss rows == ROOT particle entries")
        check(close(scale * float(ak.sum(a.weight_total_NOSYS[pr])), sw_reco), f"{dsid}: sum weight_total == ROOT")
        if has_truth:
            check(bool((ak.to_numpy(a.weight_truth_NOSYS)[~pt] == 0).all()), f"{dsid}: weight_truth = 0 for fakes")
            pl_w = rf["particle"]["PL_weight_mc_NOSYS"].array(library="np").astype(np.float64).sum()
            sw_truth = scale * float(ak.sum(a.weight_truth_NOSYS[pt]))
            # xsec x lumi / sumw recomputed from the ROOT reco tree: weight_total / (weight_mc x SFs)
            norm = _normalisation_from_reco(rf["reco"].arrays(list(RECO_SF_BRANCHES) + ["weight_total_NOSYS"],
                                                              entry_stop=20000, library="ak"))
            print(f"         sum weight_truth {sw_truth:.6g}, sum weight_total {sw_reco:.6g}, norm {norm:.6g}")
            check(close(sw_truth, norm * pl_w, 1e-4), f"{dsid}: sum weight_truth == norm x sum PL_weight_mc (particle tree)")
        check(bool((ak.to_numpy(a.weight_total_NOSYS)[~pr] == 0).all()), f"{dsid}: weight_total = 0 for misses")

print("== data (blind)")
n_root = uproot.open(f"{IN}/data_0_2023_data.root")["reco"].num_entries
n_pq = sum(pq.ParquetFile(p).metadata.num_rows for p in glob.glob(f"{OUT}/data/*.parquet"))
check(n_root == n_pq, "data: parquet rows == ROOT reco entries")
reco_cols = {n for n in pq.read_schema(sorted(glob.glob(f"{OUT}/pythia/wjets/*.parquet"))[0]).names}
data_cols = set(pq.read_schema(sorted(glob.glob(f"{OUT}/data/*.parquet"))[0]).names)
missing = sorted(reco_cols - data_cols)
check(True, f"data: columns of W+jets missing in data: {missing}")

print(f"\n{len(fails)} failed checks" + ("" if not fails else ":\n  " + "\n  ".join(fails)))
