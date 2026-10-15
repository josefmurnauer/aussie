import glob
import os
import re
import sys

from convert_to_parquet import convert_root_to_parquet

base = "/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_test"
#out_base = "/ptmp/mpp/mjosef/data_files/WbWb_files/Run3"
out_base = "/scratch/mjosef/Unfolding/aussie/data"


def dsid_of(path):
    return int(re.search(r"_(\d{6})_mc23", os.path.basename(path)).group(1))


mc_files = sorted(glob.glob(f"{base}/*_mc23d_fullsim.root"))

# ---- Pseudo-data: Herwig ttbar, treated as target "Data" for the classifier ----
files_pseudodata = [{"path": p, "dsid": dsid_of(p)} for p in mc_files if "_HW7_" in p]

# ---- Sim: all other MC (Pythia ttbar, single top DR + other top, W/Z+jets,
# diboson), to be reweighted/unfolded FROM ----
files_sim = [{"path": p, "dsid": dsid_of(p)} for p in mc_files if "_HW7_" not in p]

files_data = [
    {"path": f"{base}/data_0_2023_data.root", "dsid": 0},
]

# output directory per sample
JOBS = {
    "sim": dict(files=files_sim, output_dir=f"{out_base}/bck_sim", has_truth=True),
    # HW7 with track branches; kept separate from data/pseudodata, which holds
    # the same events in the (different) event order all earlier runs used
    "pseudodata": dict(files=files_pseudodata, output_dir=f"{out_base}/pseudodata_trk", has_truth=True),
    "data": dict(files=files_data, output_dir=f"{out_base}/data", has_truth=False),
}

if __name__ == "__main__":

    # usage: python converter.py sim pseudodata [data]
    for job in sys.argv[1:] or ["sim", "pseudodata"]:
        cfg = JOBS[job]
        print(f"== {job}: {len(cfg['files'])} file(s) -> {cfg['output_dir']}")
        convert_root_to_parquet(
            cfg["files"],
            output_dir=cfg["output_dir"],
            tree_name="reco",
            has_truth=cfg["has_truth"],
            step_size="1 GB",
        )
