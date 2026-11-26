import glob
import os
import re
import sys

from convert_to_parquet import MISS_SKIMS, convert_effake_to_parquet, convert_root_to_parquet

base = "/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_test"
# efficiency/fake ntuples: reco tree incl. events without a particle-level partner
# (PL_isMatched) and the full particle tree (ntuples_config_effake.yml)
base_effake = "/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_effake"
# for DSIDs without reco events: normalisation from the FastFrames metadata
METADATA = dict(
    filelist="/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/metadata_local/filelist.txt",
    sum_of_weights="/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/metadata_local/sum_of_weights.txt",
    xsec_file="/cvmfs/atlas.cern.ch/repo/sw/database/GroupData/dev/PMGTools/PMGxsecDB_mc23.txt",
    lumi=25767.5,  # mc23d, pb^-1
)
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

effake_files = sorted(glob.glob(f"{base_effake}/*_mc23d_fullsim.root"))
# signal only (ttbar Pythia / Herwig), same cuts at reco and particle level (ntuples_config_signal_lowpt.yml)
base_lowpt = "/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_signal_lowpt"
lowpt_files = sorted(glob.glob(f"{base_lowpt}/*_mc23d_fullsim.root"))
# track ntuples (stdm13trk): same selection, plus reco tracks and particle-level particles (ntuples_config_trk.yml)
base_trk = "/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_trk"
trk_files = sorted(glob.glob(f"{base_trk}/*_mc23d_fullsim.root"))
# matched + fakes (pass_reco) + misses (pass_truth only), see convert_effake_to_parquet
EFFAKE_JOBS = {
    "effake_sim": dict(files=[{"path": p, "dsid": dsid_of(p)} for p in effake_files if "_HW7_" not in p],
                       output_dir=f"{out_base}/effake_sim"),
    "effake_pseudodata": dict(files=[{"path": p, "dsid": dsid_of(p)} for p in effake_files if "_HW7_" in p],
                              output_dir=f"{out_base}/effake_pseudodata"),
    "lowpt_sim": dict(files=[{"path": p, "dsid": dsid_of(p)} for p in lowpt_files if "_HW7_" not in p],
                      output_dir=f"{out_base}/lowpt_sim"),
    "lowpt_pseudodata": dict(files=[{"path": p, "dsid": dsid_of(p)} for p in lowpt_files if "_HW7_" in p],
                             output_dir=f"{out_base}/lowpt_pseudodata"),
    "trk_sim": dict(files=[{"path": p, "dsid": dsid_of(p)} for p in trk_files if "_HW7_" not in p],
                    output_dir=f"{out_base}/trk_sim", tracks=True),
    "trk_pseudodata": dict(files=[{"path": p, "dsid": dsid_of(p)} for p in trk_files if "_HW7_" in p],
                           output_dir=f"{out_base}/trk_pseudodata", tracks=True),
}

if __name__ == "__main__":

    # usage: python converter.py sim pseudodata [data]
    #        python converter.py effake_sim effake_pseudodata [--miss_skim mu_b|mu|none] [--dsids 601352 ...]
    args = sys.argv[1:]
    miss_skim = "mu_b"
    if "--miss_skim" in args:
        i = args.index("--miss_skim"); miss_skim = args[i + 1]; del args[i:i + 2]
        assert miss_skim in MISS_SKIMS, miss_skim
    workers = 1
    if "--workers" in args:
        i = args.index("--workers"); workers = int(args[i + 1]); del args[i:i + 2]
    dsids = None
    if "--dsids" in args:
        i = args.index("--dsids"); dsids = {int(d) for d in args[i + 1:]}; del args[i:]
    for job in args or ["sim", "pseudodata"]:
        if job in EFFAKE_JOBS:
            cfg = EFFAKE_JOBS[job]
            files = [f for f in cfg["files"] if dsids is None or f["dsid"] in dsids]
            print(f"== {job}: {len(files)} file(s) -> {cfg['output_dir']} (miss skim: {miss_skim}, {workers} workers)")
            # read-chunk size (smaller -> less memory per worker); CONVERTER_STEP_SIZE overrides
            kw = dict(output_dir=cfg["output_dir"], metadata=METADATA, miss_skim=miss_skim,
                      step_size=os.environ.get("CONVERTER_STEP_SIZE", "1 GB"),
                      tracks=cfg.get("tracks", False))
            if workers == 1:
                convert_effake_to_parquet(files, **kw)
            else:  # one input file per task, largest first
                from concurrent.futures import ProcessPoolExecutor
                files = sorted(files, key=lambda f: -os.path.getsize(f["path"]))
                with ProcessPoolExecutor(workers) as pool:
                    for fut in [pool.submit(convert_effake_to_parquet, [f], **kw) for f in files]:
                        fut.result()
            continue
        cfg = JOBS[job]
        print(f"== {job}: {len(cfg['files'])} file(s) -> {cfg['output_dir']}")
        convert_root_to_parquet(
            cfg["files"],
            output_dir=cfg["output_dir"],
            tree_name="reco",
            has_truth=cfg["has_truth"],
            step_size="1 GB",
        )
