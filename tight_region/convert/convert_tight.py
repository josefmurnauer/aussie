"""Convert the tight-region ntuples (FastFrames/fastframes/ntuples_config.yml) to parquet.

Layout under OUT (see README.md):
  pythia/signal  ttbar Pythia8 (601229, 601230) + tW DR half 0 (601352, 601355)
  pythia/wjets   Sherpa W+jets (700777-700784) half 0
  herwig/signal  ttbar Herwig7 (601414, 601415) + tW DR half 1
  herwig/wjets   Sherpa W+jets half 1
  data           2023 data (converted blind: nothing about its content is printed)
Halves: event_half(runNumber, eventNumber); their weights are scaled x2 (squared weights x4).
Not converted: Diboson, Z+jets, singletop_othertop; tracks (trk_*).

usage: python convert_tight.py [--workers N] [stage ...]   stages: signal wjets data split (default: all)
"""
import glob
import os
import re
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor

from convert_to_parquet import convert_effake_to_parquet, convert_reco_only_to_parquet, split_into_halves

IN = "/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_tight"
OUT = "/ptmp/mpp/mjosef/WbWb_analysis/convert"
STAGING = f"{OUT}/.staging"   # unsplit tW and W+jets, removed after the split
METADATA = dict(
    filelist="/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/metadata_local/filelist.txt",
    sum_of_weights="/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/metadata_local/sum_of_weights.txt",
    xsec_file="/cvmfs/atlas.cern.ch/repo/sw/database/GroupData/dev/PMGTools/PMGxsecDB_mc23.txt",
    lumi=25767.5,  # mc23d, pb^-1 (only used for a DSID without reco events)
)
# matched = PL_isMatched && PL_fiducial_NOSYS (the particle tree holds fiducial events only)
TRUTH_FLAGS = ("PL_isMatched", "PL_fiducial_NOSYS")
# reco quantities of the tight_region selection
TIGHT_EXTRA = ("pass_mujets_NOSYS", "muon_multiplicity_NOSYS", "muon1_pt_GEV_NOSYS", "jet3_pt_GEV_NOSYS",
               "jet_multiplicity_GN2v01_FixedCutBEff_77_NOSYS")
EXCLUDE = ("trk_",)
STEP = os.environ.get("CONVERTER_STEP_SIZE", "500 MB")


def files(sample):
    out = []
    # exact sample name: "ttbar_*" alone would also match ttbar_HW7_*
    for p in sorted(glob.glob(f"{IN}/{sample}_*_mc23d_fullsim.root")):
        m = re.fullmatch(rf"{re.escape(sample)}_(\d{{6}})_mc23d_fullsim\.root", os.path.basename(p))
        if m:
            out.append({"path": p, "dsid": int(m.group(1))})
    return out


def signal_tasks():
    kw = dict(metadata=METADATA, miss_skim="none", step_size=STEP, truth_flags=TRUTH_FLAGS,
              extra_branches=TIGHT_EXTRA, exclude_prefixes=EXCLUDE)
    jobs = [(f, f"{OUT}/pythia/signal") for f in files("ttbar")] + \
           [(f, f"{OUT}/herwig/signal") for f in files("ttbar_HW7")] + \
           [(f, f"{STAGING}/singletop") for f in files("singletop_DR")]
    return [(convert_effake_to_parquet, [f], dict(output_dir=d, **kw), os.path.getsize(f["path"])) for f, d in jobs]


def wjets_tasks():
    kw = dict(output_dir=f"{STAGING}/wjets", extra_branches=TIGHT_EXTRA, exclude_prefixes=EXCLUDE, step_size=STEP)
    return [(convert_reco_only_to_parquet, [f], kw, os.path.getsize(f["path"])) for f in files("Wjets")]


def data_tasks():
    f = {"path": f"{IN}/data_0_2023_data.root", "dsid": 0}
    kw = dict(output_dir=f"{OUT}/data", extra_branches=TIGHT_EXTRA, exclude_prefixes=EXCLUDE, step_size=STEP,
              blind=True)
    return [(convert_reco_only_to_parquet, [f], kw, os.path.getsize(f["path"]))]


def split():
    for name, sub in (("singletop", "signal"), ("wjets", "wjets")):
        src = f"{STAGING}/{name}"
        n_done = len(glob.glob(f"{src}/.done_*"))
        n_in = len(files("singletop_DR" if name == "singletop" else "Wjets"))
        assert n_done == n_in, f"{src}: {n_done}/{n_in} input files converted, not splitting"
        print(f"== split {src} -> pythia/{sub} (half 0), herwig/{sub} (half 1)", flush=True)
        split_into_halves(src, (f"{OUT}/pythia/{sub}", f"{OUT}/herwig/{sub}"))


if __name__ == "__main__":
    args = sys.argv[1:]
    workers = 3
    if "--workers" in args:
        i = args.index("--workers"); workers = int(args[i + 1]); del args[i:i + 2]
    stages = args or ["signal", "wjets", "data", "split"]
    tasks = []
    for s in stages:
        tasks += {"signal": signal_tasks, "wjets": wjets_tasks, "data": data_tasks}.get(s, list)()
    tasks.sort(key=lambda t: -t[3])  # largest first
    with ProcessPoolExecutor(workers) as pool:
        for fut in [pool.submit(fn, fl, **kw) for fn, fl, kw, _ in tasks]:
            fut.result()
    if "split" in stages:
        split()
        shutil.rmtree(STAGING)
        print("staging removed", flush=True)
