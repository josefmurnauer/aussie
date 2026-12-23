import glob
import os
import re

import numpy as np
import awkward as ak
import uproot


# ----------------------------------------------------------------------------
# Branch groups -- update here if any names turn out to differ
# ----------------------------------------------------------------------------

RECO_BRANCHES = [
    # muon
    "mu_pt_NOSYS", "mu_eta", "mu_phi", "mu_e_NOSYS",
    # met
    "met_met_NOSYS", "met_phi_NOSYS",
    # jets (jagged, full collection)
    "jet_pt_NOSYS", "jet_eta", "jet_phi", "jet_e_NOSYS",
    "jet_multiplicity_NOSYS",
    # jet tagging
    "jet_GN2v01", "jet_GN2v01_Continuous_quantile",
    "jet_GN2v01_pb", "jet_GN2v01_pc", "jet_GN2v01_pu", "jet_GN2v01_ptau",
    # leading b-jet (single object, reco) -- stored but not yet used by the network
    "jet1_bjet_pt_NOSYS", "jet1_bjet_eta_NOSYS",
    "jet1_bjet_phi_NOSYS", "jet1_bjet_e_NOSYS",
    # tracks (jagged, tight selection already applied in the ntuple; the
    # constant trk_vz (always 0) and trk_select_tight_NOSYS (always 1) are
    # not stored)
    "trk_pt_NOSYS", "trk_eta", "trk_phi", "trk_charge",
    "trk_d0_NOSYS", "trk_z0_NOSYS", "trk_qOverP_NOSYS",
    # weights & identifiers
    "weight_total_NOSYS", "weight_total_squared_NOSYS",
    "eventNumber", "runNumber",
]

PARTICLE_BRANCHES = [
    # muon
    "particleLevel_PL_mu_pt", "particleLevel_PL_mu_eta",
    "particleLevel_PL_mu_phi", "particleLevel_PL_mu_e",
    # met
    "particleLevel_PL_met_met", "particleLevel_PL_met_phi",
    # jets (jagged)
    "particleLevel_PL_jet_pt", "particleLevel_PL_jet_eta",
    "particleLevel_PL_jet_phi", "particleLevel_PL_jet_e",
    "particleLevel_PL_jet_nGhosts_bHadron", "particleLevel_PL_jet_PartonTruthLabelID",
    # leading b-jet (single object, particle level)
    "PL_bjet1_pt_GEV_NOSYS", "PL_bjet1_eta_NOSYS",
    "PL_bjet1_phi_NOSYS", "PL_bjet1_e_NOSYS",
    # particle-level generator weight
    "particleLevel_PL_weight_mc_NOSYS",
]

# Human-readable process name per DSID -- used only for filenames/logging,
# NOT written into the parquet files (avoids the object-dtype issue with
# ak.with_field, and keeps files lean since dsid alone is enough provenance)
DSID_TO_PROCESS = {
    0: "data",
    601229: "ttbar_pythia",
    601230: "ttbar_pythia",
    601352: "singletop",
    601355: "singletop",
    601348: "singletop_othertop",
    601350: "singletop_othertop",
    601351: "singletop_othertop",
    601414: "ttbar_herwig",
    601415: "ttbar_herwig",
    **{dsid: "wjets" for dsid in range(700777, 700785)},
    **{dsid: "zjets" for dsid in range(700785, 700795)},
    **{dsid: "diboson" for dsid in (701085, 701090, 701105, 701115, 701120, 701125)},
}


def convert_root_to_parquet(
    files: list[dict],
    output_dir: str,
    tree_name: str = "reco",
    has_truth: bool = True,
    step_size: str = "200 MB",
):
    """
    Convert a list of ROOT files (all belonging to the same *channel*,
    e.g. all "sim" or all "pseudodata") into chunked Parquet files.

    Each input file is read in bounded-memory chunks via uproot.iterate
    and written out as one Parquet file per chunk, tagged with its
    source DSID for later bookkeeping.

    Parameters
    ----------
    files : list[dict]
        Each dict must have keys "path", "dsid", e.g.
        {"path": "/.../ttbar_601229_mc23d_fullsim.root", "dsid": 601229}
    output_dir : str
        Directory to write parquet chunks into (one directory per channel,
        e.g. .../data/sim/ or .../data/pseudodata/)
    tree_name : str
        Name of the TTree to read (confirmed "reco")
    has_truth : bool
        Whether to also read particle-level branches (True for both your
        Herwig pseudo-data and Pythia/singletop sim, since both are MC)
    step_size : str
        Chunk size passed to uproot.iterate, bounding memory usage
        regardless of total file size (e.g. safe even for the 22 GB file)
    """

    os.makedirs(output_dir, exist_ok=True)

    branches = list(RECO_BRANCHES)
    if has_truth:
        branches = branches + PARTICLE_BRANCHES
    branches = list(dict.fromkeys(branches))  # dedupe, preserve order

    chunk_idx_global = 0
    total_events = 0

    for finfo in files:
        path, dsid = finfo["path"], finfo["dsid"]
        process = DSID_TO_PROCESS.get(dsid, f"dsid{dsid}")
        print(f"Processing {path}  (dsid={dsid}, process={process})")

        chunk_idx = 0
        for chunk in uproot.iterate(
            f"{path}:{tree_name}",
            expressions=branches,
            step_size=step_size,
            library="ak",
        ):
            n = len(chunk)
            if n == 0:
                continue

            # attach provenance column (numeric only -- avoids object dtype
            # issues; process name can be looked up from dsid downstream
            # via DSID_TO_PROCESS)
            chunk = ak.with_field(chunk, np.full(n, dsid, dtype=np.int32), "dsid")

            out_path = os.path.join(
                output_dir, f"{process}_{dsid}_{chunk_idx:05d}.parquet"
            )
            ak.to_parquet(chunk, out_path)
            print(f"  wrote {n} events -> {out_path}")

            total_events += n
            chunk_idx += 1
            chunk_idx_global += 1

    print(
        f"Done: {chunk_idx_global} parquet files, "
        f"{total_events} total events -> {output_dir}"
    )


# ----------------------------------------------------------------------------
# Efficiency / fake ntuples (FastFrames ntuples_config_effake.yml)
# ----------------------------------------------------------------------------
#
# Every event of the reco tree (paired or not) and every particle-level event
# without a reco partner, one row each, with
#   pass_reco  : passes the reco selection (event from the reco tree)
#   pass_truth : passes the particle-level selection (has a particle-level event)
#     matched : pass_reco & pass_truth
#     fake    : pass_reco & ~pass_truth  (particle-level vectors empty, scalars 0)
#     miss    : ~pass_reco & pass_truth  (reco vectors empty, reco scalars NaN/0)
#   weight_total_NOSYS : reco event weight (0 for misses)
#   weight_truth_NOSYS : particle-level weight = PL_weight_mc * xsec * lumi / sumw
#                        (0 for fakes)

EFFAKE_RECO_EXTRA = [
    "PL_isMatched",
    # weight components (weight_total = product x xsec x lumi / sumw)
    "weight_mc_NOSYS", "weight_pileup_NOSYS", "weight_jvt_effSF_NOSYS", "globalTriggerEffSF_NOSYS",
    "weight_leptonSF_tight_NOSYS", "weight_ftag_effSF_GN2v01_Continuous_NOSYS",
    # fixed-cut b-tagging decisions
    "jet_select_GN2v01_FixedCutBEff_65", "jet_select_GN2v01_FixedCutBEff_70",
    "jet_select_GN2v01_FixedCutBEff_77", "jet_select_GN2v01_FixedCutBEff_85",
    "jet_select_GN2v01_FixedCutBEff_90",
]
EFFAKE_PARTICLE_EXTRA = [
    "particleLevel_PL_jet_nGhosts_cHadron", "particleLevel_PL_jet_HadronConeExclTruthLabelID",
    "particleLevel_PL_mu_origin", "particleLevel_PL_mu_type",
    "particleLevel_PL_pass_mujets_NOSYS", "particleLevel_PL_pass_ejets_NOSYS",
]
RECO_SF_BRANCHES = (
    "weight_mc_NOSYS", "weight_pileup_NOSYS", "weight_jvt_effSF_NOSYS", "globalTriggerEffSF_NOSYS",
    "weight_leptonSF_tight_NOSYS", "weight_ftag_effSF_GN2v01_Continuous_NOSYS",
)
MISS_SKIMS = ("none", "mu", "mu_b")

# ---- track ntuples (stdm13trk): reco tracks and particle-level particles, reduced at conversion
TRACK_PT_MIN = 1000.0     # MeV, for tracks and charged particles
TRACK_ETA_MAX = 2.5
TRACK_DZ0_MAX = 0.5       # mm, |(z0 - z_PV) sin(theta)| w.r.t. the estimated primary vertex
TRACK_RAW_BRANCHES = ["trk_pt_NOSYS", "trk_eta", "trk_phi", "trk_charge", "trk_d0_NOSYS", "trk_z0_NOSYS",
                      "trk_qOverP_NOSYS", "trk_select_tight_NOSYS", "trk_ftagTruthOriginLabel"]
PARTICLE_TRACK_BRANCHES = ["particleLevel_PL_part_pt", "particleLevel_PL_part_eta", "particleLevel_PL_part_phi",
                           "particleLevel_PL_part_charge", "particleLevel_PL_part_pdgId",
                           "particleLevel_PL_nu_pt", "particleLevel_PL_nu_eta", "particleLevel_PL_nu_phi", "particleLevel_PL_nu_e",
                           "particleLevel_PL_num_truth_bjets_nocuts", "particleLevel_PL_num_truth_cjets_nocuts",
                           # renamed particle-level flags of the track ntuples (written under the old names too)
                           "particleLevel_PL_pass_mujets_particle_NOSYS", "particleLevel_PL_pass_ejets_particle_NOSYS"]
RENAMED_FLAGS = {"particleLevel_PL_pass_mujets_particle_NOSYS": "particleLevel_PL_pass_mujets_NOSYS",
                 "particleLevel_PL_pass_ejets_particle_NOSYS": "particleLevel_PL_pass_ejets_NOSYS"}


def estimate_primary_vertex(z0, pt, bin_mm=0.5, window_mm=1.0, z_max=250.0):
    """z of the hard-scatter vertex per event from tracks: the z0 window (+-window_mm) with the
    largest sum of min(pT, 50 GeV)^2, refined by the weighted mean z0 of its tracks (NaN without tracks)"""
    n = len(z0)
    counts = ak.to_numpy(ak.num(z0))
    z = ak.to_numpy(ak.flatten(z0)).astype(np.float64)
    w = np.minimum(ak.to_numpy(ak.flatten(pt)).astype(np.float64) / 1e3, 50.0) ** 2
    evt = np.repeat(np.arange(n), counts)
    nb, k = int(2 * z_max / bin_mm), int(round(window_mm / bin_mm))
    b = np.clip(((z + z_max) / bin_mm).astype(np.int64), 0, nb - 1)
    h = np.bincount(evt * nb + b, weights=w, minlength=n * nb).reshape(n, nb)
    c = np.cumsum(np.pad(h, ((0, 0), (k + 1, k))), axis=1)
    window = c[:, 2 * k + 1:] - c[:, :-2 * k - 1]
    z_c = -z_max + (np.argmax(window, axis=1) + 0.5) * bin_mm
    near = np.abs(z - z_c[evt]) < window_mm
    sw = np.bincount(evt[near], weights=w[near], minlength=n)
    swz = np.bincount(evt[near], weights=(w * z)[near], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        z_pv = np.where(sw > 0, swz / sw, z_c)
    return np.where(counts > 0, z_pv, np.nan)


def select_tracks(chunk):
    """reco tracks: tight, pT >= 1 GeV, |eta| < 2.5, |dz0 sin(theta)| < 0.5 mm to the estimated vertex"""
    pt, eta, z0 = chunk["trk_pt_NOSYS"], chunk["trk_eta"], chunk["trk_z0_NOSYS"]
    base = (chunk["trk_select_tight_NOSYS"] == 1) & (pt >= TRACK_PT_MIN) & (abs(eta) < TRACK_ETA_MAX)
    z_pv = estimate_primary_vertex(z0[base], pt[base])
    dz = abs((z0 - z_pv) * np.sin(2 * np.arctan(np.exp(-eta))))
    sel = base & (dz < TRACK_DZ0_MAX)
    for k in TRACK_RAW_BRANCHES:
        if k in chunk.fields:
            chunk = ak.with_field(chunk, chunk[k][sel], k)
    chunk = ak.with_field(chunk, ak.values_astype(dz[sel], np.float32), "trk_dz0sintheta")
    return ak.with_field(chunk, z_pv.astype(np.float32), "trk_pv_z")


def select_particles(chunk, prefix):
    """particle level: charged particles with pT >= 1 GeV and |eta| < 2.5 (the track cuts)"""
    pt = chunk[prefix + "PL_part_pt"]
    sel = (chunk[prefix + "PL_part_charge"] != 0) & (pt >= TRACK_PT_MIN) & (abs(chunk[prefix + "PL_part_eta"]) < TRACK_ETA_MAX)
    for k in ("pt", "eta", "phi", "charge", "pdgId"):
        if prefix + "PL_part_" + k in chunk.fields:
            chunk = ak.with_field(chunk, chunk[prefix + "PL_part_" + k][sel], prefix + "PL_part_" + k)
    return chunk


def normalisation_from_metadata(dsid, filelist, sum_of_weights, xsec_file, lumi):
    """xsec * genFiltEff * kFactor * lumi / sumw, as FastFrames computes it (the
    e-tag of the input files picks the cross-section row)"""
    etag = None
    for line in open(filelist):
        d, _, _, path = line.split()
        if int(d) == dsid:
            m = re.search(r"\.(e\d+)_", os.path.basename(os.path.dirname(path)))
            etag = m.group(1) if m else None
            break
    sumw = None
    for line in open(sum_of_weights):
        p = line.split()
        if int(p[0]) == dsid and p[3] == "NOSYS":
            sumw = float(p[4])
    rows = [l.split() for l in open(xsec_file) if l.split() and l.split()[0] == str(dsid)]
    row = next((r for r in rows if r[-1] == etag), rows[0] if rows else None)
    if sumw is None or row is None:
        raise RuntimeError(f"no metadata for dsid {dsid} (sumw={sumw}, xsec rows={len(rows)})")
    xsec, filt, kfac = float(row[2]), float(row[3]), float(row[4])
    return xsec * filt * kfac * lumi / sumw


def _normalisation_from_reco(chunk):
    """weight_total / (weight_mc x SFs): constant per DSID"""
    sf = np.ones(len(chunk))
    for b in RECO_SF_BRANCHES:
        sf = sf * ak.to_numpy(chunk[b]).astype(np.float64)
    ok = sf != 0
    if not ok.any():
        return None
    return float(np.median(ak.to_numpy(chunk["weight_total_NOSYS"]).astype(np.float64)[ok] / sf[ok]))


def _empty_like(template, n):
    """n placeholder entries with the type of a template field: empty lists for
    jagged fields, NaN for floating-point and 0 for integer/bool scalars"""
    layout = ak.type(template).content
    if isinstance(layout, ak.types.ListType) or isinstance(layout, ak.types.OptionType) and \
            isinstance(layout.content, ak.types.ListType):
        inner = ak.to_numpy(ak.flatten(template[:0], axis=None)).dtype
        return ak.unflatten(np.zeros(0, dtype=inner), np.zeros(n, dtype=np.int64))
    dt = ak.to_numpy(template[:1]).dtype if len(template) else np.dtype(np.float32)
    return np.full(n, np.nan, dtype=dt) if np.issubdtype(dt, np.floating) else np.zeros(n, dtype=dt)


def _leading_bjet(pt, eta, phi, e, nghosts):
    """PL_bjet1_* as defined in the FastFrames custom class (leading jet with an
    odd number of ghost B hadrons; pT/E in GeV, pT = -0.999 and NaN otherwise if none)"""
    idx = ak.firsts(ak.local_index(pt)[(nghosts % 2) != 0])  # None without b-jet
    has = ak.to_numpy(~ak.is_none(idx))
    sel = lambda x: ak.to_numpy(ak.fill_none(ak.firsts(x[ak.singletons(idx)]), np.nan)).astype(np.float64)
    return {
        "PL_bjet1_pt_GEV_NOSYS": np.where(has, sel(pt) / 1e3, -0.999),
        "PL_bjet1_eta_NOSYS": np.where(has, sel(eta), np.nan),
        "PL_bjet1_phi_NOSYS": np.where(has, sel(phi), np.nan),
        "PL_bjet1_e_NOSYS": np.where(has, sel(e) / 1e3, np.nan),
    }


def _event_id(run, event):
    """one uint64 key per (runNumber, eventNumber)"""
    event = np.asarray(event).astype(np.uint64)
    assert (event < np.uint64(1 << 40)).all(), "eventNumber too large for the (run, event) key"
    return np.asarray(run).astype(np.uint64) * np.uint64(1 << 40) + event


def convert_effake_to_parquet(
    files: list[dict],
    output_dir: str,
    metadata: dict,
    miss_skim: str = "mu_b",
    step_size: str = "1 GB",
    tracks: bool = False,
    truth_flags: tuple = ("PL_isMatched",),
    extra_branches: tuple = (),
    exclude_prefixes: tuple = (),
):
    """
    Convert efficiency/fake ntuples (reco tree incl. unpaired events with
    PL_isMatched, plus the full "particle" tree) into parquet with the
    pass_reco / pass_truth flags and both event weights (see above).

    miss_skim selects which particle-level-only events are written:
      "none" : all of them
      "mu"   : >= 1 particle-level muon (the mu+jets channel)
      "mu_b" : >= 1 particle-level muon and >= 1 jet with a ghost-matched B hadron
               (default; the reco selection requires a b-tag, and without a b-jet
               requirement the particle level is dominated by W+jets)
    metadata: dict(filelist, sum_of_weights, xsec_file, lumi) for DSIDs without reco events.
    tracks: track ntuples (stdm13trk): reco tracks and particle-level charged particles are
    reduced with select_tracks / select_particles; renamed particle-level flags are also
    written under the old names.
    truth_flags: reco-tree flags whose AND defines pass_truth for reco events; they are not
    written. Default PL_isMatched (effake ntuples, the particle tree holds every event).
    For the tight ntuples (ntuples_config.yml) use ("PL_isMatched", "PL_fiducial_NOSYS"): the
    particle tree holds only fiducial events, so a paired but non-fiducial event is a fake.
    extra_branches: additional reco-tree branches to keep. exclude_prefixes: branches with these
    prefixes are not read (e.g. ("trk_",) to drop the tracks).
    """
    assert miss_skim in MISS_SKIMS, miss_skim
    os.makedirs(output_dir, exist_ok=True)
    track_branches = (TRACK_RAW_BRANCHES + PARTICLE_TRACK_BRANCHES) if tracks else []
    reco_branches = list(dict.fromkeys(RECO_BRANCHES + PARTICLE_BRANCHES + EFFAKE_RECO_EXTRA + EFFAKE_PARTICLE_EXTRA
                                       + list(truth_flags) + list(extra_branches) + track_branches))
    reco_branches = [b for b in reco_branches if not b.startswith(tuple(exclude_prefixes))]
    pl_fields = [b for b in PARTICLE_BRANCHES + EFFAKE_PARTICLE_EXTRA + track_branches if b.startswith("particleLevel_")]

    def harmonise(chunk):
        """track ntuples: reduced tracks/particles, old names for the renamed flags"""
        if not tracks:
            return chunk
        if "trk_pt_NOSYS" in chunk.fields and len(chunk):
            chunk = select_tracks(chunk)
        if "particleLevel_PL_part_pt" in chunk.fields:
            chunk = select_particles(chunk, "particleLevel_")
        for new, old in RENAMED_FLAGS.items():
            if new in chunk.fields:
                chunk = ak.with_field(chunk, chunk[new], old)
        return chunk
    summary = []

    for finfo in files:
        path, dsid = finfo["path"], finfo["dsid"]
        process = DSID_TO_PROCESS.get(dsid, f"dsid{dsid}")
        # resumable: a marker per finished input file; outputs of an unfinished one are rewritten
        marker = os.path.join(output_dir, f".done_{dsid}")
        if os.path.exists(marker):
            print(f"Skipping {path} (done)", flush=True)
            continue
        for old in glob.glob(os.path.join(output_dir, f"{process}_{dsid}_*.parquet")):
            os.remove(old)
        print(f"Processing {path}  (dsid={dsid}, process={process})", flush=True)
        f = uproot.open(path)
        available = set(f["reco"].keys())
        branches = [b for b in reco_branches if b in available]
        missing = sorted(set(reco_branches) - available)
        if missing:
            print(f"  not in reco tree (skipped): {missing}")

        # ---- reco tree: matched + fakes
        norm, template, reco_keys = None, None, []
        counts = dict(matched=0, fake=0, miss=0, miss_skimmed=0)
        for i, chunk in enumerate(uproot.iterate(f"{path}:reco", expressions=branches, step_size=step_size, library="ak")):
            n = len(chunk)
            if n == 0:
                continue
            if norm is None:
                norm = _normalisation_from_reco(chunk)
            matched = np.ones(n, dtype=bool)
            for flag in truth_flags:
                matched &= ak.to_numpy(chunk[flag]).astype(bool)
            w_pl = ak.to_numpy(chunk["particleLevel_PL_weight_mc_NOSYS"]).astype(np.float64)
            chunk = ak.with_field(chunk, np.ones(n, dtype=bool), "pass_reco")
            chunk = ak.with_field(chunk, matched, "pass_truth")
            chunk = ak.with_field(chunk, np.where(matched, w_pl * (norm or 0.0), 0.0).astype(np.float32), "weight_truth_NOSYS")
            chunk = ak.with_field(chunk, np.full(n, dsid, dtype=np.int32), "dsid")
            chunk = chunk[[k for k in chunk.fields if k not in truth_flags]]
            chunk = harmonise(chunk)
            if template is None:
                template = chunk[:1]
            reco_keys.append(_event_id(ak.to_numpy(chunk["runNumber"]), ak.to_numpy(chunk["eventNumber"])))
            ak.to_parquet(chunk, os.path.join(output_dir, f"{process}_{dsid}_reco_{i:05d}.parquet"))
            counts["matched"] += int(matched.sum())
            counts["fake"] += int((~matched).sum())

        if norm is None:
            norm = normalisation_from_metadata(dsid, **metadata)
            print(f"  no reco events: normalisation {norm:.6g} from metadata")
        else:
            print(f"  normalisation (xsec x lumi / sumw) {norm:.6g}")
        # sorted reco event keys -> membership test for the particle tree
        reco_id = np.sort(np.concatenate(reco_keys)) if reco_keys else np.zeros(0, dtype=np.uint64)

        # ---- particle tree: misses (no reco partner)
        pl_branches = ["eventNumber", "runNumber"] + [b.replace("particleLevel_", "") for b in pl_fields]
        pl_available = set(f["particle"].keys())
        pl_branches = [b for b in pl_branches if b in pl_available]
        for i, chunk in enumerate(uproot.iterate(f"{path}:particle", expressions=pl_branches, step_size=step_size, library="ak")):
            if len(chunk) == 0:
                continue
            ev = _event_id(ak.to_numpy(chunk["runNumber"]), ak.to_numpy(chunk["eventNumber"]))
            if len(reco_id):
                is_miss = reco_id[np.clip(np.searchsorted(reco_id, ev), 0, len(reco_id) - 1)] != ev
            else:
                is_miss = np.ones(len(ev), dtype=bool)
            keep = is_miss.copy()
            if miss_skim in ("mu", "mu_b"):
                keep &= ak.to_numpy(ak.num(chunk["PL_mu_pt"]) > 0)
            if miss_skim == "mu_b":
                keep &= ak.to_numpy(ak.sum(chunk["PL_jet_nGhosts_bHadron"] > 0, axis=1) >= 1)
            counts["miss"] += int(is_miss.sum())
            counts["miss_skimmed"] += int(keep.sum())
            chunk = chunk[keep]
            n = len(chunk)
            if n == 0:
                continue
            fields = {}
            if template is not None:  # reco fields: placeholders with the reco types
                for k in template.fields:
                    fields[k] = _empty_like(template[k], n)
            for b in pl_fields:
                src = b.replace("particleLevel_", "")
                if src in chunk.fields:
                    fields[b] = chunk[src]
            if tracks:  # particle-level collections: the same reduction as for the paired events
                sub = harmonise(ak.zip({b: fields[b] for b in fields if b.startswith("particleLevel_")}, depth_limit=1))
                for b in sub.fields:
                    fields[b] = sub[b]
            fields.update(_leading_bjet(chunk["PL_jet_pt"], chunk["PL_jet_eta"], chunk["PL_jet_phi"],
                                        chunk["PL_jet_e"], chunk["PL_jet_nGhosts_bHadron"]))
            fields["eventNumber"] = ak.to_numpy(chunk["eventNumber"])
            fields["runNumber"] = ak.to_numpy(chunk["runNumber"])
            for k in ("weight_total_NOSYS", "weight_total_squared_NOSYS") + RECO_SF_BRANCHES:
                # same dtype as in the reco rows, so that reco and miss files share one schema
                dt = ak.to_numpy(template[k][:0]).dtype if template is not None and k in template.fields else np.float32
                fields[k] = np.zeros(n, dtype=dt)
            fields["pass_reco"] = np.zeros(n, dtype=bool)
            fields["pass_truth"] = np.ones(n, dtype=bool)
            fields["weight_truth_NOSYS"] = (ak.to_numpy(chunk["PL_weight_mc_NOSYS"]).astype(np.float64) * norm).astype(np.float32)
            fields["dsid"] = np.full(n, dsid, dtype=np.int32)
            order = list(template.fields) if template is not None else list(fields)
            order += [k for k in fields if k not in order]
            out = ak.zip({k: fields[k] for k in order}, depth_limit=1)
            ak.to_parquet(out, os.path.join(output_dir, f"{process}_{dsid}_miss_{i:05d}.parquet"))
        summary.append((dsid, counts))
        with open(marker, "w") as m:
            m.write(" ".join(f"{k}={v}" for k, v in counts.items()) + f" norm={norm}\n")
        print(f"  matched {counts['matched']}, fakes {counts['fake']}, misses {counts['miss']} "
              f"(written with skim '{miss_skim}': {counts['miss_skimmed']})", flush=True)

    print("\nSummary (events): dsid, matched, fakes, misses (all / written)")
    for dsid, c in summary:
        print(f"  {dsid}: {c['matched']:10d} {c['fake']:10d} {c['miss']:11d} / {c['miss_skimmed']:10d}")

# ----------------------------------------------------------------------------
# Reco-only samples (backgrounds without a truth block, data)
# ----------------------------------------------------------------------------

def convert_reco_only_to_parquet(
    files: list[dict],
    output_dir: str,
    extra_branches: tuple = (),
    exclude_prefixes: tuple = (),
    step_size: str = "1 GB",
    blind: bool = False,
):
    """
    Reco tree only, with the same reco columns and flags as convert_effake_to_parquet
    (pass_reco = True, pass_truth = False, weight_truth_NOSYS = 0), so that these files
    can be read with the same code as the signal. No particle-level columns.

    blind: for real data. Prints nothing about the content (no event counts, no branch
    lists) and writes a done-marker without counts.
    """
    os.makedirs(output_dir, exist_ok=True)
    wanted = list(dict.fromkeys(RECO_BRANCHES + EFFAKE_RECO_EXTRA + list(extra_branches)))
    wanted = [b for b in wanted if b != "PL_isMatched" and not b.startswith(tuple(exclude_prefixes))]
    log = (lambda *a, **k: None) if blind else print
    for finfo in files:
        path, dsid = finfo["path"], finfo["dsid"]
        process = DSID_TO_PROCESS.get(dsid, f"dsid{dsid}")
        marker = os.path.join(output_dir, f".done_{dsid}")
        if os.path.exists(marker):
            print(f"Skipping {path} (done)", flush=True)
            continue
        for old in glob.glob(os.path.join(output_dir, f"{process}_{dsid}_*.parquet")):
            os.remove(old)
        print(f"Processing {path}  (dsid={dsid}, process={process})", flush=True)
        available = set(uproot.open(path)["reco"].keys())
        branches = [b for b in wanted if b in available]
        log(f"  not in reco tree (skipped): {sorted(set(wanted) - available)}")
        n_tot = 0
        for i, chunk in enumerate(uproot.iterate(f"{path}:reco", expressions=branches, step_size=step_size, library="ak")):
            n = len(chunk)
            if n == 0:
                continue
            chunk = ak.with_field(chunk, np.ones(n, dtype=bool), "pass_reco")
            chunk = ak.with_field(chunk, np.zeros(n, dtype=bool), "pass_truth")
            chunk = ak.with_field(chunk, np.zeros(n, dtype=np.float32), "weight_truth_NOSYS")
            chunk = ak.with_field(chunk, np.full(n, dsid, dtype=np.int32), "dsid")
            ak.to_parquet(chunk, os.path.join(output_dir, f"{process}_{dsid}_reco_{i:05d}.parquet"))
            n_tot += n
        with open(marker, "w") as m:
            m.write("done\n" if blind else f"reco={n_tot}\n")
        log(f"  reco events {n_tot}", flush=True)


# ----------------------------------------------------------------------------
# Splitting a sample into two statistically independent halves
# ----------------------------------------------------------------------------

# weights scaled so that each half alone keeps the full-sample normalisation
HALF_WEIGHT_SCALE = {"weight_total_NOSYS": 2.0, "weight_truth_NOSYS": 2.0, "weight_total_squared_NOSYS": 4.0}


def event_half(run, event):
    """0 or 1 per event: lowest bit of the splitmix64 hash of the (runNumber, eventNumber) key.
    Deterministic, so the reco and particle-level rows of one event land in the same half."""
    z = _event_id(run, event) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z & np.uint64(1)).astype(np.int8)


def split_into_halves(input_dir: str, output_dirs: tuple):
    """Every parquet file of input_dir is split by event_half: half 0 -> output_dirs[0],
    half 1 -> output_dirs[1], same file name, weights scaled by HALF_WEIGHT_SCALE."""
    for d in output_dirs:
        os.makedirs(d, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(input_dir, "*.parquet"))):
        arr = ak.from_parquet(path)
        half = event_half(ak.to_numpy(arr["runNumber"]), ak.to_numpy(arr["eventNumber"]))
        for h, out_dir in enumerate(output_dirs):
            sub = arr[half == h]
            for k, s in HALF_WEIGHT_SCALE.items():
                if k in sub.fields:
                    sub = ak.with_field(sub, sub[k] * np.asarray(s, dtype=ak.to_numpy(sub[k][:0]).dtype), k)
            ak.to_parquet(sub, os.path.join(out_dir, os.path.basename(path)))
