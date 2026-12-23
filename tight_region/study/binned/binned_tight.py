"""Binned unfolding (IBU and TUnfold) of the 2023 tight-region data, as a comparison to AUSSIE
(tight_region/study/README.md: studies s1, s2, s3a, s3b; Pythia and Herwig setups).

IBU and TUnfold come from utunfold (/scratch/mjosef/Unfolding/utunfold_dev: em.ibu, tunfold.tunfold,
tunfold.scan_lcurve, regularization.l_matrix). This script builds the histograms and the inputs per study.

Events (src.datasets.wwbb.WWbbData.read with the reader settings of the AUSSIE runs, run_chain.sh; ALL MC events,
holdout=None, no subsampling):
  S/signal (ttbar + tW), per file:
    "reco"     (matched + fakes), weight_level "reco"   -> reco observables, w_reco; matched rows = fid_reco at reco level
    "fid_reco" (matched),         weight_level "truth"  -> truth observables, w_truth of the same events
               (same row order; checked per file with eventNumber AND the particle-level tokens)
    "fid_miss" (misses),          weight_level "truth"  -> fid_truth = fid_reco + fid_miss (fiducial = pass_truth)
  S/wjets "reco", weight_total_NOSYS as stored (raw Sherpa); data "reco" with unit weights.

Binning: truth bins = "<obs>/bins" of aussie_hists.npz (evaluate_tight.py), plus an underflow, an overflow and a NaN
bin (observable undefined, e.g. no 2nd light jet) that are unfolded but not reported. Reco bins: every truth bin split
in two (geometric midpoint for log-binned observables), plus reco underflow, overflow, NaN.

Studies (y = data, b = W+jets, M_ij = sum over matched (reco i, truth j) of w_reco):
  s1  A = M / T_matched (T = matched truth, w_truth), x0 = T_matched; y - b, V_y = y + sum w_b^2
  s2  as s1, y, V_y = y
  s3a f_i = fakes_i / (matched_i + fakes_i) (S signal MC, w_reco); y -> (1 - f)(y - b), V_y = (1 - f)^2 (y + sum w_b^2);
      A = M / T_fid (T_fid = matched + misses, w_truth; columns sum to the efficiency), x0 = T_fid
  s3b as s3a without b
Methods: IBU (start at x0, 1..10 iterations, default 4), TUnfold (curvature on the reported bins, f_b = 1, x0 = prior,
Vyy = diag(V_y), tau from TUnfold's L-curve scan; also tau = 0). Covariances: data statistics only (analytic); the MC
statistics of A, f and b are not propagated.

  python binned_tight.py extract --setup pythia     # MC caches (per-event observables of the MC only)
  python binned_tight.py extract --setup herwig
  python binned_tight.py unfold --aussie ../results_prelim/aussie_hists.npz
Outputs (results/): binned_hists.npz ("<obs>/<setup>/<study>/<method>/{x,V}", ...), binned_summary.json.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
UTUNFOLD = "/scratch/mjosef/Unfolding/utunfold_dev"
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tight_region", "study"))
sys.path.insert(0, UTUNFOLD)

CONVERT = os.path.join(REPO, "tight_region", "convert")
DATA_DIR = os.path.join(CONVERT, "data")
CACHE = os.path.join(HERE, "cache")
RESULTS = os.path.join(HERE, "results")
SETUPS = ("pythia", "herwig")
STUDIES = ("s1", "s2", "s3a", "s3b")
LUMI = 25.77  # fb^-1
IBU_DEFAULT = 4
IBU_ITS = list(range(1, 11))
LCURVE_POINTS = 30
# reader settings of the AUSSIE runs (runs/tight_*_unf_rep*/.hydra/config.yaml, run_chain.sh), but all events
READER = dict(max_jets=10, reco_btag="pcbt", truth_flavour=True, fiducial="pass_truth", signed_weights=True,
              include_tagging=False, normalize=False, seed=42, holdout=None, num_sim=None, num_data=None,
              keep_event_number=True)
FLAG_RECO, FLAG_TRUTH, FLAG_FID = 1, 2, 4  # event_flags bits of the reader


# ----------------------------------------------------------------------------------------------------------------
# observables
# ----------------------------------------------------------------------------------------------------------------
def observable_pairs():
    """[(truth observable, reco observable)] of evaluate_tight.py (lowlevel_observables minus SKIP)"""
    from evaluate_tight import SKIP
    from flavour_observables import lowlevel_observables
    reco = {o.name: o for o in lowlevel_observables("reco")}
    return [(t, reco[t.name.removesuffix("_truth")]) for t in lowlevel_observables("truth") if t.name not in SKIP]


def compute_obs(obs_list, tok):
    return np.stack([o.compute(tok).numpy().astype(np.float32) for o in obs_list], 1)


# ----------------------------------------------------------------------------------------------------------------
# extraction (MC only; the per-event values of the data are never stored)
# ----------------------------------------------------------------------------------------------------------------
def _read(path, dummy, selection, weight_level, **extra):
    """one population (path) through the reader; the second (data) population is a small dummy file"""
    from src.datasets.wwbb import WWbbData
    from src.utils.weights import event_weights
    kw = dict(READER, **extra)
    raw = WWbbData.read(path_sim=path, path_data=dummy, event_selection_sim=selection, event_selection_data=selection,
                        weight_level=weight_level, **kw)
    sim = raw.labels.numpy() == 0
    import torch
    return raw[torch.from_numpy(sim)], event_weights(raw)[sim]


def _dummy(setup, selection):
    """smallest file of the setup that holds events of the selection (singletop reco / miss)"""
    kind = "reco" if selection in ("reco", "fid_reco") else "miss"
    return sorted(glob.glob(os.path.join(CONVERT, setup, "signal", f"singletop_*_{kind}_*.parquet")))[0]


def extract_file(args):
    import pyarrow.parquet as pq
    import torch
    torch.set_num_threads(4)
    setup, path = args
    t0 = time.time()
    tr_obs, rc_obs = zip(*observable_pairs())
    fl = pq.read_table(path, columns=["pass_reco", "pass_truth"])
    pr, pt = fl["pass_reco"].to_numpy(), fl["pass_truth"].to_numpy()
    out, info = {}, dict(file=os.path.basename(path), rows=len(pr), rows_reco=int(pr.sum()),
                         rows_matched=int((pr & pt).sum()), rows_miss=int((~pr & pt).sum()))
    if pr.any():
        raw, w = _read(path, _dummy(setup, "reco"), "reco", "reco")
        f = raw.event_flags.numpy()
        matched = (f & FLAG_FID) > 0
        out["reco"] = dict(ev=raw.event_number.numpy(), flags=f.astype(np.int8), w=w,
                           obs=compute_obs(rc_obs, raw.x))
        z_matched = raw.z[torch.from_numpy(matched)]
        info["kept_reco"], info["kept_matched"] = len(raw), int(matched.sum())
    if (pr & pt).any():
        raw, w = _read(path, _dummy(setup, "fid_reco"), "fid_reco", "truth")
        # pairing check: the fid_reco read at truth level has the matched rows of the reco read, in the same order
        ev_r = out["reco"]["ev"][(out["reco"]["flags"] & FLAG_FID) > 0]
        assert np.array_equal(raw.event_number.numpy(), ev_r), f"{path}: matched events not in the same order"
        assert torch.equal(raw.z, z_matched), f"{path}: particle-level tokens differ between the two reads"
        out["matched"] = dict(ev=raw.event_number.numpy(), w=w, obs=compute_obs(tr_obs, raw.z))
        info["pairing_check"] = "eventNumber and particle-level tokens identical"
    if (~pr & pt).any():
        raw, w = _read(path, _dummy(setup, "fid_miss"), "fid_miss", "truth")
        out["miss"] = dict(ev=raw.event_number.numpy(), w=w, obs=compute_obs(tr_obs, raw.z))
        info["kept_miss"] = len(raw)
    info["seconds"] = round(time.time() - t0, 1)
    print(f"  {info}", flush=True)
    return out, info


def extract(setup, workers):
    from multiprocessing import get_context
    os.makedirs(CACHE, exist_ok=True)
    files = sorted(glob.glob(os.path.join(CONVERT, setup, "signal", "*.parquet")),
                   key=os.path.getsize, reverse=True)
    print(f"[{setup}] {len(files)} signal files, {workers} workers", flush=True)
    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(extract_file, [(setup, f) for f in files], chunksize=1)
    order = sorted(range(len(files)), key=lambda i: files[i])  # concatenate in file-name order
    cat = {}
    for part in ("reco", "matched", "miss"):
        chunks = [(i, res[i][0][part]) for i in order if part in res[i][0]]
        for key in chunks[0][1]:
            cat[f"{part}/{key}"] = np.concatenate([c[key] for _, c in chunks])
        cat[f"{part}/file"] = np.concatenate([np.full(len(c["w"]), i, np.int16) for i, c in chunks])
    # W+jets of the setup, as stored (raw Sherpa, weight_total_NOSYS)
    raw, w = _read(os.path.join(CONVERT, setup, "wjets"), _dummy(setup, "reco"), "reco", "reco")
    cat["wjets/w"], cat["wjets/obs"] = w, compute_obs([r for _, r in observable_pairs()], raw.x)
    cat["files"] = np.array([os.path.basename(f) for f in files])
    np.savez(os.path.join(CACHE, f"{setup}_mc.npz"), **cat)
    with open(os.path.join(CACHE, f"{setup}_extract_info.json"), "w") as fh:
        json.dump([r[1] for r in res], fh, indent=1)
    print(f"[{setup}] reco {len(cat['reco/w'])} (matched {int(((cat['reco/flags'] & FLAG_FID) > 0).sum())}), "
          f"matched truth {len(cat['matched/w'])}, misses {len(cat['miss/w'])}, wjets {len(cat['wjets/w'])}", flush=True)


def read_data_obs():
    """reco observables of the data (unit weights); kept in memory only"""
    from src.datasets.wwbb import WWbbData
    from src.utils.weights import event_weights
    import torch
    kw = dict(READER, unit_weight_dsid=0, holdout_data="none")
    raw = WWbbData.read(path_sim=_dummy("pythia", "reco"), path_data=DATA_DIR, event_selection_sim="reco",
                        event_selection_data="reco", weight_level="reco", **kw)
    d = raw.labels.numpy() == 1
    w = event_weights(raw)[d]
    assert np.allclose(w, 1.0), "data weights are not 1"
    return compute_obs([r for _, r in observable_pairs()], raw.x[torch.from_numpy(d)])


# ----------------------------------------------------------------------------------------------------------------
# binning, histograms and study inputs (pure numpy; tested in tests/test_binned_tight.py)
# ----------------------------------------------------------------------------------------------------------------
def flow_index(v, edges):
    """bin index with flow bins: 0 underflow, 1..K the bins of `edges` (last bin closed, as np.histogram),
    K + 1 overflow, K + 2 NaN"""
    v = np.asarray(v, dtype=np.float64)
    K = len(edges) - 1
    i = np.searchsorted(edges, v, side="right")          # 0 below, 1..K inside, K + 1 above
    i[v == edges[-1]] = K                                  # the last edge belongs to the last bin
    i[np.isnan(v)] = K + 2
    return i


def reco_edges(edges, log_bins, split=2):
    """every truth bin split in `split` equal parts (in log for log-binned observables)"""
    f = np.arange(split) / split
    if log_bins:
        le = np.log(edges)
        return np.exp(np.append((le[:-1, None] + f[None, :] * np.diff(le)[:, None]).ravel(), le[-1]))
    return np.append((edges[:-1, None] + f[None, :] * np.diff(edges)[:, None]).ravel(), edges[-1])


SPLITS = (2, 3, 4, 6, 8)


def choose_split(edges, log_bins, histos_of):
    """smallest reco split (2 by default) with more active reco bins than active truth bins in every setup / study
    (eta observables: b-tagging only within |eta| < 2.5 leaves reco bins empty)"""
    for split in SPLITS:
        r_edges = reco_edges(edges, log_bins, split)
        ok = True
        for h, y in histos_of(r_edges):
            for study in STUDIES:
                yc, vc, A, x0, _, _ = study_inputs(h, study, y, y)
                rows, cols, _, _ = active_bins(yc, vc, A, x0)
                ok &= rows.sum() >= cols.sum() + 2
        if ok:
            return split, r_edges
    raise RuntimeError("no reco binning with more reco than truth bins")


def hist2d(ir, it, w, n, m):
    return np.bincount(ir * m + it, weights=w, minlength=n * m).reshape(n, m)


def hist1d(i, w, n):
    return np.bincount(i, weights=w, minlength=n)


def mc_histograms(t_edges, r_edges, reco_obs, reco_flags, w_reco, matched_truth_obs, w_truth_matched,
                  miss_truth_obs, w_miss, wjets_obs=None, w_wjets=None):
    """histograms of one observable and setup. reco_* : every reco event of the S signal (matched + fakes),
    with the matched ones (flag FLAG_FID) in the order of matched_truth_obs / w_truth_matched."""
    n, m = len(r_edges) + 2, len(t_edges) + 2
    ir = flow_index(reco_obs, r_edges)
    matched = (reco_flags & FLAG_FID) > 0
    it_m = flow_index(matched_truth_obs, t_edges)
    it_x = flow_index(miss_truth_obs, t_edges)
    h = dict(
        M=hist2d(ir[matched], it_m, w_reco[matched], n, m),
        reco_matched=hist1d(ir[matched], w_reco[matched], n),
        reco_matched_var=hist1d(ir[matched], w_reco[matched] ** 2, n),
        fakes=hist1d(ir[~matched], w_reco[~matched], n),
        fakes_var=hist1d(ir[~matched], w_reco[~matched] ** 2, n),
        T_matched=hist1d(it_m, w_truth_matched, m),
        T_matched_var=hist1d(it_m, w_truth_matched ** 2, m),
        T_miss=hist1d(it_x, w_miss, m),
        T_miss_var=hist1d(it_x, w_miss ** 2, m),
    )
    h["T_fid"], h["T_fid_var"] = h["T_matched"] + h["T_miss"], h["T_matched_var"] + h["T_miss_var"]
    if wjets_obs is not None:
        iw = flow_index(wjets_obs, r_edges)
        h["bkg"], h["bkg_var"] = hist1d(iw, w_wjets, n), hist1d(iw, w_wjets ** 2, n)
    return h


def study_inputs(h, study, y=None, y_var=None):
    """(y_corrected, V_y, A, x0, x0_var, f) of a study; y = None: the S signal MC itself (closure: matched reco for
    s1/s2, matched + fakes for s3a/s3b, variances sum w^2)"""
    s3 = study.startswith("s3")
    subtract = study in ("s1", "s3a")
    T, T_var = (h["T_fid"], h["T_fid_var"]) if s3 else (h["T_matched"], h["T_matched_var"])
    with np.errstate(divide="ignore", invalid="ignore"):
        A = np.where(T[None, :] != 0, h["M"] / T[None, :], 0.0)
        tot = h["reco_matched"] + h["fakes"]
        f = np.where(tot != 0, h["fakes"] / tot, 0.0) if s3 else np.zeros(len(tot))
    if y is None:  # MC closure: the reco histogram of the signal MC, no background
        y, y_var = (tot, h["reco_matched_var"] + h["fakes_var"]) if s3 else (h["reco_matched"], h["reco_matched_var"])
        subtract = False
    y, y_var = np.asarray(y, float), np.asarray(y_var, float)
    if subtract:
        y, y_var = y - h["bkg"], y_var + h["bkg_var"]
    y, y_var = (1.0 - f) * y, (1.0 - f) ** 2 * y_var
    return y, y_var, A, T.astype(float), T_var.astype(float), f


def active_bins(y, y_var, A, x0):
    """reco rows and truth columns that enter the fit: columns with MC truth and a response, rows with MC response
    or data; rows with data variance 0 but MC response get variance 1 (one event); returns (rows, cols, V_y)"""
    cols = (x0 > 0) & (A.sum(0) > 0)
    rows = (np.abs(A[:, cols]).sum(1) > 0) | (y != 0)
    v = y_var.copy()
    fixed = rows & (v <= 0)
    v[fixed] = 1.0
    return rows, cols, v, int(fixed.sum())


def unfold(y, y_var, A, x0, K, closure=False):
    """IBU (1..10 iterations) and TUnfold (L-curve and tau = 0) on the active bins; results on the K reported bins
    (truth indices 1..K)."""
    from utunfold.em import ibu
    from utunfold.regularization import l_matrix
    from utunfold.tunfold import scan_lcurve, tunfold
    rows, cols, v, n_fixed = active_bins(y, y_var, A, x0)
    rep = np.arange(1, K + 1)
    act = cols[rep]                         # reported bins with MC truth (eta bins beyond the acceptance are empty)
    yy, AA, xx = y[rows], A[rows][:, cols], x0[cols]
    pos = np.cumsum(cols) - 1               # index of a full truth bin among the active columns
    r_idx = pos[rep[act]]
    n, m = AA.shape
    out = dict(n_reco=int(n), n_truth=int(m), n_var_fixed=n_fixed, n_reported_empty=int((~act).sum()))

    def vec(x):                             # reported bins (empty ones: 0)
        o = np.zeros(K)
        o[act] = x[r_idx]
        return o

    def mat(V):
        o = np.zeros((K, K))
        o[np.ix_(act, act)] = V[np.ix_(r_idx, r_idx)]
        return o

    ib = ibu(yy, AA, xx, IBU_ITS, y2=v[rows])
    out["ibu_niter_x"] = np.array([vec(r["x"]) for r in ib])
    out["ibu_niter_var"] = np.array([vec(np.diag(r["V"])) for r in ib])
    r4 = ib[IBU_ITS.index(IBU_DEFAULT)]
    out["ibu"] = dict(x=vec(r4["x"]), V=mat(r4["V"]), x_all=r4["x"])
    L = np.zeros((len(r_idx) - 2, m))
    L[:, r_idx] = l_matrix(len(r_idx), "curvature")  # curvature on the reported bins; flow / NaN bins unregularised
    Vyy = np.diag(v[rows])
    tu = lambda t: tunfold(yy, AA, t, L, xx, 1.0, Vyy=Vyy)  # noqa: E731
    t0 = tu(0.0)
    out["tunfold_tau0"] = dict(x=vec(t0["x"]), V=mat(t0["Vxx"]), x_all=t0["x"])
    if not closure:
        do = lambda t: (lambda r: (r["chi2A"], r["chi2L"]))(tu(t))  # noqa: E731
        # TUnfold's automatic tau range starts at log tau_max = (log chi2A(0) - log chi2L(0)) / 2; here the
        # unregularised solution oscillates (chi2L(0) ~ 1e10-1e12), so that range ends far below the corner and the
        # scan returns tau ~ 0. Scan instead [1e-4, 10] x the natural scale s = sqrt(tr(A^T Vyy^-1 A) / tr(L^T L))
        # (penalty and data term of equal size at tau = s); the automatic-range result is kept for the record.
        scale = float(np.sqrt(np.trace(AA.T @ (AA / v[rows][:, None])) / np.trace(L.T @ L)))
        lc = scan_lcurve(do, LCURVE_POINTS, tau_min=scale * 1e-4, tau_max=scale * 10.0)
        lc_auto = scan_lcurve(do, LCURVE_POINTS, ndf=n - m)
        out["tau_auto"], out["tau_scale"] = float(10 ** lc_auto["log_tau_best"]), scale
        tau = float(10 ** lc["log_tau_best"])
        rt = tu(tau)
        out["tunfold"] = dict(x=vec(rt["x"]), V=mat(rt["Vxx"]), x_all=rt["x"])
        out["tau"] = tau
        out["lcurve"] = dict(log_tau=lc["log_tau"], X=lc["X"], Y=lc["Y"], best=lc["best"])
        out["tunfold_chi2A"], out["tunfold_ndf_A"] = float(rt["chi2A"]), int(n - m)
        out["tunfold_ndf_eff"] = float(np.trace(rt["dxdy"] @ AA))
        # variant (not in the specification): bias f_b x0 at the data normalisation, f_b = sum y / sum A x0 (TUnfold's
        # bias scale). With f_b = 1 the penalty pulls towards the MC normalisation, ~1.65 x below the data in s1/s2
        # (fakes are not corrected there).
        fb = float(yy.sum() / (AA @ xx).sum())
        tf = lambda t: tunfold(yy, AA, t, L, xx, fb, Vyy=Vyy)  # noqa: E731
        lcf = scan_lcurve(lambda t: (lambda r: (r["chi2A"], r["chi2L"]))(tf(t)), LCURVE_POINTS,
                          tau_min=scale * 1e-4, tau_max=scale * 10.0)
        rf = tf(float(10 ** lcf["log_tau_best"]))
        out["tunfold_fbnorm"] = dict(x=vec(rf["x"]), V=mat(rf["Vxx"]), x_all=rf["x"])
        out["tau_fbnorm"], out["fb"], out["fbnorm_chi2A"] = float(10 ** lcf["log_tau_best"]), fb, float(rf["chi2A"])
    out["x0_all"], out["cols"] = xx, cols
    return out


# ----------------------------------------------------------------------------------------------------------------
# the unfolding of the data
# ----------------------------------------------------------------------------------------------------------------
def load_cache(setup):
    c = dict(np.load(os.path.join(CACHE, f"{setup}_mc.npz")))
    matched = (c["reco/flags"] & FLAG_FID) > 0
    # the matched reco rows and the matched truth rows: same files, same order (checked per file in extract_file)
    assert matched.sum() == len(c["matched/w"])
    assert np.array_equal(c["reco/ev"][matched], c["matched/ev"]) and np.array_equal(c["reco/file"][matched],
                                                                                    c["matched/file"])
    return c


def heldout_prior(c, j, edges, s3):
    """the AUSSIE prior: held-out events (eventNumber % 10 == 0) scaled by all / held-out events"""
    ev = np.concatenate([c["matched/ev"]] + [c["miss/ev"]] * s3)
    w = np.concatenate([c["matched/w"]] + [c["miss/w"]] * s3)
    v = np.concatenate([c["matched/obs"][:, j]] + [c["miss/obs"][:, j]] * s3)
    ho = ev % 10 == 0
    from src.utils.metrics import weighted_hist
    return weighted_hist(v[ho], w[ho] * len(ho) / ho.sum(), edges)  # var = sum of the scaled w^2


def bins_for(obs_name, aussie, pairs_index, caches):
    """truth bins: aussie_hists.npz; without it the rule of evaluate_tight.py on the held-out fiducial MC of both
    setups (observable_bins with 15 edges)"""
    key = f"{obs_name}/bins"
    if aussie is not None and key in aussie:
        return np.asarray(aussie[key], float), "aussie_hists.npz"
    from plot_repeat_summary import plot_bins
    t_obs = observable_pairs()[pairs_index][0]
    vals = []
    for c in caches.values():
        for part in ("matched", "miss"):
            vals.append(c[f"{part}/obs"][c[f"{part}/ev"] % 10 == 0, pairs_index])
    allv = np.concatenate(vals)
    return plot_bins(t_obs, allv, allv, 15), "recomputed (evaluate_tight rule, held-out MC of both setups)"


def run_unfold(aussie_path, out_dir):
    from src.utils.metrics import chi2_per_bin  # noqa: F401  (chi2 in compare_binned.py)
    os.makedirs(out_dir, exist_ok=True)
    aussie = dict(np.load(aussie_path)) if aussie_path and os.path.exists(aussie_path) else None
    print(f"AUSSIE file: {aussie_path} ({'found' if aussie is not None else 'MISSING: bins recomputed'})", flush=True)
    pairs = observable_pairs()
    caches = {s: load_cache(s) for s in SETUPS}
    print("reading the data (reco observables, unit weights; histograms only)", flush=True)
    data_obs = read_data_obs()
    export, summary = {}, dict(aussie_file=aussie_path, aussie_found=aussie is not None, n_data=len(data_obs),
                               lumi_fb=LUMI, ibu_default_iterations=IBU_DEFAULT, lcurve_points=LCURVE_POINTS,
                               setups={}, results={}, closure={}, prior_check={}, bins={})
    for s, c in caches.items():
        matched = (c["reco/flags"] & FLAG_FID) > 0
        summary["setups"][s] = dict(
            reco_events=int(len(c["reco/w"])), matched_events=int(matched.sum()), miss_events=int(len(c["miss/w"])),
            reco_yield=float(c["reco/w"].sum()), matched_reco_yield=float(c["reco/w"][matched].sum()),
            fake_yield=float(c["reco/w"][~matched].sum()), matched_truth_yield=float(c["matched/w"].sum()),
            miss_yield=float(c["miss/w"].sum()), wjets_yield=float(c["wjets/w"].sum()),
            wjets_events=int(len(c["wjets/w"])))
    for j, (t_obs, r_obs) in enumerate(pairs):
        name = t_obs.name
        edges, src = bins_for(name, aussie, j, caches)
        K = len(edges) - 1

        def histos_of(r_edges, j=j, edges=edges):
            y = hist1d(flow_index(data_obs[:, j], r_edges), np.ones(len(data_obs)), len(r_edges) + 2)
            return [(mc_histograms(edges, r_edges, c["reco/obs"][:, j], c["reco/flags"], c["reco/w"],
                                   c["matched/obs"][:, j], c["matched/w"], c["miss/obs"][:, j], c["miss/w"],
                                   c["wjets/obs"][:, j], c["wjets/w"]), y) for c in caches.values()]
        split, r_edges = choose_split(edges, t_obs.log_bins, histos_of)
        export[f"{name}/bins"] = edges
        summary["bins"][name] = dict(source=src, n_truth_reported=K, n_reco_inside=len(r_edges) - 1, reco_split=split)
        export[f"{name}/reco_bins"] = r_edges
        y_data = hist1d(flow_index(data_obs[:, j], r_edges), np.ones(len(data_obs)), len(r_edges) + 2)
        for s, c in caches.items():
            h = mc_histograms(edges, r_edges, c["reco/obs"][:, j], c["reco/flags"], c["reco/w"],
                              c["matched/obs"][:, j], c["matched/w"], c["miss/obs"][:, j], c["miss/w"],
                              c["wjets/obs"][:, j], c["wjets/w"])
            for study in STUDIES:
                key = f"{name}/{s}/{study}"
                y, y_var, A, x0, x0_var, f = study_inputs(h, study, y_data, y_data)
                res = unfold(y, y_var, A, x0, K)
                rep = slice(1, K + 1)
                for meth in ("ibu", "tunfold", "tunfold_tau0", "tunfold_fbnorm"):
                    export[f"{key}/{meth}/x"], export[f"{key}/{meth}/V"] = res[meth]["x"], res[meth]["V"]
                export[f"{key}/tunfold_tau"] = np.array(res["tau"])
                export[f"{key}/tunfold_fbnorm_tau"], export[f"{key}/tunfold_fbnorm_fb"] = (np.array(res["tau_fbnorm"]),
                                                                                         np.array(res["fb"]))
                export[f"{key}/ibu_niter"] = res["ibu_niter_x"]
                export[f"{key}/ibu_niter_var"] = res["ibu_niter_var"]
                export[f"{key}/prior"], export[f"{key}/prior_var"] = x0[rep], x0_var[rep]
                export[f"{key}/lcurve_log_tau"], export[f"{key}/lcurve_X"], export[f"{key}/lcurve_Y"] = (
                    res["lcurve"]["log_tau"], res["lcurve"]["X"], res["lcurve"]["Y"])
                it = res["ibu_niter_x"]
                err4 = np.sqrt(res["ibu_niter_var"][IBU_ITS.index(IBU_DEFAULT)])
                ok = err4 > 0
                dpull = lambda n1, n2: float(np.max(np.abs(it[n2 - 1] - it[n1 - 1])[ok] / err4[ok]))  # noqa: E731
                summary["results"][key] = dict(
                    data_reco_total=float(y_data.sum()), corrected_reco_total=float(y.sum()),
                    bkg_total=float(h["bkg"].sum()) if study in ("s1", "s3a") else 0.0,
                    fake_fraction_total=float((h["fakes"].sum()) / (h["reco_matched"] + h["fakes"]).sum()),
                    efficiency_total=float(A.sum(0) @ x0 / x0.sum()),
                    prior_reported=float(x0[rep].sum()), prior_all=float(x0.sum()),
                    ibu_reported=float(res["ibu"]["x"].sum()), ibu_all=float(res["ibu"]["x_all"].sum()),
                    tunfold_reported=float(res["tunfold"]["x"].sum()), tunfold_all=float(res["tunfold"]["x_all"].sum()),
                    tunfold_tau0_reported=float(res["tunfold_tau0"]["x"].sum()),
                    tunfold_fbnorm_reported=float(res["tunfold_fbnorm"]["x"].sum()),
                    tunfold_fbnorm_all=float(res["tunfold_fbnorm"]["x_all"].sum()), tau_fbnorm=res["tau_fbnorm"],
                    fb=res["fb"], fbnorm_chi2A=res["fbnorm_chi2A"],
                    tunfold_min_reported=float(res["tunfold"]["x"].min()),
                    ibu_err_reported=float(np.sqrt(res["ibu"]["V"].sum())),
                    tunfold_err_reported=float(np.sqrt(res["tunfold"]["V"].sum())),
                    tau=res["tau"], tau_auto_range=res["tau_auto"], tau_scale=res["tau_scale"],
                    tunfold_chi2A=res["tunfold_chi2A"], tunfold_ndf_A=res["tunfold_ndf_A"],
                    tunfold_ndf_eff=res["tunfold_ndf_eff"], n_reco=res["n_reco"], n_truth=res["n_truth"],
                    n_var_fixed=res["n_var_fixed"],
                    ibu_conv_4to5_max_pull=dpull(4, 5),
                    ibu_conv_3to4_max_pull=dpull(3, 4),
                    ibu_conv_9to10_max_pull=dpull(9, 10),
                    ibu_conv_4to10_max_pull=dpull(4, 10),
                    ibu_conv_4to5_max_rel=float(np.max(np.abs(it[4][ok] / it[3][ok] - 1))),
                    n_reported_empty=res["n_reported_empty"])
                # cross-check: binned prior (all MC) vs the AUSSIE prior (10 % held-out, scaled)
                pc = dict(binned=float(x0[rep].sum()))
                yh, vh = heldout_prior(c, j, edges, study.startswith("s3"))
                pc["heldout_own"] = float(yh.sum())
                ak = f"{key}/prior"
                if aussie is not None and ak in aussie:
                    pa_, pv_ = aussie[ak], aussie[f"{key}/prior_var"]
                    pc["aussie"] = float(pa_.sum())
                    pc["aussie_over_binned"] = float(pa_.sum() / x0[rep].sum())
                    pc["chi2_aussie_vs_binned"] = chi2_per_bin(pa_, pv_, x0[rep], x0_var[rep])
                    pc["aussie_vs_own_heldout_maxdiff"] = float(np.max(np.abs(pa_ - yh)))
                pc["chi2_heldout_vs_binned"] = chi2_per_bin(yh, vh, x0[rep], x0_var[rep])
                summary["prior_check"][key] = pc
            # MC closure: the S signal MC reco histogram unfolded with its own response
            for study in ("s1", "s3a"):
                y, y_var, A, x0, _, _ = study_inputs(h, study)
                res = unfold(y, y_var, A, x0, K, closure=True)
                cols = res["cols"]
                d = {meth: float(np.max(np.abs(res[meth]["x_all"] / res["x0_all"] - 1)))
                     for meth in ("ibu", "tunfold_tau0")}
                summary["closure"][f"{name}/{s}/{'s1s2' if study == 's1' else 's3a3b'}"] = dict(
                    max_rel_dev_ibu4=d["ibu"], max_rel_dev_tunfold_tau0=d["tunfold_tau0"], n_truth=int(cols.sum()))
        r = {k: v for k, v in summary["results"].items() if k.startswith(name + "/")}
        print(f"{name}: " + ", ".join(f"{k.split('/', 1)[1]} ibu {v['ibu_reported']:.0f} tun {v['tunfold_reported']:.0f}"
                                      f" (tau {v['tau']:.2g})" for k, v in r.items()), flush=True)
    np.savez(os.path.join(out_dir, "binned_hists.npz"), **export)
    with open(os.path.join(out_dir, "binned_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    print(f"wrote {out_dir}/binned_hists.npz, binned_summary.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("extract", "unfold"))
    ap.add_argument("--setup", choices=SETUPS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--aussie", default=os.path.join(REPO, "tight_region/study/results_prelim/aussie_hists.npz"))
    ap.add_argument("--out", default=RESULTS)
    a = ap.parse_args()
    if a.stage == "extract":
        extract(a.setup, a.workers)
    else:
        run_unfold(a.aussie, a.out)


if __name__ == "__main__":
    main()
