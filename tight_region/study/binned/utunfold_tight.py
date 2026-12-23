"""Unbinned utunfold (utunfold-tau at tau = 0, i.e. the unregularised maximum-likelihood fit) of the 2023
tight-region data, as a further comparison to AUSSIE, IBU and TUnfold (tight_region/study/README.md).

Method (/scratch/mjosef/Unfolding/utunfold_dev, README and utunfold/pipeline.py): a classifier q_k(r) =
P_MC(truth bin k | reco features r, selected) is trained on the simulation; the extended Poisson likelihood of the data
events, with the MC sums n_k = sum_MC w q_k (on held-out MC: sample splitting) as expected reconstructed counts, is
maximised in beta = x / x0 (likelihood.fit_penalized_poisson via pipeline.fit_weighted; tau = 0). The result does not
depend on the classifier's calibration (the same q is used on data and MC); the classifier only sets the precision.

Here, per setup:
  classifier: ONE multi-head MLP for the 13 observables (one softmax head per truth observable; each head is a
      utunfold classifier for its observable), inputs = the 13 reco observables (log for the log-binned ones, NaN -> 0
      with an indicator). Truth bins = the bins of aussie_hists.npz plus underflow, overflow and NaN (flow_index of
      binned_tight.py), as for IBU / TUnfold. Training weights: reco weights with negative ones set to 0 (the cross
      entropy with negative weights is unbounded below, the AUSSIE failure; any q is valid for the fit).
  variant "m" (studies s1, s2): selected MC = matched events only, classes = truth bins (no fake class);
      x0 = matched truth (truth weights).
  variant "f" (studies s3a, s3b): selected MC = matched + fakes, classes = truth bins + 1 fake class; x0 = fiducial
      truth (matched + misses, truth weights). Fakes: the fake class with its MC expectation nB at the data
      normalisation (utunfold's "data_count" normalisation: the selected MC is scaled to the data yield); efficiency:
      n_k includes only the selected events while x0 has the misses (n_k = eps_k x0_k).
  Reco weights for the selected MC (n_k, nB), truth weights for x0 (the MC carries two weights; utunfold's mcstat
      assumes one, so the inputs are built here, with the same definitions as mcstat.inputs_from_sums).
  MC split (seeded, per event): train 25 %, validation 5 %, sample 2 (the sums) 70 %; f2 = reco-weighted s2 fraction.
  W+jets (studies s1, s3a): the W+jets events of the setup enter the data with negative weights (data term
      sum_i w_i ln(...), variance weights w_i^2), the unbinned form of y - b with V_y = y + sum w_b^2.
Uncertainty: data statistics (sandwich covariance of fit_weighted). MC statistics of n, nB, x0 and the classifier
training are not included (as for IBU / TUnfold here).
Check: self-closure, the sample-2 MC unfolded as data, gives beta = 1 (exact identity of the inputs).
Bins the data cannot determine (singular information or expected sigma(beta) > 100 %) are held at the MC prediction
(fit_tau0, undetermined_bins), logged as 'fixed'.

  python utunfold_tight.py --setup pythia --device cuda:1     # trains, fits, writes results/utunfold_<setup>.npz
  python utunfold_tight.py --merge                             # results/utunfold_hists.npz + utunfold_summary.json
Keys: "<obs>/<setup>/<study>/utunfold/{x,V}" (reported bins), like binned_hists.npz.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from binned_tight import FLAG_FID, flow_index, load_cache, observable_pairs, read_data_obs  # noqa: E402

UTUNFOLD = "/scratch/mjosef/Unfolding/utunfold_dev"
sys.path.insert(0, UTUNFOLD)
RESULTS = os.path.join(HERE, "results")
SPLIT = (0.25, 0.05, 0.70)  # train, validation, sample 2
STUDIES = {"s1": ("m", True), "s2": ("m", False), "s3a": ("f", True), "s3b": ("f", False)}  # variant, subtract W+jets


# ------------------------------------------------------------------------------------------------ features
def features(obs, log_cols):
    """(N, 13 + n_nan) float32: log for log-binned observables, NaN -> 0 plus an indicator column where NaN occurs"""
    X = np.array(obs, dtype=np.float64)
    for j in log_cols:
        X[:, j] = np.log(np.clip(X[:, j], 1e-3, None))
    nan = np.isnan(X)
    X[nan] = 0.0
    ind = nan[:, nan.any(0)].astype(np.float64)
    return np.hstack([X, ind]).astype(np.float32), np.flatnonzero(nan.any(0))


def features_fixed(obs, log_cols, nan_cols):
    """features() with a given set of indicator columns (the training set's), for MC sample 2, data and W+jets"""
    X = np.array(obs, dtype=np.float64)
    for j in log_cols:
        X[:, j] = np.log(np.clip(X[:, j], 1e-3, None))
    nan = np.isnan(X)
    X[nan] = 0.0
    return np.hstack([X, nan[:, nan_cols].astype(np.float64)]).astype(np.float32)


# ------------------------------------------------------------------------------------------------ classifier
def make_net(n_in, n_out, width=256, depth=4):
    import torch.nn as nn
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def train_multihead(X, Y, w, sizes, tr, va, device, log, epochs=200, patience=10, lr=1e-3, batch=8192, seed=1):
    """multi-head MLP: one softmax head per observable (sizes = classes per head); loss = sum of the heads' weighted
    cross entropies (weights normalised to mean 1); early stopping on the validation loss. Returns (net, std, hist)."""
    import torch
    import torch.nn.functional as F
    from utunfold import nn as unn
    torch.manual_seed(seed)
    std = unn.Standardizer().fit(X[tr], w[tr])
    off = np.concatenate([[0], np.cumsum(sizes)])
    net = make_net(X.shape[1], int(off[-1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    to = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    Xt, Yt, wt = to(std(X[tr])), to(Y[tr], torch.long), to(w[tr] / w[tr].mean())
    Xv, Yv, wv = to(std(X[va])), to(Y[va], torch.long), to(w[va] / w[va].mean())

    def loss_of(z, y, ww):
        return sum((F.cross_entropy(z[:, off[h]:off[h + 1]], y[:, h], reduction="none") * ww).sum() / ww.sum()
                   for h in range(len(sizes)))
    best, best_state, bad, hist, t0 = np.inf, None, 0, [], time.time()
    g = torch.Generator(device=device).manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=device, generator=g)
        for s in range(0, len(Xt), batch):
            i = perm[s:s + batch]
            loss = loss_of(net(Xt[i]), Yt[i], wt[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(sum(loss_of(net(Xv[s:s + 65536]), Yv[s:s + 65536], wv[s:s + 65536]) * wv[s:s + 65536].sum()
                           for s in range(0, len(Xv), 65536)) / wv.sum())
        sched.step(vl)
        hist.append(vl)
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        log(f"    epoch {ep:3d}  val loss (sum of {len(sizes)} heads) {vl:.5f}  best {best:.5f}  "
            f"lr {opt.param_groups[0]['lr']:.1e}  ({time.time() - t0:.0f} s)")
        if bad >= patience:
            break
    net.load_state_dict(best_state)
    return net, std, dict(val_loss=hist, best=best, epochs=len(hist), seconds=time.time() - t0)


def head_probs(net, std, X, sizes, device):
    """list of (N, C_h) float64 probabilities per head"""
    import torch
    off = np.concatenate([[0], np.cumsum(sizes)])
    out = [[] for _ in sizes]
    net.eval()
    with torch.no_grad():
        for s in range(0, len(X), 262144):
            z = net(torch.as_tensor(std(X[s:s + 262144]), device=device))
            for h in range(len(sizes)):
                out[h].append(torch.softmax(z[:, off[h]:off[h + 1]].double(), 1).cpu().numpy())
    return [np.concatenate(o) for o in out]


# ------------------------------------------------------------------------------------------------ fit inputs
def fit_inputs(q_s2, w_s2, sel_w_total, f2, x_truth, m, has_fake, q_data, wd):
    """utunfold inputs (pipeline.CacheInputs.from_sums, 'data_count' normalisation) with reco weights for the selected
    MC and truth weights for x0: n = s N / f2, nB = s N_fake / f2, x0 = s X with s = sum(wd) / (selected MC, reco w)."""
    s = wd.sum() / sel_w_total
    N = w_s2 @ q_s2
    n = s * N[:m] / f2
    nB = float(s * N[m:].sum() / f2) if has_fake else 0.0
    c = q_data[:, m:].sum(1) if has_fake else np.zeros(len(q_data))
    return dict(Q=q_data[:, :m], c=c, n=n, nB=nB, x0=s * x_truth)


SIGMA_BETA_MAX = 1.0  # bins with an expected relative data uncertainty above 100 % are held at the MC prediction


def _info(Q, c, wd):
    """Fisher information of beta at beta = 1, I = sum_i |w_i| q_i q_i^T / lambda_i^2 (|w|: a diagnostic, the negative
    W+jets weights must not make it indefinite)"""
    lam = Q.sum(1) + c
    ok = (wd != 0) & (lam > 0)
    q = Q[ok]
    return (q * (np.abs(wd[ok]) / lam[ok] ** 2)[:, None]).T @ q


def undetermined_bins(Q, c, wd, act, sigma_max=SIGMA_BETA_MAX):
    """indices (among all bins) the data cannot determine: zero information, a (near-)singular information matrix
    (bin with the largest component of the smallest eigenvector) or an expected sigma(beta) > SIGMA_BETA_MAX;
    one bin at a time, the information is recomputed after each"""
    act = act.copy()
    fixed = []
    while act.sum() > 1:
        idx = np.flatnonzero(act)
        cc = c + Q[:, ~act].sum(1)
        I = _info(Q[:, idx], cc, wd)
        d = np.diag(I)
        if np.any(d <= 0):
            k = idx[int(np.argmin(d))]
        else:
            C = I / np.sqrt(np.outer(d, d))
            ev, evec = np.linalg.eigh(C)
            if ev[0] < 1e-12 * ev[-1]:
                k = idx[int(np.argmax(np.abs(evec[:, 0])))]
            else:
                sig = np.sqrt(np.diag(np.linalg.inv(C)) / d)
                if sig.max() <= sigma_max:
                    break
                k = idx[int(np.argmax(sig))]
        act[k] = False
        fixed.append(int(k))
    return fixed


def fit_tau0(inp, wd):
    """utunfold-tau at tau = 0. Truth bins without MC truth or expected counts, and bins the data cannot determine
    (undetermined_bins: e.g. b-jet eta beyond the b-tagging acceptance), are held at the MC prediction (beta = 1): their
    q x 1 joins the offset c and their n the fixed nB (as IBU, which keeps the prior where the data carry no
    information). Fixed bins: x = x0 with variance 0. Returns dict(x, V, beta, niter, fixed, n_empty)."""
    from numpy.linalg import LinAlgError
    from utunfold.pipeline import fit_weighted
    Q, n, x0 = inp["Q"], inp["n"], inp["x0"]
    act0 = (x0 > 0) & (n > 0)
    n_empty = int((~act0).sum())
    # fallback: if the fit (or its covariance at the fitted beta) fails, stricter thresholds, logged as sigma_max
    for sigma_max in (SIGMA_BETA_MAX, 0.5, 0.3, 0.2):
        act = act0.copy()
        fixed = undetermined_bins(Q, inp["c"], wd, act, sigma_max)
        act[fixed] = False
        F = ~act
        sub = dict(Q=Q[:, act], c=inp["c"] + Q[:, F].sum(1), n=n[act], nB=inp["nB"] + float(n[F].sum()), x0=x0[act])
        try:
            r = fit_weighted(sub, 0.0, np.eye(int(act.sum())), wd)
            break
        except (LinAlgError, ValueError, RuntimeError):
            if sigma_max == 0.2:
                raise
    x, V, beta = x0.astype(float).copy(), np.zeros((len(x0), len(x0))), np.ones(len(x0))
    x[act], beta[act] = r["x"], r["beta"]
    V[np.ix_(act, act)] = r["V"]
    return dict(x=x, V=V, beta=beta, niter=int(r["niter"]), fixed=sorted(fixed), n_empty=n_empty, sigma_max=sigma_max)


# ------------------------------------------------------------------------------------------------ one setup
def run_setup(setup, device, log):
    bh = np.load(os.path.join(RESULTS, "binned_hists.npz"))
    pairs = observable_pairs()
    names = [t.name for t, _ in pairs]
    log_cols = [j for j, (t, _) in enumerate(pairs) if t.log_bins]
    c = load_cache(setup)
    matched = (c["reco/flags"] & FLAG_FID) > 0
    w_reco = c["reco/w"]
    edges = [np.asarray(bh[f"{n}/bins"], float) for n in names]
    m_h = [len(e) - 1 + 3 for e in edges]                               # under, K bins, over, NaN
    # truth class of every reco event per observable (matched: flow_index of its truth value; fakes: -1)
    tcls = np.full((len(w_reco), len(names)), -1, np.int64)
    tcls[matched] = np.stack([flow_index(c["matched/obs"][:, j], edges[j]) for j in range(len(names))], 1)
    split = np.searchsorted(np.cumsum(SPLIT), np.random.default_rng(20261221).random(len(w_reco)), side="right")
    X, nan_cols = features(c["reco/obs"], log_cols)
    log(f"[{setup}] reco events {len(w_reco)} (matched {matched.sum()}), features {X.shape[1]}, split "
        f"{np.bincount(split).tolist()}")
    log(f"[{setup}] reading the data (reco observables, unit weights; in memory only)")
    data_obs = read_data_obs()
    Xd = features_fixed(data_obs, log_cols, nan_cols)
    Xw = features_fixed(c["wjets/obs"], log_cols, nan_cols)
    ww = c["wjets/w"]
    out, info = {}, dict(setup=setup, n_data=len(Xd), wjets_sum=float(ww.sum()), split=SPLIT, variants={})
    for variant in ("m", "f"):
        sel = matched if variant == "m" else np.ones(len(w_reco), bool)
        has_fake = variant == "f"
        sizes = [mh + has_fake for mh in m_h]
        Y = np.where(tcls >= 0, tcls, np.array(m_h)[None, :])            # fakes -> class m_h (variant f only)
        tr, va, s2 = (np.flatnonzero(sel & (split == i)) for i in range(3))
        wtrain = np.clip(w_reco, 0.0, None)
        log(f"[{setup}/{variant}] training on {len(tr)} events (validation {len(va)}), heads {sizes}")
        net, std, h = train_multihead(X, Y, wtrain, sizes, tr, va, device, log)
        log(f"[{setup}/{variant}] {h['epochs']} epochs, {h['seconds']:.0f} s, best val loss {h['best']:.5f}")
        q_s2, q_d, q_w = (head_probs(net, std, A, sizes, device) for A in (X[s2], Xd, Xw))
        sel_w = w_reco[sel].sum()
        f2 = w_reco[s2].sum() / sel_w
        vinfo = dict(epochs=h["epochs"], best_val_loss=h["best"], seconds=h["seconds"], f2=f2, n_train=len(tr),
                     n_s2=len(s2), obs={})
        for j, name in enumerate(names):
            m, K = m_h[j], len(edges[j]) - 1
            # truth histogram (truth weights): matched (+ misses for variant f), all MC events
            xt = np.bincount(flow_index(c["matched/obs"][:, j], edges[j]), c["matched/w"], m)
            if has_fake:
                xt = xt + np.bincount(flow_index(c["miss/obs"][:, j], edges[j]), c["miss/w"], m)
            # self-closure: sample 2 of the MC as data (reco weights) -> beta = 1
            inp = fit_inputs(q_s2[j], w_reco[s2], sel_w, f2, xt, m, has_fake, q_s2[j], w_reco[s2])
            sc = fit_tau0(inp, w_reco[s2])
            vinfo["obs"][name] = dict(self_closure_max_abs_beta_minus_1=float(np.max(np.abs(sc["beta"] - 1))))
            for study, (var, subtract) in STUDIES.items():
                if var != variant:
                    continue
                qd = np.vstack([q_d[j], q_w[j]]) if subtract else q_d[j]
                wd = np.concatenate([np.ones(len(Xd)), -ww]) if subtract else np.ones(len(Xd))
                inp = fit_inputs(q_s2[j], w_reco[s2], sel_w, f2, xt, m, has_fake, qd, wd)
                r = fit_tau0(inp, wd)
                rep = slice(1, K + 1)
                key = f"{name}/{setup}/{study}"
                out[f"{key}/utunfold/x"], out[f"{key}/utunfold/V"] = r["x"][rep], r["V"][rep, rep]
                out[f"{key}/utunfold/prior"] = inp["x0"][rep]
                out[f"{key}/utunfold/x_all"], out[f"{key}/utunfold/x0_all"] = r["x"], inp["x0"]
                out[f"{key}/utunfold/fixed"] = np.array(r["fixed"], int)
                vinfo["obs"][name][study] = dict(total_all=float(r["x"].sum()), total_reported=float(r["x"][rep].sum()),
                                                 prior_all=float(inp["x0"].sum()), niter=r["niter"],
                                                 fixed_bins=r["fixed"], n_empty=r["n_empty"],
                                                 sigma_beta_max_used=r["sigma_max"], nB=inp["nB"], data_sum=float(wd.sum()),
                                                 min_reported=float(r["x"][rep].min()),
                                                 err_total_reported=float(np.sqrt(r["V"][rep, rep].sum())))
            log(f"  {name}: self-closure max|beta-1| {vinfo['obs'][name]['self_closure_max_abs_beta_minus_1']:.1e}; "
                + ", ".join(f"{s} {vinfo['obs'][name][s]['total_all']:.0f} (fixed {vinfo['obs'][name][s]['fixed_bins']})"
                            for s in STUDIES if s in vinfo['obs'][name]))
        info["variants"][variant] = vinfo
    np.savez(os.path.join(RESULTS, f"utunfold_{setup}.npz"), **out)
    with open(os.path.join(RESULTS, f"utunfold_{setup}.json"), "w") as fh:
        json.dump(info, fh, indent=1, default=float)
    log(f"[{setup}] wrote results/utunfold_{setup}.npz, .json")


def merge():
    out, info = {}, {}
    for s in ("pythia", "herwig"):
        out.update(dict(np.load(os.path.join(RESULTS, f"utunfold_{s}.npz"))))
        with open(os.path.join(RESULTS, f"utunfold_{s}.json")) as fh:
            info[s] = json.load(fh)
    np.savez(os.path.join(RESULTS, "utunfold_hists.npz"), **out)
    with open(os.path.join(RESULTS, "utunfold_summary.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print("wrote results/utunfold_hists.npz, utunfold_summary.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", choices=("pythia", "herwig"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge()
    import torch
    run_setup(a.setup, torch.device(a.device), lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
