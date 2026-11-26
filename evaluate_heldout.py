"""
Evaluate trained wwbb classifiers on a COMMON held-out event set
(eventNumber % holdout_mod == 0, see WWbbData.read(holdout=...)), so
runs with different num_sim/num_data, max_jets or architecture are
compared on identical events with identical weights.

Per run, reports on the held-out set:
  - weighted BCE loss (same definition as Classifier.batch_loss, bce)
  - weighted AUC
  - chi2/N per observable (reco level, and truth level with the
    classifier weights pulled back to sim truth) on ABSOLUTE yields
    (src.utils.metrics.chi2_per_bin), with a PAIRED Poisson bootstrap
    error: every run is evaluated on the same bootstrap replicas, so the
    spread of chi2(run A) - chi2(run B) is also available
    (bootstrap.npz).

Runs sharing a `group` (run directory name with a trailing `_rep<k>`
removed) are also summarized as mean +- std over repeats, plus a deep
ENSEMBLE whose log R is the average over the group's members.

Training must have used `+dataset.reader.holdout=exclude` (checked).

Usage:
    python evaluate_heldout.py runs/scan_salt_*/*/ --out heldout_scan
"""

import argparse
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score

from src.datasets.wwbb import WWbbData, WWbbProcess, flatten_logweights
from src.utils.weights import event_weights as _event_weights, mean_logweight
from src.datasets.wwbb_multi import WWbbMultiData, tokens_to_features
from src.utils.metrics import chi2_per_bin, observable_bins
from src.utils.utils import load_model

MAX_JETS_EVAL = 10


# ----------------------------------------------------------------------------
# chi2 with fixed bins, precomputed once so bootstrap replicas only need bincounts.
# Bins and chi2 are the repository-wide definition (src.utils.metrics.observable_bins /
# chi2_per_bin): absolute yields, chi2/N = mean squared pull over the filled data bins.
# ----------------------------------------------------------------------------

class BinnedObservable:

    def __init__(self, obs, exp_vals, sim_vals, num_bins):
        self.name = obs.name
        self.bins = observable_bins(exp_vals, sim_vals, num_bins, obs.qlims, obs.xlims, obs.log_bins,
                                    obs.discrete)
        self.num_bins = len(self.bins)
        self.idx_exp = self._digitize(exp_vals, np.isfinite(exp_vals), self.bins)
        self.idx_sim = self._digitize(sim_vals, np.isfinite(sim_vals), self.bins)

    @staticmethod
    def _digitize(v, ok, bins):
        # np.histogram convention: last bin is closed on the right
        idx = np.searchsorted(bins, v, side="right") - 1
        idx[v == bins[-1]] = len(bins) - 2
        idx[~ok | (idx < 0) | (idx > len(bins) - 2)] = -1
        return idx

    def _hist(self, idx, w):
        sel = idx >= 0
        n = self.num_bins - 1
        return (np.bincount(idx[sel], w[sel], minlength=n),
                np.bincount(idx[sel], w[sel] ** 2, minlength=n))

    def hist_sim(self, w_curve):
        """weighted sim histogram (sum w, sum w^2) for per-event weights"""
        return self._hist(self.idx_sim, w_curve)

    def chi2(self, w_exp, w_curve):
        """chi2/N of one prediction (per-event weights) vs the data, absolute yields, stat. errors"""
        y_c, s_c = self._hist(self.idx_sim, w_curve)
        return self.chi2_hist(w_exp, y_c, s_c)

    def chi2_hist(self, w_exp, y_c, var_c):
        """chi2/N of a predicted histogram y_c with variance var_c (e.g. stat. + spread over repeats)
        vs the data (chi2_per_bin)"""
        return chi2_per_bin(y_c, var_c, *self._hist(self.idx_exp, w_exp))


def jet_pt_entries(tokens):
    """(pT per jet, event index per jet) for all real jets of raw tokens
    [E, px, py, pz, flags] (GeV); padded jet slots have E == 0."""
    jets = tokens[:, 2:]
    mask = ((jets[..., 0] > 0) & (jets[..., 6] > 0)).numpy()  # jet tokens only (not tracks)
    pt = torch.sqrt(jets[..., 1] ** 2 + jets[..., 2] ** 2).numpy()
    return pt[mask], np.nonzero(mask)[0]


class InclusiveBinned(BinnedObservable):
    """
    Multi-entry observable: every jet of an event is one histogram entry,
    carrying its event's weight (e.g. inclusive jet pT). Per-event weights
    (and bootstrap multipliers) are expanded to the entries, so the jets of
    one event fluctuate together. Log-spaced bins over the 0.1-99.9%
    quantile range (steeply falling spectrum); same chi2 definition as
    BinnedObservable otherwise.
    """

    def __init__(self, name, vals_exp, ev_exp, vals_sim, ev_sim, num_bins, qlims=(1e-3, 1 - 1e-3)):
        self.name = name
        self.num_bins = num_bins
        self.bins = observable_bins(vals_exp, vals_sim, num_bins, qlims, log_bins=True)
        self.idx_exp = self._digitize(vals_exp, np.isfinite(vals_exp), self.bins)
        self.idx_sim = self._digitize(vals_sim, np.isfinite(vals_sim), self.bins)
        self.ev_exp, self.ev_sim = ev_exp, ev_sim

    def hist_sim(self, w_curve):
        return self._hist(self.idx_sim, w_curve[self.ev_sim])

    # per-event weights in, expanded to the entries here
    def chi2(self, w_exp, w_curve):
        return self.chi2_hist(w_exp, *self.hist_sim(w_curve))

    def chi2_hist(self, w_exp, y_c, var_c):
        return super().chi2_hist(w_exp[self.ev_exp], y_c, var_c)


def inclusive_jet_pt(raw, sim, dat, level, num_bins):
    tokens = raw.x if level == "reco" else raw.z
    sim_t, dat_t = torch.as_tensor(np.flatnonzero(sim)), torch.as_tensor(np.flatnonzero(dat))
    v_e, e_e = jet_pt_entries(tokens[dat_t])
    v_s, e_s = jet_pt_entries(tokens[sim_t])
    return InclusiveBinned("inclusive_jet_pt" + ("_truth" if level == "truth" else ""),
                           v_e, e_e, v_s, e_s, num_bins)


# ----------------------------------------------------------------------------
# data / model evaluation
# ----------------------------------------------------------------------------

def load_heldout(reader_cfg, jet_order="pt", reco_btag=None, truth_flavour=False, tracks=0, tracks_dr_jet=0.0,
                 tracks_pt_min=0.0, tracks_dz0sintheta_max=0.0):
    """Held-out events with MAX_JETS_EVAL jet tokens in the given jet order,
    with the plain MC weights (no flattening; runs trained with a flattened
    prior get their factor back via run_flatten_logweights)."""
    kw = OmegaConf.to_container(reader_cfg, resolve=True)
    kw.pop("_target_")
    kw.pop("flatten_table", None)
    kw.pop("max_jets_truth", None)
    kw.update(max_jets=MAX_JETS_EVAL, holdout="only", num_sim=None, num_data=None, num=None,
              jet_order=jet_order, reco_btag=reco_btag, truth_flavour=truth_flavour, tracks=tracks,
              tracks_dr_jet=tracks_dr_jet, tracks_pt_min=tracks_pt_min, tracks_dz0sintheta_max=tracks_dz0sintheta_max)
    return WWbbData.read(**kw)


class HeldoutCache:
    """Loads the held-out set once per input configuration (jet ordering,
    reco b-tagging inputs, truth flavour); all configurations contain the
    same events in the same order (checked on the muon four-vectors)."""

    def __init__(self, reader_cfg):
        self.reader_cfg, self.raws = reader_cfg, {}

    def __call__(self, jet_order="pt", reco_btag=None, truth_flavour=False, tracks=0, tracks_dr_jet=0.0,
                 tracks_pt_min=0.0, tracks_dz0sintheta_max=0.0):
        key = (jet_order, reco_btag, truth_flavour if truth_flavour == "b" else bool(truth_flavour), int(tracks), float(tracks_dr_jet),
               float(tracks_pt_min), float(tracks_dz0sintheta_max))
        if key not in self.raws:
            print(f"Loading held-out set (max_jets={MAX_JETS_EVAL}, jet_order={jet_order}, "
                  f"reco_btag={reco_btag}, truth_flavour={truth_flavour}, tracks={tracks}, tracks_dr_jet={tracks_dr_jet}, "
                  f"tracks_pt_min={tracks_pt_min}, tracks_dz0sintheta_max={tracks_dz0sintheta_max})")
            raw = load_heldout(self.reader_cfg, *key)
            for other in self.raws.values():
                assert len(other) == len(raw) and torch.equal(other.labels, raw.labels) and \
                    torch.allclose(other.x[:, 0, :4], raw.x[:, 0, :4]), "held-out sets differ between configurations"
            self.raws[key] = raw
        return self.raws[key]


def event_weights(raw):
    """per-event MC weights w (signed if the reader kept the sign): src.utils.weights.event_weights"""
    return _event_weights(raw)


def run_inputs(cfg):
    """held-out input configuration a run was trained with (HeldoutCache kwargs)"""
    r = cfg.dataset.reader
    return dict(jet_order=r.get("jet_order", "pt"), reco_btag=r.get("reco_btag", None),
                truth_flavour=r.get("truth_flavour", False), tracks=r.get("tracks", 0),
                tracks_dr_jet=r.get("tracks_dr_jet", 0.0), tracks_pt_min=r.get("tracks_pt_min", 0.0),
                tracks_dz0sintheta_max=r.get("tracks_dz0sintheta_max", 0.0))


def n_tokens(reader):
    """(reco, particle-level) token counts of a run: muon, MET, jets [, tracks]; track tokens
    follow MAX_JETS_EVAL jet slots in the held-out set, so runs with tracks need max_jets == MAX_JETS_EVAL"""
    tracks = reader.get("tracks", 0)
    n_jz = reader.get("max_jets_truth", None) or reader.max_jets
    if tracks:
        assert reader.max_jets == MAX_JETS_EVAL and n_jz == MAX_JETS_EVAL, "track runs need max_jets == MAX_JETS_EVAL"
    return 2 + reader.max_jets + tracks, 2 + n_jz + tracks


def run_jet_order(cfg):
    return cfg.dataset.reader.get("jet_order", "pt")


def run_flatten_logweights(cfg, raw, sim):
    """log f(z) of a run trained with a flattened truth prior (0 otherwise),
    for the held-out sim events; raw must be pT-ordered."""
    table = cfg.dataset.reader.get("flatten_table", None)
    if table is None:
        return 0.0
    return flatten_logweights(raw.z[torch.as_tensor(np.flatnonzero(sim))], table)


def as_model_input(cfg, raw, idx, n_tok, n_tok_z):
    """held-out events idx in the input format of the run: tokens, or the 8 flat features (wwbb_multi)"""
    if cfg.dataset.name == "wwbb_multi":
        return WWbbMultiData(x=tokens_to_features(raw.x[idx]), z=tokens_to_features(raw.z[idx]),
                             batch_size=[len(raw.x[idx])])
    return WWbbData(
        x=raw.x[idx, :n_tok].clone(), z=raw.z[idx, :n_tok_z].clone(),
        mask_x=raw.mask_x[idx, :n_tok].clone(), mask_z=raw.mask_z[idx, :n_tok_z].clone(),
        batch_size=[len(raw.x[idx])],
    )


@torch.inference_mode()
def predict(run_dir, raw, device, batch_size=16384):
    cfg = OmegaConf.load(os.path.join(run_dir, ".hydra/config.yaml"))
    reader = cfg.dataset.reader
    assert reader.get("holdout", None) == "exclude", (
        f"{run_dir} was not trained with dataset.reader.holdout=exclude -- "
        f"its training events overlap the held-out set"
    )
    assert reader.get("flatten_table", None) is None or run_jet_order(cfg) == "pt"
    n_tok, n_tok_z = n_tokens(reader)

    data = as_model_input(cfg, raw, slice(None), n_tok, n_tok_z)
    for t in instantiate(cfg.dataset.process).transforms:
        data = t.forward(data)

    model, _ = load_model(run_dir, device=device)
    out = []
    for i in range(0, len(data), batch_size):
        lw = model(data[i : i + batch_size].to(device)).squeeze(-1)
        out.append((mean_logweight(lw) if model.ensembled else lw).float().cpu())
    lw = torch.cat(out).numpy().astype(np.float64)

    # classifier trained against a flattened sim prior: the reweighted sim is
    # f(z) x exp(lw_x) relative to the plain MC weights
    sim = raw.labels.numpy() == 0
    lw[sim] += run_flatten_logweights(cfg, raw, sim)
    return lw


def group_name(run_dir):
    name = os.path.basename(os.path.dirname(os.path.normpath(run_dir)))
    return re.sub(r"_rep\d+$", "", name)


def calibrated_bce(lw, labels, w):
    """Class-balanced weighted BCE (as in Classifier.batch_loss), after
    fitting the best CONSTANT logit offset on this set. The offset absorbs
    the log of the sim/data per-event weight-scale ratio, which differs
    between training (total/num per population) and the held-out set, and
    carries no shape information -- AUC (rank) is unaffected by it; chi2 uses
    the raw weights (absolute yields), not this offset."""
    sim, dat = labels == 0, labels == 1

    def loss(c):
        l = lw + c
        return (np.mean(np.logaddexp(0, -l[dat]) * w[dat])
                + np.mean(np.logaddexp(0, l[sim]) * w[sim])) / 2

    opt = minimize_scalar(loss, bounds=(-5, 5), method="bounded")
    return float(opt.fun), float(opt.x)


def base_weights(cfg, heldout, w, sim, device):
    """per-event weights the run's classifier was trained on top of: the MC weights w, times the
    previous iteration's unfolding weights nu_{k-1}(z) on the sim events for an iterated run"""
    if (prev := cfg.get("prev_it_path", None)) is None:
        return w
    from evaluate_unfolding_heldout import predict_unfolder  # (imports this module)
    w = w.copy()
    prev_unf = os.path.join(prev, "unf")
    raw_prev = heldout(**run_inputs(OmegaConf.load(os.path.join(prev_unf, ".hydra/config.yaml"))))
    w[sim] *= np.exp(predict_unfolder(prev_unf, raw_prev, sim, device))
    return w


def summarize(lw, labels, w, binned_x, binned_z, boot):
    sim, dat = labels == 0, labels == 1
    bce, offset = calibrated_bce(lw, labels, w)
    res = {
        "bce": bce,
        "logit_offset": offset,
        "auc": float(roc_auc_score(labels, lw, sample_weight=w)),
    }
    w_cls = w[sim] * np.exp(lw[sim])
    for level, binned in (("reco", binned_x), ("truth", binned_z)):
        res[f"chi2_{level}"] = [b.chi2(w[dat], w_cls) for b in binned]
        res[f"chi2_{level}_boot"] = np.array([
            [b.chi2(w[dat] * m_dat, w_cls * m_sim) for b in binned] for m_sim, m_dat in boot
        ])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="heldout_eval")
    ap.add_argument("--n_boot", type=int, default=100)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--num_bins", type=int, default=15)
    args = ap.parse_args()

    runs = sorted(os.path.normpath(r) for r in args.runs)
    first_cfg = OmegaConf.load(os.path.join(runs[0], ".hydra/config.yaml"))

    # one held-out event set; each run gets its OWN input configuration (jet order, b-tagging, tracks,
    # truth flavour) from the cache, the observables and bins come from the default pT-ordered inputs
    heldout = HeldoutCache(first_cfg.dataset.reader)
    raw = heldout()
    labels = raw.labels.numpy().astype(int)
    w = event_weights(raw)
    sim, dat = labels == 0, labels == 1
    print(f"  {sim.sum()} sim / {dat.sum()} data events")

    process = WWbbProcess()
    binned_x = [BinnedObservable(o, o.compute(raw.x[dat]).numpy(), o.compute(raw.x[sim]).numpy(),
                                 args.num_bins) for o in process.observables_x]
    binned_z = [BinnedObservable(o, o.compute(raw.z[dat]).numpy(), o.compute(raw.z[sim]).numpy(),
                                 args.num_bins) for o in process.observables_z]

    rng = np.random.default_rng(0)
    boot = [(rng.poisson(1.0, sim.sum()), rng.poisson(1.0, dat.sum())) for _ in range(args.n_boot)]

    results, preds = {}, defaultdict(list)
    for r in runs:
        print(f"Evaluating {r}")
        cfg_r = OmegaConf.load(os.path.join(r, ".hydra/config.yaml"))
        raw_r = heldout(**run_inputs(cfg_r))
        lw = predict(r, raw_r, args.device)
        w_r = base_weights(cfg_r, heldout, w, sim, args.device)
        preds[group_name(r)].append((lw, w_r))
        results[r] = summarize(lw, labels, w_r, binned_x, binned_z, boot)

    # unweighted sim reference and deep ensembles (arithmetic mean of the ratios, on the first
    # member's base weights)
    results["sim (unweighted)"] = summarize(np.zeros(len(labels)), labels, w, binned_x, binned_z, boot)
    for g, members in preds.items():
        if len(members) > 1:
            results[f"{g} [ensemble x{len(members)}]"] = summarize(
                mean_logweight([lw for lw, _ in members]), labels, members[0][1], binned_x, binned_z, boot)

    # ------------------------------------------------------------------
    # report
    # ------------------------------------------------------------------
    # n_jets (discrete) is reported separately: a 3-jet model cannot see it,
    # and its chi2 would otherwise dominate the mean over observables
    kin_x = np.array([not o.discrete for o in process.observables_x])
    kin_z = np.array([not o.discrete for o in process.observables_z])
    nj_x, nj_z = int(np.flatnonzero(~kin_x)[0]), int(np.flatnonzero(~kin_z)[0])

    def stats(res):
        """kinematic mean chi2 and n_jets chi2, each with bootstrap error"""
        out = {}
        for lvl, kin, nj in (("reco", kin_x, nj_x), ("truth", kin_z, nj_z)):
            c, cb = np.array(res[f"chi2_{lvl}"]), res[f"chi2_{lvl}_boot"]
            out[f"{lvl}_kin"] = (np.nanmean(c[kin]), np.nanmean(cb[:, kin], 1).std())
            out[f"{lvl}_njets"] = (c[nj], cb[:, nj].std())
        return out

    def fmt(t, w=7, p=3):
        return f"{t[0]:{w}.{p}f} ± {t[1]:<5.{p}f}"

    rows = []
    print(f"\nchi2/N: mean over {kin_x.sum()} kinematic observables, and n_jets separately "
          f"(± = paired-bootstrap stat. error, n_boot={args.n_boot}); BCE after best constant offset")
    print(f"{'run':56s} {'BCE':>9s} {'AUC':>8s} {'reco kin':>15s} {'reco n_jets':>17s} "
          f"{'truth kin':>15s} {'truth n_jets':>17s}")
    for name, res in results.items():
        s = stats(res)
        print(f"{name:56s} {res['bce']:9.6f} {res['auc']:8.5f} {fmt(s['reco_kin'])} "
              f"{fmt(s['reco_njets'], 8, 2)} {fmt(s['truth_kin'])} {fmt(s['truth_njets'], 8, 2)}")
        rows.append({"run": name, "bce": res["bce"], "logit_offset": res["logit_offset"],
                     "auc": res["auc"], **{k: list(v) for k, v in s.items()},
                     "chi2_reco": res["chi2_reco"], "chi2_truth": res["chi2_truth"]})

    # mean +- std over repeats (training stochasticity)
    groups = defaultdict(list)
    for r in runs:
        groups[group_name(r)].append(results[r])
    if any(len(v) > 1 for v in groups.values()):
        print(f"\n{'group: mean ± std over repeats (training)':56s} {'BCE':>20s} {'AUC':>17s} "
              f"{'reco kin':>15s} {'reco n_jets':>17s} {'truth kin':>15s} {'truth n_jets':>17s}")
        for g, rs in groups.items():
            if len(rs) < 2:
                continue
            ss = [stats(x) for x in rs]
            ms = lambda a: (np.mean(a), np.std(a, ddof=1))
            b, a = ms([x["bce"] for x in rs]), ms([x["auc"] for x in rs])
            cols = [ms([s[k][0] for s in ss]) for k in ("reco_kin", "reco_njets", "truth_kin", "truth_njets")]
            print(f"{g + f' (n={len(rs)})':56s} {b[0]:9.6f} ± {b[1]:8.6f} {a[0]:8.5f} ± {a[1]:7.5f} "
                  f"{fmt(cols[0])} {fmt(cols[1], 8, 2)} {fmt(cols[2])} {fmt(cols[3], 8, 2)}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"observables_x": [b.name for b in binned_x],
                   "observables_z": [b.name for b in binned_z], "rows": rows}, f, indent=1)
    np.savez(os.path.join(args.out, "bootstrap.npz"),
             names=np.array(list(results), dtype=object),
             **{f"{k}/{lvl}": v[f"chi2_{lvl}_boot"] for k, v in results.items() for lvl in ("reco", "truth")})
    print(f"\nWrote {args.out}/summary.json and bootstrap.npz")


if __name__ == "__main__":
    main()
