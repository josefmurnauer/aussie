"""Where does the normalisation offset of the binned Pythia <-> Herwig cross-closure come from? (MC only)

The cross-closure (cross_closure.py) unfolds one setup's reco MC with the other setup's corrections. Its total is off
by about +-2.3 % (s2) and +-0.4-0.7 % (s3b), the same in every observable. Here the corrections are factorised,
    A_ij = P_ij * rho_j * m_j      P_ij  = M_ij / sum_i M_ij        migration of matched events (reco | truth)
                                   rho_j = sum_i M_ij / T_matched_j reco-weight / truth-weight ratio of matched events
                                   m_j   = T_matched_j / T_fid_j    matched share of the fiducial events (s3b only)
    efficiency eps_j = rho_j m_j,  fake fraction f_i,  prior x0,
and each factor is taken from the pseudo-data setup instead of the response setup, alone and cumulatively; the change
of the total bias attributes the offset. Methods: IBU 4 and 10 iterations, TUnfold tau = 0. Totals over all truth bins
(incl. under/overflow/NaN), so bin-edge effects do not enter.

  python closure_offset.py   -> results/cross_closure/offset.md, offset.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from binned_tight import IBU_ITS, load_cache, mc_histograms, observable_pairs  # noqa: E402
from cross_closure import DIRECTIONS  # noqa: E402

FACTORS = ("fakes", "rho", "m", "migration", "prior")


def factors(h, study):
    with np.errstate(divide="ignore", invalid="ignore"):
        colsum = h["M"].sum(0)
        P = np.where(colsum[None, :] != 0, h["M"] / colsum[None, :], 0.0)
        rho = np.where(h["T_matched"] != 0, colsum / h["T_matched"], 0.0)
        m = np.where(h["T_fid"] != 0, h["T_matched"] / h["T_fid"], 0.0) if study == "s3b" else np.ones_like(rho)
        tot = h["reco_matched"] + h["fakes"]
        f = np.where(tot != 0, h["fakes"] / tot, 0.0) if study == "s3b" else np.zeros(len(tot))
    x0 = h["T_fid"] if study == "s3b" else h["T_matched"]
    return dict(migration=P, rho=rho, m=m, fakes=f, prior=x0.astype(float))


def unfold_total(fac, y):
    from utunfold.em import ibu
    from utunfold.tunfold import tunfold
    A = fac["migration"] * (fac["rho"] * fac["m"])[None, :]
    yc = (1 - fac["fakes"]) * y
    v = np.where(yc > 0, (1 - fac["fakes"]) ** 2 * y, 1.0)
    cols = (fac["prior"] > 0) & (A.sum(0) > 0)
    rows = (A[:, cols].sum(1) > 0) | (yc != 0)
    yy, AA, xx = yc[rows], A[rows][:, cols], fac["prior"][cols]
    ib = ibu(yy, AA, xx, IBU_ITS, y2=v[rows], errors=False)
    t0 = tunfold(yy, AA, 0.0, np.eye(len(xx)), xx, 1.0, Vyy=np.diag(v[rows]))
    return dict(ibu4=ib[3]["x"].sum(), ibu10=ib[9]["x"].sum(), tunfold_tau0=t0["x"].sum())


def main():
    out = os.path.join(HERE, "results", "cross_closure")
    bh = np.load(os.path.join(HERE, "results", "binned_hists.npz"))
    caches = {s: load_cache(s) for s in ("pythia", "herwig")}
    res = {}
    for j, (t_obs, _) in enumerate(observable_pairs()):
        name = t_obs.name
        edges, r_edges = np.asarray(bh[f"{name}/bins"], float), np.asarray(bh[f"{name}/reco_bins"], float)
        h = {s: mc_histograms(edges, r_edges, c["reco/obs"][:, j], c["reco/flags"], c["reco/w"],
                              c["matched/obs"][:, j], c["matched/w"], c["miss/obs"][:, j], c["miss/w"])
             for s, c in caches.items()}
        for study in ("s2", "s3b"):
            for resp, pseudo in DIRECTIONS:
                fr, fp = factors(h[resp], study), factors(h[pseudo], study)
                hp = h[pseudo]
                y = hp["reco_matched"] + hp["fakes"] if study == "s3b" else hp["reco_matched"]
                target = (hp["T_fid"] if study == "s3b" else hp["T_matched"]).sum()
                bias = lambda fac: {k: v / target - 1 for k, v in unfold_total(fac, y).items()}  # noqa: E731
                r = dict(baseline=bias(fr), own=bias(fp), alone={}, cumulative={})
                cum = dict(fr)
                for fname in FACTORS:
                    r["alone"][fname] = bias({**fr, fname: fp[fname]})
                    cum[fname] = fp[fname]
                    r["cumulative"][fname] = bias(dict(cum))
                # total-level ratios of the factors (yield-weighted), pseudo / response
                Tp, Tr = (hp["T_fid"], h[resp]["T_fid"]) if study == "s3b" else (hp["T_matched"], h[resp]["T_matched"])
                tot = lambda hh: (hh["reco_matched"] + hh["fakes"]).sum()  # noqa: E731
                r["totals"] = dict(
                    rho=(h[pseudo]["M"].sum() / hp["T_matched"].sum(), h[resp]["M"].sum() / h[resp]["T_matched"].sum()),
                    m=(hp["T_matched"].sum() / hp["T_fid"].sum(), h[resp]["T_matched"].sum() / h[resp]["T_fid"].sum()),
                    fake_fraction=(hp["fakes"].sum() / tot(hp), h[resp]["fakes"].sum() / tot(h[resp])))
                res.setdefault(study, {}).setdefault(f"{resp}->{pseudo}", {})[name] = r
        print(name, {st: {d: round(100 * v[name]["baseline"]["ibu4"], 3) for d, v in res[st].items()} for st in res},
              flush=True)
    with open(os.path.join(out, "offset.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    write_md(os.path.join(out, "offset.md"), res)
    print(f"wrote {out}/offset.md, offset.json", flush=True)


def write_md(path, res):
    L = ["# Normalisation offset of the binned cross-closure: attribution (closure_offset.py)", "",
         "Total bias (unfolded / target - 1, all truth bins incl. flow) of the cross-closure with the response "
         "setup's corrections ('baseline'), with ONE factor taken from the pseudo-data setup ('alone'), and with the "
         "factors swapped one after the other in the order of the columns ('cumulative'; the last column = all "
         "pseudo-data corrections = self-closure). Values in %, IBU 4 iterations; median over the 13 observables "
         "[min, max].", ""]
    for study, dd in res.items():
        for d, obs in dd.items():
            med = lambda f: (np.median([f(r) for r in obs.values()]), min(f(r) for r in obs.values()),  # noqa: E731
                             max(f(r) for r in obs.values()))
            fmt = lambda t: f"{100 * t[0]:+.2f} [{100 * t[1]:+.2f}, {100 * t[2]:+.2f}]"  # noqa: E731
            r0 = next(iter(obs.values()))
            tt = r0["totals"]
            L += [f"## {study}: {d.split('->')[1]} pseudo-data, {d.split('->')[0]} corrections", "",
                  f"Totals (pseudo / response setup): reco/truth weight ratio rho {tt['rho'][0]:.4f} / {tt['rho'][1]:.4f}"
                  f" ({100 * (tt['rho'][1] / tt['rho'][0] - 1):+.2f} %); matched share m {tt['m'][0]:.4f} / "
                  f"{tt['m'][1]:.4f}; fake fraction {tt['fake_fraction'][0]:.4f} / {tt['fake_fraction'][1]:.4f}", "",
                  "| | baseline | " + " | ".join(FACTORS) + " |", "|---|---|" + "---|" * len(FACTORS)]
            for meth in ("ibu4", "ibu10", "tunfold_tau0"):
                L.append(f"| {meth}: swap alone | {fmt(med(lambda r: r['baseline'][meth]))} | "
                         + " | ".join(fmt(med(lambda r, f=f: r['alone'][f][meth])) for f in FACTORS) + " |")
                L.append(f"| {meth}: cumulative | | "
                         + " | ".join(fmt(med(lambda r, f=f: r['cumulative'][f][meth])) for f in FACTORS) + " |")
            L.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    sys.path.insert(0, "/scratch/mjosef/Unfolding/utunfold_dev")
    main()
