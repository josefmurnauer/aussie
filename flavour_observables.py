"""
Flavour-split jet observables on raw (pT-ordered) WWbb tokens
[E, px, py, pz, is_mu, is_met, is_jet, extras...] in GeV:
the two leading b-jets, the two leading light (non-b) jets and the two
leading jets of any flavour.

  reco level : b-jet = PCBT bin >= wp (needs reco_btag="pcbt" tokens)
  truth level: b-jet = ghost-matched B hadron (needs truth_flavour tokens)
  light jet  : every other jet (incl. c / gluon at truth; untagged or
               not taggable |eta| > 2.5 at reco)

Events without the requested jet give NaN (left out of the histograms).
"""

import numpy as np
import torch

from src.datasets.wwbb import PCBT_BINS
from src.utils.observable import Observable

EXTRA = 7  # first per-jet extra channel after [E, px, py, pz, is_mu, is_met, is_jet]


def jet_flavour_masks(tok, level, wp):
    """(real jet, b-jet) masks, shape (N, n_jets)"""
    jets = tok[:, 2:]
    real = (jets[..., 0] > 0) & (jets[..., 6] > 0)  # jet tokens only (not track tokens)
    if level == "reco":
        onehot = jets[..., EXTRA:EXTRA + len(PCBT_BINS)]
        assert onehot.shape[-1] == len(PCBT_BINS), "reco tokens need reco_btag='pcbt'"
        cols = [i for i, b in enumerate(PCBT_BINS) if b >= wp]
        is_b = onehot[..., cols].sum(-1) > 0.5
    else:
        assert jets.shape[-1] >= EXTRA + 4, "truth tokens need truth_flavour=True"
        is_b = jets[..., EXTRA] > 0.5
    return real, is_b & real


def nth_jet(tok, sel, k):
    """four-vector (N, 4) of the k-th selected jet (pT order kept), NaN if absent"""
    jets = tok[:, 2:, :4]
    rank = torch.cumsum(sel.long(), dim=1) - 1
    pick = sel & (rank == k)
    out = (jets * pick[..., None]).sum(1)
    out[~pick.any(1)] = float("nan")
    return out


def pt(p):
    return torch.sqrt(p[:, 1] ** 2 + p[:, 2] ** 2)


def eta(p):
    return torch.arctanh(p[:, 3] / torch.sqrt(p[:, 1] ** 2 + p[:, 2] ** 2 + p[:, 3] ** 2).clamp(min=1e-8))


def phi(p):
    return torch.atan2(p[:, 2], p[:, 1])


def mass(p):
    return torch.sqrt((p[:, 0] ** 2 - p[:, 1] ** 2 - p[:, 2] ** 2 - p[:, 3] ** 2).clamp(min=0))


def delta_r(p1, p2):
    dphi = torch.remainder(phi(p1) - phi(p2) + np.pi, 2 * np.pi) - np.pi
    return torch.sqrt((eta(p1) - eta(p2)) ** 2 + dphi**2)


def flavour_observables(level, wp=4):
    """Observable tuple for 'reco' or 'truth' level"""
    sfx = "" if level == "reco" else "_truth"
    lsfx = "" if level == "reco" else r"^{\rm truth}"
    b_name = rf"b-tagged (PCBT$\geq${wp})" if level == "reco" else "b"
    l_name = "untagged" if level == "reco" else "non-b"
    cats = {
        "all": ("jet", lambda real, is_b: real),
        "b": (f"{b_name} jet", lambda real, is_b: is_b),
        "light": (f"{l_name} jet", lambda real, is_b: real & ~is_b),
    }

    def sel_fn(cat):
        def sel(tok):
            real, is_b = jet_flavour_masks(tok, level, wp)
            return cats[cat][1](real, is_b)
        return sel

    def single(cat, k, fn):
        sel = sel_fn(cat)
        return lambda tok: fn(nth_jet(tok, sel(tok), k))

    def pair(cat, fn):
        sel = sel_fn(cat)

        def compute(tok):
            s = sel(tok)
            return fn(nth_jet(tok, s, 0), nth_jet(tok, s, 1))
        return compute

    obs = []
    for cat, (name, _) in cats.items():
        for k, ordinal in ((0, "Leading"), (1, "Subleading")):
            obs.append(Observable(
                name=f"{cat}{k + 1}_pt{sfx}", compute=single(cat, k, pt),
                label=rf"{ordinal} {name} $p_T{lsfx}$ [GeV]",
                qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True))
            obs.append(Observable(
                name=f"{cat}{k + 1}_eta{sfx}", compute=single(cat, k, eta),
                label=rf"{ordinal} {name} $\eta{lsfx}$", xlims=(-5, 5)))
        obs.append(Observable(
            name=f"{cat}12_m{sfx}", compute=pair(cat, lambda a, b: mass(a + b)),
            label=rf"$m_{{12}}{lsfx}$ of the two leading {name}s [GeV]",
            qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True))
        obs.append(Observable(
            name=f"{cat}12_dr{sfx}", compute=pair(cat, delta_r),
            label=rf"$\Delta R_{{12}}{lsfx}$ of the two leading {name}s", xlims=(0, 6)))
    for cat in ("b", "light"):
        sel = sel_fn(cat)
        obs.append(Observable(
            name=f"n_{cat}{sfx}", compute=lambda tok, sel=sel: sel(tok).sum(-1).float(),
            label=rf"$N$ {cats[cat][0]}s" + ("" if level == "reco" else " (truth)"),
            xlims=(-0.5, 4.5 if cat == "b" else 8.5), discrete=True))
    return tuple(obs)


def lowlevel_observables(level, wp=4):
    """Low-level overview: muon, the four leading jets, the two leading b- and light jets, MET and the
    multiplicities (no pair observables)"""
    from src.datasets.wwbb import WWbbProcess
    process = WWbbProcess()
    std = {o.name: o for o in (process.observables_x if level == "reco" else process.observables_z)}
    flav = {o.name: o for o in flavour_observables(level, wp)}
    sfx = "" if level == "reco" else "_truth"
    lsfx = "" if level == "reco" else r"^{\rm truth}"
    real = lambda tok: jet_flavour_masks(tok, level, wp)[0]
    j4 = Observable(name=f"j4_pt{sfx}", compute=lambda tok: pt(nth_jet(tok, real(tok), 3)),
                    label=rf"4th jet $p_T{lsfx}$ [GeV]", qlims=(1e-3, 1 - 1e-3), logy=True, log_bins=True)
    names_std = ["mu_pt", "mu_eta", "j1_pt", "j2_pt", "j3_pt"]
    names_flav = ["b1_pt", "b2_pt", "b1_eta", "b2_eta", "light1_pt", "light2_pt"]
    return (tuple(std[n + sfx] for n in names_std) + (j4, std["j1_eta" + sfx])
            + tuple(flav[n + sfx] for n in names_flav)
            + tuple(std[n + sfx] for n in ("met", "n_jets")) + (flav["n_b" + sfx], flav["n_light" + sfx]))
