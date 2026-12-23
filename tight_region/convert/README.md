# Tight-region parquet files for the unbinned unfolding (ttbar + tW, mu+jets, mc23d / 2023 data)

These files are for training the unbinned unfolding. The real 2023 data are unfolded twice, once
with a Pythia8 setup and once with a Herwig7 setup. The difference between the two results is the
ttbar parton-shower and hadronisation (model) uncertainty.

## 0. Rules for the agent working with these files (read first)

1. **Never load or open the data.** Do not read, open, load or inspect any file in `data/` in any way,
   not even to count events or list columns. Making plots is allowed: MC distributions,
   closure tests, unfolded MC results, and plotting code. Develop and test everything on MC
   (section 2). Any step that has to read `data/`, such as the final unfolding of the real data, is
   run by the analyser, not by you: prepare the script and hand it over. Pass this rule on in any
   handover to another agent.
2. **Start with matched events only:** use `pass_reco & pass_truth` for ttbar + tW (section 4). Use fakes
   and misses only when the analyser asks for the efficiency and fake corrections.
3. **Background subtraction is already implemented in the training code.** Its use is described in
   the `.md` instructions of the training-code repository on GitHub. Read those and the code, and
   explain to the analyser in a few sentences how it works before you use it.
4. **Run two checks** (section 2): check 1 with the W+jets background subtraction, check 2 without it.
5. **Do not mix the halves.** The simulation and the W+jets estimate of a setup come only from that
   setup's directories. The other setup is used only as pseudo-data (section 2).

## 1. Directory layout

```
pythia/signal/   ttbar PowhegBox+Pythia8 (601229, 601230)       all events
                 + tW DR PowhegBox+Pythia8 (601352, 601355)    half 0
pythia/wjets/    W+jets Sherpa (700777-700784)                 half 0
herwig/signal/   ttbar PowhegBox+Herwig7 (601414, 601415)       all events
                 + tW DR PowhegBox+Pythia8 (601352, 601355)    half 1
herwig/wjets/    W+jets Sherpa (700777-700784)                 half 1
data/            2023 data, reco level only                    (never load or open, see section 0)
```

File names are `<process>_<dsid>_<reco|miss>_<chunk>.parquet`. Here `process` is `ttbar_pythia`,
`ttbar_herwig`, `singletop` (tW DR), `wjets` or `data`. `reco` files hold events that pass the
reco selection, and `miss` files hold particle-level events that fail it. All files in one directory
share one schema, so a directory can be read in one go:

```python
import awkward as ak
# pythia/signal is 6.4 GB on disk: read only the columns you need
cols = ["pass_reco", "pass_truth", "weight_total_NOSYS", "weight_truth_NOSYS",
        "mu_pt_NOSYS", "jet_pt_NOSYS", "particleLevel_PL_mu_pt", "particleLevel_PL_jet_pt"]
sig = ak.from_parquet("pythia/signal", columns=cols)
matched = sig[sig.pass_reco & sig.pass_truth]
```

The signal is ttbar + tW. tW exists only with Pythia8, so it was split into two statistically
independent halves: one goes to the Pythia setup and the other to the Herwig setup. W+jets is
split the same way, so the two setups share no event. In both setups the tW is the same Pythia8
sample, and only the ttbar shower differs. W+jets is the only background provided. Diboson, Z+jets
and the other single-top processes are not included.

**Halves.** An event goes to half `h = splitmix64(runNumber * 2^40 + eventNumber) & 1`
(`event_half` in `convert_to_parquet.py`): half 0 to Pythia, half 1 to Herwig. In each half,
`weight_total_NOSYS` and `weight_truth_NOSYS` are multiplied by 2 and `weight_total_squared_NOSYS`
by 4, so that each half alone has the full-sample normalisation. Do not apply another factor 2.

## 2. The two setups and the two checks

| setup  | simulation (ttbar + tW, matched) | W+jets background estimate |
|--------|----------------------------------|----------------------------|
| Pythia | `pythia/signal`                  | `pythia/wjets`             |
| Herwig | `herwig/signal`                  | `herwig/wjets`             |

The target always contains W+jets, as real data do. Every unfolding is done twice:

- **Check 1, with background subtraction.** Subtract W+jets from the target with the background
  subtraction of the training code. Use the W+jets estimate of the setup you unfold with, weighted
  with `weight_total_NOSYS` (raw Sherpa, see section 6). The simulation is the matched ttbar + tW of
  that setup.
- **Check 2, without background subtraction.** Use the same target and the same simulation, and
  subtract nothing. The W+jets events in the target are then unfolded as if they were signal. The
  simulation does **not** get W+jets added; it stays ttbar + tW.

The difference between check 2 and check 1 shows how much the W+jets background and its subtraction
change the unfolded result.

**On MC (what you run).** Pseudo-data are the reco level of one setup plus its W+jets, unfolded with
the other setup:

| pseudo-data (target)                                     | unfolded with  | check 1 subtracts | truth to compare with                |
|----------------------------------------------------------|----------------|-------------------|--------------------------------------|
| `herwig/signal` (matched, `weight_total_NOSYS`) + `herwig/wjets` | Pythia setup | `pythia/wjets`    | `herwig/signal` (matched, `weight_truth_NOSYS`) |
| `pythia/signal` (matched, `weight_total_NOSYS`) + `pythia/wjets` | Herwig setup | `herwig/wjets`    | `pythia/signal` (matched, `weight_truth_NOSYS`) |

The subtracted W+jets is the other half of the W+jets sample, so it is statistically independent
of the W+jets in the pseudo-data, as it would be for real data.

**On data (run by the analyser, never by you).** The target is `data/`, unfolded once with each
setup. Check 1 subtracts the W+jets of that setup; check 2 subtracts nothing. The difference
between the Pythia and Herwig results is the model uncertainty.

## 3. Selection (identical at reco and particle level)

The ntuples were made with FastFrames
(`/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/fastframes/ntuples_config.yml`, region `tight_region`).
The particle-level cuts come from the custom class (`wwbbcustomclass`, `defineFiducial`), which
applies the same thresholds:

| cut | reco | particle level |
|---|---|---|
| mu+jets channel | `pass_mujets_NOSYS` (1 tight isolated muon, 0 electrons >= 10 GeV, >= 3 jets >= 25 GeV, >= 1 b-tag at 90%) | `PL_pass_mujets_NOSYS` |
| exactly one muon | `muon_multiplicity_NOSYS == 1` | 1 muon |
| muon pT | > 40 GeV | > 40 GeV |
| jets | >= 4 jets with pT > 20 GeV | >= 4 jets with pT > 20 GeV |
| leading 3 jets | 3rd jet pT >= 40 GeV | 3 jets >= 40 GeV |
| b-jets | >= 2 GN2v01 77% tags (\|eta\| < 2.5, pT > 20 GeV) | >= 2 jets with a ghost-matched B hadron (\|eta\| < 2.5, pT > 20 GeV) |
| MET | >= 30 GeV | >= 30 GeV (neutrinos) |

Object definitions (TopCPToolkit): jets have pT > 20 GeV and |eta| < 4.5 at both levels. Muons
have pT > 10 GeV and |eta| < 2.5.

## 4. Event categories: matched, fakes, misses

Reco and particle-level events are paired by `(runNumber, eventNumber)`. Every row carries two flags:

| category | flags | what it is | weights |
|---|---|---|---|
| **matched** | `pass_reco & pass_truth` | passes the reco **and** the particle-level selection; reco and particle-level columns both filled | `weight_total_NOSYS` (reco), `weight_truth_NOSYS` (particle) |
| fake | `pass_reco & ~pass_truth` | passes reco, but either has no particle-level event at all, or its particle-level event fails the particle-level cuts. **Do not use the particle-level columns of fakes**: they are empty in the first case and hold a non-fiducial event in the second. | `weight_truth_NOSYS = 0` |
| miss | `~pass_reco & pass_truth` | passes the particle-level cuts but not the reco selection. Reco vectors are empty, reco scalars are NaN or 0. | `weight_total_NOSYS = 0` |

Matched rows are the migrations used by the unfolding. Fakes and misses are needed later for the
fake and efficiency corrections. W+jets and data have only `pass_reco` rows (`pass_truth = False`)
and no particle-level columns.

Event counts (unweighted; tW and W+jets per half) are in section 7.

## 5. Columns

Energies and momenta of the object vectors are in **MeV**. Columns with `_GEV_` in the name, as
well as `jet1_bjet_*` and `PL_bjet1_*`, are in **GeV**. Vectors are jagged (one entry per object).
**Reco jets are not pT-ordered** (in a ttbar file, 39% of the events have a jet with higher pT than the jet
before it), so sort them yourself if your network or your variables need an order. Particle-level jets are pT-ordered.

**Reco level**
- muon: `mu_pt_NOSYS`, `mu_eta`, `mu_phi`, `mu_e_NOSYS` (vectors; exactly one muon after the selection)
- MET: `met_met_NOSYS`, `met_phi_NOSYS`
- jets: `jet_pt_NOSYS`, `jet_eta`, `jet_phi`, `jet_e_NOSYS`, `jet_multiplicity_NOSYS`
- b-tagging: `jet_GN2v01` (discriminant), `jet_GN2v01_Continuous_quantile` (pseudo-continuous b-tag bin),
  `jet_GN2v01_pb/pc/pu/ptau`, `jet_select_GN2v01_FixedCutBEff_{65,70,77,85,90}` (0/1 per jet),
  `jet_multiplicity_GN2v01_FixedCutBEff_77_NOSYS`
- leading b-tagged jet: `jet1_bjet_{pt,eta,phi,e}_NOSYS` (GeV)
- selection quantities: `pass_mujets_NOSYS`, `muon_multiplicity_NOSYS`, `muon1_pt_GEV_NOSYS`, `jet3_pt_GEV_NOSYS`
- weights: `weight_total_NOSYS`, `weight_total_squared_NOSYS`, components `weight_mc_NOSYS`,
  `weight_pileup_NOSYS`, `weight_jvt_effSF_NOSYS`, `globalTriggerEffSF_NOSYS`, `weight_leptonSF_tight_NOSYS`,
  `weight_ftag_effSF_GN2v01_Continuous_NOSYS`
- ids: `runNumber`, `eventNumber`, `dsid`

**Particle level** (prefix `particleLevel_PL_`; signal only)
- muon: `mu_pt`, `mu_eta`, `mu_phi`, `mu_e`, `mu_origin`, `mu_type`
- MET: `met_met`, `met_phi`
- jets: `jet_pt`, `jet_eta`, `jet_phi`, `jet_e`, `jet_nGhosts_bHadron`, `jet_nGhosts_cHadron`,
  `jet_PartonTruthLabelID`, `jet_HadronConeExclTruthLabelID`
- flags: `pass_mujets_NOSYS`, `pass_ejets_NOSYS`; generator weight `weight_mc_NOSYS`
- leading particle-level b-jet (leading jet with a B hadron): `PL_bjet1_{pt_GEV,eta,phi,e}_NOSYS` (GeV)

**Flags and weights added by the converter**
- `pass_reco`, `pass_truth` (section 4)
- `weight_truth_NOSYS` = `particleLevel_PL_weight_mc_NOSYS` x xsec x lumi / sum of weights
  (the same normalisation as in `weight_total_NOSYS`, recovered per DSID from the reco weights)

**No tracks.** The ntuples contain reco tracks but no particle-level charged particles, so the tracks
were not converted (to save storage).

## 6. Weights and normalisation

- Use `weight_total_NOSYS` at reco level and `weight_truth_NOSYS` at particle level. Both are
  normalised to the mc23d luminosity, 25.77 fb^-1, and include the cross-section. Some weights are
  negative (NLO generators); keep their sign.
- tW and W+jets halves are already scaled by 2 (section 1).
- **W+jets is raw Sherpa MC, by decision of the analyser:** no data-driven normalisation (mu_W) and no
  other W+jets scale factor. In check 1, subtract it with `weight_total_NOSYS` as it is (the `weight_suffix` of the
  Wjets sample is commented out in `ntuples_config.yml`).
- For data use unit weights. The data files carry the same reco columns, except the MC weight components listed in section 7.

## 7. Event counts and validation

Unweighted event counts per DSID. These are rows of the full samples; for tW and W+jets each half
holds about half of them.

| sample | DSID | reco (matched + fakes) | matched | fakes | misses | sum weight_total (reco) | sum weight_truth |
|---|---|---|---|---|---|---|---|
| ttbar PhPy8 | 601229 | 6 587 084 | 4 460 999 | 2 126 085 | 10 089 475 | 219 639 | 607 213 |
| ttbar PhPy8 | 601230 | 4 834 984 | 2 191 912 | 2 643 072 | 4 545 287 | 39 445 | 67 605 |
| ttbar PhH7 | 601414 | 3 145 169 | 2 110 904 | 1 034 265 | 4 971 696 | 214 917 | 591 075 |
| ttbar PhH7 | 601415 | 2 345 916 | 1 069 539 | 1 276 377 | 2 306 077 | 39 128 | 67 680 |
| tW DR PhPy8 | 601352 | 46 869 | 29 561 | 17 308 | 66 947 | 4 284 | 10 938 |
| tW DR PhPy8 | 601355 | 46 956 | 29 476 | 17 480 | 66 912 | 4 286 | 10 922 |
| W+jets Sherpa | 700777-700784 | 1 / 0 / 0 / 239 721 / 9 261 / 893 / 11 863 / 498 | - | - | - | - | - |

The weighted sums count events in 25.77 fb^-1. In 601229 and 601414, almost every fake has a
particle-level partner that fails the particle-level cuts (resolution at the 40 GeV muon and 3rd-jet
thresholds, the MET cut, b-tag vs. B-hadron). In 601230 and 601415, many reco events have no
particle-level partner at all. These are probably the dilepton ttbar samples, whose particle-level tree
holds no l+jets events; this is inferred from the fake fraction, not checked against the sample
metadata.

The halves are independent (no event in both) and each reproduces the full normalisation within
statistics, e.g. tW 601352: half 0 / full = 0.9994, half 1 / full = 1.0006 (stat. ~0.010);
W+jets 700780: 1.018 / 0.982 (stat. ~0.019).

`validate_tight.py` checked that, for every MC DSID against the ROOT files:
- the number of reco, matched and particle-level events agrees exactly;
- the sums of `weight_total_NOSYS` agree, and `sum weight_truth_NOSYS` = xsec x lumi / sumw x
  sum PL_weight_mc of the particle tree;
- the halves are disjoint;
- every folder has a single schema and no track columns.
For data, only the number of rows and the set of columns were checked, without printing any
content. The data have no MC weight or scale-factor columns (`weight_mc_NOSYS`, `weight_pileup_NOSYS`,
`weight_jvt_effSF_NOSYS`, `globalTriggerEffSF_NOSYS`, `weight_leptonSF_tight_NOSYS`,
`weight_ftag_effSF_GN2v01_Continuous_NOSYS`).

## 8. Provenance and reproduction

- input ntuples: `/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/output_ntuples_tight/`
- FastFrames config: `/ptmp/mpp/mjosef/WbWb_analysis/FastFrames/fastframes/ntuples_config.yml`
- conversion: `python convert_tight.py` (log: `logs/convert_tight.log`); it uses
  `convert_effake_to_parquet` (signal), `convert_reco_only_to_parquet` (W+jets, data) and
  `split_into_halves` from `convert_to_parquet.py`
- validation against the ROOT files: `python validate_tight.py` (log: `logs/validate_tight.log`)
- Python environment: `/ptmp/mpp/mjosef/miniforge3/envs/aussie` (uproot 5.1.2, awkward 2.14.0, pyarrow 25.0.1)
