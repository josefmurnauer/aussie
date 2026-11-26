#!/usr/bin/bash
# copy the figures used in aussie_manual.tex from the evaluation outputs into figures/ (rerun after re-evaluations)
cd "$(dirname "$0")"; R=/scratch/mjosef/Unfolding/aussie/runs; H=$R/heldout_eval; O=$H/summary_oct26; F=figures
mkdir -p $F
cp_() { if [ -f "$1" ]; then cp "$1" "$F/$2"; else echo "missing: $1"; fi; }
# overview pages: study_overview.py writes one page per available study in this order
page=0; declare -A OV
for s in sel bkg trk25_fid trk25 trk40 reg40 regtrk40; do
  case $s in sel) [ -f $O/sel40/summary.json ] || [ -f $O/sel25/summary.json ] || continue;; *) [ -f $O/$s/summary.json ] || continue;; esac
  page=$((page + 1)); OV[$s]=$page
done
for s in "${!OV[@]}"; do cp_ $O/overview_${OV[$s]}.png overview_$s.png; done
# acceptance / efficiency, selections
cp_ $O/sel40/png/score_x.png sel40_score_x.png
cp_ $O/sel40/png/score_z.png sel40_score_z.png
cp_ $O/sel40/png/j1_pt_truth.png sel40_j1_pt.png
cp_ $O/sel40/png/n_jets_truth.png sel40_n_jets.png
# background
cp_ $H/bkgsub/png/b2_pt_truth.png bkg_b2_pt.png
# jets, flavour, closure
cp_ $R/jet_matching/jet_matching.pdf jet_matching.pdf
cp_ $H/compare_orderings_pcbt/png/truth_j2_pt_truth.png ordering_j2_pt.png
cp_ $H/summary_plots_pcbt/png/truth_n_jets_truth.png pcbt_n_jets.png
cp_ $H/b_response/eff_b.png b_response_eff_b.png
cp_ $H/rwp/png/truth_n_jets_truth.png rwp_n_jets.png
# tracks, evaluation
cp_ $O/trk40/png/truth_j1_pt_truth.png trk40_j1_pt.png
cp_ $O/trk40/png/truth_n_b_truth.png trk40_n_b.png
cp_ "$O/trk40/png/truth_judge_no tracks.png" trk40_judge_notracks.png
# weights and regularisation
cp_ $H/weights40/calibration.png weights40_calibration.png
cp_ $H/weights40/weights_dist.png weights40_dist.png
cp_ $H/weights40/2d_40_GeV_tracks_0.png weights40_2d_tracks.png
cp_ $H/weights40/2d_40_GeV_no_tracks_1.png weights40_2d_notracks.png
cp_ $H/weights40_trkreg/calibration.png weights40_trkreg_calibration.png
cp_ $H/weights40_trkreg/weights_dist.png weights40_trkreg_dist.png
cp_ $H/weights40_batch/weights_dist.png weights40_batch_dist.png
cp_ $H/weights40_batch_trk/weights_dist.png weights40_batch_trk_dist.png
cp_ $H/weights40_kernpe/weights_dist.png weights40_kernpe_dist.png
# tW mismatch, extreme weights, overfitting checks (ttbar only, 40 GeV)
cp_ $O/tt40/png/reco_score_1_full.png tt40_score_tw_full.png
cp_ $O/tt40/png/reco_score_0_full.png tt40_score_full.png
cp_ $O/tt40/trainset_unf/png/nu_train_full.png tt40_nu_train_full.png
cp_ $O/tt40/trainset_unf/png/nu_test_full.png tt40_nu_test_full.png
cp_ "$O/tt40/trainset_phi/png/score_train_full.png" tt40_phi_train_full.png
cp_ "$O/tt40/trainset_phi/png/score_test_full.png" tt40_phi_test_full.png
# step-2 kernels on point clouds (ttbar only, 40 GeV)
cp_ $O/kernel_tt40/png/truth_j2_pt_truth.png kern_tt40_j2_pt.png
cp_ $O/kernel_tt40/png/truth_score_5.png kern_tt40_nu_latent.png
cp_ $O/kernel_tt40/png/truth_score_7.png kern_tt40_nu_swd.png
ls $F | wc -l
