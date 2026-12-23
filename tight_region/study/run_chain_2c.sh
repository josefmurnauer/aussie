#!/usr/bin/bash
# Two-classifier W+jets subtraction (tight_region/study/README.md, studies s1c and s3ac; replaces the negated-template
# studies s1 / s3a, whose classifiers collapsed on the negative weights). Per study and repeat:
#   cls1: data + |W- (Sherpa weight < 0)| vs sim   -> r1 = (D + W-) / S
#   cls2: W+ (Sherpa weight > 0)          vs sim   -> r2 = W+ / S
#   unf : AutoDiffUnfolder with model.cls_path = cls1, model.cls_sub_path = cls2 (target r1 - r2 = (D - W) / S)
# Positive weights only in every classifier. Inputs: make_inputs_2c.py; s3ac: acceptance delta of the existing
# tight_<setup>_acc_cls_rep{1,2} runs applied to both targets (by the rep-1 chain, once).
# Everything else as run_chain.sh (standard AUSSIE setup, 10M sim events with all/used weight scale).
# usage: run_chain_2c.sh <pythia|herwig> <rep> <gpu>
set -euo pipefail
SETUP=$1; REP=$2; GPU=$3
AUSSIE=/scratch/mjosef/Unfolding/aussie
STUDY=$AUSSIE/tight_region/study
PY=/scratch/mjosef/conda-envs/aussie-salt-1217/bin/python
export HYDRA_FULL_ERROR=1 MKL_THREADING_LAYER=GNU
cd "$AUSSIE"

SIM=$AUSSIE/tight_region/convert/$SETUP/signal
TARGET=$STUDY/inputs/target
TARGET_ACC=$STUDY/inputs/target_acc/$SETUP
PREFIX=tight
STATUS=$STUDY/logs/status_2c_${SETUP}_rep${REP}.txt
mkdir -p "$STUDY/logs"
log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

COMMON="+dataset.reader.holdout=exclude +dataset.reader.holdout_data=none +dataset.reader.unit_weight_dsid=0
 dataset.reader.max_jets=10 +dataset.reader.reco_btag=pcbt +dataset.reader.truth_flavour=true
 +dataset.reader.fiducial=pass_truth +dataset.reader.event_selection_sim=fid_reco
 +dataset.reader.event_selection_data=reco +dataset.reader.signed_weights=true
 dataset.reader.num_sim=10000000 dataset.reader.num_data=null dataset.reader.path_sim=$SIM device=$GPU
 training.epochs=150 training.patience=10"

latest() { ls -d "$AUSSIE/runs/$1"/*/ | sort | tail -1; }

train() {  # name, config, extra overrides...
    local name=$1 cfg=$2; shift 2
    if [ -f "$AUSSIE/runs/$name/.done" ]; then log "skip $name (done)"; return; fi
    log "start $name"
    $PY aussie.py --config-name "$cfg" run_name="$name" "$@" > "$STUDY/logs/$name.log" 2>&1 \
        || { log "FAILED $name (exit $?)"; exit 1; }
    touch "$AUSSIE/runs/$name/.done"
    log "done $name -> $(latest "$name")"
}

study() {  # study key, cls1 target, cls2 target, data population of the unfolder (D - W, plots only)
    local key=$1 t1=$2 t2=$3 tu=$4 base=${PREFIX}_${SETUP}_$1
    train "${base}_cls1_rep$REP" cls/wwbb_salt $COMMON dataset.reader.path_data="$t1" training.lr=3e-4 model.net.num_flags=10
    train "${base}_cls2_rep$REP" cls/wwbb_salt $COMMON dataset.reader.path_data="$t2" training.lr=3e-4 model.net.num_flags=10
    train "${base}_unf_rep$REP" unf/wwbb_salt $COMMON dataset.reader.path_data="$tu" \
        model.net.num_flags=7 tunfold.enabled=false uncertainty.enabled=false \
        model.cls_path="$(latest "${base}_cls1_rep$REP")" +model.cls_sub_path="$(latest "${base}_cls2_rep$REP")"
}

log "chain 2c $SETUP rep$REP on GPU $GPU"
study s1c "$TARGET/data_plus_wjneg_$SETUP" "$TARGET/wjets_pos_$SETUP" "$TARGET/data_minus_wjets_$SETUP"

ACC_DONE=$TARGET_ACC/.done_2c
if [ "$REP" = 1 ]; then
    if [ ! -f "$ACC_DONE" ]; then
        for t in data_plus_wjneg:"$TARGET/data_plus_wjneg_$SETUP" wjets_pos:"$TARGET/wjets_pos_$SETUP"; do
            log "apply acceptance -> $TARGET_ACC/${t%%:*}"
            $PY tight_region/study/apply_acceptance_tight.py --runs "runs/${PREFIX}_${SETUP}_acc_cls_rep[12]/*/" \
                --src "${t#*:}" --out "$TARGET_ACC/${t%%:*}" --device cuda:$GPU \
                >> "$STUDY/logs/2c_${SETUP}_apply_acceptance.log" 2>&1 || { log "FAILED apply acceptance"; exit 1; }
        done
        touch "$ACC_DONE"
    fi
else
    while [ ! -f "$ACC_DONE" ]; do
        grep -q FAILED "$STUDY/logs/status_2c_${SETUP}_rep1.txt" 2>/dev/null && { log "rep1 chain failed"; exit 1; }
        sleep 120
    done
fi
study s3ac "$TARGET_ACC/data_plus_wjneg" "$TARGET_ACC/wjets_pos" "$TARGET_ACC/data_minus_wjets"
log "chain finished"
