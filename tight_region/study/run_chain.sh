#!/usr/bin/bash
# One training chain of the tight-region data unfolding (tight_region/study/README.md):
#   acceptance classifier, studies 1 and 2 (cls -> unf), [delta applied to the targets], studies 3a and 3b.
# usage: run_chain.sh <pythia|herwig> <rep> <gpu> [smoke]
#   smoke: 200k sim events, 1 epoch, run names tightsmoke_* (pipeline check only)
set -euo pipefail
SETUP=$1; REP=$2; GPU=$3; MODE=${4:-full}
AUSSIE=/scratch/mjosef/Unfolding/aussie
STUDY=$AUSSIE/tight_region/study
PY=/scratch/mjosef/conda-envs/aussie-salt-1217/bin/python  # rebuilt 2026-12-17 after the /scratch purge
export HYDRA_FULL_ERROR=1 MKL_THREADING_LAYER=GNU
cd "$AUSSIE"

SIM=$AUSSIE/tight_region/convert/$SETUP/signal
TARGET=$STUDY/inputs/target
TARGET_ACC=$STUDY/inputs/target_acc/$SETUP
PREFIX=tight
NUM_SIM=10000000
TRAIN="training.epochs=150 training.patience=10"
if [ "$MODE" = smoke ]; then
    PREFIX=tightsmoke; NUM_SIM=200000; TRAIN="training.epochs=1 training.patience=1"
    TARGET_ACC=$STUDY/inputs/smoke_target_acc/$SETUP
fi
STATUS=$STUDY/logs/status_${PREFIX}_${SETUP}_rep${REP}.txt
mkdir -p "$STUDY/logs"
log() { echo "$(date '+%F %T') $*" | tee -a "$STATUS"; }

# the standard AUSSIE setup (tt40_notracks): SALT, PCBT b-tagging, particle-level flavour, 10 jets;
# sim = matched ttbar + tW of the setup (fid_reco with fiducial = pass_truth), at most 10M events
# (the reader scales the weights by all/used); data population = every data event (+ negated W+jets),
# no holdout, unit data weights; signed weights everywhere (negative MC weights, negated template)
COMMON="+dataset.reader.holdout=exclude +dataset.reader.holdout_data=none +dataset.reader.unit_weight_dsid=0
 dataset.reader.max_jets=10 +dataset.reader.reco_btag=pcbt +dataset.reader.truth_flavour=true
 +dataset.reader.fiducial=pass_truth +dataset.reader.event_selection_sim=fid_reco
 +dataset.reader.event_selection_data=reco +dataset.reader.signed_weights=true
 dataset.reader.num_sim=$NUM_SIM dataset.reader.num_data=null dataset.reader.path_sim=$SIM device=$GPU $TRAIN"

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

study() {  # study key, target dir
    local key=$1 target=$2 base=${PREFIX}_${SETUP}_$1
    train "${base}_cls_rep$REP" cls/wwbb_salt $COMMON dataset.reader.path_data="$target" \
        training.lr=3e-4 model.net.num_flags=10
    train "${base}_unf_rep$REP" unf/wwbb_salt $COMMON dataset.reader.path_data="$target" \
        model.net.num_flags=7 tunfold.enabled=false uncertainty.enabled=false \
        model.cls_path="$(latest "${base}_cls_rep$REP")"
}

log "chain $SETUP rep$REP on GPU $GPU ($MODE)"

# acceptance classifier delta(x) = P(fiducial | x): fakes (label 0) vs matched (label 1), signal sim of the setup
train "${PREFIX}_${SETUP}_acc_cls_rep$REP" cls/wwbb_salt \
    +dataset.reader.holdout=exclude dataset.reader.max_jets=10 +dataset.reader.reco_btag=pcbt \
    +dataset.reader.fiducial=pass_truth +dataset.reader.event_selection_sim=nonfid_reco \
    +dataset.reader.event_selection_data=fid_reco +dataset.reader.signed_weights=true \
    dataset.reader.num_sim=$NUM_SIM dataset.reader.num_data=$NUM_SIM \
    dataset.reader.path_sim="$SIM" dataset.reader.path_data="$SIM" \
    training.lr=3e-4 model.net.num_flags=10 device=$GPU $TRAIN

study s1 "$TARGET/data_minus_wjets_$SETUP"   # check 1: W+jets subtracted
study s2 "$TARGET/data"                      # check 2: nothing subtracted

# study 3: delta of both acceptance repeats applied to the targets (by the rep-1 chain, once)
ACC_DONE=$TARGET_ACC/.done
if [ "$REP" = 1 ]; then
    ACC_REPS="1 2"; [ "$MODE" = smoke ] && ACC_REPS=1
    for r in $ACC_REPS; do
        while [ ! -f "$AUSSIE/runs/${PREFIX}_${SETUP}_acc_cls_rep$r/.done" ]; do
            grep -q "FAILED ${PREFIX}_${SETUP}_acc_cls_rep$r" "$STUDY"/logs/status_${PREFIX}_${SETUP}_rep$r.txt 2>/dev/null \
                && { log "acceptance rep$r failed"; exit 1; }
            sleep 120
        done
    done
    if [ ! -f "$ACC_DONE" ]; then
        for t in data_minus_wjets:"$TARGET/data_minus_wjets_$SETUP" data:"$TARGET/data"; do
            log "apply acceptance -> $TARGET_ACC/${t%%:*}"
            $PY tight_region/study/apply_acceptance_tight.py --runs "runs/${PREFIX}_${SETUP}_acc_cls_rep[$(echo $ACC_REPS | tr -d ' ')]/*/" \
                --src "${t#*:}" --out "$TARGET_ACC/${t%%:*}" --device cuda:$GPU \
                >> "$STUDY/logs/${PREFIX}_${SETUP}_apply_acceptance.log" 2>&1 \
                || { log "FAILED apply acceptance"; exit 1; }
        done
        touch "$ACC_DONE"
    fi
else
    while [ ! -f "$ACC_DONE" ]; do
        grep -q FAILED "$STUDY"/logs/status_${PREFIX}_${SETUP}_rep1.txt 2>/dev/null && { log "rep1 chain failed"; exit 1; }
        sleep 120
    done
fi

study s3a "$TARGET_ACC/data_minus_wjets"     # fakes + misses, W+jets subtracted
study s3b "$TARGET_ACC/data"                 # fakes + misses, nothing subtracted
log "chain finished"
