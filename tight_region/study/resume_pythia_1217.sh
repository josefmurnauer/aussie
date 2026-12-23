#!/usr/bin/bash
# Resume the Pythia chains after the /scratch purge of 2026-12-17: the two study-3a classifiers were trained
# with the old env but failed at their plots (atlas_mpl_style sources purged). Redo only their plots with the
# rebuilt env (bit-identical predictions checked), mark them done, then restart both chains (they skip done runs).
set -euo pipefail
AUSSIE=/scratch/mjosef/Unfolding/aussie
PY=/scratch/mjosef/conda-envs/aussie-salt-1217/bin/python
LOG=$AUSSIE/tight_region/study/logs
cd "$AUSSIE"
export HYDRA_FULL_ERROR=1 MKL_THREADING_LAYER=GNU
for rep in 1 2; do
    name=tight_pythia_s3a_cls_rep$rep
    run=$(ls -d runs/$name/*/ | sort | tail -1)
    echo "$(date '+%F %T') replot $run" >> "$LOG/status_tight_pythia_rep$rep.txt"
    $PY aussie.py prev_exp_dir="$run" train=false evaluate=false > "$LOG/${name}_replot.log" 2>&1
    touch "runs/$name/.done"
    echo "$(date '+%F %T') done $name (replot) -> $AUSSIE/$run" >> "$LOG/status_tight_pythia_rep$rep.txt"
done
for rep in 1 2; do
    tmux -L "tight_pythia_$rep" new-session -d -s chain "bash tight_region/study/run_chain.sh pythia $rep $((rep - 1))"
done
