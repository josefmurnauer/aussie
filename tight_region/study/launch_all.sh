#!/usr/bin/bash
# Start the four training chains of the tight-region data unfolding, one detached tmux server each
# (a crash of one server only hits its chain). Progress: tight_region/study/logs/status_tight_*.txt
#   GPU 0: pythia rep1   GPU 1: pythia rep2   GPU 2: herwig rep1   GPU 3: herwig rep2
# then (after all chains): python tight_region/study/evaluate_tight.py --out tight_region/study/results
set -euo pipefail
cd /scratch/mjosef/Unfolding/aussie
gpu=0
for setup in pythia herwig; do
    for rep in 1 2; do
        tmux -L "tight_${setup}_${rep}" new-session -d -s chain \
            "bash tight_region/study/run_chain.sh $setup $rep $gpu"
        echo "tight_${setup}_${rep} on GPU $gpu"
        gpu=$((gpu + 1))
    done
done
