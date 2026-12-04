#!/usr/bin/env bash
set -euo pipefail
# E4B: evaluate the archived E3 weights on all ten validation conformers.
# From the repo root, submit the cache job first and wait for it to finish:
# bsub -env "E4_PREPARE=1" < prepare_data.sh
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

for task in regression classification; do
    for seed in 42 43 44 45 46; do
        out="runs/$task/atom_jepa/e4/$batch/B/seed_$seed"
        bsub -J "e4b_${task}_${seed}" -env "E4_ARM=B,TASK=$task,SEED=$seed,E4_OUT=$out" < finetune.sh
    done
done
