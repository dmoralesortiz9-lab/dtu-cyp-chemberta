#!/usr/bin/env bash
set -euo pipefail
# E2.3: compare schedulers. Constant-LR references come from E1 and E2.2.
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

for scheduler in cosine plateau; do
    for task in regression classification; do
        epochs=20
        if [[ $task == classification ]]; then epochs=40; fi
        submit_seeds e2 "$task" "scheduler_$scheduler" model.freeze_encoder_epochs=5 \
            train.epochs="$epochs" train.scheduler="$scheduler"
    done
done
