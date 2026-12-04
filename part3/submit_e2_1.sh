#!/usr/bin/env bash
set -euo pipefail
# E2.1: the fifth learning rate (1e-5) is the existing E1 freeze5 reference.
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

for task in regression classification; do
    for lr in 1e-6 3e-5 1e-4 1e-3; do
        submit_seeds e2.1 "$task" "lr_$lr" model.freeze_encoder_epochs=5 model.encoder_lr="$lr"
    done
done
