#!/usr/bin/env bash
set -euo pipefail
# E3: MSE reuses E1 freeze5; BCE reuses the 40-epoch E2.2 runs.
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

for loss in mae huber; do
    submit_seeds e3 regression "loss_$loss" +experiment=e3 train.loss="$loss"
done
for loss in weighted_bce focal; do
    submit_seeds e3 classification "loss_$loss" +experiment=e3 train.loss="$loss"
done
