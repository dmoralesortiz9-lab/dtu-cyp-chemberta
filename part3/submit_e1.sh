#!/usr/bin/env bash
set -euo pipefail
# E1: compare full training, a frozen encoder and five initial frozen epochs.
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

for task in regression classification; do
    submit_seeds e1 "$task" full    model.freeze_encoder=false
    submit_seeds e1 "$task" frozen  model.freeze_encoder=true
    submit_seeds e1 "$task" freeze5 model.freeze_encoder_epochs=5
done
