#!/usr/bin/env bash
set -euo pipefail
# E2.2: score the 20-, 30- and 40-epoch budgets from each 40-epoch history.
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

submit_seeds e2 classification epochs_40 model.freeze_encoder_epochs=5 train.epochs=40
