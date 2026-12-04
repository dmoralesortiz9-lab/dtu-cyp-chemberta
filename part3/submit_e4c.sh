#!/usr/bin/env bash
set -euo pipefail
# E4C: train from the pretrained encoder, sampling one conformer per molecule per epoch.
# From the repo root, submit the cache job first and wait for it to finish:
# bsub -env "E4_PREPARE=1" < prepare_data.sh
source "$(dirname "${BASH_SOURCE[0]}")/submit_common.bash"

for task in regression classification; do
    submit_seeds e4 "$task" C +experiment=e4c
done
