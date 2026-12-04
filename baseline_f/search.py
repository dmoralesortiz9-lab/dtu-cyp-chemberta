
from __future__ import annotations

import argparse
import csv
import itertools
import random
import re
import shlex
import subprocess
from pathlib import Path


SEED = 42
N_CONFIGS_PER_TASK = 30
MODEL = "morgan_rdkit_mlp"
FINETUNE_SCRIPT = Path("finetune.sh")
MANIFEST = Path("random_search_jobs.csv")

# The readout keys below assume conf/readout/mlp.yaml defines:
#   dropout, hidden_dim, num_layers
# Check that file before submitting. If the names differ, edit READOUT_PREFIX
# or the keys in make_overrides().
READOUT_PREFIX = "readout"

# Search ranges are guided by the one-parameter experiments already run.
# Regression hidden_dim is included as an additional exploratory dimension.
SEARCH_SPACE = {
    "classification": {
        "dropout": [0.05, 0.1, 0.2, 0.3, 0.4],
        "weight_decay": [0.001, 0.003, 0.01, 0.03, 0.1],
        "learning_rate": [0.0003, 0.0005, 0.001, 0.002, 0.003],
        "hidden_dim": [256, 512, 1024],
        "num_layers": [2, 3, 4],
        "batch_size": [32, 64, 128],
    },
    "regression": {
        "dropout": [0.1, 0.2, 0.3, 0.4, 0.5],
        "weight_decay": [0.01, 0.03, 0.1, 0.2],
        "learning_rate": [0.0003, 0.0005, 0.001, 0.002, 0.003],
        "hidden_dim": [256, 512, 1024],
        "num_layers": [2, 3, 4],
        "batch_size": [32, 64, 128],
    },
}


def sample_configurations(task: str, count: int, rng: random.Random) -> list[dict]:
    """Sample unique combinations from the discrete search space."""
    space = SEARCH_SPACE[task]
    all_combinations = list(
        itertools.product(*(space[name] for name in space))
    )
    rng.shuffle(all_combinations)
    selected = all_combinations[: min(count, len(all_combinations))]
    names = list(space)
    return [dict(zip(names, values)) for values in selected]


def make_overrides(config: dict) -> str:
    """Convert one sampled configuration to Hydra override syntax."""
    return " ".join(
        [
            f"{READOUT_PREFIX}.dropout={config['dropout']}",
            f"{READOUT_PREFIX}.hidden_dim={config['hidden_dim']}",
            f"{READOUT_PREFIX}.num_layers={config['num_layers']}",
            f"train.weight_decay={config['weight_decay']}",
            f"model.readout_lr={config['learning_rate']}",
            f"train.batch_size={config['batch_size']}",
        ]
    )


def submit_job(task: str, index: int, config: dict, do_submit: bool) -> tuple[str, str]:
    overrides = make_overrides(config)
    job_name = f"cyp_{task[:4]}_{index:03d}"

    # LSF's -env argument uses comma-separated NAME=value assignments.
    env_string = (
        f"MODEL={MODEL},TASK={task},OVERRIDES={overrides}"
    )

