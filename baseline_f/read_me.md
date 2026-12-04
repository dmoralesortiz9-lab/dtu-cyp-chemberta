# CYP Inhibition — Experiments

This folder contains our baseline experiments for CYP inhibition prediction. We compared several molecular representations and models, then studied how the main hyperparameters affect classification and regression performance.

## 1. Running experiments

On DTU HPC, we used `finetune.sh` with LSF (`bsub`). The model and task are selected with environment variables.

**Classification:**

```bash
bsub -env "MODEL=morgan_rdkit_mlp,TASK=classification" < finetune.sh
```

**Regression:**

```bash
bsub -env "MODEL=morgan_rdkit_mlp,TASK=regression" < finetune.sh
```

The script uses seed 42.

## 2. Changing hyperparameters

To modify hyperparameters, we pass Hydra overrides through the `OVERRIDES` environment variable.

For example:

```bash
bsub -env "MODEL=morgan_rdkit_mlp,TASK=classification,OVERRIDES=train.weight_decay=0.01 model.readout_lr=0.001 train.batch_size=64" < finetune.sh
```

Some examples of parameter paths:

| Parameter | Hydra override |
|---|---|
| Learning rate | `model.readout_lr=0.001` |
| Weight decay | `train.weight_decay=0.01` |
| Batch size | `train.batch_size=64` |

The MLP architecture parameters (dropout, hidden dimension and number of layers) belong to the separate `readout` configuration.

To check the available parameters:

```bash
cat conf/readout/mlp.yaml
```

Then use the corresponding `readout.<parameter>` override.

## 3. Hyperparameter exploration

We first used a one-factor-at-a-time approach: changing one hyperparameter while keeping the others fixed.

This allowed us to understand the influence of each parameter and identify promising values.

The results are stored in:

- `results_csv/classification.csv`
- `results_csv/regression.csv`

Each CSV contains the tested hyperparameter values and their validation and test scores.

The validation score is used to compare configurations, while the test score is reserved for final evaluation.

## 4. Further hyperparameter optimization

After identifying promising values individually, the next step is to explore combinations of hyperparameters with search.py.
