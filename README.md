# CYP Inhibition 🧬 - Starter code

**[Leaderboard](https://khelverskovp.github.io/dtu-cyp-leaderboard/)** · [Atom-JEPA](https://github.com/khelverskovp/atom-jepa) · [Dataset](https://huggingface.co/datasets/openadmet/cyp-challenge-train-test)

This repository contains the starter code to get started on the DTU Deep Learning project **Predicting CYP Inhibition with Molecular Foundation Models**.

The data comes from the [OpenADMET CYP Inhibition Blind Challenge](https://huggingface.co/spaces/openadmet/cyp-challenge). The challenge ends on November 3, 2026, before this project starts, so we repurpose its training data for this project: we split it into our own train/validation/test sets and run our own leaderboard.

The repo gives you a simple, working fine-tuning setup to build on:

- **Atom-JEPA**: code for loading the pretrained Atom-JEPA model and fine-tuning it with a simple readout head.
- **Four baselines** to compare against: an MLP on Morgan fingerprints, on RDKit descriptors, and on both, plus LightGBM on both.
- **A simple fine-tuning protocol**: fixed train/validation/test splits, one training loop for all models, and the challenge metrics.

Your job is to extend and change it to complete the tasks in the project description.

Along the way you can submit your test predictions to the [project leaderboard](https://khelverskovp.github.io/dtu-cyp-leaderboard/) to see how you rank.

## What is in the repo

| Path | What it does |
|---|---|
| `prepare_data.py` | Downloads the two datasets, generates 3D conformers and splits each into 70/15/15 train/val/test |
| `finetune.py` | Trains one model, picks the best epoch on validation, then evaluates on test |
| `models/atom_jepa.py` | Atom-JEPA encoder + readout head |
| `models/baselines.py` | Morgan / RDKit features + readout head |
| `models/gbm.py` | LightGBM on Morgan + RDKit features |
| `models/readouts.py` | Readout heads (linear, MLP). **Add your own here** |
| `conf/` | [Hydra](https://hydra.cc) configs: `config.yaml` (shared), `model/` (one per model), `readout/` (one per head) |
| `prepare_data.sh`, `finetune.sh` | DTU HPC job scripts. Logs go to `outputs/` |

## Setup

```bash
git clone https://github.com/khelverskovp/dtu-cyp-project.git
cd dtu-cyp-project
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## Run on DTU HPC

**1. Prepare the data (once).** This writes `data/regression/` and `data/classification/` (each with `train.csv`, `val.csv`, `test.csv`) and takes a few minutes. Open a terminal and run:

```bash
bsub < prepare_data.sh
```

**2. Fine-tune.** Pick the model and task with `-env` (default: Atom-JEPA, regression):

```bash
bsub < finetune.sh
bsub -env "MODEL=morgan_mlp, TASK=classification" < finetune.sh
bsub -env "MODEL=atom_jepa, OVERRIDES=readout=linear train.epochs=10" < finetune.sh
```

`MODEL` is `atom_jepa`, `morgan_mlp`, `rdkit_mlp`, `morgan_rdkit_mlp` or `morgan_rdkit_lgbm`. `TASK` is `regression` or `classification`. `OVERRIDES` takes any Hydra settings, separated by spaces. Check jobs with `bjobs`.

### Encoder learning rate scheduling

Set the Hydra override `train.scheduler=none` (default), `train.scheduler=cosine` or `train.scheduler=plateau`. Scheduling starts with the configured encoder LR on its first trainable epoch. For example, with `model.freeze_encoder_epochs=5 train.epochs=40`, cosine starts at epoch 6 and uses `T_max=35`. Plateau monitors validation MA-ST-RAE in regression (minimise) or macro MCC in classification (maximise), with `train.plateau_factor=0.5` and `train.plateau_patience=3`. Both schedulers use PyTorch's default minimum LR of zero.

Each epoch in `history.jsonl` and the job log records the LR used in that epoch, before the post-validation scheduler step. `readout_lr` stays constant and `encoder_lr` is zero while the encoder is frozen.

### E1 — Atom-JEPA encoder adaptation

From the repository root, use the existing prepared splits and submit one LSF job per task, adaptation mode and training seed. These 30 runs select checkpoints on validation and save validation metrics and predictions. Omit `skip_test=true` to also evaluate the best checkpoint on test.

```bash
batch=$(date -u +%Y%m%dT%H%M%SZ)
for task in regression classification; do
  for mode in full frozen freeze5; do
    case "$mode" in
      full)    adaptation="model.freeze_encoder=false" ;;
      frozen)  adaptation="model.freeze_encoder=true" ;;
      freeze5) adaptation="model.freeze_encoder_epochs=5" ;;
    esac
    for seed in 42 43 44 45 46; do
      dir="runs/$task/atom_jepa/e1/$batch/$mode/seed_$seed"
      bsub -J "e1_${task}_${mode}_${seed}" \
        -env "MODEL=atom_jepa,TASK=$task,OVERRIDES=seed=$seed $adaptation skip_test=true hydra.run.dir=$dir" \
        < finetune.sh
    done
  done
done
```

`full` trains the encoder and readout from epoch 1. `frozen` trains only the readout. `freeze5` trains only the readout in epochs 1–5 and both from epoch 6, using the configured encoder and readout learning rates.

Run `uv run part3/analyze_e1.py` from the repository root to audit and analyse the validation outputs. If several batches exist, add `--batch <batch>`. Results go to `part3/analysis/e1/<batch>/`. The CSVs give individual checkpoint scores and epochs, means and sample SDs, and all three seed-paired contrasts per task with 95% intervals and Holm-adjusted p-values. Blank training times indicate missing measurements. In the learning-curve figure, the bands span one sample SD across the five seeds and the vertical line marks the first unfrozen epoch for `freeze5`. Both figures are exported as 300 dpi PNGs.

### E2 — Atom-JEPA encoder learning rate

Run `uv run part3/analyze_e2.py` from the repository root. The analysis reads 40 E2 runs and reuses the ten E1 `freeze5` runs at the reference encoder LR of `1e-5`. Use `--e1-batch` and `--e2-batch` to select batches when multiple exist. Outputs go to `part3/analysis/e2/<E2 batch>/`.

Each score is from the checkpoint selected on validation. Error bars and learning-curve bands show one sample SD across seeds 42–46. The vertical line on the curves marks the unfreeze at epoch 6. In `paired_comparisons.csv`, positive advantages favour the candidate LR. The 95% intervals are pointwise, and the two-sided paired t-tests use Holm correction across the four comparisons within each task.

In batch `20261128T140131Z`, `1e-5` gave the lowest mean validation MA-ST-RAE (0.6865 ± 0.0131) and the highest mean validation MCC (0.2880 ± 0.0232). In regression, `1e-4` and `1e-3` performed significantly worse than the reference after Holm adjustment. In classification, only `1e-3` did. These comparisons measure variation across training seeds on the fixed validation split. [Validation scores](part3/analysis/e2/20261128T140131Z/summary.csv) · [Paired differences and intervals](part3/analysis/e2/20261128T140131Z/paired_comparisons.csv)

### E2.2 — Choosing a classification budget of 20, 30 or 40 epochs

Run `uv run part3/analyze_e2_2.py` to compare three stopping budgets on the five classification runs with encoder LR `1e-5` and schedule `freeze5`. At each cutoff, select the earliest epoch with the highest validation MCC seen so far on that same trajectory. The script writes four CSVs and two PNGs under `part3/analysis/e2/<40-epoch batch>/`.

For batch `20261129T152541Z`, mean validation-selected MCC was 0.2907 at 20 epochs, 0.3145 at 30 and 0.3244 at 40. The first ten extra epochs improved three of five seeds (+0.0238 on average). The next ten improved two (+0.0099), at epochs 35 and 37. Choose 40 epochs for the highest observed validation MCC and retain the best checkpoint. A budget of 30 uses 25% fewer epochs. Since a longer selection window includes every earlier checkpoint, `budget_gains.csv` reports observed gains and ties. The paired t-test in `paired_comparisons.csv` compares the separately trained E1 20-epoch and E2.2 40-epoch runs (p = 0.0120). [Summary](part3/analysis/e2/20261129T152541Z/summary.csv) · [Scores and selected epochs by seed](part3/analysis/e2/20261129T152541Z/per_seed.csv)

### E2.3 — Encoder learning rate scheduling

Run `uv run part3/analyze_e2_3.py` from the repository root. Batch `20261129T214558Z` contains 20 scheduled runs. The five constant-LR references for regression come from E1 (20 epochs) and the five for classification from E2.2 (40 epochs). Each task uses seeds 42–46, five frozen epochs, an initial encoder LR of `1e-5` and a readout LR of `1e-3`. The analysis checks the logged LR at each epoch for cosine and plateau. The historical references derive their constant LR from configuration.

Select **constant LR for both tasks**, keeping the validation-best checkpoint. In regression, constant and cosine gave nearly identical mean MA-ST-RAE (0.6865 and 0.6883). All five plateau runs reached their selected checkpoint while the encoder LR was still `1e-5`. In classification, constant averaged 0.3244 MCC, ahead of cosine (0.2994, five of five paired seeds) and plateau (0.3059, four of five). Constant also had the smallest sample SD for both tasks. Two-sided paired t-tests with Holm adjustment over all three contrasts per task gave no adjusted p below 0.05. The choice follows the observed validation means and the simpler schedule. Five seeds on one split leave uncertainty about generalisation. [Summary](part3/analysis/e2/20261129T214558Z/summary.csv) · [Paired differences and pointwise 95% intervals](part3/analysis/e2/20261129T214558Z/paired_comparisons.csv) · [Validation trajectories by seed](part3/analysis/e2/20261129T214558Z/validation_by_seed.png)

### E3 — Task-specific training losses

Use the Hydra preset `+experiment=e3` with `model=atom_jepa`. Set `task=regression` (20 epochs) or `task=classification` (40 epochs), and choose `train.loss` from the table. The preset uses five frozen epochs, a constant encoder LR of `1e-5` after unfreezing, a readout LR of `1e-3`, and validation-only checkpoint selection with test evaluation skipped. Use the same prepared splits and training seeds 42–46 for comparisons.

| Task | `train.loss` | Definition |
|---|---|---|
| Regression | `mse`, `mae`, `huber` | Squared error, absolute error or Huber loss (delta 1), on targets standardised with the training mean and SD for each endpoint. |
| Classification | `bce`, `weighted_bce`, `focal` | BCE with logits, BCE with a positive-class weight of training negatives / training positives per endpoint, or focal loss with gamma 2 and no class weights. |

All six objectives average over observed labels. Missing labels are excluded from both the loss and the class counts. The default `train.loss=auto` reproduces MSE for regression and BCE for classification. To inspect an E3 configuration without training:

```bash
python finetune.py +experiment=e3 task=classification train.loss=weighted_bce --cfg job --resolve
```

Run `uv run part3/analyze_e3.py` to regenerate the validation analysis in `part3/analysis/e3/<batch>/`. The references are E1 freeze5 for MSE and E2.2 at 40 epochs for BCE. Group summaries use each loss's completed seeds and sample SD. Each two-sided paired t-test uses the seeds shared by those two losses, with pointwise 95% intervals and Holm adjustment over the three contrasts within each task.

All 30 runs are complete in batch `20261201T091742Z`. Select MAE for regression (20 epochs) and BCE for classification (40 epochs). MAE had the lowest mean validation MA-ST-RAE (0.6769), though all three paired regression intervals include zero. BCE had the highest mean macro MCC (0.3244) and outperformed weighted BCE on all five seeds (mean gain 0.0279, Holm-adjusted p = 0.0176). The difference from focal loss was inconclusive (adjusted p = 0.653). [Summary](part3/analysis/e3/20261201T091742Z/summary.csv) · [Paired comparisons](part3/analysis/e3/20261201T091742Z/paired_comparisons.csv)

## Tasks and results

There are two separate datasets from the [challenge data](https://huggingface.co/datasets/openadmet/cyp-challenge-train-test), one per task:

- **Regression** (`cyp-challenge-TRAIN_inhibition.csv`): pIC50 for CYP1A2, CYP2C9, CYP2D6 and CYP3A4. Leaderboard score: MA-ST-RAE, the soft-threshold relative absolute error averaged over the four enzymes (lower is better).
- **Classification** (`cyp-challenge-TRAIN_TDI.csv`): time-dependent inhibition (TDI) for CYP2D6 and CYP3A4. Leaderboard score: MCC, averaged over the two enzymes (higher is better).

Many molecules appear in both datasets; they are always in the same split for both tasks, so you can safely combine the tasks. Missing labels are ignored in the loss. Each run is saved in `runs/<task>/<model>/<timestamp>/` with the validation history, the best checkpoint, `test_metrics.json` and `test_predictions.csv`. Use the same splits for every model, choose settings on validation, and use the test split only for the final comparison.

## Leaderboard

The original challenge ends before this project starts, so we run our own leaderboard on this repo's test split: **https://khelverskovp.github.io/dtu-cyp-leaderboard/**. There is one board for regression and one for classification, each showing the best submission per team.

**How to submit**

1. Choose your final model on the **validation** set.
2. Take the `test_predictions.csv` from that run (`runs/<task>/<model>/<timestamp>/`).
3. [Open a submission](https://github.com/khelverskovp/dtu-cyp-leaderboard/issues/new?template=submission.yml) (needs a GitHub account): enter your team name, the task and a short model description, and drag the CSV into the form.
4. A bot comments your score on the issue within a few minutes and updates the leaderboard.

**Rules**

- **Fine-tune and tune on the validation set, never on the test set.** Choose models, hyperparameters and epochs by validation scores only. Submit test predictions only for models you have already chosen.
- **One submission per team per task per day** (Copenhagen time). Rejected submissions do not count.
- **Use the splits from `prepare_data.py` with the default seed.** Don't train on test molecules or look at their labels. `data/<task>/test.csv` contains the labels and the data is public, so the leaderboard relies on your honesty.
- **Use the same team name** for all of your team's submissions.

## Models and readouts

| `model=` | Input | Default readout |
|---|---|---|
| `atom_jepa` | 3D conformer → pretrained Atom-JEPA encoder (fine-tuned) | `mlp` |
| `morgan_mlp` | Morgan count fingerprint | `mlp` |
| `rdkit_mlp` | 200 normalized RDKit descriptors | `mlp` |
| `morgan_rdkit_mlp` | Both, concatenated | `mlp` |
| `morgan_rdkit_lgbm` | Both, concatenated | none (LightGBM) |

The MLP baselines follow those in the [Atom-JEPA repository](https://github.com/khelverskovp/atom-jepa). Any readout works with any neural model, e.g. `model=atom_jepa readout=linear`. `morgan_rdkit_lgbm` is a gradient-boosted tree baseline outside the epoch loop: one LightGBM model per enzyme, with early stopping on validation.

> **Extending the code is the core of the project.** Below is how to add your own readout head and your own model.

### Add your own readout

A readout maps a molecule embedding `[batch, in_dim]` to predictions `[batch, n_targets]`.

1. In `models/readouts.py`, write a class whose `__init__` takes `(in_dim, n_targets, **options)` and whose `forward(x)` returns the predictions. `MLPReadout` is a good template.
2. Register it in the same file: `READOUTS['my_readout'] = MyReadout`.
3. Add `conf/readout/my_readout.yaml` with `type: my_readout` and your options, e.g. `hidden_dim: 256`.
4. Use it with any model: `python finetune.py model=atom_jepa readout=my_readout`, or `bsub -env "MODEL=atom_jepa, OVERRIDES=readout=my_readout" < finetune.sh`.

### Add your own model

A model turns a batch of molecules into embeddings and passes them through a readout.

1. Create `models/my_model.py` with an `nn.Module` class. Copy `models/atom_jepa.py` as a template. It needs:
   - `__init__(cfg, readout, n_targets, data_dir, device)`: load your encoder and build the head with `build_readout(readout, embedding_dim, n_targets)`.
   - `loader(frame, targets, batch_size, shuffle)`: a `DataLoader` whose batches contain your inputs and the labels as `y`.
   - `forward(batch)`: returns predictions `[batch, n_targets]`.
   - `param_groups()`: parameters and learning rates for the optimizer.
   - `fit_preprocessing(train)`: anything fitted on the training set (can be empty).
2. Register it in `models/__init__.py`: `MODELS['my_model'] = MyModel`.
3. Add `conf/model/my_model.yaml`. Copy `conf/model/atom_jepa.yaml` and set `model.name: my_model`, `model.type: my_model`, your model's settings and the `train` settings.
4. Run it like the others: `bsub -env "MODEL=my_model, TASK=regression" < finetune.sh`.

Every model goes through the same training loop, metrics and test evaluation, so your results compare directly with the baselines.

## Notes

- Two molecules (`OCNT-0453746`, `OCNT-0453782`) are excluded because their SMILES have impossible stereochemistry, so no 3D conformer exists. Both only have a negative CYP3A4 TDI label.
- Atom-JEPA runs in fp32 by default, because V100 GPUs do not support bf16 natively. On L40s or A100s, `model.precision=bf16` is faster.
