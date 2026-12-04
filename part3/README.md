# Part 3 · Fine-tuning Atom-JEPA to predict CYP inhibition

These experiments evaluate the Atom-JEPA 3D molecular encoder on regression and classification tasks. All configurations use the same training and validation molecules and the same five random seeds (42–46), so results can be compared seed by seed. The best checkpoint is the one with the lowest validation MA-ST-RAE for regression or the highest validation macro MCC for classification.

## Configuration changes and experiments

| Experiment | Question | New options and existing settings |
|---|---|---|
| **E1 · Encoder freezing** | When should the encoder weights start updating? | The existing `model.freeze_encoder` option freezes the encoder for the entire run. The new `model.freeze_encoder_epochs=5` setting trains only the prediction head for five epochs, then unfreezes the encoder at epoch 6. E1 compares this schedule with keeping the encoder frozen and fine-tuning it from epoch 1. |
| **E2.1 · Encoder learning rate** | Which learning rate works best after unfreezing? | E2.1 varies the existing `model.encoder_lr` across `1e-6`, `1e-5`, `3e-5`, `1e-4`, and `1e-3` after five frozen epochs. The head uses `model.readout_lr=1e-3` throughout. E1 supplies the reference runs at `1e-5`. |
| **E2.2 · Training duration** | How many epochs should classification use? | Each seed uses the existing `train.epochs` setting for a single 40-epoch run. Its history gives the best validation MCC reached by epochs 20, 30, and 40. |
| **E2.3 · Learning rate schedule** | Should the encoder learning rate decrease after unfreezing? | The new `train.scheduler` option supports `none` (constant rate), `cosine` (cosine decay), and `plateau` (a reduction when the validation metric stops improving). The plateau schedule uses `train.plateau_factor=0.5` and `train.plateau_patience=3`. The head learning rate stays constant. |
| **E3 · Loss function** | Which training objective works best for each task? | The new `train.loss` option adds `mae` and `huber` alongside `mse` for regression, and `weighted_bce` and `focal` alongside `bce` for classification. The `auto` setting preserves the original objectives, MSE for regression and BCE for classification. |
| **E4 · Multiple conformers** | Do multiple 3D geometries per molecule improve predictions? | The new `--e4` preparation option creates a set of ten conformers per molecule. E4 supports averaging predictions across all ten and sampling one conformer per molecule per training epoch. The protocol fixes the count at ten. |

Two changes apply across experiments. Setting `skip_test=true` ends each run after validation and reserves the test set for final evaluation. The HPC job now passes through the chosen `seed` at submission. The configuration already supported this parameter, but the original job command hard-coded `seed=42`. [Shared configuration](../conf/config.yaml) · [Atom-JEPA configuration](../conf/model/atom_jepa.yaml)

## E4 · Conformers during inference and training

Data preparation keeps the original conformer and generates nine additional geometries for each training and validation molecule. It stores all ten in `data/conformers_e4/`. [Data preparation](../prepare_data.py)

| Variant | Model weights | Validation prediction |
|---|---|---|
| **E4A** | Best E3 checkpoint for each seed | Reuse the archived score obtained with the original conformer. |
| **E4B** | Same checkpoint as E4A | Average ten predictions per molecule. For classification, average the probabilities before applying the 0.5 threshold. |
| **E4C** | New run from the pretrained encoder using the settings selected in E3 | Sample one conformer per molecule at each training epoch. Select the checkpoint using validation predictions averaged over all ten conformers. |

Comparing **E4B with E4A** measures the effect of averaging predictions while holding the weights fixed. Comparing **E4C with E4B** keeps the inference rule fixed and measures the combined effect of sampling conformers during training and selecting a checkpoint using ten-conformer validation. [E4B evaluation](evaluate_e4b.py) · [E4C configuration](../conf/experiment/e4c.yaml)

## Running on the DTU HPC cluster

From the repository root on the login node, submit `bsub < prepare_data.sh` once and wait for the job to finish. For **E4B and E4C**, then submit `bsub -env "E4_PREPARE=1" < prepare_data.sh` and wait for the ten-conformer cache to finish building. E4A reads the archived scores directly. [Environment setup](../README.md#setup)

| Experiment | Command from the repository root | Jobs submitted |
|---|---|---:|
| E1 | `bash part3/submit_e1.sh` | 30 GPU |
| E2.1 | `bash part3/submit_e2_1.sh` | 40 GPU |
| E2.2 | `bash part3/submit_e2_2.sh` | 5 GPU |
| E2.3 | `bash part3/submit_e2_3.sh` | 20 GPU |
| E3 | `bash part3/submit_e3.sh` | 20 GPU |
| E4A | `bash part3/submit_e4a.sh` | 1 CPU |
| E4B | `bash part3/submit_e4b.sh` | 10 GPU |
| E4C | `bash part3/submit_e4c.sh` | 10 GPU |

E2.3 reuses the constant-rate references from E1 and E2.2. E3 also reuses their MSE and BCE results, respectively. To run a single E4 regression job with seed 42 on a compute allocation, use the command for the variant you need.

```bash
python part3/evaluate_e4b.py --task regression --seed 42
python finetune.py +experiment=e4c task=regression seed=42
```
