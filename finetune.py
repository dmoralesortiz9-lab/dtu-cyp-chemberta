#!/usr/bin/env python3
"""Fine-tune one model (Atom-JEPA or a baseline) for regression OR classification.

Configured with Hydra (conf/), e.g. python finetune.py model=morgan_mlp task=classification"""
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
from omegaconf import OmegaConf
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import matthews_corrcoef, mean_absolute_error, r2_score, roc_auc_score, average_precision_score
from models import MODELS
from models.gbm import LightGBMModel
from prepare_data import REG, CLS, verify_bank


REGRESSION_LOSSES = {'mse': nn.functional.mse_loss, 'mae': nn.functional.l1_loss,
                     'huber': nn.functional.huber_loss}  # PyTorch's default delta is 1.
CLASSIFICATION_LOSSES = ('bce', 'weighted_bce', 'focal')


def training_pos_weight(train, targets, device):
    labels = train[targets]
    positives = labels.eq(1).sum()
    negatives = labels.eq(0).sum()
    if (positives.eq(0) | negatives.eq(0)).any():
        raise ValueError('Weighted BCE requires both classes per target in the training split')
    return torch.tensor((negatives / positives).to_numpy(), dtype=torch.float32, device=device)


def masked_loss(pred, y, task, mean, std, loss_name='auto', pos_weight=None):
    mask = torch.isfinite(y)
    if not mask.any():
        return None
    # Index BEFORE applying the loss: multiplying NaN losses by zero is not safe.
    if task == 'regression':
        criterion = REGRESSION_LOSSES['mse' if loss_name == 'auto' else loss_name]
        return criterion(pred[mask], ((y - mean) / std)[mask])
    logits, labels = pred[mask], y[mask]
    if loss_name == 'weighted_bce':
        if pos_weight is None:
            raise ValueError('Weighted BCE needs training-set positive weights')
        return nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=pos_weight.expand_as(y)[mask])
    if loss_name == 'focal':
        bce = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none')
        # For binary labels, 1 - p_t = 1 - exp(-BCE). expm1 retains precision for easy examples.
        return ((-torch.expm1(-bce)).square() * bce).mean()
    if loss_name not in ('auto', 'bce'):
        raise ValueError(f'Unsupported classification loss {loss_name!r}')
    return nn.functional.binary_cross_entropy_with_logits(logits, labels)


def metrics(frame, predictions, targets, task):
    result = {}
    for j, target in enumerate(targets):
        y = frame[target].to_numpy(dtype=float)
        mask = np.isfinite(y)
        y, pred = y[mask], predictions[mask, j]
        if not len(y):
            result[target] = {'n': 0, ('ST-RAE' if task == 'regression' else 'MCC'): None}
            continue
        if task == 'regression':
            low = frame[target + '_conf_low'].to_numpy(dtype=float)[mask]
            high = frame[target + '_conf_high'].to_numpy(dtype=float)[mask]
            if not (np.isfinite(low).all() and np.isfinite(high).all() and (low <= high).all()):
                raise ValueError(f'Invalid credible intervals for {target}')
            distance = lambda p: np.maximum(low - p, 0) + np.maximum(p - high, 0)
            denom = distance(y.mean()).sum()
            result[target] = {'MAE': float(mean_absolute_error(y, pred)),
                              'R2': float(r2_score(y, pred)) if len(y) > 1 else None,
                              'ST-RAE': float(distance(pred).sum() / denom) if denom > 0 else None,
                              'n': len(y)}
        else:
            both = len(np.unique(y)) == 2
            result[target] = {'MCC': float(matthews_corrcoef(y, pred >= .5)),
                              'AUROC': float(roc_auc_score(y, pred)) if both else None,
                              'AP': float(average_precision_score(y, pred)) if both else None,
                              'n': len(y), 'positive_fraction': float(y.mean())}
    primary = 'ST-RAE' if task == 'regression' else 'MCC'
    scores = [result[t][primary] for t in targets]
    # Do not silently omit an endpoint when reporting a macro score.
    result['macro_' + primary] = (float(np.mean(scores))
        if all(s is not None and np.isfinite(s) for s in scores) else None)
    return result


@torch.no_grad()
def predict(model, loader, task, mean, std):
    model.eval()
    out = []
    for batch in loader:
        p = model(batch)
        p = p * std + mean if task == 'regression' else p.sigmoid()
        out.append(p.float().cpu().numpy())
    values = np.concatenate(out)
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite predictions')
    views = getattr(loader.dataset, 'evaluation_conformers', 1)
    if views > 1:
        values = values.reshape(-1, views, values.shape[-1]).mean(axis=1)
    return values


def save_validation(out, val, predictions, targets, task):
    scores = metrics(val, predictions, targets, task)
    (out / 'validation_metrics.json').write_text(json.dumps(scores, indent=2))
    vp = val[['SMILES', 'Molecule_Name']].copy()
    vp[targets] = predictions
    vp.to_csv(out / 'validation_predictions.csv', index=False)


def train_torch(cfg, train, val, targets, task, data, out):
    """Trains a torch model with the epoch loop; returns a function frame -> predictions."""
    if cfg.train.epochs < 1 or cfg.train.batch_size < 1:
        raise ValueError('epochs and batch_size must be positive')
    loss_name = cfg.train.get('loss', 'auto')
    if loss_name == 'auto':
        loss_name = 'mse' if task == 'regression' else 'bce'
    choices = REGRESSION_LOSSES if task == 'regression' else CLASSIFICATION_LOSSES
    if loss_name not in choices:
        raise ValueError(f'Unknown {task} loss {loss_name!r}. Choose from {", ".join(choices)}')
    model = MODELS[cfg.model.type](cfg.model, cfg.readout, len(targets), data, cfg.device)
    model.fit_preprocessing(train)  # Feature scaling etc. is fitted on the training split ONLY.
    mean = torch.zeros(len(targets), device=model.device)
    std = torch.ones_like(mean)
    pos_weight = None
    if task == 'regression':
        # Fit scaling on the training fold ONLY, separately for each observed endpoint.
        mean = torch.tensor(train[targets].mean().to_numpy(), dtype=torch.float32, device=model.device)
        std = torch.tensor(train[targets].std(ddof=0).to_numpy(), dtype=torch.float32,
                           device=model.device).clamp_min(1e-6)
    elif loss_name == 'weighted_bce':
        pos_weight = training_pos_weight(train, targets, model.device)
        print('Training pos_weight:', dict(zip(targets, pos_weight.tolist())), flush=True)
    batch_size = cfg.train.batch_size
    train_loader = model.loader(train, targets, batch_size, shuffle=True)
    val_loader = model.loader(val, targets, batch_size)
    schedule = cfg.train.get('scheduler', 'none')
    if schedule not in ('none', 'cosine', 'plateau'):
        raise ValueError(f'Unknown encoder LR scheduler {schedule!r}')
    groups = model.param_groups()
    encoder_group = next((g for g in groups if g.get('name') == 'encoder'), None)
    schedule_encoder = encoder_group is not None and schedule != 'none'
    fixed_groups = [g for g in groups if g is not encoder_group] if schedule_encoder else groups
    optimizers = [torch.optim.AdamW(fixed_groups, weight_decay=cfg.train.weight_decay)]
    first_unfrozen = getattr(model, 'freeze_epochs', 0) + 1
    scheduler = None
    best = float('inf')
    for epoch in range(1, cfg.train.epochs + 1):
        if hasattr(train_loader.dataset, 'set_epoch'):
            train_loader.dataset.set_epoch(epoch)
        if hasattr(model, 'on_epoch_start'):
            model.on_epoch_start(epoch)
        if schedule_encoder and epoch == first_unfrozen:
            encoder_optimizer = torch.optim.AdamW([encoder_group], weight_decay=cfg.train.weight_decay)
            optimizers.append(encoder_optimizer)
            if schedule == 'cosine':
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    encoder_optimizer, T_max=cfg.train.epochs - epoch + 1)
            else:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    encoder_optimizer, mode='min' if task == 'regression' else 'max',
                    factor=cfg.train.plateau_factor, patience=cfg.train.plateau_patience)
        model.train()
        loss_sum, observed = 0., 0
        for batch in train_loader:
            y = batch['y'].to(model.device)
            loss = masked_loss(model(batch).float(), y, task, mean, std, loss_name, pos_weight)
            if loss is None:
                continue
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], cfg.train.grad_clip)
            for optimizer in optimizers:
                optimizer.step()
            n = int(torch.isfinite(y).sum())
            loss_sum += loss.item() * n
            observed += n
        score = metrics(val, predict(model, val_loader, task, mean, std), targets, task)
        primary = score['macro_ST-RAE' if task == 'regression' else 'macro_MCC']
        if primary is None:
            raise ValueError('Validation metric undefined; check endpoint coverage and split')
        selection = primary if task == 'regression' else -primary
        rates = {f"{g['name']}_lr": g['lr'] for g in groups if 'name' in g}
        if hasattr(model, 'encoder') and (encoder_group is None or epoch < first_unfrozen):
            rates['encoder_lr'] = 0.0
        record = {'epoch': epoch, 'train_loss': loss_sum / observed, **rates, **score}
        with (out / 'history.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        print(json.dumps(record), flush=True)
        if scheduler is not None:
            if schedule == 'plateau':
                scheduler.step(primary)
            else:
                scheduler.step()
        if selection < best:
            best = selection
            torch.save({'model': model.state_dict(), 'mean': mean, 'std': std,
                        'epoch': epoch, 'config': cfg_dict(cfg)}, out / 'best.pt')
    saved = torch.load(out / 'best.pt', map_location=model.device, weights_only=True)
    model.load_state_dict(saved['model'])
    mean, std = saved['mean'], saved['std']
    print(f'Best epoch: {saved["epoch"]}', flush=True)
    return lambda frame: predict(model, model.loader(frame, targets, batch_size), task, mean, std)


def cfg_dict(cfg):
    return OmegaConf.to_container(cfg, resolve=True)


def e3_reference(task, seed, runs=None):
    """Find the paired MAE/BCE run, including BCE references originally trained in E2."""
    root = Path(__file__).resolve().parent
    index = root / 'part3/analysis/e3/20261201T091742Z/per_seed.csv'
    loss = 'mae' if task == 'regression' else 'bce'
    with index.open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['task'] == task and
                int(r['seed']) == seed and r['loss'] == loss and r['status'] == 'complete']
    if len(rows) != 1:
        raise ValueError(f'Expected one complete E3 reference for {task}, seed {seed}')
    row = rows[0]
    source = (Path(runs) if runs else root / 'runs') / row['source_run']
    if runs is None and not source.exists():
        source = root / 'part3/runs' / row['source_run']
    cfg = json.loads((source / 'config.json').read_text())
    metric = 'macro_ST-RAE' if task == 'regression' else 'macro_MCC'
    score = json.loads((source / 'validation_metrics.json').read_text())[metric]
    if (cfg['task'] != task or cfg['seed'] != seed or cfg['model']['type'] != 'atom_jepa'
            or cfg['train'].get('loss', 'bce' if task == 'classification' else 'mse') != loss
            or cfg['train']['epochs'] != int(row['observed_epochs'])
            or row['metric'] != metric or score != float(row['score'])):
        raise ValueError(f'E3 configuration or score differs from the index: {source}')
    return row, source, cfg


@hydra.main(config_path='conf', config_name='config', version_base='1.3')
def main(cfg):
    if cfg.task not in ('regression', 'classification'):
        raise ValueError(f'Unknown task {cfg.task!r}')
    out = Path(HydraConfig.get().runtime.output_dir)
    data = Path(cfg.data)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    task = cfg.task
    targets = REG if task == 'regression' else CLS
    train_all = pd.read_csv(data / task / 'train.csv')
    val_all = pd.read_csv(data / task / 'val.csv')
    frame = pd.concat([train_all, val_all], ignore_index=True)
    train = train_all[train_all[targets].notna().any(axis=1)].copy()
    val = val_all[val_all[targets].notna().any(axis=1)].copy()
    if not len(train) or not len(val):
        raise ValueError('Empty train or validation set')
    if set(train_all.canonical_smiles) & set(val_all.canonical_smiles):
        raise ValueError('Exact molecule leakage between train and validation')
    for t in targets:
        if not train[t].notna().any() or not val[t].notna().any():
            raise ValueError(f'Missing train/validation labels for {t}')
        if task == 'classification':
            if not set(frame[t].dropna()).issubset({0, 1}):
                raise ValueError(f'Nonbinary labels: {t}')
            if train[t].nunique() != 2 or val[t].nunique() != 2:
                raise ValueError(f'{t} needs both classes in train and validation; revise split')
    config = cfg_dict(cfg)
    e4c = cfg.get('arm') == 'C'
    packages = ['torch', 'atom-jepa', 'rdkit', 'numpy', 'pandas', 'scikit-learn', 'hydra-core',
                'descriptastorus', 'lightgbm']
    config.update(targets=targets, output_dir=str(out),
                  versions={k: importlib.metadata.version(k) for k in packages},
                  preparation=json.loads((data / 'manifest.json').read_text()),
                  split_sha256={name: hashlib.sha256((data / task / f'{name}.csv').read_bytes()).hexdigest()
                                for name in (['train', 'val'] if e4c else ['train', 'val', 'test'])})
    if e4c:
        if cfg.model.type != 'atom_jepa' or not cfg.skip_test:
            raise ValueError('E4C requires Atom-JEPA and validation-only evaluation')
        row, _, reference = e3_reference(task, cfg.seed, cfg.e3_runs)
        if (reference['targets'] != targets or reference['preparation'] != config['preparation']
                or any(reference['split_sha256'][s] != config['split_sha256'][s] for s in ('train', 'val'))):
            raise ValueError('E4C requires the same prepared train and validation data as E3')
        config.update(e3_reference=row['source_run'], e3_best_epoch=int(row['best_epoch']),
                      validation_conformers=10, conformer_bank_sha256={
                          s: verify_bank(data, dict(zip(f.key, f.SMILES)), config['preparation'])
                          for s, f in [('train', train), ('val', val)]})
    with (out / 'config.json').open('x' if e4c else 'w') as f:
        json.dump(config, f, indent=2)
    frame[['Molecule_Name', 'key', 'split']].to_csv(out / 'split.csv', index=False)
    # Sanity baseline fitted on training labels only.
    baseline = np.tile(train[targets].mean().to_numpy(), (len(val), 1))
    (out / 'baseline_metrics.json').write_text(json.dumps(metrics(val, baseline, targets, task), indent=2))
    if cfg.model.type == 'lightgbm':
        model = LightGBMModel(cfg.model, data, cfg.seed)
        best = model.fit(train, val, targets, task, out)
        (out / 'best_iterations.json').write_text(json.dumps(best, indent=2))
        predict_frame = model.predict
    else:
        predict_frame = train_torch(cfg, train, val, targets, task, data, out)
    save_validation(out, val, predict_frame(val), targets, task)
    if cfg.skip_test:
        print('Skipping held-out test evaluation', flush=True)
        return
    # Only now load and evaluate the held-out labelled test split.
    test = pd.read_csv(data / task / 'test.csv')
    if not len(test):
        raise ValueError('Empty test set')
    if set(frame.canonical_smiles) & set(test.canonical_smiles):
        raise ValueError('Exact molecule leakage into the test split')
    predictions = predict_frame(test)
    test_scores = metrics(test, predictions, targets, task)
    (out / 'test_metrics.json').write_text(json.dumps(test_scores, indent=2))
    # Classification exports probabilities; metrics use a fixed 0.5 threshold.
    output = test[['SMILES', 'Molecule_Name']].copy()
    output[targets] = predictions
    output.to_csv(out / 'test_predictions.csv', index=False)
    print(f'Held-out test metrics: {test_scores}')

if __name__ == '__main__':
    main()
