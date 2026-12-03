"""E4 multiple-conformer experiment. Run from the repository root."""
import argparse
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part3.e4_conformers import verify_bank

LOSSES = {'regression': 'mae', 'classification': 'bce'}
SEEDS = range(42, 47)
INDEX = ROOT / 'part3/analysis/e3/20261201T091742Z/per_seed.csv'


def reference(rows, runs, task, seed):
    matches = [r for r in rows if (r['task'], r['loss'], int(r['seed'])) == (task, LOSSES[task], seed)]
    if len(matches) != 1 or matches[0]['status'] != 'complete':
        raise ValueError(f'Expected one complete E3 reference for {task}, seed {seed}')
    row = matches[0]
    source = runs / row['source_run']
    config = json.loads((source / 'config.json').read_text())
    metric = 'macro_ST-RAE' if task == 'regression' else 'macro_MCC'
    score = json.loads((source / 'validation_metrics.json').read_text())[metric]
    if (config['task'] != task or config['seed'] != seed or config['model']['type'] != 'atom_jepa'
            or config['train'].get('loss', 'bce' if task == 'classification' else 'mse') != LOSSES[task]
            or config['train']['epochs'] != int(row['observed_epochs'])
            or metric != row['metric'] or score != float(row['score'])):
        raise ValueError(f'E3 configuration or score differs from the index: {source}')
    if not (source / 'best.pt').is_file():
        raise FileNotFoundError(source / 'best.pt')
    with (source / 'validation_predictions.csv').open(newline='') as f:
        predictions = csv.DictReader(f)
        if (predictions.fieldnames != ['SMILES', 'Molecule_Name', *config['targets']]
                or sum(1 for _ in predictions) != config['preparation']['counts'][task]['val']):
            raise ValueError(f'Incomplete validation predictions in {source}')
    return row, source, config


def read_split(data, config, split):
    import pandas as pd

    path = data / config['task'] / f'{split}.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != config['split_sha256'][split]:
        raise ValueError(f'{path} differs from the split used for the E3 checkpoint')
    frame = pd.read_csv(path)
    return frame.loc[frame[config['targets']].notna().any(axis=1)].copy()


def evaluate_or_train(action, data, runs, row, source, cfg, frames, bank_hashes):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from finetune import MODELS, predict, save_validation, train_torch

    seed, task, targets = cfg['seed'], cfg['task'], cfg['targets']
    settings = {k: cfg[k] for k in ('task', 'seed', 'model', 'readout', 'train', 'device')}
    config = OmegaConf.create(settings)
    config.data = str(data)
    config.skip_test = True
    config.train.loss = LOSSES[task]
    config.model.e4_seed = seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    val = frames['val']
    out = runs / task / 'atom_jepa' / 'e4' / action / f'seed_{seed}'
    if out.exists():
        raise FileExistsError(out)
    if action == 'B':
        saved = torch.load(source / 'best.pt', map_location='cpu', weights_only=True)
        if (saved['epoch'] != int(row['best_epoch'])
                or any(saved['config'][k] != v for k, v in settings.items())):
            raise ValueError(f'Checkpoint metadata differs from E3 reference: {source}')
        model = MODELS['atom_jepa'](config.model, config.readout, len(targets), data, config.device)
        model.load_state_dict(saved['model'])
        loader = model.loader(val, targets, config.train.batch_size)
        predictions = predict(model, loader, task, saved['mean'].to(model.device), saved['std'].to(model.device))
    out.mkdir(parents=True, exist_ok=False)
    record = {**OmegaConf.to_container(config, resolve=True), 'arm': action,
              'e3_reference': row['source_run'], 'e3_best_epoch': int(row['best_epoch']),
              'targets': targets, 'split_sha256': {s: cfg['split_sha256'][s] for s in frames},
              'conformer_bank_sha256': bank_hashes, 'validation_conformers': 10}
    (out / 'config.json').write_text(json.dumps(record, indent=2))
    if action == 'C':
        predict_frame = train_torch(config, frames['train'], val, targets, task, data, out)
        predictions = predict_frame(val)
    save_validation(out, val, predictions, targets, task)
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['A', 'prepare', 'check', 'B', 'C'],
                        help='A exports E3 references, B evaluates E3 weights, C trains a new model')
    parser.add_argument('--task', choices=LOSSES)
    parser.add_argument('--seed', choices=SEEDS, type=int, help='B/C training or checkpoint seed')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--validation-only', action='store_true', help='prepare/check only the B geometries')
    parser.add_argument('--replay', action='store_true', help='prepare/check by regenerating every selected bank')
    parser.add_argument('--workers', type=int, default=1, help='parallel conformer preparation/check processes')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if (args.replay or args.validation_only) and args.action not in ('prepare', 'check'):
        parser.error('--replay and --validation-only apply to prepare/check')
    if args.action in ('B', 'C') and (args.task is None or args.seed is None):
        parser.error('Specify --task and --seed for each B/C run')
    if args.action not in ('B', 'C') and args.seed is not None:
        parser.error('--seed applies to B/C')
    if args.action == 'A' and args.task is not None:
        parser.error('A exports the ten references together')
    with INDEX.open(newline='') as f:
        rows = list(csv.DictReader(f))
    baseline = []
    for task in ([args.task] if args.task else LOSSES):
        refs = [reference(rows, args.runs, task, seed) for seed in ([args.seed] if args.seed else SEEDS)]
        row, source, cfg = refs[0]
        for r, _, c in refs:
            if any(c[k] != cfg[k] for k in ('model', 'train', 'readout', 'targets', 'split_sha256', 'preparation')):
                raise ValueError(f'{task} E3 configuration differs across seeds')
            baseline.append({k: r[k] for k in ('task', 'loss', 'seed', 'metric', 'score', 'best_epoch', 'source_run')})
        if args.action == 'A':
            continue
        splits = ('val',) if args.validation_only or args.action == 'B' else ('val', 'train')
        frames = {s: read_split(args.data, cfg, s) for s in splits}
        hashes = {}
        for split, frame in frames.items():
            molecules = dict(zip(frame.key, frame.SMILES))
            hashes[split] = verify_bank(args.data, molecules, cfg['preparation'],
                                        build=args.action == 'prepare', replay=args.replay, workers=args.workers)
            print(f'{task} {split}: {len(molecules)} molecules x 10, sha256={hashes[split]}', flush=True)
        if args.action in ('B', 'C'):
            evaluate_or_train(args.action, args.data, args.runs, row, source, cfg, frames, hashes)
    if args.action == 'A':
        path = ROOT / 'part3/analysis/e4/a_per_seed.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(baseline[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(baseline)
        print(path)


if __name__ == '__main__':
    main()
