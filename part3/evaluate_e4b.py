"""Compare an archived E3 validation score with ten-conformer inference using the same weights."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from omegaconf import OmegaConf

from finetune import MODELS, e3_reference, predict, save_validation
from prepare_data import e4_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['regression', 'classification'])
    parser.add_argument('--seed', type=int, choices=range(42, 47))
    parser.add_argument('--runs', type=Path, help='Directory containing the E3 source runs')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path, help='New directory for E4B validation results')
    parser.add_argument('--device', help='Inference device (defaults to the archived setting)')
    parser.add_argument(
        '--export-a', type=Path, metavar='CSV',
        help='Export the ten original single-conformer reference scores and exit',
    )
    args = parser.parse_args()

    if args.export_a:
        if args.task or args.seed is not None or args.out:
            parser.error('--export-a exports all reference scores together')

        # E4A reuses the score recorded by E3 for each task and seed.
        fields = ['task', 'loss', 'seed', 'metric', 'score', 'best_epoch', 'source_run']
        rows = [
            e3_reference(task, seed, args.runs)[0]
            for task in ('regression', 'classification')
            for seed in range(42, 47)
        ]
        args.export_a.parent.mkdir(parents=True, exist_ok=True)
        with args.export_a.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        return

    if args.task is None or args.seed is None:
        parser.error('Specify --task and --seed for E4B')

    row, source, cfg = e3_reference(args.task, args.seed, args.runs)
    out = args.out or ROOT / 'runs' / args.task / 'atom_jepa/e4/B' / f'seed_{args.seed}'
    if out.exists():
        raise FileExistsError(out)

    # The comparison with E4A is paired by seed and checkpoint epoch.
    saved = torch.load(source / 'best.pt', map_location='cpu', weights_only=True)
    settings = {k: cfg[k] for k in ('task', 'seed', 'model', 'readout', 'train', 'device')}
    if (
        saved['epoch'] != int(row['best_epoch'])
        or any(saved['config'][k] != v for k, v in settings.items())
    ):
        raise ValueError(f'Checkpoint metadata differs from the E3 reference: {source}')

    targets = cfg['targets']
    val, digest = e4_split(
        args.data, args.task, 'val', targets, cfg['preparation'],
        expected_hash=cfg['split_sha256']['val'],
    )

    config = OmegaConf.create(settings)
    config.model.e4_seed = args.seed
    config.device = args.device or cfg['device']
    model = MODELS['atom_jepa'](
        config.model, config.readout, len(targets), args.data, config.device,
    )
    model.load_state_dict(saved['model'], strict=True)

    # The loader keeps each molecule's ten conformers together. predict() averages
    # their probabilities for classification or their scores in the original regression units.
    loader = model.loader(val, targets, config.train.batch_size)
    predictions = predict(
        model, loader, args.task,
        saved['mean'].to(model.device),
        saved['std'].to(model.device),
    )

    record = dict(
        OmegaConf.to_container(config, resolve=True),
        arm='B',
        data=str(args.data),
        skip_test=True,
        targets=targets,
        e3_reference=row['source_run'],
        e3_best_epoch=saved['epoch'],
        split_sha256={'val': cfg['split_sha256']['val']},
        conformer_bank_sha256={'val': digest},
        validation_conformers=10,
    )

    # Publish the run directory only once the predictions, metrics and config are on disk.
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / 'results'
        stage.mkdir()
        save_validation(stage, val, predictions, targets, args.task)
        (stage / 'config.json').write_text(json.dumps(record, indent=2))
        score = json.loads((stage / 'validation_metrics.json').read_text())[row['metric']]
        stage.rename(out)

    baseline = float(row['score'])
    print(
        f"{row['metric']} | E3 (1 conformer) {baseline:.6f} | "
        f"E4B (10) {score:.6f} | delta {score - baseline:+.6f}"
    )
    print(out)


if __name__ == '__main__':
    main()
