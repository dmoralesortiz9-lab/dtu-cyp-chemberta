#!/usr/bin/env python3
"""Download the CYP regression and classification training data, generate conformers,
and split each task 70/15/15 (a molecule in both tasks gets the same split)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import urllib.request

import numpy as np
import pandas as pd
from atom_jepa.conformers import smiles_to_samples
from rdkit import Chem, rdBase
from sklearn.model_selection import GroupShuffleSplit

DATA_REVISION = '146282d2ce1532f1803679a834a9bec9dac1e482'
ATOM_JEPA_VERSION = importlib.metadata.version('atom-jepa')
REG = [f'{c}_pIC50_direct_inhibition' for c in ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']]
CLS = ['CYP2D6_is_TDI', 'CYP3A4_is_TDI']
FILES = ['cyp-challenge-TRAIN_inhibition.csv', 'cyp-challenge-TRAIN_TDI.csv']
TASK_LABELS = {'regression': REG, 'classification': CLS}


def conformer(job):
    key, smiles, folder, seed = job
    path = Path(folder) / f'{key}.npz'
    if path.exists():
        return key, ''
    try:
        # Use the original SMILES and the upstream defaults, without retries or centering.
        sample = smiles_to_samples(smiles, num_conformers=1, seed=seed, mmff_max_iters=500)[0]
        np.savez_compressed(path, z=sample['atomic_numbers'].numpy(),
                            pos=sample['node_coordinates'].numpy())
        return key, ''
    except Exception as exc:
        return key, str(exc)


def extra_seed(key, preparation_seed):
    digest = hashlib.sha256(f'e4:{preparation_seed}:{key}'.encode()).digest()
    return 1 + int.from_bytes(digest[:8], 'big') % (2**31 - 2)


def generate_e4_conformers(smiles, seed, z, first):
    samples = smiles_to_samples(smiles, num_conformers=9, seed=seed, mmff_max_iters=500)
    if len(samples) != 9 or any(not np.array_equal(s['atomic_numbers'].numpy(), z) for s in samples):
        raise ValueError('Conformer count or atom order differs from the original')
    return np.stack([first, *(s['node_coordinates'].numpy() for s in samples)])


def verify_bank(data, molecules, preparation, *, build=False, replay=False, workers=1):
    """Return a content fingerprint independent of NPZ compression and input row order."""
    protocol = preparation['config']
    if (protocol['protocol'] != 'atom-jepa-' + ATOM_JEPA_VERSION
            or protocol['rdkit'] != rdBase.rdkitVersion):
        raise ValueError('Use the Atom-JEPA and RDKit versions recorded in the E3 preparation')
    folder = data / 'conformers_e4'
    if build:
        folder.mkdir(exist_ok=True)
    entries = sorted(molecules.items())
    process = partial(molecule_digest, data=data, protocol=protocol, build=build, replay=replay)
    fingerprint = hashlib.sha256()
    if workers == 1:
        for entry in entries:
            fingerprint.update(process(entry))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for digest in pool.map(process, entries, chunksize=4):
                fingerprint.update(digest)
    return fingerprint.hexdigest()


def molecule_digest(entry, data, protocol, build, replay):
    key, smiles = entry
    folder = data / 'conformers_e4'
    if hashlib.sha256(smiles.encode()).hexdigest() != key:
        raise ValueError(f'SMILES does not match cache key {key}')
    path = folder / f'{key}.npz'
    seed = extra_seed(key, protocol['seed'])
    tag = f"e4-v1:{key}:{seed}:{protocol['protocol']}:{protocol['rdkit']}"
    try:
        with np.load(data / 'conformers' / path.name) as base:
            z, first = base['z'], base['pos']
        if build and not path.exists():
            pos = generate_e4_conformers(smiles, seed, z, first)
            validate_e4_conformers(z, pos, first)
            with NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as tmp:
                tmp_path = tmp.name
            try:
                np.savez_compressed(tmp_path, z=z, pos=pos, protocol=tag)
                os.replace(tmp_path, path)
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
        with np.load(path) as bank:
            if bank['protocol'].item() != tag or not np.array_equal(z, bank['z']):
                raise ValueError('Incompatible generator or atomic numbers')
            pos = bank['pos']
        validate_e4_conformers(z, pos, first)
        if replay and not np.array_equal(pos, generate_e4_conformers(smiles, seed, z, first)):
            raise ValueError('Seeded regeneration differs')
    except Exception as exc:
        raise ValueError(f'E4 conformer verification failed for {key}: {exc}') from exc
    fingerprint = hashlib.sha256(tag.encode())
    fingerprint.update(z.tobytes())
    fingerprint.update(pos.tobytes())
    return fingerprint.digest()


def validate_e4_conformers(z, pos, first):
    if (z.ndim != 1 or not z.size or pos.shape != (10, z.size, 3)
            or not np.isfinite(pos).all() or not np.array_equal(pos[0], first)):
        raise ValueError('Expected ten finite geometries with the original conformer in slot zero')


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f'Invalid SMILES: {smiles}')
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def assign_splits(frame, seed, val_fraction=.15, test_fraction=.15):
    # Canonical duplicates stay together, including across the two task tables.
    n_groups = frame.canonical_smiles.nunique()
    n_test = max(1, round(n_groups * test_fraction))
    n_val = max(1, round(n_groups * val_fraction))
    if n_groups <= n_test + n_val:
        raise ValueError('Not enough distinct molecules for three nonempty splits')
    split = GroupShuffleSplit(n_splits=1, test_size=n_test, random_state=seed)
    development, test = next(split.split(frame, groups=frame.canonical_smiles))
    dev = frame.iloc[development]
    split = GroupShuffleSplit(n_splits=1, test_size=n_val,
                              random_state=seed + 1)
    _, val = next(split.split(dev, groups=dev.canonical_smiles))
    frame = frame.copy()
    frame['split'] = 'train'
    frame.loc[frame.index[test], 'split'] = 'test'
    frame.loc[frame.index[development[val]], 'split'] = 'val'
    return frame


def e4_split(data, task, split, targets, preparation, *, build=False, replay=False,
             workers=1, expected_hash=None):
    path = data / task / f'{split}.csv'
    if expected_hash is not None and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f'{path} differs from the split used for the E3 checkpoint')
    frame = pd.read_csv(path)
    frame = frame.loc[frame[targets].notna().any(axis=1)].copy()
    molecules = dict(zip(frame.key, frame.SMILES))
    fingerprint = verify_bank(data, molecules, preparation, build=build, replay=replay, workers=workers)
    print(f'{task} {split}: {len(molecules)} molecules x 10, sha256={fingerprint}', flush=True)
    return frame, fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data'))
    e4_mode = p.add_mutually_exclusive_group()
    e4_mode.add_argument('--e4', action='store_true',
                         help='Add nine conformers to each prepared train/validation molecule in --out')
    e4_mode.add_argument('--e4-check', action='store_true', help='Verify an existing ten-conformer cache')
    p.add_argument('--validation-only', action='store_true', help='Only process E4 validation molecules')
    p.add_argument('--replay', action='store_true', help='Regenerate E4 geometries to check exact agreement')
    p.add_argument('--raw-dir', type=Path, help='Folder containing the two labelled CSVs')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--val-fraction', type=float, default=.15)
    p.add_argument('--test-fraction', type=float, default=.15)
    p.add_argument('--limit', type=int, help='Small preparation smoke test only: first N rows')
    args = p.parse_args()
    if (args.workers < 1 or not 0 <= args.seed < 2**31 - 1 or
        min(args.val_fraction, args.test_fraction) <= 0 or
        args.val_fraction + args.test_fraction >= 1 or
        (args.limit is not None and args.limit < 3)):
        p.error('Use positive fractions summing to < 1, workers >= 1, limit >= 3 and a valid seed')
    manifest_path = args.out / 'manifest.json'
    if (args.validation_only or args.replay) and not (args.e4 or args.e4_check):
        p.error('--validation-only and --replay require --e4 or --e4-check')
    if args.e4 or args.e4_check:
        if not manifest_path.is_file():
            p.error(f'Run the initial preparation in {args.out} before using --e4')
        manifest = json.loads(manifest_path.read_text())
        for task, targets in TASK_LABELS.items():
            for split in (('val',) if args.validation_only else ('train', 'val')):
                e4_split(args.out, task, split, targets, manifest, build=args.e4,
                         replay=args.replay, workers=args.workers)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    config = {'data_revision': DATA_REVISION, 'seed': args.seed,
              'val_fraction': args.val_fraction, 'test_fraction': args.test_fraction,
              'limit': args.limit, 'rdkit': rdBase.rdkitVersion,
              'protocol': 'atom-jepa-' + ATOM_JEPA_VERSION}
    if manifest_path.exists() and json.loads(manifest_path.read_text())['config'] != config:
        raise ValueError('Settings or conformer protocol changed; use a NEW --out directory')
    raw = args.raw_dir or args.out / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = raw / name
        if not path.exists():
            if args.raw_dir:
                raise FileNotFoundError(path)
            url = f'https://huggingface.co/datasets/openadmet/cyp-challenge-train-test/resolve/{DATA_REVISION}/{name}'
            with urllib.request.urlopen(url, timeout=120) as response:
                content = response.read()
            path.write_bytes(content)
    hashes = {name: hashlib.sha256((raw / name).read_bytes()).hexdigest() for name in FILES}
    if manifest_path.exists() and json.loads(manifest_path.read_text())['sha256'] != hashes:
        raise ValueError('Raw files changed; use a new --out directory')
    manifest_path.write_text(json.dumps({'config': config, 'sha256': hashes}, indent=2))
    reg, cls = [pd.read_csv(raw / f) for f in FILES]
    for frame in (reg, cls):
        if frame.Molecule_Name.isna().any() or not frame.Molecule_Name.is_unique:
            raise ValueError('Missing or duplicate Molecule_Name')
    # Use regression labels from its table and released TDI labels from its own table.
    frame = reg.merge(cls[['Molecule_Name', 'SMILES'] + CLS], on=['Molecule_Name', 'SMILES'],
                      how='outer', validate='one_to_one')
    if not frame.Molecule_Name.is_unique:
        raise ValueError('Inconsistent SMILES for a molecule across the two tables')
    for col in CLS:
        mapping = {'true': 1., 'false': 0., '1': 1., '0': 0., '1.0': 1., '0.0': 0.}
        values = frame[col].astype(str).str.lower()
        if (frame[col].notna() & ~values.isin(mapping)).any():
            raise ValueError(f'Unexpected boolean values in {col}')
        frame[col] = values.map(mapping)
    frame = frame[frame[REG + CLS].notna().any(axis=1)].copy()
    if args.limit:
        frame = frame.head(args.limit).copy()
    frame['canonical_smiles'] = frame.SMILES.map(canonical)
    # Raw-SMILES cache keys preserve the exact input and atom ordering of the pipeline.
    frame['key'] = frame.SMILES.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    folder = args.out / 'conformers'
    folder.mkdir(exist_ok=True)
    unique = frame.drop_duplicates('key')
    work = [(r.key, r.SMILES, str(folder), args.seed) for r in unique.itertuples()]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(conformer, work), 1):
            results.append(result)
            if i % 100 == 0:
                print(f'Conformers {i}/{len(work)}', flush=True)
    report = pd.DataFrame(results, columns=['key', 'error'])
    report.to_csv(args.out / 'conformer_report.csv', index=False)
    failed = set(report.loc[report.error != '', 'key'])
    frame[frame.key.isin(failed)].to_csv(args.out / 'excluded_conformer_failures.csv', index=False)
    frame = frame[~frame.key.isin(failed)].reset_index(drop=True)
    # Splits are assigned over both tasks together, then each task gets its own dataset.
    frame = assign_splits(frame, args.seed, args.val_fraction, args.test_fraction)
    extra = ['canonical_smiles', 'key', 'split']
    columns = {'regression': list(reg.columns) + extra,
               'classification': ['Molecule_Name', 'SMILES'] + CLS + extra}
    counts = {}
    for task, labels in TASK_LABELS.items():
        data = frame[frame[labels].notna().any(axis=1)][columns[task]]
        (args.out / task).mkdir(exist_ok=True)
        for split in ['train', 'val', 'test']:
            data[data.split == split].to_csv(args.out / task / f'{split}.csv', index=False)
        counts[task] = data.split.value_counts().to_dict()
    manifest = {'config': config, 'sha256': hashes, 'counts': counts, 'failed_conformers': len(failed)}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
