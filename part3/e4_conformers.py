"""Build and audit the E4 conformer bank alongside the original single-view cache."""
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from tempfile import NamedTemporaryFile

import numpy as np


def extra_seed(key, preparation_seed):
    digest = hashlib.sha256(f'e4:{preparation_seed}:{key}'.encode()).digest()
    return 1 + int.from_bytes(digest[:8], 'big') % (2**31 - 2)


def generate(smiles, seed, z, first):
    from atom_jepa.conformers import smiles_to_samples

    samples = smiles_to_samples(smiles, num_conformers=9, seed=seed, mmff_max_iters=500)
    if len(samples) != 9 or any(not np.array_equal(s['atomic_numbers'].numpy(), z) for s in samples):
        raise ValueError('Conformer count or atom order differs from the original')
    return np.stack([first, *(s['node_coordinates'].numpy() for s in samples)])


def verify_bank(data, molecules, preparation, *, build=False, replay=False, workers=1):
    """Return a content fingerprint independent of NPZ compression and input row order."""
    from importlib.metadata import version
    from rdkit import rdBase

    protocol = preparation['config']
    if (protocol['protocol'] != 'atom-jepa-' + version('atom-jepa')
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
            pos = generate(smiles, seed, z, first)
            validate(z, pos, first)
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
        validate(z, pos, first)
        if replay and not np.array_equal(pos, generate(smiles, seed, z, first)):
            raise ValueError('Seeded regeneration differs')
    except Exception as exc:
        raise ValueError(f'E4 conformer verification failed for {key}: {exc}') from exc
    fingerprint = hashlib.sha256(tag.encode())
    fingerprint.update(z.tobytes())
    fingerprint.update(pos.tobytes())
    return fingerprint.digest()


def validate(z, pos, first):
    if (z.ndim != 1 or not z.size or pos.shape != (10, z.size, 3)
            or not np.isfinite(pos).all() or not np.array_equal(pos[0], first)):
        raise ValueError('Expected ten finite geometries with the original conformer in slot zero')
