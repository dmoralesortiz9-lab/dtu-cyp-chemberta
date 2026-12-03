"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from atom_jepa import AtomJEPA
from models.readouts import build_readout


class Conformers(Dataset):
    def __init__(self, frame, folder, targets):
        self.frame, self.folder = frame.reset_index(drop=True), folder
        self.y = frame.reindex(columns=targets).to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        with np.load(self.folder / f'{self.frame.iloc[i].key}.npz') as d:
            return {'atomic_numbers': torch.tensor(d['z'], dtype=torch.long),
                    'node_coordinates': torch.tensor(d['pos'], dtype=torch.float32),
                    'y': torch.tensor(self.y[i])}


class MultipleConformers(Conformers):
    """Train on one seeded view per row, or enumerate all views in molecule order."""
    def __init__(self, frame, folder, targets, seed, training):
        super().__init__(frame, folder, targets)
        self.seed = seed
        self.training_views = training
        self.evaluation_conformers = 1 if training else 10
        self.epoch = 1
        self.last_key = None

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.frame) * self.evaluation_conformers

    def __getitem__(self, i):
        row, slot = divmod(i, self.evaluation_conformers)
        key = self.frame.iloc[row].key
        if self.training_views:
            digest = hashlib.sha256(f'{self.seed}:{self.epoch}:{key}'.encode()).digest()
            slot = int.from_bytes(digest[:8], 'big') % 10
        if self.last_key != key:
            with np.load(self.folder / f'{key}.npz') as d:
                self.z, self.positions = d['z'], d['pos']
            self.last_key = key
        return {'atomic_numbers': torch.tensor(self.z, dtype=torch.long),
                'node_coordinates': torch.tensor(self.positions[slot], dtype=torch.float32),
                'y': torch.tensor(self.y[row])}


class AtomJEPAModel(nn.Module):
    def __init__(self, cfg, readout, n_targets, data_dir, device):
        super().__init__()
        self.cfg, self.folder = cfg, data_dir / 'conformers'
        self.freeze_epochs = cfg.get('freeze_encoder_epochs', 0)
        if type(self.freeze_epochs) is not int or self.freeze_epochs < 0:
            raise ValueError('freeze_encoder_epochs must be a nonnegative integer')
        if cfg.freeze_encoder and self.freeze_epochs:
            raise ValueError('Set freeze_encoder=false to use freeze_encoder_epochs')
        self.encoder = AtomJEPA.from_pretrained(cfg.checkpoint, device=device,
                                                precision=cfg.precision, cuequivariance=False)
        self._set_encoder_frozen(cfg.freeze_encoder or self.freeze_epochs > 0)
        self.readout = build_readout(readout, self.encoder.embedding_dim, n_targets).to(self.encoder.device)

    @property
    def device(self):
        return self.encoder.device

    def _set_encoder_frozen(self, frozen):
        self.encoder_frozen = frozen
        self.encoder.set_grad_checkpointing(not frozen)
        self.encoder.requires_grad_(not frozen)
        self.encoder.train(self.training and not frozen)

    def on_epoch_start(self, epoch):
        if self.freeze_epochs and epoch == self.freeze_epochs + 1:
            self._set_encoder_frozen(False)
            print(f'Unfreezing Atom-JEPA encoder at epoch {epoch}', flush=True)

    def train(self, mode=True):
        super().train(mode)
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def fit_preprocessing(self, train):
        pass

    def loader(self, frame, targets, batch_size, shuffle=False):
        if 'e4_seed' in self.cfg:
            dataset = MultipleConformers(frame, self.folder.with_name('conformers_e4'),
                                         targets, self.cfg.e4_seed, training=shuffle)
        else:
            dataset = Conformers(frame, self.folder, targets)
        return DataLoader(dataset, batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'name': 'readout', 'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        # AdamW skips parameters with no gradient until the scheduled unfreeze.
        if not self.cfg.freeze_encoder:
            groups.append({'name': 'encoder', 'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
