"""Pretrained Atom-JEPA encoder with a readout head from models/readouts.py."""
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
        return DataLoader(Conformers(frame, self.folder, targets), batch_size=batch_size,
                          shuffle=shuffle, collate_fn=self.encoder.collate, num_workers=0)

    def param_groups(self):
        groups = [{'name': 'readout', 'params': list(self.readout.parameters()), 'lr': self.cfg.readout_lr}]
        # AdamW skips parameters with no gradient until the scheduled unfreeze.
        if not self.cfg.freeze_encoder:
            groups.append({'name': 'encoder', 'params': list(self.encoder.parameters()), 'lr': self.cfg.encoder_lr})
        return groups

    def forward(self, batch):
        return self.readout(self.encoder(batch))  # Differentiable forward; do NOT use encoder.embed().
