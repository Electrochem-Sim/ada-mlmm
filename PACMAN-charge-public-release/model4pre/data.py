from __future__ import print_function, division
import os
import json
import functools
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


def get_data_loader(dataset, collate_fn, batch_size=64, num_workers=0, pin_memory=False, prefetch_factor=2, shuffle=False):
    """
    Get a DataLoader for the dataset.

    Memory-safe changes for MD/PACMAN inference:
      1. Default shuffle=False because charge prediction uses a single current structure.
      2. prefetch_factor is only passed when num_workers > 0. Passing it with
         num_workers=0 can fail in some PyTorch versions and is unnecessary.
    """
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
    )
    if num_workers and num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
        kwargs["persistent_workers"] = False
    return DataLoader(dataset, **kwargs)


def collate_pool(dataset_list):
    """
    Collate function for pooling data from multiple samples.
    """
    batch_atom_fea = []
    batch_nbr_fea = []
    batch_nbr_fea_idx1 = []
    batch_nbr_fea_idx2 = []
    batch_num_nbr = []
    crystal_atom_idx = []
    batch_pos = []
    batch_dij_ = []
    base_idx = 0

    for i, ((atom_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbr, dij_), pos) in enumerate(dataset_list):
        n_i = atom_fea.shape[0]
        batch_atom_fea.append(atom_fea)
        batch_nbr_fea.append(nbr_fea)
        batch_dij_.append(dij_)
        tt1 = np.asarray(nbr_fea_idx1, dtype=np.int64) + base_idx
        tt2 = np.asarray(nbr_fea_idx2, dtype=np.int64) + base_idx
        batch_nbr_fea_idx1.append(torch.as_tensor(tt1, dtype=torch.long))
        batch_nbr_fea_idx2.append(torch.as_tensor(tt2, dtype=torch.long))
        batch_num_nbr.append(num_nbr)
        crystal_atom_idx.append(torch.full((n_i,), i, dtype=torch.long))
        batch_pos.append(pos)
        base_idx += n_i

    return (torch.cat(batch_atom_fea, dim=0), torch.cat(batch_nbr_fea, dim=0),
            torch.cat(batch_nbr_fea_idx1, dim=0), torch.cat(batch_nbr_fea_idx2, dim=0),
            torch.cat(batch_num_nbr, dim=0), torch.cat(crystal_atom_idx, dim=0), torch.cat(batch_dij_, dim=0),
            torch.cat(batch_pos, dim=0))


class GaussianDistance(object):
    """Gaussian distance expansion for neighbor distances."""
    def __init__(self, dmin, dmax, step, var=None):
        assert dmin < dmax
        assert dmax - dmin > step
        self.filter = np.arange(dmin, dmax + step, step)
        if var is None:
            var = step
        self.var = var

    def expand(self, distances):
        distances = np.asarray(distances, dtype=np.float32)
        return np.exp(-(distances[..., np.newaxis] - self.filter) ** 2 / self.var ** 2).astype(np.float32, copy=False)


class AtomInitializer(object):
    """Base class for atom feature initialization."""
    def __init__(self, atom_types):
        self.atom_types = set(atom_types)
        self._embedding = {}

    def get_atom_fea(self, atom_type):
        return self._embedding[atom_type]

    def load_state_dict(self, state_dict):
        self._embedding = state_dict
        self.atom_types = set(self._embedding.keys())
        self._decodedict = {idx: atom_type for atom_type, idx in self._embedding.items()}

    def state_dict(self):
        return self._embedding

    def decode(self, idx):
        if not hasattr(self, '_decodedict'):
            self._decodedict = {idx: atom_type for atom_type, idx in self._embedding.items()}
        return self._decodedict[idx]


class AtomCustomJSONInitializer(AtomInitializer):
    """Atom initializer that loads features from JSON file."""
    def __init__(self, elem_embedding_file):
        if not os.path.isabs(elem_embedding_file) and not os.path.isfile(elem_embedding_file):
            elem_embedding_file = os.path.join(os.path.dirname(__file__), 'atom_init.json')

        elem_embedding = json.load(open(elem_embedding_file))
        elem_embedding = {int(key): value for key, value in elem_embedding.items()}
        atom_types = set(elem_embedding.keys())
        super(AtomCustomJSONInitializer, self).__init__(atom_types)

        for key in range(101):
            zz = np.zeros((101,), dtype=np.float32)
            zz[key] = 1.0
            self._embedding[key] = zz.reshape(1, -1)


class CIFData(Dataset):
    """Dataset class for one current structure.

    Important memory fix:
      The old version used @functools.lru_cache(maxsize=None) on __getitem__.
      That is not appropriate for MD because each prediction uses a new geometry.
      Removing it prevents old graph tensors from being retained through Dataset objects.
    """
    def __init__(self, crystal_data, pos, radius=6, dmin=0, step=0.2, atom_init_file=None):
        self.crystal_data = crystal_data
        self.pos = np.asarray(pos, dtype=np.float32)
        self.radius = radius

        if atom_init_file is None:
            atom_init_file = os.path.join(os.path.dirname(__file__), 'atom_init.json')
        elif not os.path.isabs(atom_init_file) and not os.path.isfile(atom_init_file):
            atom_init_file = os.path.join(os.path.dirname(__file__), 'atom_init.json')

        self.ari = AtomCustomJSONInitializer(atom_init_file)
        self.gdf = GaussianDistance(dmin=dmin, dmax=self.radius, step=step)

    def __len__(self):
        return 1

    def __getitem__(self, _):
        nums = np.asarray(self.crystal_data['numbers'], dtype=np.int64)
        atom_fea = np.vstack([self.ari.get_atom_fea(int(nn)) for nn in nums]).astype(np.float32, copy=False)

        pos = self.pos
        index1 = np.asarray(self.crystal_data['index1'], dtype=np.int64)
        index2 = np.asarray(self.crystal_data['index2'], dtype=np.int64)
        dij = np.asarray(self.crystal_data['dij'], dtype=np.float32)
        num_nbr = np.asarray(self.crystal_data['nn_num'], dtype=np.float32)
        nbr_fea = self.gdf.expand(dij)

        atom_fea = torch.as_tensor(atom_fea, dtype=torch.float32)
        nbr_fea = torch.as_tensor(nbr_fea, dtype=torch.float32)
        nbr_fea_idx1 = torch.as_tensor(index1, dtype=torch.long)
        nbr_fea_idx2 = torch.as_tensor(index2, dtype=torch.long)
        num_nbr = torch.as_tensor(num_nbr, dtype=torch.float32)
        dij_ = torch.as_tensor(dij, dtype=torch.float32)
        pos = torch.as_tensor(pos, dtype=torch.float32)

        return (atom_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbr, dij_), pos
