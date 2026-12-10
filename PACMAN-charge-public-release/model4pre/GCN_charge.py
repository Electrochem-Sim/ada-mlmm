from __future__ import print_function, division
import gc
import numpy as np
import torch
import torch.nn as nn


class ConvLayer(nn.Module):
    def __init__(self, atom_fea_len, nbr_fea_len):
        super(ConvLayer, self).__init__()
        self.atom_fea_len = atom_fea_len
        self.nbr_fea_len = nbr_fea_len
        self.tanh_e = nn.Tanh()
        self.tanh_v = nn.Tanh()
        self.bn_v = nn.BatchNorm1d(self.atom_fea_len)
        self.phi_e = nn.Sequential(
            nn.Linear(2 * self.atom_fea_len + self.nbr_fea_len, self.atom_fea_len),
            nn.LeakyReLU(0.2),
            nn.Linear(self.atom_fea_len, self.atom_fea_len),
            nn.LeakyReLU(0.2),
            nn.Linear(self.atom_fea_len, self.atom_fea_len),
        )
        self.phi_v = nn.Sequential(
            nn.Linear(2 * self.atom_fea_len, self.atom_fea_len),
            nn.LeakyReLU(0.2),
            nn.Linear(self.atom_fea_len, self.atom_fea_len),
            nn.LeakyReLU(0.2),
            nn.Linear(self.atom_fea_len, self.atom_fea_len),
        )

    def forward(self, atom_in_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbrs, crystal_atom_idx):
        # Memory/device fix:
        # Do not create tensors with global .cuda() checks. Always allocate on the
        # same device and dtype as the input tensor. This allows CPU-only PACMAN
        # worker mode even when a GPU exists on the node.
        N, M = atom_in_fea.shape
        device = atom_in_fea.device
        dtype = atom_in_fea.dtype

        atom_nbr_fea1 = atom_in_fea[nbr_fea_idx1, :]
        atom_nbr_fea2 = atom_in_fea[nbr_fea_idx2, :]
        nbr_num_fea = num_nbrs[nbr_fea_idx1].view(-1, 1).clamp_min(1.0)
        total_nbr_fea = torch.cat([atom_nbr_fea1, atom_nbr_fea2, nbr_fea], dim=1)

        ek = self.phi_e(total_nbr_fea)
        rho_e_v = torch.zeros((N, M), device=device, dtype=dtype).scatter_add_(
            0, nbr_fea_idx1.view(-1, 1).repeat(1, M), ek / nbr_num_fea
        )

        total_node_fea = torch.cat([atom_in_fea, rho_e_v], dim=1)
        vi = self.phi_v(total_node_fea)
        vi = self.bn_v(vi)

        ek = nbr_fea + ek
        vi = atom_in_fea + vi

        ek_sum = torch.zeros((N, M), device=device, dtype=dtype).scatter_add_(
            0, nbr_fea_idx1.view(-1, 1).repeat(1, M), ek / nbr_num_fea
        )

        Ncrys = torch.unique(crystal_atom_idx.view(-1, 1)).shape[0]
        atom_nbr_fea = torch.cat([vi, ek_sum], dim=1)
        global_fea = torch.zeros((Ncrys, 2 * M), device=device, dtype=dtype).scatter_add_(
            0, crystal_atom_idx.view(-1, 1).repeat(1, 2 * M), atom_nbr_fea
        )
        return ek, vi, global_fea, atom_nbr_fea


class SemiFullGN(nn.Module):
    def __init__(self, orig_atom_fea_len, nbr_fea_len, atom_fea_len, n_conv, n_feature):
        super(SemiFullGN, self).__init__()
        self.node_embedding = nn.Linear(orig_atom_fea_len, atom_fea_len)
        self.edge_embedding = nn.Linear(nbr_fea_len, atom_fea_len)
        self.convs = nn.ModuleList([
            ConvLayer(atom_fea_len=atom_fea_len, nbr_fea_len=atom_fea_len)
            for _ in range(n_conv)
        ])
        self.feature_embedding = nn.Sequential(nn.Linear(n_feature, 512))
        self.atom_nbr_fea_embedding = nn.Sequential(nn.Linear(2 * atom_fea_len, 128))
        self.phi_pos = nn.Sequential(
            nn.Linear(512 + 128, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(64, 512, 3, stride=1, padding=0), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 512, 3, stride=1, padding=0), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 256, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.Conv1d(256, 256, 3, stride=1, padding=1), nn.LeakyReLU(0.2),
            nn.Conv1d(256, 1, kernel_size=4, stride=1, padding=0),
        )
        self.cell_embedding = nn.Sequential(nn.Linear(9, 128))  # preserved for checkpoint compatibility

    def _model_device(self):
        return next(self.parameters()).device

    def forward(self, atom_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbrs, atom_idx, structure_feature):
        # Device fix:
        # Old code used "x.cuda() if torch.cuda.is_available() else x", which forces
        # GPU use whenever CUDA exists. That breaks CPU-only PACMAN worker mode and
        # can also create GPU memory accumulation during long MD.
        device = self._model_device()
        atom_fea = atom_fea.to(device=device, non_blocking=True)
        nbr_fea = nbr_fea.to(device=device, non_blocking=True)
        nbr_fea_idx1 = nbr_fea_idx1.to(device=device, non_blocking=True)
        nbr_fea_idx2 = nbr_fea_idx2.to(device=device, non_blocking=True)
        num_nbrs = num_nbrs.to(device=device, non_blocking=True)
        atom_idx = atom_idx.to(device=device, non_blocking=True)
        structure_feature = structure_feature.to(device=device, non_blocking=True)

        atom_fea = self.node_embedding(atom_fea)
        nbr_fea = self.edge_embedding(nbr_fea)

        for conv_func in self.convs:
            nbr_fea, atom_fea, _, atom_nbr_fea = conv_func(
                atom_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbrs, atom_idx
            )

        feature = structure_feature[atom_idx]
        feature = self.feature_embedding(feature)
        atom_nbr_fea = self.atom_nbr_fea_embedding(atom_nbr_fea)
        final_feature = torch.cat((atom_nbr_fea, feature), dim=-1)
        charge = self.phi_pos(final_feature)
        charge = charge.view(charge.shape[0], 64, 8)
        charge = self.conv(charge).squeeze()
        return charge


def predict_charge_numpy(model, batch, structure_feature, clear_cuda_cache=False):
    """
    Safe one-shot charge prediction helper for AP/MLMM.

    Returns a detached CPU numpy array, so the MD engine never keeps PyTorch
    tensors or autograd graphs alive.
    """
    model.eval()
    with torch.inference_mode():
        atom_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbrs, atom_idx, _dij, _pos = batch
        charge = model(atom_fea, nbr_fea, nbr_fea_idx1, nbr_fea_idx2, num_nbrs, atom_idx, structure_feature)
        charge_np = charge.detach().cpu().numpy().astype(np.float64, copy=True)

    del charge
    gc.collect()
    if clear_cuda_cache and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return charge_np
