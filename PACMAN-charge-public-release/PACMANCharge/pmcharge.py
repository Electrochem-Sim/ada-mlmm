"""Portable version of the supplied predict(atoms, charge_type, chkpt) wrapper.

The supplied per-call, freshly initialized GCN encoder policy is retained. This
compatibility adapter does not turn that encoder into a pretrained encoder.
"""

import io
import logging
import os
from pathlib import Path
import pickle
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_NOTICE_ISSUED = False
_CONFIG = {}
_CHARGE_DIRECTORIES = {"DDEC6": "best_ddec/ddec", "BADER": "best_bader/bader",
                       "CM5": "best_cm5/cm5", "REPEAT": "best_repeat/repeat"}


def configure(root=None, model_path=None, normalizer_path=None, atom_init=None, force_cpu=None):
    """Accept effective engine settings, including JSON overrides, without changing the API."""
    _CONFIG.clear()
    _CONFIG.update(root=root, model=model_path, normalizer=normalizer_path,
                   atom_init=atom_init, force_cpu=force_cpu)


def asset_paths(charge_type="DDEC6"):
    """Resolve model assets independently of the process working directory."""
    kind = str(charge_type).upper()
    if kind not in _CHARGE_DIRECTORIES:
        raise ValueError(f"Unsupported charge_type: {charge_type!r}")
    root = Path(_CONFIG.get("root") or os.environ.get("PACMAN_ROOT") or _ROOT).expanduser().resolve()
    default_model = root / "pth" / (_CHARGE_DIRECTORIES[kind] + ".pth")
    model = Path(_CONFIG.get("model") or os.environ.get("PMCHARGE_MODEL_PATH") or default_model).expanduser().resolve()
    normalizer = Path(_CONFIG.get("normalizer") or os.environ.get("PMCHARGE_NORMALIZER_PATH") or model.with_suffix(".pkl")).expanduser().resolve()
    features = Path(_CONFIG.get("atom_init") or os.environ.get("PMCHARGE_ATOM_INIT") or root / "model4pre/atom_init.json").expanduser().resolve()
    return {"model": model, "normalizer": normalizer, "atom_init": features}


def _model_imports():
    # This root belongs to the selected adapter, not an unrelated installed PACMAN.
    root = str(_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)
    from model4pre.GCN_E import GCN
    from model4pre.GCN_charge import SemiFullGN
    from model4pre.atom2data import CIF2json, pre4pre
    from model4pre.data import CIFData, collate_pool, get_data_loader
    return GCN, SemiFullGN, CIF2json, pre4pre, CIFData, collate_pool, get_data_loader


class _NormalizerUnpickler(pickle.Unpickler):
    """Read the supplied normalizer without importing the MD engine's utils.py."""

    def find_class(self, module, name):
        if name == "Normalizer" and module in {"model.utils", "model4pre.utils", "utils", "__main__"}:
            from model4pre.utils import Normalizer
            return Normalizer
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch
            return lambda data: torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
        return super().find_class(module, name)


def load_normalizer(path):
    """Load a trusted PACMAN normalizer; .pkl files must match the checkpoint."""
    _model_imports()
    with open(path, "rb") as handle:
        normalizer = _NormalizerUnpickler(handle).load()
    if not callable(getattr(normalizer, "denorm", None)):
        raise ValueError("The PACMAN normalizer must provide denorm().")
    return normalizer


def pred_charge(pre_loader, device, chkpt, charge_nor):
    """Preserve the supplied network dimensions, initialization order and neutrality."""
    import torch
    GCN, SemiFullGN, *_ = _model_imports()
    for inputs in pre_loader:
        with torch.no_grad():
            chg_1 = inputs[0].shape[-1] + 3
            chg_2 = inputs[1].shape[-1]
            # Deliberately retain the supplied fresh encoder and its train mode.
            gcn = GCN(chg_1 - 3, chg_2, 128, 7, 256, 5).to(device)
            model4chg = SemiFullGN(chg_1, chg_2, 128, 8, 256).to(device)
            model4chg.load_state_dict(chkpt["state_dict"], strict=True)
            model4chg.eval()
            encoder_feature = gcn.Encoding(*(value.to(device) for value in inputs[:6]))
            atom_features = torch.cat((inputs[0], inputs[7]), dim=-1)
            charges = model4chg(atom_features.to(device), *(value.to(device) for value in inputs[1:6]), encoder_feature.to(device))
        charges = charge_nor.denorm(charges.detach().cpu())
        charges = charges - torch.sum(charges) / charges.numel()
        return charges.detach().cpu().numpy().reshape(-1).copy()
    raise ValueError("The PACMAN prediction data loader is empty.")


def predict(atoms, charge_type="DDEC6", chkpt=None):
    """Return finite, neutralized charges in ASE atom order.

    Ada-ML/MM subsequently applies its configured region-specific charge target.
    Model weights are loaded here only when the caller did not supply chkpt.
    """
    global _NOTICE_ISSUED
    paths = asset_paths(charge_type)
    for key in ("normalizer", "atom_init"):
        if not paths[key].is_file():
            raise FileNotFoundError(f"PACMAN {key} file not found: {paths[key]}")
    if len(atoms) == 0:
        raise ValueError("PACMAN prediction requires at least one atom.")
    if not np.isfinite(atoms.get_positions()).all() or not np.isfinite(np.asarray(atoms.cell)).all():
        raise ValueError("PACMAN coordinates and cell must be finite.")
    if not _NOTICE_ISSUED:
        logging.getLogger(__name__).warning(
            "PACMAN adapter retains the supplied freshly initialized GCN encoder; "
            "no pretrained encoder weights are loaded. Predictions depend on RNG state."
        )
        _NOTICE_ISSUED = True
    import torch
    force_cpu = _CONFIG.get("force_cpu")
    if force_cpu is None:
        force_cpu = os.environ.get("PACMAN_FORCE_CPU", "1").lower() not in {"0", "false", "no"}
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    if chkpt is None:
        if not paths["model"].is_file():
            raise FileNotFoundError(f"PACMAN model file not found: {paths['model']}")
        chkpt = torch.load(paths["model"], map_location=device, weights_only=True)
    if not isinstance(chkpt, dict) or "state_dict" not in chkpt:
        raise ValueError("Expected a PACMAN checkpoint dictionary containing state_dict.")
    _, _, CIF2json, pre4pre, CIFData, collate_pool, get_data_loader = _model_imports()
    dataset = CIFData(CIF2json(atoms), pre4pre(atoms), radius=6, dmin=0, step=0.2,
                      atom_init_file=str(paths["atom_init"]))
    loader = get_data_loader(dataset, collate_pool, batch_size=1, num_workers=0,
                             pin_memory=False, prefetch_factor=None, shuffle=False)
    charges = pred_charge(loader, device, chkpt, load_normalizer(paths["normalizer"]))
    if charges.shape != (len(atoms),) or not np.isfinite(charges).all():
        raise RuntimeError("PACMAN charge update rejected: invalid or non-finite predicted charges.")
    return charges
