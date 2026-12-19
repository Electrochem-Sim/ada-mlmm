# -*- coding: utf-8 -*-
"Evaluate MACE subsystem energies and forces in the supplied atom order."

import torch
import numpy as np
import os
import logging
from ase import Atoms
import config
from config import *
from utils import rank, get_global_correct_symbols, FORCE_LAMMPS_TYPE_TO_ELEMENT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def clear_gpu_cache():
    """Clear CUDA cache to prevent memory leaks."""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _cfg(name: str, default=None):
    return getattr(config, name, globals().get(name, default))


class MACECalculatorWrapper:
    def __init__(self, model_path: str = None):
        self.model_path = model_path
        self.calculator = None
        self.device = None
        self.element_e0_map = None
        self.initialized = False
        self.model_type = str(_cfg("MACE_MODEL_TYPE", "mace_mp")).lower()
        self.mh1_head = str(_cfg("MACE_MH1_HEAD", "omat_pbe"))
        self.default_dtype = str(_cfg("MACE_DEFAULT_DTYPE", "float32"))
        self.dispersion = bool(_cfg("MACE_DISPERSION", False))
        self.atomic_energy_fallback = str(
            _cfg("MACE_ATOMIC_ENERGY_FALLBACK", "uniform_total")
        ).lower()

        if rank == 0:
            self._initialize_mace_calculator()
            self.initialized = True

    def _resolve_model_type(self) -> str:
        mt = self.model_type
        if mt == "auto":
            name = (
                os.path.basename(str(self.model_path)).lower()
                if self.model_path is not None
                else ""
            )
            if any(k in name for k in ("mh", "multihead", "foundation", "mace-mh")):
                return "mace_mh1"
            if any(k in name for k in ("mp", "mace-mp", "0b")):
                return "mace_mp"
            return "local"
        if mt in ("mh1", "mace_mh1", "mace-mh-1", "foundation", "multihead"):
            return "mace_mh1"
        if mt in ("mace_mp", "mace-mp", "mp", "mace_mp_0", "mace-mp-0"):
            return "mace_mp"
        return "local"

    def _build_mace_calculator(self, device_str: str):
        model_type = self._resolve_model_type()
        if model_type in ("mace_mp", "mace_mh1"):
            from mace.calculators import mace_mp

            kwargs = dict(
                model=self.model_path,
                device=device_str,
                default_dtype=self.default_dtype,
                dispersion=self.dispersion,
            )
            if model_type == "mace_mh1":
                kwargs["head"] = self.mh1_head
                logger.info(
                    f"Loading multi-head MACE: model={self.model_path}, head={self.mh1_head}, dtype={self.default_dtype}, device={device_str}, dispersion={self.dispersion}"
                )
            else:
                logger.info(
                    f"Loading MACE-MP with mace_mp: model={self.model_path}, dtype={self.default_dtype}, device={device_str}, dispersion={self.dispersion}"
                )
            try:
                return mace_mp(**kwargs)
            except TypeError as exc:
                logger.warning(f"mace_mp argument compatibility retry: {str(exc)[:160]}")
                kwargs.pop("dispersion", None)
                try:
                    return mace_mp(**kwargs)
                except TypeError:
                    if "head" in kwargs:
                        kwargs.pop("head", None)
                    return mace_mp(**kwargs)

        from mace.calculators import MACECalculator

        logger.info(
            f"Loading local single-head MACECalculator: model_path={self.model_path}, dtype={self.default_dtype}, device={device_str}, dispersion={self.dispersion}"
        )
        return MACECalculator(
            model_path=self.model_path,
            device=device_str,
            default_dtype=self.default_dtype,
            dispersion=self.dispersion,
        )

    def _initialize_e0_map(self):
        self.element_e0_map = {6: 0.0, 1: 0.0, 8: 0.0, 7: 0.0, 9: 0.0, 16: 0.0, 3: 0.0}
        try:
            model = self.calculator.models[0]
            element_types = [int(z) for z in model.atomic_numbers]
            e0_raw = getattr(model.atomic_energies_fn, "atomic_energies")
            if isinstance(e0_raw, torch.Tensor):
                arr = e0_raw.detach().cpu().numpy()
            else:
                arr = np.asarray(e0_raw)
            arr = np.squeeze(arr).astype(np.float64)
            if arr.ndim == 2:
                # Best-effort head selection for multi-head atomic references.
                head_names = [
                    "matpes_r2scan",
                    "mp_pbe_refit_add",
                    "spice_wB97M",
                    "oc20_usemppbe",
                    "omol",
                    "omat_pbe",
                ]
                head_idx = head_names.index(self.mh1_head) if self.mh1_head in head_names else 0
                if arr.shape[0] == len(head_names) and arr.shape[1] == len(element_types):
                    arr = arr[head_idx]
                elif arr.shape[1] == len(head_names) and arr.shape[0] == len(element_types):
                    arr = arr[:, head_idx]
                else:
                    arr = arr.reshape(-1)[: len(element_types)]
            arr = arr.reshape(-1)
            if len(arr) >= len(element_types):
                self.element_e0_map = {
                    z: float(e) for z, e in zip(element_types, arr[: len(element_types)])
                }
                logger.info(f"Loaded atomic E0 references for {len(element_types)} elements")
        except Exception as e:
            logger.warning(f"Could not extract E0 references; using zero fallback: {str(e)[:160]}")

    def _initialize_mace_calculator(self):
        logger.info("Initializing MACE calculator")
        if self.model_path is None:
            # For mace_mp this can be a local file path, a model keyword, or a downloaded model path.
            self.model_path = _cfg("MACE_MODEL_PATH", "medium")

        model_type = self._resolve_model_type()
        if model_type == "local" and not os.path.exists(str(self.model_path)):
            raise FileNotFoundError(f"Local MACE model file not found: {self.model_path}")

        requested_device = str(_cfg("MACE_DEVICE", "auto")).lower().strip()
        if requested_device == "auto":
            device_candidates = ["cuda:0", "cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]
        elif requested_device == "cpu":
            device_candidates = ["cpu"]
        elif requested_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"MACE_DEVICE={requested_device!r}, but torch.cuda.is_available() is False."
                )
            device_candidates = [requested_device]
        else:
            raise ValueError(
                f"Unsupported MACE_DEVICE={requested_device!r}; use auto, cpu, cuda, or cuda:N."
            )

        last_error = None
        for device_str in device_candidates:
            try:
                logger.info(f"Initializing on {device_str} MACE ({model_type})")
                self.calculator = self._build_mace_calculator(device_str)
                self.device = device_str
                self._initialize_e0_map()
                logger.info(f"MACE calculator on {device_str} initialized successfully")
                clear_gpu_cache()
                return
            except Exception as exc:
                last_error = exc
                logger.warning(f"MACE on {device_str} initialization failed: {str(exc)[:200]}")
                clear_gpu_cache()
        raise RuntimeError(f"MACE initialization failed on all devices: {last_error}")

    def validate_atoms(self, atoms_sub: Atoms) -> Atoms:
        atoms = atoms_sub.copy()
        if "correct_symbols" in atoms.arrays:
            atoms.set_chemical_symbols(atoms.arrays["correct_symbols"])
            return atoms
        if "main_system_indices" in atoms.arrays:
            global_symbols = get_global_correct_symbols()
            if global_symbols is not None:
                atoms.set_chemical_symbols(global_symbols[atoms.arrays["main_system_indices"]])
                return atoms
        nums = atoms.get_atomic_numbers()
        symbols = atoms.get_chemical_symbols()
        for i in range(len(nums)):
            if nums[i] <= 0:
                lmp_type = None
                if hasattr(atoms_sub, "info") and "lammps_type" in atoms_sub.info:
                    lmp_type = atoms_sub.info["lammps_type"][i]
                symbols[i] = FORCE_LAMMPS_TYPE_TO_ELEMENT.get(lmp_type, "C")
        atoms.set_chemical_symbols(symbols)
        if np.any(atoms.get_atomic_numbers() <= 0):
            raise ValueError("Invalid atomic numbers remain after symbol correction")
        return atoms

    def calculate_subsystem(self, atoms_sub: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
        if rank != 0:
            return 0.0, np.zeros((len(atoms_sub), 3)), np.zeros(len(atoms_sub))
        if not self.initialized or self.calculator is None:
            raise RuntimeError("MACE calculator is not initialized")

        atoms_valid = self.validate_atoms(atoms_sub)
        atoms_valid.calc = self.calculator
        atoms_valid.pbc = atoms_sub.pbc

        try:
            energy = float(atoms_valid.get_potential_energy())
            forces = np.asarray(atoms_valid.get_forces(), dtype=np.float64)
            node_energies = atoms_valid.calc.results.get("node_energy", None)
            if node_energies is None:
                node_energies = atoms_valid.calc.results.get("node_energies", None)
            if node_energies is not None:
                node_energies = np.asarray(node_energies, dtype=np.float64).reshape(-1)
                if len(node_energies) != len(atoms_valid):
                    node_energies = None
            if node_energies is None:
                if self.atomic_energy_fallback == "zeros":
                    node_energies = np.zeros(len(atoms_valid), dtype=np.float64)
                else:
                    node_energies = np.full(
                        len(atoms_valid),
                        energy / max(1, len(atoms_valid)),
                        dtype=np.float64,
                    )
            clear_gpu_cache()
            return energy, forces, node_energies
        except Exception as e:
            logger.error(f"MACE calculation failed: {e}")
            clear_gpu_cache()
            raise

    def get_potential_energy(self, atoms_sub: Atoms) -> float:
        e, _, _ = self.calculate_subsystem(atoms_sub)
        return e

    def get_forces(self, atoms_sub: Atoms) -> np.ndarray:
        _, f, _ = self.calculate_subsystem(atoms_sub)
        return f
