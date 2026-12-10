# -*- coding: utf-8 -*-
"Run adaptive ML/MM molecular dynamics with controlled subsystem reconstruction."

import os
from validation_io import capture_state, save_snapshot
import config as _early_config

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(getattr(_early_config, "CUDA_VISIBLE_DEVICES", "0"))
os.environ["OMP_NUM_THREADS"] = str(int(getattr(_early_config, "LAMMPS_CPUS", 1)))
os.environ["PACMAN_FORCE_CPU"] = (
    "1" if bool(getattr(_early_config, "PACKMAN_FORCE_CPU", True)) else "0"
)

import torch

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

import sys
import os
import shutil
import csv
import time
from datetime import datetime


def safe_linecache_updatecache(filename, module_globals=None):
    cache = linecache.cache
    try:
        with open(filename, "r", encoding="utf-8") as fp:
            lines = fp.readlines()
    except (UnicodeDecodeError, OSError):
        try:
            with open(filename, "r", encoding="latin-1") as fp:
                lines = fp.readlines()
        except (OSError, IOError):
            return []

    if filename in cache:
        del cache[filename]
    if not lines:
        return []

    try:
        size = os.path.getsize(filename)
        mtime = os.path.getmtime(filename)
    except OSError:
        size, mtime = 0, 0

    cache[filename] = (size, mtime, lines, filename)
    return lines


import linecache

linecache.updatecache = safe_linecache_updatecache

import numpy as np
from numpy import isnan, isinf
import logging

# AUTO-COMPATIBLE CONFIG LOADING
import config

FULL_STATE_DATA_FILE = getattr(config, "FULL_STATE_DATA_FILE", "c_FAN_system.current.data")
DYNAMIC_CHARGE_SNAPSHOT_FILE = getattr(
    config, "DYNAMIC_CHARGE_SNAPSHOT_FILE", "c_FAN_system.current.mm_charges.npy"
)
FIXED_CHARGE_REFERENCE_FILE = getattr(
    config, "FIXED_CHARGE_REFERENCE_FILE", "c_FAN_system.fixed_mm_charges.npy"
)
ACTIVE_PARTITION_SNAPSHOT_FILE = getattr(
    config,
    "ACTIVE_PARTITION_SNAPSHOT_FILE",
    "c_FAN_system.active_subsystem_indices.npy",
)
SUBSYSTEM_DATA_FILE = getattr(config, "SUBSYSTEM_DATA_FILE", "ml_subsystem.data")
SUBSYSTEM_FORCE_FIELD_FILE = getattr(config, "SUBSYSTEM_FORCE_FIELD_FILE", "ml_subsystem.ff")
SUBSYSTEM_XYZ_FILE = getattr(config, "SUBSYSTEM_XYZ_FILE", "ml_subsystem.xyz")
LOG_FREQ = getattr(config, "LOG_FREQ", 10)
TRAJ_FREQ = getattr(config, "TRAJ_FREQ", 1000)
LOG_FILE = getattr(config, "LOG_FILE", "md_log.lammps")
TRAJ_FILE = getattr(config, "TRAJ_FILE", "md_traj.lammpstrj")

DUAL_TRAJECTORY_OUTPUT = getattr(config, "DUAL_TRAJECTORY_OUTPUT", True)
TRAJ_FILE_WRAP = getattr(config, "TRAJ_FILE_WRAP", "md_traj_wrap.lammpstrj")
TRAJ_FILE_UNWRAP = getattr(config, "TRAJ_FILE_UNWRAP", "md_traj_unwrap.lammpstrj")
SIMULATION_STEPS = getattr(config, "SIMULATION_STEPS", 1000000)
TIME_STEP = getattr(config, "TIME_STEP", 0.5)
TEMPERATURE = getattr(config, "TEMPERATURE", 298)
THERMOSTAT_TYPE = getattr(config, "THERMOSTAT_TYPE", "langevin")
LANGEVIN_FRICTION = getattr(config, "LANGEVIN_FRICTION", 0.01)
Z_ML_BOUNDARY = getattr(config, "Z_ML_BOUNDARY", 35.0)
Z_BUFFER_BOUNDARY = getattr(config, "Z_BUFFER_BOUNDARY", 40.0)
AP_UPDATE_FREQ = getattr(config, "AP_UPDATE_FREQ", 100)
BUFFER_WEIGHT_CUTOFF = getattr(config, "BUFFER_WEIGHT_CUTOFF", 0.001)
BULK_MOL_IDS = getattr(config, "BULK_MOL_IDS", [1])
RESTART_CHECK_INTERVAL = getattr(config, "RESTART_CHECK_INTERVAL", 100)
RESTART_TRIGGER_Z = getattr(config, "RESTART_TRIGGER_Z", 30.0)
PACKMAN_UPDATE_FREQ = getattr(config, "PACKMAN_UPDATE_FREQ", 100)
LAMMPS_DATA_FILE = getattr(config, "LAMMPS_DATA_FILE", "lammps.data")
LAMMPS_FORCE_FIELD = getattr(config, "LAMMPS_FORCE_FIELD", "forcefield.lammps")
MACE_MODEL_PATH = getattr(config, "MACE_MODEL_PATH", "mace.model")
FIX_XLO = getattr(config, "FIX_XLO", 0.0)
FIX_XHI = getattr(config, "FIX_XHI", 100.0)
FIX_YLO = getattr(config, "FIX_YLO", 0.0)
FIX_YHI = getattr(config, "FIX_YHI", 100.0)
FIX_ZLO = getattr(config, "FIX_ZLO", 0.0)
FIX_ZHI = getattr(config, "FIX_ZHI", 10.0)
XLO_SUB = getattr(config, "XLO_SUB", 0.0)
XHI_SUB = getattr(config, "XHI_SUB", 100.0)
YLO_SUB = getattr(config, "YLO_SUB", 0.0)
YHI_SUB = getattr(config, "YHI_SUB", 100.0)
ZLO_SUB = getattr(config, "ZLO_SUB", 0.0)
ZHI_SUB = getattr(config, "ZHI_SUB", 40.0)
THERMOSTAT_TAU = getattr(config, "THERMOSTAT_TAU", 100.0)


SLIDING_BOUNDARY_ENABLED = getattr(config, "SLIDING_BOUNDARY_ENABLED", False)
SLIDING_EXECUTION_FREQ = getattr(config, "SLIDING_EXECUTION_FREQ", 1000)
SLIDING_SINGLE_STEP_DISTANCE = getattr(config, "SLIDING_SINGLE_STEP_DISTANCE", 0.01)
SLIDING_MAX_TOTAL_DISTANCE = getattr(config, "SLIDING_MAX_TOTAL_DISTANCE", 50.0)
SLIDING_INITIAL_ML_RIGHT = getattr(config, "SLIDING_INITIAL_ML_RIGHT", 35.0)
SLIDING_INITIAL_BUFFER_RIGHT = getattr(config, "SLIDING_INITIAL_BUFFER_RIGHT", 40.0)
SLIDING_RESTART_ACCUMULATED_DISTANCE = getattr(
    config, "SLIDING_RESTART_ACCUMULATED_DISTANCE", SLIDING_SINGLE_STEP_DISTANCE
)
DYNAMIC_RESTART_TRIGGER_ENABLED = getattr(config, "DYNAMIC_RESTART_TRIGGER_ENABLED", True)
RESTART_TRIGGER_MARGIN = getattr(config, "RESTART_TRIGGER_MARGIN", 0.0)
FORCE_EMERGENCY_TERMINATE = getattr(config, "FORCE_EMERGENCY_TERMINATE", True)


ENERGY_ANOMALY_DETECTION_ENABLED = getattr(config, "ENERGY_ANOMALY_DETECTION_ENABLED", False)
ENERGY_BALANCE_STEPS = getattr(config, "ENERGY_BALANCE_STEPS", 10000)
ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD = getattr(
    config, "ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD", 100.0
)
ENERGY_SINGLE_STEP_WARNING_THRESHOLD = getattr(config, "ENERGY_SINGLE_STEP_WARNING_THRESHOLD", 30.0)
ENERGY_MAX_CONSECUTIVE_ANOMALIES = getattr(config, "ENERGY_MAX_CONSECUTIVE_ANOMALIES", 3)
ENERGY_CONSECUTIVE_TOTAL_THRESHOLD = getattr(config, "ENERGY_CONSECUTIVE_TOTAL_THRESHOLD", 150.0)


RESTART_TEMPERATURE_NORMALIZATION = getattr(config, "RESTART_TEMPERATURE_NORMALIZATION", False)
RESTART_MAX_TEMPERATURE_DEVIATION = getattr(config, "RESTART_MAX_TEMPERATURE_DEVIATION", 50.0)

from utils import (
    initialize_mlmm_files,
    read_lammps_system,
    extract_subsystem,
    update_packman_charges,
    preinitialize_packman_backend,
    calculate_electric_field_force,
    calculate_electric_field_energy,
    write_lammps_trajectory,
    write_energy_log,
    rank,
    comm,
    check_atomic_overlap,
    calculate_molecule_centers,
    calculate_smoothing_weights,
    calculate_atom_weights,
    _read_lammps_data_full,
    _write_lammps_data_subsystem,
    _select_complete_molecules_in_region,
    _build_new_atoms,
    _remap_types,
    _filter_topology,
    _remap_item_types,
    _convert_force_field_subsystem,
)
from mm_calculator import LAMMPSCalculator
from ml_calculator import MACECalculatorWrapper
from md_engine import (
    FIREMinimization,
    calculate_temperature,
    normalize_velocities_to_temperature,
    LangevinNVT_Compatible,
)


_pre_restart_state = None


def log(msg):
    if rank == 0:
        print(f"[Main] {msg}", flush=True)


class MDPerformanceMonitor:
    """Measure throughput only while ASE dynamics is actively integrating."""

    def __init__(self):
        self.enabled = bool(getattr(config, "MD_SPEED_MONITOR_ENABLED", True))
        self.report_ps = float(getattr(config, "MD_SPEED_REPORT_INTERVAL_PS", 1.0))
        self.output_file = str(getattr(config, "MD_SPEED_LOG_FILE", "md_speed.tsv"))
        self.log_mode = str(getattr(config, "MD_SPEED_LOG_MODE", "overwrite")).lower()
        self.print_console = bool(getattr(config, "MD_SPEED_PRINT_CONSOLE", True))
        self.flush_every = max(1, int(getattr(config, "MD_SPEED_FLUSH_EVERY", 1)))
        if self.report_ps <= 0.0:
            raise ValueError("MD_SPEED_REPORT_INTERVAL_PS must be > 0.")

        self.total_steps = 0
        self.total_sim_fs = 0.0
        self.total_active_wall_s = 0.0
        self.interval_steps = 0
        self.interval_sim_fs = 0.0
        self.interval_active_wall_s = 0.0
        self.last_observe_wall = None
        self.report_index = 0
        self._rows_since_flush = 0
        self._fh = None
        self._current_stage = None

        if self.enabled and rank == 0:
            file_mode = "a" if self.log_mode == "append" else "w"
            existed = (
                file_mode == "a"
                and os.path.exists(self.output_file)
                and os.path.getsize(self.output_file) > 0
            )
            self._fh = open(self.output_file, file_mode, encoding="utf-8", buffering=1)
            if not existed:
                self._fh.write(
                    "report_index\tstage\tglobal_step\tstage_step\t"
                    "interval_steps\tinterval_sim_ps\tinterval_wall_s\t"
                    "interval_ns_day\tinterval_steps_s\tinterval_ms_step\t"
                    "cumulative_steps\tcumulative_sim_ps\tcumulative_wall_s\t"
                    "cumulative_ns_day\tcumulative_steps_s\tcumulative_ms_step\t"
                    "estimated_remaining_wall_s\testimated_remaining_h\n"
                )

    def start_segment(self):
        if not self.enabled:
            return
        self.last_observe_wall = time.perf_counter()

    def pause_segment(self):
        if not self.enabled or self.last_observe_wall is None:
            return
        now = time.perf_counter()
        tail = max(0.0, now - self.last_observe_wall)
        self.total_active_wall_s += tail
        self.interval_active_wall_s += tail
        self.last_observe_wall = None

    @staticmethod
    def _metrics(sim_fs, wall_s, steps):
        if wall_s <= 0.0 or sim_fs <= 0.0 or steps <= 0:
            return 0.0, 0.0, 0.0
        return sim_fs * 0.0864 / wall_s, steps / wall_s, 1000.0 * wall_s / steps

    def observe_step(
        self,
        *,
        stage_name,
        global_step,
        stage_step,
        timestep_fs,
        remaining_total_steps=None,
    ):
        if not self.enabled:
            return
        now = time.perf_counter()
        if self.last_observe_wall is None:
            self.last_observe_wall = now
        elapsed = max(0.0, now - self.last_observe_wall)
        self.last_observe_wall = now

        self.total_active_wall_s += elapsed

        if self._current_stage is None:
            self._current_stage = str(stage_name)
        elif str(stage_name) != self._current_stage:
            # Do not label a mixed equilibration/production partial window as one stage.
            # Reset before adding the first completed step of the new stage so its wall
            # time is not accidentally discarded from the local 1-ps window.
            self.interval_steps = 0
            self.interval_sim_fs = 0.0
            self.interval_active_wall_s = 0.0
            self._current_stage = str(stage_name)

        self.interval_active_wall_s += elapsed
        self.total_steps += 1
        self.interval_steps += 1
        self.total_sim_fs += float(timestep_fs)
        self.interval_sim_fs += float(timestep_fs)

        if self.interval_sim_fs + 1e-12 < self.report_ps * 1000.0:
            return

        self.report_index += 1
        ins_ns_day, ins_steps_s, ins_ms_step = self._metrics(
            self.interval_sim_fs, self.interval_active_wall_s, self.interval_steps
        )
        cum_ns_day, cum_steps_s, cum_ms_step = self._metrics(
            self.total_sim_fs, self.total_active_wall_s, self.total_steps
        )
        remain_s = remain_h = -1.0
        if remaining_total_steps is not None and cum_steps_s > 0.0:
            remain_s = max(0, int(remaining_total_steps)) / cum_steps_s
            remain_h = remain_s / 3600.0

        if rank == 0:
            line = (
                f"{self.report_index}\t{stage_name}\t{int(global_step)}\t{int(stage_step)}\t"
                f"{self.interval_steps}\t{self.interval_sim_fs / 1000.0:.6f}\t"
                f"{self.interval_active_wall_s:.6f}\t{ins_ns_day:.8f}\t"
                f"{ins_steps_s:.6f}\t{ins_ms_step:.6f}\t"
                f"{self.total_steps}\t{self.total_sim_fs / 1000.0:.6f}\t"
                f"{self.total_active_wall_s:.6f}\t{cum_ns_day:.8f}\t"
                f"{cum_steps_s:.6f}\t{cum_ms_step:.6f}\t"
                f"{remain_s:.3f}\t{remain_h:.6f}\n"
            )
            if self._fh is not None:
                self._fh.write(line)
                self._rows_since_flush += 1
                if self._rows_since_flush >= self.flush_every:
                    self._fh.flush()
                    self._rows_since_flush = 0
            if self.print_console:
                eta = "" if remain_h < 0.0 else f", ETA={remain_h:.2f} h"
                log(
                    f"[MD speed] stage={stage_name}, simulated={self.total_sim_fs / 1000.0:.3f} ps, "
                    f"last {self.interval_sim_fs / 1000.0:.3f} ps: {ins_ns_day:.6f} ns/day, "
                    f"{ins_steps_s:.3f} steps/s, {ins_ms_step:.3f} ms/step; "
                    f"cumulative={cum_ns_day:.6f} ns/day{eta}"
                )

        self.interval_steps = 0
        self.interval_sim_fs = 0.0
        self.interval_active_wall_s = 0.0

    def close(self):
        if not self.enabled:
            return
        self.pause_segment()
        if rank == 0 and self.total_steps > 0:
            ns_day, steps_s, ms_step = self._metrics(
                self.total_sim_fs, self.total_active_wall_s, self.total_steps
            )
            log(
                f"[MD speed summary] simulated={self.total_sim_fs / 1000.0:.6f} ps, "
                f"active wall={self.total_active_wall_s:.3f} s, "
                f"{ns_day:.8f} ns/day, {steps_s:.6f} steps/s, {ms_step:.6f} ms/step"
            )
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None


def _as_positive_int(value, default=0):
    try:
        value = int(value)
    except Exception:
        return default
    return value if value > 0 else default


def build_fixed_atom_mask(atoms, mode: str = None, log_details: bool = True) -> np.ndarray:
    """Build the frozen-atom mask from config in one authoritative place.

    True means the atom is frozen by force-zeroing and by the MD thermostat
    exclusion.  This mask is separate from AP/ML subsystem selection and from
    PACMAN charge-prediction selection.
    """
    if mode is None:
        mode = getattr(config, "FIX_ATOM_SELECTION_MODE", "bulk_box")
    mode = str(mode).lower().strip()

    n_atoms = len(atoms)
    if mode in ("none", "off", "false", "0"):
        mask = np.zeros(n_atoms, dtype=bool)
        if rank == 0 and log_details:
            log("Fixed atom selection disabled: 0 atoms frozen")
        return mask

    positions = atoms.get_positions()
    fix_bounds = np.array([[FIX_XLO, FIX_XHI], [FIX_YLO, FIX_YHI], [FIX_ZLO, FIX_ZHI]], dtype=float)

    in_box = np.all((positions >= fix_bounds[:, 0]) & (positions <= fix_bounds[:, 1]), axis=1)
    in_z = (positions[:, 2] >= float(FIX_ZLO)) & (positions[:, 2] <= float(FIX_ZHI))

    if "mol" in atoms.arrays:
        mol_ids = atoms.arrays["mol"]
        bulk_mask = np.isin(mol_ids, list(BULK_MOL_IDS))
    else:
        mol_ids = None
        bulk_mask = np.zeros(n_atoms, dtype=bool)

    if mode == "box":
        mask = in_box
    elif mode in ("bulk_box", "bulk_region", "bulk"):
        mask = bulk_mask & in_box
    elif mode in ("bulk_z", "bulk_below_z", "bulk_slab"):
        mask = bulk_mask & in_z
    else:
        raise ValueError(
            f"Unknown FIX_ATOM_SELECTION_MODE={mode!r}. Use 'bulk_box', 'box', 'bulk_z', or 'none'."
        )

    mask = np.asarray(mask, dtype=bool)

    if rank == 0 and log_details:
        n_bulk = int(np.sum(bulk_mask)) if mol_ids is not None else 0
        n_box = int(np.sum(in_box))
        n_z = int(np.sum(in_z))
        n_fixed = int(np.sum(mask))
        log(f"Fixed atom mode: {mode}")
        log(f"Fixed atom bounds: {fix_bounds.tolist()}")
        log(f"Fixed atoms selected: {n_fixed}/{n_atoms}")
        if mol_ids is not None:
            log(f"  bulk atoms by BULK_MOL_IDS={list(BULK_MOL_IDS)}: {n_bulk}")
            log(f"  atoms inside FIX box: {n_box}; atoms inside FIX z-slab: {n_z}")
            log(
                "  frozen = mode rule result, not AP subsystem atoms and not PACMAN fixed-charge atoms"
            )
        if n_fixed == 0:
            log("  [WARNING] No atoms were frozen. Check FIX_ATOM_SELECTION_MODE/FIX_* bounds.")
    return mask


def count_lammps_data_atoms(data_file: str):
    """Return the atom count declared in a LAMMPS data file, or None if unavailable."""
    try:
        with open(data_file, "r", encoding="latin-1") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] == "atoms":
                    return int(parts[0])
    except FileNotFoundError:
        return None
    except Exception as exc:
        log(f"  [Sub Sync] Could not read atom count from {data_file}: {exc}")
        return None
    return None


def save_active_partition_snapshot(
    active_mask, snapshot_file: str = ACTIVE_PARTITION_SNAPSHOT_FILE
):
    if rank != 0:
        return
    indices = np.where(np.asarray(active_mask, dtype=bool))[0].astype(np.int64)
    np.save(snapshot_file, indices)
    log(f"  [Partition] Saved committed subsystem indices: {snapshot_file} ({len(indices)} atoms)")


def load_active_partition_snapshot(
    natoms: int, snapshot_file: str = ACTIVE_PARTITION_SNAPSHOT_FILE
):
    if not os.path.exists(snapshot_file):
        return None
    indices = np.asarray(np.load(snapshot_file), dtype=int)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= int(natoms)):
        raise RuntimeError(f"Invalid active partition snapshot: {snapshot_file}")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError(f"Duplicate indices in active partition snapshot: {snapshot_file}")
    mask = np.zeros(int(natoms), dtype=bool)
    mask[indices] = True
    return mask


def save_fixed_charge_reference_from_original(
    source_data_file: str = LAMMPS_DATA_FILE,
    reference_file: str = FIXED_CHARGE_REFERENCE_FILE,
):
    """Create/validate the immutable force-field charge vector."""
    _, _, _, atoms_dict, _, _, _, _, _, _ = _read_lammps_data_full(source_data_file)
    source_q = np.asarray([float(a.get("charge", 0.0)) for a in atoms_dict], dtype=float)
    if os.path.exists(reference_file):
        reference_q = np.asarray(np.load(reference_file), dtype=float)
        if reference_q.shape != source_q.shape:
            raise RuntimeError(
                f"Fixed-charge reference length mismatch: {len(reference_q)} vs {len(source_q)}."
            )
        max_diff = float(np.max(np.abs(reference_q - source_q))) if len(source_q) else 0.0
        if max_diff > 1.0e-10:
            raise RuntimeError(
                f"{reference_file} differs from original force-field charges by max "
                f"{max_diff:.6e} e. Delete it only after confirming the intended input system."
            )
    elif rank == 0:
        np.save(reference_file, source_q)
        log(f"  [Charges] Saved immutable fixed-charge reference: {reference_file}")
    return source_q


def attach_fixed_charge_reference(atoms, reference_file: str = FIXED_CHARGE_REFERENCE_FILE):
    fixed = np.asarray(np.load(reference_file), dtype=float)
    if len(fixed) != len(atoms):
        raise RuntimeError(
            f"Fixed charge reference length mismatch ({len(fixed)} vs {len(atoms)})."
        )
    atoms.arrays["fixed_mm_charges"] = fixed.copy()
    return atoms


def save_dynamic_charge_snapshot(atoms, snapshot_file: str = DYNAMIC_CHARGE_SNAPSHOT_FILE):
    if rank != 0:
        return
    q = np.asarray(atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float)
    np.save(snapshot_file, q)


def restore_dynamic_charge_snapshot(atoms, snapshot_file: str = DYNAMIC_CHARGE_SNAPSHOT_FILE):
    if not os.path.exists(snapshot_file):
        return atoms
    q = np.asarray(np.load(snapshot_file), dtype=float)
    if len(q) != len(atoms):
        raise RuntimeError(f"Dynamic charge snapshot length mismatch ({len(q)} vs {len(atoms)}).")
    atoms.arrays["mm_charges"] = q.copy()
    atoms.set_initial_charges(q.copy())
    if rank == 0:
        log(
            f"  [Charges] Restored dynamic charges to mm_charges and initial_charges: {snapshot_file}"
        )
    return atoms


def enforce_fixed_charges_outside_mask(atoms, active_mask):
    """Prevent PACMAN charges from leaking into the pure-MM region."""
    mask = np.asarray(active_mask, dtype=bool)
    fixed = np.asarray(atoms.arrays["fixed_mm_charges"], dtype=float)
    current = np.asarray(
        atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float
    ).copy()
    if len(mask) != len(atoms) or len(fixed) != len(atoms):
        raise RuntimeError("Charge/partition length mismatch.")
    outside = ~mask
    n_reset = (
        int(np.sum(np.abs(current[outside] - fixed[outside]) > 1.0e-12)) if np.any(outside) else 0
    )
    current[outside] = fixed[outside]
    atoms.arrays["mm_charges"] = current.copy()
    atoms.set_initial_charges(current.copy())
    if rank == 0 and n_reset:
        log(f"  [Charges] Reset {n_reset} atoms outside AP subsystem to fixed charges.")
    return atoms


def validate_inherited_dynamic_charges(atoms, active_mask):
    """Validate restart charges before LAMMPS calculators consume them."""
    current = np.asarray(atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float)
    fixed = np.asarray(atoms.arrays["fixed_mm_charges"], dtype=float)
    mask = np.asarray(active_mask, dtype=bool)
    tol = float(getattr(config, "RESTART_CHARGE_VALIDATION_TOL", 1.0e-8))
    reasons = []

    if not np.all(np.isfinite(current)):
        reasons.append("non-finite charge values")
    if abs(float(np.sum(current) - np.sum(fixed))) > tol:
        reasons.append(f"full-system charge residual={np.sum(current) - np.sum(fixed):.6e} e")
    if (
        str(getattr(config, "PACKMAN_CHARGE_TARGET_SOURCE", "fixed_reference")).lower()
        == "fixed_reference"
    ):
        residual = float(np.sum(current[mask]) - np.sum(fixed[mask]))
        if abs(residual) > tol:
            reasons.append(f"AP charge residual={residual:.6e} e")
    if np.any(~mask):
        outside_dev = float(np.max(np.abs(current[~mask] - fixed[~mask])))
        if outside_dev > tol:
            reasons.append(
                f"outside-AP charges differ from fixed reference by max {outside_dev:.6e} e"
            )

    abs_limit = float(getattr(config, "CHARGE_ABSOLUTE_MAX", np.inf))
    if np.any(np.abs(current) > abs_limit):
        reasons.append(f"absolute charge exceeds {abs_limit:.6f} e")

    symbols = np.asarray(atoms.get_chemical_symbols())
    if bool(getattr(config, "CHARGE_ELEMENT_BOUNDS_ENABLED", True)):
        for elem, bounds in dict(getattr(config, "CHARGE_ELEMENT_BOUNDS", {})).items():
            lo, hi = map(float, bounds)
            idx = np.where(symbols == str(elem))[0]
            if len(idx) and np.any((current[idx] < lo) | (current[idx] > hi)):
                vals = current[idx]
                reasons.append(
                    f"{elem} range [{np.min(vals):.6f},{np.max(vals):.6f}] outside [{lo:.6f},{hi:.6f}]"
                )

    if not reasons:
        return atoms

    action = str(getattr(config, "INVALID_RESTART_CHARGE_ACTION", "reset_to_fixed")).lower()
    message = "; ".join(reasons)
    if action == "fatal":
        raise RuntimeError(f"Invalid inherited dynamic charges: {message}")
    atoms.arrays["mm_charges"] = fixed.copy()
    atoms.set_initial_charges(fixed.copy())
    if rank == 0:
        log(f"  [Charges] Invalid inherited charges; reset to fixed reference: {message}")
        save_dynamic_charge_snapshot(atoms)
    return atoms


def wrap_positions_to_lammps_bounds(atoms, positions=None):
    pos = np.asarray(
        atoms.get_positions(wrap=False) if positions is None else positions, dtype=float
    ).copy()
    boxlo = np.asarray(atoms.info.get("lammps_boxlo", [0.0, 0.0, 0.0]), dtype=float)
    cell = np.asarray(atoms.get_cell(), dtype=float)
    frac = np.dot(pos - boxlo, np.linalg.inv(cell))
    return boxlo + np.dot(frac - np.floor(frac), cell)


def wrapped_atoms_copy(atoms):
    out = atoms.copy()
    out.calc = None
    out.set_positions(wrap_positions_to_lammps_bounds(atoms))
    return out


def write_li_drift_diagnostics(step, atoms, total_forces, calculator):
    if rank != 0 or not bool(getattr(config, "SAVE_LI_DRIFT_DIAGNOSTICS", True)):
        return
    freq = max(1, int(getattr(config, "LI_DRIFT_DIAGNOSTICS_FREQ", LOG_FREQ)))
    if int(step) % freq != 0:
        return
    symbols = np.asarray(atoms.get_chemical_symbols())
    idx = np.where(symbols == "Li")[0]
    if len(idx) == 0:
        return
    q = np.asarray(atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float)
    z = np.asarray(atoms.get_positions(wrap=False), dtype=float)[:, 2]
    comps = getattr(calculator, "force_components", {}) or {}
    f_mm = np.asarray(comps.get("F_MM_full", np.zeros_like(total_forces)), dtype=float)
    f_corr = np.asarray(comps.get("F_AP_correction", np.zeros_like(total_forces)), dtype=float)
    f_field = np.asarray(comps.get("F_field", np.zeros_like(total_forces)), dtype=float)
    filename = str(getattr(config, "LI_DRIFT_DIAGNOSTICS_FILE", "li_drift_diagnostics.tsv"))
    header = (
        "step\tLi_count\tLi_z_mean\tLi_z_min\tLi_z_max\tLi_q_mean\tLi_q_min\tLi_q_max\t"
        "Li_Fz_total_mean\tLi_Fz_MMfull_mean\tLi_Fz_APcorr_mean\tLi_Fz_field_mean\t"
        "Li_force_norm_mean\tLi_force_norm_max\n"
    )
    norms = np.linalg.norm(total_forces[idx], axis=1)
    row = (
        f"{int(step)}\t{len(idx)}\t{np.mean(z[idx]):.10f}\t{np.min(z[idx]):.10f}\t{np.max(z[idx]):.10f}\t"
        f"{np.mean(q[idx]):.10f}\t{np.min(q[idx]):.10f}\t{np.max(q[idx]):.10f}\t"
        f"{np.mean(total_forces[idx, 2]):.10f}\t{np.mean(f_mm[idx, 2]):.10f}\t"
        f"{np.mean(f_corr[idx, 2]):.10f}\t{np.mean(f_field[idx, 2]):.10f}\t"
        f"{np.mean(norms):.10f}\t{np.max(norms):.10f}\n"
    )
    write_header = not os.path.exists(filename) or os.path.getsize(filename) == 0
    with open(filename, "a", encoding="utf-8") as fh:
        if write_header:
            fh.write(header)
        fh.write(row)


def ensure_subsystem_files_match_mask(
    mask,
    atoms_full,
    mm_calc=None,
    reason: str = "runtime",
    allow_regeneration: bool = False,
) -> bool:
    """Validate atom count and exact committed atom identities."""
    mask = np.asarray(mask, dtype=bool)
    expected_indices = np.where(mask)[0].astype(int)
    expected_n = len(expected_indices)
    actual_n = count_lammps_data_atoms(SUBSYSTEM_DATA_FILE)

    snapshot_ok = False
    if os.path.exists(ACTIVE_PARTITION_SNAPSHOT_FILE):
        try:
            saved = np.asarray(np.load(ACTIVE_PARTITION_SNAPSHOT_FILE), dtype=int)
            snapshot_ok = np.array_equal(saved, expected_indices)
        except Exception:
            snapshot_ok = False

    files_ok = actual_n == expected_n and os.path.exists(SUBSYSTEM_FORCE_FIELD_FILE)
    if files_ok and snapshot_ok:
        return False

    if not allow_regeneration:
        raise RuntimeError(
            "[Sub Sync] Runtime subsystem mismatch detected. In-place rebuilding is forbidden. "
            f"Reason={reason}; expected count={expected_n}, file count={actual_n}, "
            f"exact-index snapshot match={snapshot_ok}. A controlled restart is required."
        )

    if rank == 0:
        log(f"  [Sub Sync] Regenerating subsystem at segment boundary: {reason}")
    regenerate_subsystem_files(mask, atoms_full=atoms_full)
    save_active_partition_snapshot(mask)
    if mm_calc is not None:
        mm_calc.reset_subsystem()

    actual_after = count_lammps_data_atoms(SUBSYSTEM_DATA_FILE)
    saved_after = np.asarray(np.load(ACTIVE_PARTITION_SNAPSHOT_FILE), dtype=int)
    if actual_after != expected_n or not np.array_equal(saved_after, expected_indices):
        raise RuntimeError("Subsystem synchronization failed after regeneration.")
    return True


def cleanup_old_files(directory: str, prefix: str = None, suffix: str = None, keep_last: int = 0):
    "Cleanup old files."
    if rank != 0:
        return
    keep_last = _as_positive_int(keep_last, 0)
    if keep_last <= 0 or not os.path.isdir(directory):
        return
    files = []
    for name in os.listdir(directory):
        if prefix is not None and not name.startswith(prefix):
            continue
        if suffix is not None and not name.endswith(suffix):
            continue
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            files.append(path)
    files.sort(key=os.path.getmtime)
    for old_file in files[:-keep_last]:
        try:
            os.remove(old_file)
        except OSError:
            pass


def cleanup_restart_file_sets(directory: str, keep_last: int = 0):
    "Cleanup restart file sets."
    if rank != 0:
        return
    keep_last = _as_positive_int(keep_last, 0)
    if keep_last <= 0 or not os.path.isdir(directory):
        return
    import re

    pattern = re.compile(
        r"(?:current_step_|ml_subsystem_step_|dynamic_charges_step_|fixed_charges_step_|active_indices_step_)(\d{8})"
    )
    step_to_files = {}
    for name in os.listdir(directory):
        m = pattern.search(name)
        if not m:
            continue
        step_to_files.setdefault(m.group(1), []).append(os.path.join(directory, name))
    steps = sorted(step_to_files)
    for step_key in steps[:-keep_last]:
        for old_file in step_to_files[step_key]:
            try:
                os.remove(old_file)
            except OSError:
                pass


def get_dynamic_restart_trigger_z(sliding_state: dict) -> float:
    "Get dynamic restart trigger z."
    if getattr(config, "DYNAMIC_RESTART_TRIGGER_ENABLED", True):
        margin = float(getattr(config, "RESTART_TRIGGER_MARGIN", 0.0))
        return float(sliding_state["current_ml_right"]) - margin
    return float(RESTART_TRIGGER_Z)


def check_force_anomaly(forces: np.ndarray, max_force: float, step: int) -> tuple[bool, str]:
    "Check force anomaly."
    if not getattr(config, "FORCE_NAN_CHECK", True):
        return False, ""
    if np.any(np.isnan(forces)) or np.any(np.isinf(forces)):
        return True, "Force array contains NaN or Inf"
    threshold = float(getattr(config, "MAX_FORCE_THRESHOLD", 0.0) or 0.0)
    if threshold > 0.0 and max_force > threshold:
        msg = f"Max force {max_force:.4f} eV/A exceeds threshold {threshold:.4f} eV/A"
        if getattr(config, "FORCE_EMERGENCY_TERMINATE", True):
            return True, msg
        if rank == 0:
            log(f"  [FORCE WARNING] {msg}")
    return False, ""


def save_emergency_state(
    md_atoms,
    current_data_file: str,
    step: int,
    e_total: float,
    temp: float,
    max_force: float,
    reason: str,
    e_comps: dict = None,
):
    if rank != 0:
        return
    log("\n" + "=" * 60)
    log(f"  Emergency termination: {reason}")
    log("  Saving current system state...")
    log("=" * 60 + "\n")
    emergency_dir = "emergency_state"
    os.makedirs(emergency_dir, exist_ok=True)
    emergency_data_file = os.path.join(emergency_dir, f"emergency_state_step_{step:08d}.data")
    write_current_state_to_lammps_data(md_atoms, current_data_file, emergency_data_file)
    q_now = np.asarray(
        md_atoms.arrays.get("mm_charges", md_atoms.get_initial_charges()), dtype=float
    )
    np.save(
        os.path.join(emergency_dir, f"emergency_dynamic_charges_step_{step:08d}.npy"),
        q_now,
    )
    if "fixed_mm_charges" in md_atoms.arrays:
        np.save(
            os.path.join(emergency_dir, f"emergency_fixed_charges_step_{step:08d}.npy"),
            np.asarray(md_atoms.arrays["fixed_mm_charges"], dtype=float),
        )
    if os.path.exists(ACTIVE_PARTITION_SNAPSHOT_FILE):
        shutil.copy(
            ACTIVE_PARTITION_SNAPSHOT_FILE,
            os.path.join(emergency_dir, f"emergency_active_indices_step_{step:08d}.npy"),
        )
    emergency_log_file = os.path.join(emergency_dir, f"emergency_energy_log_step_{step:08d}.csv")
    with open(emergency_log_file, "w", encoding="utf-8") as f:
        f.write("step,reason,energy,temperature,max_force\n")
        f.write(f"{step},{reason},{e_total:.6f},{temp:.2f},{max_force:.6f}\n")
        if e_comps:
            f.write("\ncomponent,value\n")
            for key, value in e_comps.items():
                f.write(f"{key},{value}\n")
    log(f"  Emergency state saved to: {emergency_dir}")
    log("  Terminating simulation")


def validate_restart(step: int, pre_restart_state: dict, post_restart_state: dict):
    "Validate restart."
    if rank != 0 or not config.ENABLE_RESTART_VALIDATION:
        return

    os.makedirs(config.RESTART_VALIDATION_DIR, exist_ok=True)
    report_file = os.path.join(
        config.RESTART_VALIDATION_DIR, f"restart_validation_step_{step:08d}.csv"
    )

    energy_diff = post_restart_state["energy"] - pre_restart_state["energy"]
    temp_diff = post_restart_state["temperature"] - pre_restart_state["temperature"]
    max_force_diff = np.max(
        np.abs(post_restart_state["max_force"] - pre_restart_state["max_force"])
    )
    pos_diff = np.max(
        np.linalg.norm(post_restart_state["positions"] - pre_restart_state["positions"], axis=1)
    )
    vel_diff = np.max(
        np.linalg.norm(post_restart_state["velocities"] - pre_restart_state["velocities"], axis=1)
    )

    with open(report_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Parameter", "Pre-restart", "Post-restart", "Difference"])
        writer.writerow(
            [
                "Restart Reason",
                pre_restart_state.get("restart_reason", "unknown"),
                "-",
                "-",
            ]
        )
        writer.writerow(
            ["Target ML Right (A)", pre_restart_state.get("target_z_ml", "-"), "-", "-"]
        )
        writer.writerow(
            [
                "Target Buffer Right (A)",
                pre_restart_state.get("target_z_buf", "-"),
                "-",
                "-",
            ]
        )
        writer.writerow(
            [
                "Target Subsystem Atoms",
                pre_restart_state.get("target_subsystem_atoms", "-"),
                "-",
                "-",
            ]
        )
        writer.writerow(
            [
                "Total Energy (eV)",
                f"{pre_restart_state['energy']:.6f}",
                f"{post_restart_state['energy']:.6f}",
                f"{energy_diff:.6f}",
            ]
        )
        writer.writerow(
            [
                "Temperature (K)",
                f"{pre_restart_state['temperature']:.2f}",
                f"{post_restart_state['temperature']:.2f}",
                f"{temp_diff:.2f}",
            ]
        )
        writer.writerow(
            [
                "Max Force (eV/Å)",
                f"{pre_restart_state['max_force']:.2f}",
                f"{post_restart_state['max_force']:.2f}",
                f"{max_force_diff:.2f}",
            ]
        )
        writer.writerow(["Max Position Diff (Å)", "-", "-", f"{pos_diff:.6f}"])
        writer.writerow(["Max Velocity Diff (Å/fs)", "-", "-", f"{vel_diff:.6f}"])
        writer.writerow(["Validation Time", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])

    cleanup_old_files(
        config.RESTART_VALIDATION_DIR,
        prefix="restart_validation_step_",
        suffix=".csv",
        keep_last=getattr(config, "RESTART_VALIDATION_KEEP_LAST", 0),
    )
    log(f"  [Validation] Restart report saved: {report_file}")
    log(f"    Trigger: {pre_restart_state.get('restart_reason', 'unknown')}")
    log(f"    Energy difference: {energy_diff:.6f} eV")
    log(f"    Temperature difference: {temp_diff:.2f} K")


def write_current_state_to_lammps_data(atoms, original_data_file: str, output_file: str):
    if rank != 0:
        return
    log(f"  [Write] Saving current state to {output_file}")

    (
        header,
        masses,
        box_bounds,
        atoms_dict,
        bonds,
        angles,
        dihedrals,
        impropers,
        atom_style,
        atom_cols,
    ) = _read_lammps_data_full(original_data_file)

    # Wrap with the original LAMMPS lower bounds. ASE atoms.wrap() assumes
    # a zero box origin and is wrong when xlo/ylo/zlo are nonzero.
    current_pos = np.asarray(atoms.get_positions(wrap=False), dtype=float).copy()
    boxlo_vec = np.array([box_bounds["xlo"], box_bounds["ylo"], box_bounds["zlo"]], dtype=float)
    boxhi_vec = np.array([box_bounds["xhi"], box_bounds["yhi"], box_bounds["zhi"]], dtype=float)
    boxlen_vec = boxhi_vec - boxlo_vec
    current_pos = boxlo_vec + np.mod(current_pos - boxlo_vec, boxlen_vec)
    current_vel = atoms.get_velocities()

    current_charges = atoms.arrays["mm_charges"].copy()

    for i, atom_dict in enumerate(atoms_dict):
        ase_idx = i
        atom_dict["x"] = current_pos[ase_idx, 0]
        atom_dict["y"] = current_pos[ase_idx, 1]
        atom_dict["z"] = current_pos[ase_idx, 2]
        atom_dict["vx"] = current_vel[ase_idx, 0]
        atom_dict["vy"] = current_vel[ase_idx, 1]
        atom_dict["vz"] = current_vel[ase_idx, 2]

        if current_charges is not None:
            atom_dict["charge"] = current_charges[ase_idx]

    with open(output_file, "w", encoding="latin-1") as f:
        f.write("LAMMPS data file with velocities\n\n")
        f.write(f"{len(atoms_dict)} atoms\n")
        f.write(f"{len(bonds)} bonds\n")
        f.write(f"{len(angles)} angles\n")
        f.write(f"{len(dihedrals)} dihedrals\n")
        f.write(f"{len(impropers)} impropers\n\n")

        atom_types = len(set(atom["type"] for atom in atoms_dict))
        bond_types = len(set(bond["type"] for bond in bonds)) if bonds else 0
        angle_types = len(set(angle["type"] for angle in angles)) if angles else 0
        dihedral_types = len(set(dihedral["type"] for dihedral in dihedrals)) if dihedrals else 0
        improper_types = len(set(improper["type"] for improper in impropers)) if impropers else 0

        f.write(f"{atom_types} atom types\n")
        f.write(f"{bond_types} bond types\n")
        f.write(f"{angle_types} angle types\n")
        f.write(f"{dihedral_types} dihedral types\n")
        f.write(f"{improper_types} improper types\n\n")

        xlo = box_bounds["xlo"]
        xhi = box_bounds["xhi"]
        ylo = box_bounds["ylo"]
        yhi = box_bounds["yhi"]
        zlo = box_bounds["zlo"]
        zhi = box_bounds["zhi"]
        f.write(
            f"{int(xlo) if xlo.is_integer() else xlo} {int(xhi) if xhi.is_integer() else xhi} xlo xhi\n"
        )
        f.write(
            f"{int(ylo) if ylo.is_integer() else ylo} {int(yhi) if yhi.is_integer() else yhi} ylo yhi\n"
        )
        f.write(
            f"{int(zlo) if zlo.is_integer() else zlo} {int(zhi) if zhi.is_integer() else zhi} zlo zhi\n\n"
        )

        f.write("Masses\n\n")
        for t in range(1, atom_types + 1):
            if t in masses:
                f.write(f"{int(t)} {masses[t]}\n")
        f.write("\n")

        f.write("Atoms # full\n\n")
        for atom in atoms_dict:
            aid = int(atom["id"])
            mol = int(atom.get("mol", 0)) if "mol" in atom else 0
            typ = int(atom["type"])
            q = float(atom.get("charge", 0.0))
            q_str = "0" if abs(q) < 1e-9 else f"{q:.6f}"
            x, y, z = float(atom["x"]), float(atom["y"]), float(atom["z"])
            f.write(f"{aid} {mol} {typ} {q_str} {x:.6f} {y:.6f} {z:.6f}\n")
        f.write("\n")

        f.write("Velocities\n\n")
        for atom in atoms_dict:
            aid = int(atom["id"])
            vx = float(atom["vx"])
            vy = float(atom["vy"])
            vz = float(atom["vz"])
            f.write(f"{aid} {vx:.10f} {vy:.10f} {vz:.10f}\n")
        f.write("\n")

        if bonds:
            f.write("Bonds\n\n")
            for bond in bonds:
                f.write(
                    f"{int(bond['id'])} {int(bond['type'])} {int(bond['a1'])} {int(bond['a2'])}\n"
                )
            f.write("\n")
        if angles:
            f.write("Angles\n\n")
            for angle in angles:
                f.write(
                    f"{int(angle['id'])} {int(angle['type'])} {int(angle['a1'])} {int(angle['a2'])} {int(angle['a3'])}\n"
                )
            f.write("\n")
        if dihedrals:
            f.write("Dihedrals\n\n")
            for dihedral in dihedrals:
                f.write(
                    f"{int(dihedral['id'])} {int(dihedral['type'])} {int(dihedral['a1'])} {int(dihedral['a2'])} {int(dihedral['a3'])} {int(dihedral['a4'])}\n"
                )
            f.write("\n")
        if impropers:
            f.write("Impropers\n\n")
            for improper in impropers:
                f.write(
                    f"{int(improper['id'])} {int(improper['type'])} {int(improper['a1'])} {int(improper['a2'])} {int(improper['a3'])} {int(improper['a4'])}\n"
                )
            f.write("\n")

    log(f"  [Write] Successfully updated {output_file}")


def regenerate_subsystem_files(new_mask, atoms_full=None):
    if rank != 0:
        return
    log("\n" + "=" * 60)
    log("[AUTO-RESTART] Regenerating ML Subsystem Files")
    log("=" * 60)

    current_data_file = FULL_STATE_DATA_FILE
    full_ff_file = LAMMPS_FORCE_FIELD
    ml_data_file = SUBSYSTEM_DATA_FILE
    ml_ff_file = SUBSYSTEM_FORCE_FIELD_FILE
    ml_xyz_file = SUBSYSTEM_XYZ_FILE

    log(f"Reading updated full system data: {current_data_file}")
    (
        header,
        masses,
        full_box_bounds,
        atoms_dict,
        bonds,
        angles,
        dihedrals,
        impropers,
        atom_style,
        atom_cols,
    ) = _read_lammps_data_full(current_data_file)

    if len(atoms_dict) != len(new_mask):
        raise RuntimeError(
            f"[Subsystem Rebuild] Atom count mismatch: data file has {len(atoms_dict)} atoms, "
            f"but restart mask has {len(new_mask)} entries."
        )

    selected_indices = np.where(new_mask)[0].tolist()

    log(
        f"Selected {len(selected_indices)} atoms for ML region out of {len(atoms_dict)} total atoms"
    )
    if not selected_indices:
        raise RuntimeError("[Subsystem Rebuild] No atoms selected for the ML/AP subsystem.")

    new_atoms, old2new_id = _build_new_atoms(atoms_dict, selected_indices)
    new_atoms, old2new_atom_type, old_atom_types_used = _remap_types(new_atoms)

    new_masses = {}
    for old_type in old_atom_types_used:
        new_type = old2new_atom_type[old_type]
        new_masses[new_type] = masses[old_type]

    new_bonds = _filter_topology(bonds, old2new_id, atom_keys=["a1", "a2"])
    new_angles = _filter_topology(angles, old2new_id, atom_keys=["a1", "a2", "a3"])
    new_dihedrals = _filter_topology(dihedrals, old2new_id, atom_keys=["a1", "a2", "a3", "a4"])
    new_impropers = _filter_topology(impropers, old2new_id, atom_keys=["a1", "a2", "a3", "a4"])

    max_new_id = len(new_atoms)
    for angle in new_angles:
        if angle["a1"] > max_new_id or angle["a2"] > max_new_id or angle["a3"] > max_new_id:
            raise RuntimeError(
                "[Subsystem Rebuild] Invalid angle atom ID detected after topology remapping."
            )

    old2new_bond_type = {}
    old2new_angle_type = {}
    old2new_dihedral_type = {}
    old2new_improper_type = {}

    if new_bonds:
        new_bonds, old2new_bond_type, _ = _remap_item_types(new_bonds)
    if new_angles:
        new_angles, old2new_angle_type, _ = _remap_item_types(new_angles)
    if new_dihedrals:
        new_dihedrals, old2new_dihedral_type, _ = _remap_item_types(new_dihedrals)
    if new_impropers:
        new_impropers, old2new_improper_type, _ = _remap_item_types(new_impropers)

    subsystem_charges = None
    if atoms_full is not None:
        try:
            subsystem_charges = atoms_full.arrays["mm_charges"][selected_indices].copy()
            log(f"  [SUCCESS] Using current subsystem mm_charges ({len(subsystem_charges)} atoms)")
        except KeyError:
            log(f"  [WARNING] mm_charges not found, using data file charges")

    _write_lammps_data_subsystem(
        ml_data_file,
        header,
        new_masses,
        full_box_bounds,
        new_atoms,
        new_bonds,
        new_angles,
        new_dihedrals,
        new_impropers,
        atom_style,
        atom_cols,
        main_system_indices=selected_indices,
        current_charges=subsystem_charges,
    )
    log(f"ML subsystem LAMMPS data file written to: {ml_data_file}")

    mapping = {
        "atom": old2new_atom_type,
        "bond": old2new_bond_type,
        "angle": old2new_angle_type,
        "dihedral": old2new_dihedral_type,
        "improper": old2new_improper_type,
    }
    _convert_force_field_subsystem(full_ff_file, ml_ff_file, mapping)
    log(f"ML subsystem force field file written to: {ml_ff_file}")

    from utils import write_xyz_file_manual

    write_xyz_file_manual(
        new_atoms_dict=new_atoms,
        old_type_to_mass_map=masses,
        old2new_atom_type=old2new_atom_type,
        full_box_bounds=full_box_bounds,
        filename=ml_xyz_file,
    )
    log(f"ML subsystem XYZ file regenerated: {ml_xyz_file}")
    save_active_partition_snapshot(new_mask)

    log("=" * 60)
    log("[AUTO-RESTART] Subsystem Regeneration Complete!")
    log("=" * 60 + "\n")


def build_adaptive_mask_for_boundaries(
    atoms, z_ml: float, z_buf: float, weight_cutoff: float, bulk_mol_ids: list
) -> np.ndarray:
    "Build adaptive mask for boundaries."
    mol_centers = calculate_molecule_centers(atoms)
    weight_dict = calculate_smoothing_weights(mol_centers, z_ml, z_buf, weight_cutoff)
    atom_weights = calculate_atom_weights(atoms, weight_dict)
    new_mask = atom_weights > weight_cutoff

    mol_ids = atoms.arrays["mol"]
    bulk_atom_mask = np.isin(mol_ids, list(bulk_mol_ids))
    if np.any(bulk_atom_mask):
        positions = atoms.get_positions()
        sub_bounds = np.array([[XLO_SUB, XHI_SUB], [YLO_SUB, YHI_SUB], [ZLO_SUB, ZHI_SUB]])
        bulk_in_region = np.all(
            (positions >= sub_bounds[:, 0]) & (positions <= sub_bounds[:, 1]), axis=1
        )
        new_mask = new_mask & (~bulk_atom_mask | (bulk_atom_mask & bulk_in_region))

    return new_mask


def get_reference_molecule_ids_for_subsystem(
    atoms, z_ml: float, z_buf: float, weight_cutoff: float, bulk_mol_ids: list
) -> set:
    """
    Return the molecule IDs that are already represented in the current
    adaptive ML/MM subsystem, i.e. ML core + Buffer.

    For this half-cell model, the controlled-restart trigger boundary is the
    ML/Buffer interface (current_ml_right), but molecules already present in
    the Buffer must be treated as reference molecules.  Otherwise normal
    Buffer -> ML thermal motion would be misclassified as a new MM molecule
    entering the ML region and would cause restarts every RESTART_CHECK_INTERVAL.

    Therefore:
      reference = molecules included by the AP subsystem mask at the last clean
                  initialization/restart (ML + Buffer);
      trigger   = non-reference molecule center crossing z <= current_ml_right.
    """
    if "mol" not in atoms.arrays:
        return set()

    sub_mask = build_adaptive_mask_for_boundaries(atoms, z_ml, z_buf, weight_cutoff, bulk_mol_ids)
    mol_ids = atoms.arrays["mol"]
    ref_ids = set(int(x) for x in np.unique(mol_ids[sub_mask]))
    ref_ids.update(int(x) for x in bulk_mol_ids)
    return ref_ids


def check_boundary_simple(
    atoms,
    reference_mol_ids_set: set,
    z_trigger: float = 40.0,
    trigger_margin: float = 0.0,
) -> bool:
    """
    Check whether a true MM molecule has crossed the ML/Buffer boundary.

    Correct half-cell criterion:
      - reference_mol_ids_set contains molecules already included in the
        AP subsystem at the last clean initialization/restart (ML + Buffer);
      - z_trigger is the current ML/Buffer interface, current_ml_right;
      - only a non-reference, non-bulk molecule with z_center <= z_trigger
        triggers adaptive_partition restart.

    This keeps Buffer -> ML motion from triggering restarts, while still
    catching an outside-MM molecule that unexpectedly enters the ML region.
    """
    if rank != 0:
        return False

    mol_centers = calculate_molecule_centers(atoms)
    needs_restart = False
    effective_trigger = float(z_trigger) - float(trigger_margin)
    bulk_ids = set(int(x) for x in BULK_MOL_IDS)

    log(
        f"  [Check] DYNAMIC ML/Buffer boundary check: non-reference MM molecules "
        f"with Z_center <= {effective_trigger:.4f} Å "
        f"(reference set = current ML+Buffer subsystem)"
    )

    for mol_id, z_center in mol_centers:
        mol_id = int(mol_id)

        if mol_id in reference_mol_ids_set:
            continue
        if mol_id in bulk_ids:
            continue

        if float(z_center) <= effective_trigger:
            log(
                f"  [ALERT] Non-reference MM molecule {mol_id} crossed ML/Buffer boundary "
                f"(Z_center={z_center:.2f} <= {effective_trigger:.2f} Å)."
            )
            needs_restart = True

    return needs_restart


def execute_fixed_step_sliding(sliding_state: dict, step: int) -> tuple[dict, float, float]:
    "Execute fixed step sliding."
    if not config.SLIDING_BOUNDARY_ENABLED:
        return (
            sliding_state,
            sliding_state["current_ml_right"],
            sliding_state["current_buf_right"],
        )

    last_slide_step = int(sliding_state.get("last_slide_step", 0))
    if (int(step) - last_slide_step) < int(config.SLIDING_EXECUTION_FREQ):
        return (
            sliding_state,
            sliding_state["current_ml_right"],
            sliding_state["current_buf_right"],
        )

    if sliding_state["total_slide_distance"] >= config.SLIDING_MAX_TOTAL_DISTANCE:
        if rank == 0 and step % (config.SLIDING_EXECUTION_FREQ * 10) == 0:
            log(
                f"  [Sliding Boundary] Maximum total displacement reached: {config.SLIDING_MAX_TOTAL_DISTANCE:.2f} A; boundary motion stopped"
            )
        return (
            sliding_state,
            sliding_state["current_ml_right"],
            sliding_state["current_buf_right"],
        )

    remaining_distance = config.SLIDING_MAX_TOTAL_DISTANCE - sliding_state["total_slide_distance"]
    actual_slide_distance = min(config.SLIDING_SINGLE_STEP_DISTANCE, remaining_distance)
    new_ml_right = sliding_state["current_ml_right"] + actual_slide_distance
    new_buf_right = sliding_state["current_buf_right"] + actual_slide_distance
    new_total_distance = sliding_state["total_slide_distance"] + actual_slide_distance

    new_sliding_state = {
        "current_ml_right": new_ml_right,
        "current_buf_right": new_buf_right,
        "total_slide_distance": new_total_distance,
        "last_slide_step": step,
    }

    if rank == 0:
        log(f"\n  [Sliding Boundary] Applying fixed-distance boundary update (step {step})")
        log(
            f"    Previous boundary-update step: {int(sliding_state.get('last_slide_step', 0))}, current step: {step}"
        )
        log(f"    Displacement: {actual_slide_distance:.2f} Å")
        log(
            f"    Total displacement: {new_total_distance:.2f} Å / {config.SLIDING_MAX_TOTAL_DISTANCE:.2f} Å"
        )
        log(f"    New boundary: ML={new_ml_right:.2f} Å, Buffer={new_buf_right:.2f} Å\n")

    return new_sliding_state, new_ml_right, new_buf_right


def check_energy_anomaly(current_energy: float, energy_state: dict, step: int) -> tuple[bool, dict]:
    "Check energy anomaly."
    if not config.ENERGY_ANOMALY_DETECTION_ENABLED:
        return False, energy_state

    if step <= config.ENERGY_BALANCE_STEPS:
        energy_state["last_energy"] = current_energy
        energy_state["consecutive_anomalies"] = 0
        energy_state["cumulative_energy_diff"] = 0.0
        return False, energy_state

    if energy_state.get("last_energy") is None:
        energy_state["last_energy"] = current_energy
        energy_state["consecutive_anomalies"] = 0
        energy_state["cumulative_energy_diff"] = 0.0
        return False, energy_state

    energy_diff = abs(current_energy - energy_state["last_energy"])

    if energy_diff > config.ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD:
        if rank == 0:
            log("\n" + "!" * 60)
            log(f"  [ENERGY EMERGENCY] Single-step energy difference exceeds emergency threshold")
            log(f"    Step: {step}")
            log(f"    Previous energy: {energy_state['last_energy']:.2f} eV")
            log(f"    Current energy: {current_energy:.2f} eV")
            log(f"    Energy difference: {energy_diff:.2f} eV")
            log(f"    Threshold: {config.ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD:.2f} eV")
            log("!" * 60 + "\n")
        return True, energy_state

    if energy_diff > config.ENERGY_SINGLE_STEP_WARNING_THRESHOLD:
        energy_state["consecutive_anomalies"] += 1
        energy_state["cumulative_energy_diff"] += energy_diff

        if rank == 0:
            log(
                f"\n  [ENERGY WARNING] Single-step energy difference exceeds warning threshold (step {step})"
            )
            log(f"    Energy difference: {energy_diff:.2f} eV")
            log(f"    Consecutive anomalous steps: {energy_state['consecutive_anomalies']}")
            log(
                f"    Cumulative energy difference: {energy_state['cumulative_energy_diff']:.2f} eV\n"
            )

        if (
            energy_state["consecutive_anomalies"] >= config.ENERGY_MAX_CONSECUTIVE_ANOMALIES
            and energy_state["cumulative_energy_diff"] > config.ENERGY_CONSECUTIVE_TOTAL_THRESHOLD
        ):
            if rank == 0:
                log("\n" + "!" * 60)
                log(
                    f"  [ENERGY EMERGENCY] Cumulative difference over anomalous steps exceeds threshold"
                )
                log(f"    Step: {step}")
                log(f"    Consecutive anomalous steps: {energy_state['consecutive_anomalies']}")
                log(
                    f"    Cumulative energy difference: {energy_state['cumulative_energy_diff']:.2f} eV"
                )
                log(f"    Threshold: {config.ENERGY_CONSECUTIVE_TOTAL_THRESHOLD:.2f} eV")
                log("!" * 60 + "\n")
            return True, energy_state

    else:
        energy_state["consecutive_anomalies"] = 0
        energy_state["cumulative_energy_diff"] = 0.0

    energy_state["last_energy"] = current_energy

    return False, energy_state


def main():
    # LOCAL COPY OF ALL CONFIG VARIABLES TO AVOID CLOSURE LOOKUP ISSUES
    local_LOG_FREQ = LOG_FREQ
    local_TRAJ_FREQ = TRAJ_FREQ
    local_TRAJ_FILE = TRAJ_FILE
    local_DUAL_TRAJ = DUAL_TRAJECTORY_OUTPUT
    local_TRAJ_WRAP = TRAJ_FILE_WRAP
    local_TRAJ_UNWRAP = TRAJ_FILE_UNWRAP
    local_LOG_FILE = LOG_FILE
    local_SIM_STEPS = SIMULATION_STEPS
    local_TIME_STEP = TIME_STEP
    local_TEMP = TEMPERATURE
    local_THERMO_TYPE = THERMOSTAT_TYPE
    local_LANGEVIN_FRIC = LANGEVIN_FRICTION
    local_Z_ML = Z_ML_BOUNDARY
    local_Z_BUF = Z_BUFFER_BOUNDARY
    local_AP_UPDATE = AP_UPDATE_FREQ
    local_WEIGHT_CUTOFF = BUFFER_WEIGHT_CUTOFF
    local_BULK_MOL_IDS = BULK_MOL_IDS
    local_RESTART_CHECK = RESTART_CHECK_INTERVAL
    local_PACKMAN_UPDATE = PACKMAN_UPDATE_FREQ
    local_LAMMPS_DATA = LAMMPS_DATA_FILE
    local_LAMMPS_FF = LAMMPS_FORCE_FIELD
    local_MACE_MODEL = MACE_MODEL_PATH
    local_FIX_XLO = FIX_XLO
    local_FIX_XHI = FIX_XHI
    local_FIX_YLO = FIX_YLO
    local_FIX_YHI = FIX_YHI
    local_FIX_ZLO = FIX_ZLO
    local_FIX_ZHI = FIX_ZHI
    local_FIX_MODE = getattr(config, "FIX_ATOM_SELECTION_MODE", "bulk_box")
    local_XLO_SUB = XLO_SUB
    local_XHI_SUB = XHI_SUB
    local_YLO_SUB = YLO_SUB
    local_YHI_SUB = YHI_SUB
    local_ZLO_SUB = ZLO_SUB
    local_ZHI_SUB = ZHI_SUB
    local_THERMOSTAT_TAU = THERMOSTAT_TAU
    local_RESTART_NORMALIZE = RESTART_TEMPERATURE_NORMALIZATION
    local_RESTART_MAX_DEVIATION = RESTART_MAX_TEMPERATURE_DEVIATION

    # STAGED WORKFLOW: minimization -> equilibration NVT -> production NVT
    local_MIN_STAGE = bool(getattr(config, "ENABLE_MINIMIZATION_STAGE", False))
    local_MIN_STEPS = int(getattr(config, "MINIMIZATION_STEPS", 0))
    local_MIN_FMAX = float(getattr(config, "MINIMIZATION_F_TOL", 0.05))
    local_MIN_LOG = str(getattr(config, "MINIMIZATION_LOG_FILE", "minimization.log"))

    local_EQ_STAGE = bool(getattr(config, "ENABLE_EQUILIBRATION_STAGE", False))
    local_EQ_STEPS = int(getattr(config, "EQUILIBRATION_STEPS", 0)) if local_EQ_STAGE else 0
    local_EQ_TEMP = float(getattr(config, "EQUILIBRATION_TEMPERATURE", local_TEMP))
    local_EQ_DT = float(getattr(config, "EQUILIBRATION_TIME_STEP", local_TIME_STEP))
    local_EQ_PACKMAN = bool(getattr(config, "EQUILIBRATION_PACKMAN_UPDATE_ENABLED", True))
    local_EQ_RESTART = bool(getattr(config, "EQUILIBRATION_RESTART_CHECK_ENABLED", True))
    local_EQ_OUTPUT = bool(getattr(config, "EQUILIBRATION_OUTPUT_ENABLED", True))

    local_PROD_STAGE = bool(getattr(config, "ENABLE_PRODUCTION_STAGE", True))
    local_PROD_STEPS = (
        int(getattr(config, "PRODUCTION_STEPS", local_SIM_STEPS)) if local_PROD_STAGE else 0
    )
    local_PROD_TEMP = float(getattr(config, "PRODUCTION_TEMPERATURE", local_TEMP))
    local_PROD_DT = float(getattr(config, "PRODUCTION_TIME_STEP", local_TIME_STEP))
    local_PROD_PACKMAN = bool(getattr(config, "PRODUCTION_PACKMAN_UPDATE_ENABLED", True))
    local_PROD_RESTART = bool(getattr(config, "PRODUCTION_RESTART_CHECK_ENABLED", True))
    local_PROD_OUTPUT = bool(getattr(config, "PRODUCTION_OUTPUT_ENABLED", True))
    local_TOTAL_MD_STEPS = max(0, local_EQ_STEPS + local_PROD_STEPS)
    if local_TOTAL_MD_STEPS <= 0:
        local_TOTAL_MD_STEPS = local_SIM_STEPS
        local_PROD_STEPS = local_SIM_STEPS
        local_PROD_STAGE = True

    log("=" * 60)
    log("STARTING ADAPTIVE AP-ML/MM SIMULATION WITH FIXED-STEP SLIDING BOUNDARY")
    log(f"THERMOSTAT: {local_THERMO_TYPE.upper()} (T={local_TEMP} K)")
    log("[MODIFIED] Batch charge prediction enabled, MM uses predicted charges")
    log(
        f"[CONFIG] Restart temperature normalization: {('ENABLED' if local_RESTART_NORMALIZE else 'DISABLED')}"
    )
    log("[Integrator] MD engine: md_engine.py")
    log(f"  - charge_history: every {local_PACKMAN_UPDATE} steps")
    log(f"  - snapshots: every {config.SNAPSHOT_FREQ} steps")
    log(f"  - restart_files: saved at each restart")
    log(f"  - restart_validation: checked at each restart")
    log("[STAGES] Workflow stage controls:")
    log(
        f"  - minimization: {'ENABLED' if local_MIN_STAGE else 'DISABLED'} (steps={local_MIN_STEPS}, fmax={local_MIN_FMAX})"
    )
    log(
        f"  - equilibration NVT: {'ENABLED' if local_EQ_STAGE else 'DISABLED'} (steps={local_EQ_STEPS}, T={local_EQ_TEMP} K)"
    )
    log(
        f"  - production NVT: {'ENABLED' if local_PROD_STAGE else 'DISABLED'} (steps={local_PROD_STEPS}, T={local_PROD_TEMP} K)"
    )
    log("[Integrator] ASE Langevin integration")
    log("=" * 60)

    if rank == 0:
        save_fixed_charge_reference_from_original(local_LAMMPS_DATA, FIXED_CHARGE_REFERENCE_FILE)

    current_data_file = local_LAMMPS_DATA
    persistent_current_file = FULL_STATE_DATA_FILE
    if rank == 0:
        start_input_mode = str(getattr(config, "START_INPUT_MODE", "original")).lower()
        use_persistent_structure = start_input_mode == "persistent_structure" and os.path.exists(
            persistent_current_file
        )
        if use_persistent_structure:
            log(
                f"[INIT] Using persistent structure as a NEW MD starting point: {persistent_current_file}. "
                "Global step/stage counters restart from zero."
            )
        else:
            if not os.path.exists(local_LAMMPS_DATA):
                raise FileNotFoundError(f"Original LAMMPS data file not found: {local_LAMMPS_DATA}")
            shutil.copy(local_LAMMPS_DATA, persistent_current_file)
            for stale_state in (
                DYNAMIC_CHARGE_SNAPSHOT_FILE,
                ACTIVE_PARTITION_SNAPSHOT_FILE,
            ):
                if os.path.exists(stale_state):
                    os.remove(stale_state)
            mode_text = (
                "START_INPUT_MODE=original"
                if start_input_mode == "original"
                else "persistent file not found"
            )
            log(f"[INIT] Created fresh current state ({mode_text}): {persistent_current_file}")

    # All ranks/process paths must agree; multi-rank runs are rejected by utils.py.
    current_data_file = persistent_current_file

    if rank == 0:
        if not os.path.exists(SUBSYSTEM_DATA_FILE):
            log("\n" + "!" * 60)
            log(f"[INIT] {SUBSYSTEM_DATA_FILE} not found!")
            log("[INIT] Running automatic subsystem initialization...")
            log("!" * 60 + "\n")
            initialize_mlmm_files()
        else:
            log(f"[INIT] {SUBSYSTEM_DATA_FILE} found.")

    sliding_state = None
    pending_sliding_state = None
    energy_state = None
    global_reference_mol_ids_set = None
    global_atoms_full = None
    global_fix_mask = None
    global_mm_calc = None
    global_ml_calc = None
    simulation_start_step = 0
    minimization_done = False
    just_restarted = False

    is_first_step_after_restart = False

    charge_smoothing_active = False
    charge_smoothing_step = 0
    q_old = None
    q_new = None
    delta_q = None
    original_observers = None
    restart_just_happened = False
    consecutive_charge_rejects = 0

    # [CRITICAL FIX] Emergency stop must escape both the ASE callback and the
    # outer stage/restart loop.  Returning from run_step() alone only stops the
    # callback, which previously caused the same step to be reloaded forever.
    emergency_terminated = False
    emergency_reason = ""
    emergency_step = None

    # [ENERGY CONTINUITY FIX]
    # This state survives calculator reconstruction at equilibration -> production
    # transitions and controlled restarts.  A newly constructed calculator is
    # evaluated once on the saved boundary structure and receives a constant
    # energy shift so that the reported AP-ML/MM energy remains continuous.
    # Forces are unaffected because the correction is position-independent.
    persistent_energy_continuity = {
        "energy_reference": None,
        "continuity_shift": 0.0,
        "last_reported_energy": None,
        "last_mask_indices": None,
        "ml_energy_offset": None,
        "ml_energy_offset_natoms": None,
        # Set explicitly whenever subsystem files are rebuilt at a segment boundary.
        "force_alignment_pending": False,
    }

    performance_monitor = MDPerformanceMonitor()

    try:
        while True:
            if global_atoms_full is None:
                log(f"Loading full system from {current_data_file}")
                global_atoms_full = read_lammps_system(current_data_file)
                log(f"System loaded: {len(global_atoms_full)} atoms")
            else:
                log(f"[AUTO-RESTART] Re-loading system from {current_data_file}")
                global_atoms_full = read_lammps_system(current_data_file)

            # Restore immutable fixed charges and the latest accepted dynamic charges.
            attach_fixed_charge_reference(global_atoms_full, FIXED_CHARGE_REFERENCE_FILE)
            restore_dynamic_charge_snapshot(global_atoms_full, DYNAMIC_CHARGE_SNAPSHOT_FILE)

            # Reproduce the exact committed AP atom identities. Atom count alone is
            # insufficient because different atoms can enter/leave while count stays equal.
            committed_mask = load_active_partition_snapshot(len(global_atoms_full))
            if committed_mask is None:
                committed_mask = build_adaptive_mask_for_boundaries(
                    global_atoms_full,
                    local_Z_ML,
                    local_Z_BUF,
                    local_WEIGHT_CUTOFF,
                    local_BULK_MOL_IDS,
                )
                ensure_subsystem_files_match_mask(
                    committed_mask,
                    global_atoms_full,
                    mm_calc=None,
                    reason="startup without active-index snapshot",
                    allow_regeneration=True,
                )
            else:
                ensure_subsystem_files_match_mask(
                    committed_mask,
                    global_atoms_full,
                    mm_calc=None,
                    reason="startup exact-index validation",
                    allow_regeneration=True,
                )

            enforce_fixed_charges_outside_mask(global_atoms_full, committed_mask)
            validate_inherited_dynamic_charges(global_atoms_full, committed_mask)
            save_dynamic_charge_snapshot(global_atoms_full)
            committed_indices = np.where(committed_mask)[0].astype(int)
            persistent_energy_continuity["last_mask_indices"] = tuple(committed_indices.tolist())

            if np.any(global_atoms_full.get_masses() <= 0):
                raise ValueError("Invalid atomic masses")

            # Build the frozen-atom mask from the authoritative helper.
            # Default mode "bulk_box" freezes only deep electrode/bulk atoms,
            # not any electrolyte atoms that happen to be in the same z slab.
            global_fix_mask = build_fixed_atom_mask(
                global_atoms_full, mode=local_FIX_MODE, log_details=True
            )

            velocities = global_atoms_full.get_velocities()
            if rank == 0:
                free_atoms_vel = velocities[~global_fix_mask]
                avg_abs_vel = np.mean(np.abs(free_atoms_vel))
                log(f"[Velocity Check] Average velocity of free atoms: {avg_abs_vel:.6f} A/fs")

                initial_temp = calculate_temperature(global_atoms_full, global_fix_mask)
                log(f"[Temperature Check] System temperature after loading: {initial_temp:.2f} K")

            velocities[global_fix_mask] = 0.0
            global_atoms_full.set_velocities(velocities)

            log("Initializing LAMMPS MM calculator")
            global_mm_calc = LAMMPSCalculator(
                full_data_file=current_data_file, full_ff_file=local_LAMMPS_FF
            )

            if rank == 0:
                corrected_pos = global_mm_calc.get_initial_corrected_positions("full")
                if corrected_pos is not None:
                    global_atoms_full.set_positions(corrected_pos)
                    log(
                        f"  [Init Sync] Updated ASE starting positions to match LAMMPS topology-aware reset"
                    )
                    # LAMMPS reset_atoms image all can wrap/shift coordinates.  The
                    # frozen-atom mask must be rebuilt after this synchronization,
                    # otherwise the MD integrator may freeze a different atom set
                    # than the one implied by the printed FIX_* bounds.
                    global_fix_mask = build_fixed_atom_mask(
                        global_atoms_full, mode=local_FIX_MODE, log_details=True
                    )
                    velocities = global_atoms_full.get_velocities()
                    velocities[global_fix_mask] = 0.0
                    global_atoms_full.set_velocities(velocities)

            if global_ml_calc is None:
                log("Initializing MACE ML calculator")
                global_ml_calc = MACECalculatorWrapper(local_MACE_MODEL)
            else:
                log("Re-using existing MACE calculator")

            if sliding_state is None:
                if rank == 0:
                    log("\n" + "=" * 60)
                    log("[INIT] Initializing fixed-distance boundary updates")
                    log("=" * 60)
                sliding_state = {
                    "current_ml_right": config.SLIDING_INITIAL_ML_RIGHT,
                    "current_buf_right": config.SLIDING_INITIAL_BUFFER_RIGHT,
                    "total_slide_distance": 0.0,
                    "last_slide_step": 0,
                }

                if rank == 0:
                    log(f"  Initial ML outer boundary: {config.SLIDING_INITIAL_ML_RIGHT:.2f} Å")
                    log(
                        f"  Initial Buffer outer boundary: {config.SLIDING_INITIAL_BUFFER_RIGHT:.2f} Å"
                    )
                    log(f"  Boundary update every {config.SLIDING_EXECUTION_FREQ} steps")
                    log(f"  Displacement per update: {config.SLIDING_SINGLE_STEP_DISTANCE:.2f} Å")
                    log(f"  Maximum total displacement: {config.SLIDING_MAX_TOTAL_DISTANCE:.2f} Å")

            if pending_sliding_state is not None:
                if rank == 0:
                    log("\n" + "=" * 60)
                    log("[Sliding Boundary] Restart complete; committing ML/Buffer boundaries")
                    log("=" * 60)
                    log(
                        f"  ML outer boundary: {sliding_state['current_ml_right']:.4f} -> {pending_sliding_state['current_ml_right']:.4f} Å"
                    )
                    log(
                        f"  Buffer outer boundary: {sliding_state['current_buf_right']:.4f} -> {pending_sliding_state['current_buf_right']:.4f} Å"
                    )
                    log("=" * 60 + "\n")
                sliding_state.update(pending_sliding_state)
                pending_sliding_state = None

                if global_mm_calc is not None:
                    global_mm_calc.reset_subsystem()

            if energy_state is None:
                if rank == 0:
                    log("\n" + "=" * 60)
                    log("[INIT] Initializing energy anomaly detection")
                    log("=" * 60)
                energy_state = {
                    "last_energy": None,
                    "consecutive_anomalies": 0,
                    "cumulative_energy_diff": 0.0,
                }

                if rank == 0:
                    log(f"  Initial detection-free interval: {config.ENERGY_BALANCE_STEPS} steps")
                    log(
                        f"  Single-step emergency threshold: {config.ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD:.2f} eV"
                    )
                    log(
                        f"  Single-step warning threshold: {config.ENERGY_SINGLE_STEP_WARNING_THRESHOLD:.2f} eV"
                    )
                    log(
                        f"  Maximum consecutive anomalies: {config.ENERGY_MAX_CONSECUTIVE_ANOMALIES}"
                    )
                    log(
                        f"  Cumulative threshold: {config.ENERGY_CONSECUTIVE_TOTAL_THRESHOLD:.2f} eV"
                    )

            # Reference molecule set for adaptive controlled restart
            # Half-cell model criterion:
            #   reference = molecules already contained in the active AP subsystem
            #               at this clean initialization/restart (ML + Buffer);
            #   trigger   = only a non-reference MM molecule crossing the ML/Buffer
            #               interface, z_center <= current_ml_right, requests a
            #               controlled restart.
            #
            # This prevents normal Buffer -> ML motion from causing repeated
            # restarts every RESTART_CHECK_INTERVAL.
            if rank == 0:
                log("\n" + "=" * 60)
                log("[Reference] Updating ML+Buffer reference molecule IDs")
                log("=" * 60)

            committed_idx_ref = np.asarray(
                persistent_energy_continuity.get("last_mask_indices", ()), dtype=int
            )
            if len(committed_idx_ref) == 0:
                raise RuntimeError(
                    "Committed AP indices are unavailable for restart reference tracking."
                )
            mol_ids_ref = np.asarray(global_atoms_full.arrays["mol"], dtype=int)
            global_reference_mol_ids_set = set(
                int(x) for x in np.unique(mol_ids_ref[committed_idx_ref])
            )

            if rank == 0:
                log(
                    f"[Reference] Tracking {len(global_reference_mol_ids_set)} ML+Buffer molecule IDs "
                    f"for restart checks. ML/Buffer trigger boundary: "
                    f"Z <= {sliding_state['current_ml_right']:.4f} Å; "
                    f"Buffer outer boundary: Z <= {sliding_state['current_buf_right']:.4f} Å."
                )

            from ase import units
            from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
            from ase.calculators.calculator import Calculator, all_changes

            if local_THERMO_TYPE.lower() == "berendsen":
                from ase.md.nvtberendsen import NVTBerendsen

            class MLMMCalculator(Calculator):
                implemented_properties = ["energy", "forces"]

                def __init__(self, mm_calc_ref, ml_calc_ref, **kwargs):
                    Calculator.__init__(self, **kwargs)
                    self.mm_calc = mm_calc_ref
                    self.ml_calc = ml_calc_ref
                    self.step_counter = 0

                    self.z_ml = sliding_state["current_ml_right"]
                    self.z_buf = sliding_state["current_buf_right"]
                    self.ap_update_freq = local_AP_UPDATE
                    self.weight_cutoff = local_WEIGHT_CUTOFF
                    self.current_atom_weights = None

                    self.in_sub_active = None
                    self.main_indices_active = None

                    # [SEGMENT MASK INHERITANCE]
                    # A new Calculator object is created at stage transitions and
                    # controlled restarts.  The AP subsystem itself, however, is a
                    # committed segment-level object and must not be re-selected from
                    # the instantaneous geometry on the first force call.  Reuse the
                    # exact global atom indices that produced the existing
                    # ml_subsystem.data file.  Normal AP-mask fluctuations are only
                    # observed; they do not replace this active mask in-place.
                    self.last_sub_mask = None
                    saved_mask_indices = persistent_energy_continuity.get("last_mask_indices", None)
                    if saved_mask_indices is not None:
                        saved_idx = np.asarray(saved_mask_indices, dtype=int)
                        n_full = len(global_atoms_full)
                        valid = (
                            saved_idx.ndim == 1
                            and len(saved_idx) > 0
                            and np.all(saved_idx >= 0)
                            and np.all(saved_idx < n_full)
                            and len(np.unique(saved_idx)) == len(saved_idx)
                        )
                        declared_n = count_lammps_data_atoms(SUBSYSTEM_DATA_FILE)
                        if valid and declared_n == len(saved_idx):
                            inherited_mask = np.zeros(n_full, dtype=bool)
                            inherited_mask[saved_idx] = True
                            self.last_sub_mask = inherited_mask
                            self.in_sub_active = inherited_mask.copy()
                            self.main_indices_active = saved_idx.copy()
                            if rank == 0:
                                log(
                                    f"  [Sub Sync] Inherited committed segment mask: "
                                    f"{len(saved_idx)} atoms, matching ml_subsystem.data"
                                )
                        elif rank == 0:
                            log(
                                "  [Sub Sync WARNING] Saved active-mask indices could not be "
                                f"reused (valid={valid}, saved={len(saved_idx)}, "
                                f"data={declared_n}). The segment boundary must synchronize "
                                "the subsystem before force evaluation."
                            )

                    self.bulk_mol_ids = set(local_BULK_MOL_IDS)

                    self.ap_restart_needed = False
                    self.ap_restart_new_mask = None
                    self.ap_restart_changed_atoms = 0

                    # [ENERGY ZERO ALIGNMENT] ML and MM absolute energies use different zero points.
                    # Store a constant ML offset for the active subsystem; forces are unchanged.
                    self.ml_energy_offset = None
                    self.ml_energy_offset_natoms = None
                    self._offset_state_checked = False

                    # Constant correction carried across calculator reconstruction.
                    self.energy_continuity_shift = float(
                        persistent_energy_continuity.get("continuity_shift", 0.0) or 0.0
                    )
                    self._previous_reported_energy = persistent_energy_continuity.get(
                        "last_reported_energy", None
                    )
                    self._continuity_alignment_pending = bool(
                        persistent_energy_continuity.get("force_alignment_pending", False)
                        or self._previous_reported_energy is not None
                    )

                    # [LOGGING ENERGY REFERENCE]
                    # Keep the physical/ASE energy returned by the calculator unchanged, but
                    # record a shifted energy for logs and plotting:
                    #   E_total_shifted = E_total_raw - E_total_reference
                    # This removes the arbitrary constant ML/MM zero-point offset from the
                    # main log without changing forces or MD propagation.
                    self.energy_reference = persistent_energy_continuity.get(
                        "energy_reference", None
                    )

                def calculate(self, atoms=None, properties=["energy"], system_changes=all_changes):
                    Calculator.calculate(self, atoms, properties, system_changes)
                    self.current_atoms = atoms.copy()
                    self.results = {}
                    self.e_components = {}

                    if not charge_smoothing_active and self.step_counter % self.ap_update_freq == 0:
                        mol_centers = calculate_molecule_centers(atoms)
                        weight_dict = calculate_smoothing_weights(
                            mol_centers, self.z_ml, self.z_buf, self.weight_cutoff
                        )
                        self.current_atom_weights = calculate_atom_weights(atoms, weight_dict)

                        mol_ids = atoms.arrays["mol"]
                        positions = atoms.get_positions()

                        new_mask = self.current_atom_weights > self.weight_cutoff
                        bulk_atom_mask = np.isin(mol_ids, list(self.bulk_mol_ids))
                        if np.any(bulk_atom_mask):
                            sub_bounds = np.array(
                                [
                                    [local_XLO_SUB, local_XHI_SUB],
                                    [local_YLO_SUB, local_YHI_SUB],
                                    [local_ZLO_SUB, local_ZHI_SUB],
                                ]
                            )
                            bulk_in_region = np.all(
                                (positions >= sub_bounds[:, 0]) & (positions <= sub_bounds[:, 1]),
                                axis=1,
                            )
                            new_mask = (self.current_atom_weights > self.weight_cutoff) & (
                                ~bulk_atom_mask | (bulk_atom_mask & bulk_in_region)
                            )

                            if rank == 0:
                                total_bulk = np.sum(bulk_atom_mask)
                                selected_bulk = np.sum(new_mask & bulk_atom_mask)
                                log(
                                    f"  Bulk atoms: {selected_bulk}/{total_bulk} selected for AP subsystem from bulk/electrode region"
                                )

                        if self.last_sub_mask is None:
                            self.last_sub_mask = new_mask.copy()
                            self.in_sub_active = new_mask.copy()
                            self.main_indices_active = np.where(new_mask)[0]
                        elif not np.array_equal(new_mask, self.last_sub_mask):
                            changed = int(np.sum(new_mask != self.last_sub_mask))
                            if bool(
                                getattr(config, "AP_MASK_RESTART_ENABLED", False)
                            ) and changed >= int(
                                getattr(config, "AP_MASK_RESTART_MIN_CHANGED_ATOMS", 1)
                            ):
                                self.ap_restart_needed = True
                                self.ap_restart_new_mask = new_mask.copy()
                                self.ap_restart_changed_atoms = changed
                                if rank == 0:
                                    log(
                                        f"  [AP] Mask changed for {changed} atoms; controlled restart requested by AP_MASK_RESTART_ENABLED"
                                    )
                            else:
                                self.ap_restart_needed = False
                                if rank == 0:
                                    log(
                                        f"  [AP] Mask changed for {changed} atoms; keeping current subsystem until physical boundary restart"
                                    )
                            self.in_sub_active = self.last_sub_mask.copy()
                            self.main_indices_active = np.where(self.in_sub_active)[0]
                        else:
                            self.in_sub_active = self.last_sub_mask.copy()
                            if self.main_indices_active is None:
                                self.main_indices_active = np.where(self.in_sub_active)[0]

                        if rank == 0:
                            current_mask = (
                                new_mask if self.in_sub_active is None else self.in_sub_active
                            )
                            subsystem_weights = self.current_atom_weights[current_mask]
                            n_ml = np.sum(subsystem_weights >= (1.0 - self.weight_cutoff))
                            n_buf = np.sum(
                                (subsystem_weights > self.weight_cutoff)
                                & (subsystem_weights < (1.0 - self.weight_cutoff))
                            )
                            log(
                                f"  [Weight Diagnostics] Max weight: {np.max(self.current_atom_weights):.6f}, Min weight: {np.min(self.current_atom_weights):.6f}"
                            )
                            log(
                                f"  Weights updated: {n_ml} ML atoms, {n_buf} buffer atoms in subsystem (total {n_ml + n_buf})"
                            )

                    # 1. Calculate Full System (MM)
                    e_mm_full, f_mm_full, pe_atom_mm_full = self.mm_calc.calculate_full_system(
                        atoms
                    )

                    # 2. Get Subsystem
                    if self.in_sub_active is None:
                        _, self.in_sub_active, self.main_indices_active = extract_subsystem(atoms)
                    if self.main_indices_active is None:
                        self.main_indices_active = np.where(self.in_sub_active)[0]

                    atoms_sub = atoms[self.in_sub_active].copy()
                    atoms_sub.set_cell(atoms.get_cell())
                    atoms_sub.pbc = atoms.pbc

                    # Assign UNIQUE TAGS to track atoms (main system index)
                    atoms_sub.set_tags(self.main_indices_active)

                    # 3. Calculate Subsystem
                    # [CRITICAL RESTART/SYNC FIX]
                    # Before creating/reusing the subsystem LAMMPS instance, make sure
                    # ml_subsystem.data was generated from exactly the same active mask.
                    # Otherwise LAMMPS may still contain/read the old subsystem size
                    # (e.g. 1577 atoms) while atoms_sub already has the new size
                    # (e.g. 1553 atoms), causing force-length mismatch.
                    # Runtime calculation is validation-only.  Never rebuild the
                    # subsystem inside calculate(); AP membership changes are
                    # committed exclusively by the outer controlled-restart path.
                    ensure_subsystem_files_match_mask(
                        self.in_sub_active,
                        atoms,
                        self.mm_calc,
                        reason="before calculate_subsystem",
                        allow_regeneration=False,
                    )

                    # Restore the ML/MM zero-point offset only when the active atom
                    # identity is exactly the same as in the previous calculator.
                    # Atom count alone is insufficient: two different subsystems may
                    # contain the same number of atoms but require different offsets.
                    if not self._offset_state_checked:
                        current_mask_indices = tuple(
                            np.asarray(self.main_indices_active, dtype=int).tolist()
                        )
                        previous_mask_indices = persistent_energy_continuity.get(
                            "last_mask_indices", None
                        )
                        if previous_mask_indices == current_mask_indices:
                            saved_offset = persistent_energy_continuity.get(
                                "ml_energy_offset", None
                            )
                            saved_natoms = persistent_energy_continuity.get(
                                "ml_energy_offset_natoms", None
                            )
                            if saved_offset is not None and saved_natoms == len(atoms_sub):
                                self.ml_energy_offset = float(saved_offset)
                                self.ml_energy_offset_natoms = int(saved_natoms)
                                if rank == 0:
                                    log(
                                        f"  [Energy Align] Reused persistent ML/MM offset "
                                        f"{self.ml_energy_offset:.6f} eV for unchanged subsystem."
                                    )
                        self._offset_state_checked = True

                    e_mm_sub, f_mm_sub, pe_atom_mm_sub = self.mm_calc.calculate_subsystem(atoms_sub)
                    e_ml_sub_raw, f_ml_sub, pe_atom_ml_sub_raw = self.ml_calc.calculate_subsystem(
                        atoms_sub
                    )

                    # [ENERGY ZERO ALIGNMENT]
                    # ML and MM absolute energies are not on the same zero-point scale.  This is
                    # a constant shift only; it does not change ML forces.  The offset is initialized
                    # from the first active subsystem so E_ML_sub_aligned ~= E_MM_sub at the reference
                    # structure, then kept fixed while the active subsystem is unchanged.
                    if bool(getattr(config, "ML_MM_ENERGY_ALIGN_ENABLED", True)):
                        reset_offset = (
                            self.ml_energy_offset is None
                            or self.ml_energy_offset_natoms != len(atoms_sub)
                        )
                        if reset_offset:
                            self.ml_energy_offset = float(e_mm_sub - e_ml_sub_raw)
                            self.ml_energy_offset_natoms = len(atoms_sub)
                            if rank == 0:
                                log(
                                    f"  [Energy Align] ML zero shifted by {self.ml_energy_offset:.6f} eV "
                                    f"for active subsystem with {len(atoms_sub)} atoms. "
                                    f"E_ML_raw={e_ml_sub_raw:.6f}, E_MM_sub={e_mm_sub:.6f}"
                                )

                        per_atom_offset = self.ml_energy_offset / max(1, len(atoms_sub))
                        pe_atom_ml_sub = pe_atom_ml_sub_raw + per_atom_offset
                        e_ml_sub = float(e_ml_sub_raw + self.ml_energy_offset)
                    else:
                        self.ml_energy_offset = 0.0
                        self.ml_energy_offset_natoms = len(atoms_sub)
                        pe_atom_ml_sub = pe_atom_ml_sub_raw
                        e_ml_sub = float(e_ml_sub_raw)

                    # [DIRECT-ORDER FIX] mm_calculator.py already returns f_mm_sub and pe_atom_mm_sub
                    # in atoms_sub order after strict direct-order validation.  Do not remap again.

                    if len(f_mm_sub) != len(atoms_sub):
                        raise RuntimeError(
                            f"Force array length mismatch: f_mm_sub has {len(f_mm_sub)} elements, "
                            f"but atoms_sub has {len(atoms_sub)} atoms. This indicates a subsystem state sync error."
                        )

                    if len(f_ml_sub) != len(atoms_sub):
                        raise RuntimeError(
                            f"ML force array length mismatch: f_ml_sub has {len(f_ml_sub)} elements, "
                            f"but atoms_sub has {len(atoms_sub)} atoms."
                        )

                    # 4. Get weights
                    if self.current_atom_weights is None:
                        weights_sub = np.ones(len(atoms_sub))
                    else:
                        weights_sub = self.current_atom_weights[self.in_sub_active]

                    if len(weights_sub) != len(atoms_sub):
                        raise RuntimeError(
                            f"Weights array length mismatch: weights_sub has {len(weights_sub)} elements, "
                            f"but atoms_sub has {len(atoms_sub)} atoms."
                        )
                    # 5. Split masks for logging
                    mask_R1_sub = weights_sub >= (1.0 - self.weight_cutoff)
                    mask_R2_sub = (weights_sub > self.weight_cutoff) & (
                        weights_sub < (1.0 - self.weight_cutoff)
                    )

                    e_ml_R1 = (
                        np.sum(pe_atom_ml_sub[mask_R1_sub]) if np.sum(mask_R1_sub) > 0 else 0.0
                    )
                    e_ml_R2 = (
                        np.sum(pe_atom_ml_sub[mask_R2_sub]) if np.sum(mask_R2_sub) > 0 else 0.0
                    )

                    # Energy calculation
                    sum_ml_sub = np.sum(pe_atom_ml_sub)
                    mm_atomic_energies_valid = not np.allclose(pe_atom_mm_sub, 0.0)

                    e_mm_R1 = 0.0
                    e_mm_R2 = 0.0
                    if mm_atomic_energies_valid:
                        delta_e_per_atom = pe_atom_ml_sub - pe_atom_mm_sub
                        e_mm_R1 = (
                            np.sum(pe_atom_mm_sub[mask_R1_sub]) if np.sum(mask_R1_sub) > 0 else 0.0
                        )
                        e_mm_R2 = (
                            np.sum(pe_atom_mm_sub[mask_R2_sub]) if np.sum(mask_R2_sub) > 0 else 0.0
                        )
                    else:
                        if rank == 0 and self.step_counter % 500 == 0:
                            log(
                                f"  [Info] LAMMPS pe/atom unavailable. Using per-atom conservative repartitioning."
                            )

                        if abs(sum_ml_sub) > 1e-6:
                            pe_atom_mm_sub = e_mm_sub * (pe_atom_ml_sub / sum_ml_sub)
                        else:
                            pe_atom_mm_sub = np.full_like(pe_atom_ml_sub, e_mm_sub / len(atoms_sub))

                        delta_e_per_atom = pe_atom_ml_sub - pe_atom_mm_sub
                        e_mm_R1 = (
                            np.sum(pe_atom_mm_sub[mask_R1_sub]) if np.sum(mask_R1_sub) > 0 else 0.0
                        )
                        e_mm_R2 = (
                            np.sum(pe_atom_mm_sub[mask_R2_sub]) if np.sum(mask_R2_sub) > 0 else 0.0
                        )

                    energy_correction = np.sum(weights_sub * delta_e_per_atom)

                    # Force mapping: F = F_MM_full + w(F_ML_sub-F_MM_sub) + F_field.
                    delta_F = f_ml_sub - f_mm_sub
                    if len(delta_F) != len(self.main_indices_active):
                        raise IndexError(
                            f"Fatal Index Mismatch: delta_F has {len(delta_F)} elements, "
                            f"but main_indices has {len(self.main_indices_active)}."
                        )

                    f_ap_correction = np.zeros_like(f_mm_full)
                    f_ap_correction[self.main_indices_active] = weights_sub[:, np.newaxis] * delta_F
                    f_field = calculate_electric_field_force(atoms)
                    f_total = f_mm_full + f_ap_correction + f_field

                    # Fixed atoms are excluded from propagation and diagnostic components.
                    f_mm_component = f_mm_full.copy()
                    f_mm_component[global_fix_mask] = 0.0
                    f_ap_correction[global_fix_mask] = 0.0
                    f_field[global_fix_mask] = 0.0
                    f_total[global_fix_mask] = 0.0
                    self.force_components = {
                        "F_MM_full": f_mm_component,
                        "F_AP_correction": f_ap_correction.copy(),
                        "F_field": f_field.copy(),
                    }
                    force_reassembled = f_mm_component + f_ap_correction + f_field
                    force_closure_max = (
                        float(np.max(np.abs(f_total - force_reassembled))) if len(f_total) else 0.0
                    )
                    closure_tol = float(getattr(config, "FORCE_ASSEMBLY_CLOSURE_TOL", 1.0e-10))
                    if force_closure_max > closure_tol:
                        msg = (
                            f"Subtractive force assembly closure failed: max residual={force_closure_max:.6e} eV/A "
                            f"> tolerance={closure_tol:.6e} eV/A"
                        )
                        if bool(getattr(config, "FORCE_ASSEMBLY_CLOSURE_FATAL", True)):
                            raise RuntimeError(msg)
                        if rank == 0:
                            log(f"  [FORCE CLOSURE WARNING] {msg}")

                    e_field = calculate_electric_field_energy(atoms)

                    # Base AP-ML/MM energy before the cross-segment continuity shift.
                    e_total_base = float(e_mm_full + energy_correction + e_field)

                    # When a calculator is reconstructed, evaluate the saved boundary
                    # structure once and choose a constant correction that reproduces
                    # the final reported energy of the preceding segment.  This also
                    # handles a legitimate AP-subsystem change, where a newly aligned
                    # ML zero point would otherwise create a large artificial jump.
                    if self._continuity_alignment_pending:
                        old_shift = float(self.energy_continuity_shift)
                        unaligned_reported = e_total_base + old_shift
                        delta_shift = float(self._previous_reported_energy) - unaligned_reported
                        self.energy_continuity_shift = old_shift + delta_shift
                        self._continuity_alignment_pending = False
                        persistent_energy_continuity["force_alignment_pending"] = False
                        if rank == 0:
                            log(
                                f"  [Energy Continuity] Applied constant segment shift {delta_shift:+.6f} eV; "
                                f"cumulative shift={self.energy_continuity_shift:+.6f} eV."
                            )

                    e_total_raw = float(e_total_base + self.energy_continuity_shift)

                    if self.energy_reference is None:
                        self.energy_reference = e_total_raw
                        if rank == 0:
                            log(
                                f"  [Energy Reference] E_total_reference set to {self.energy_reference:.6f} eV. "
                                f"Log column E_total_shifted will use E_total_raw - E_total_reference."
                            )
                    e_total_shifted = e_total_raw - float(self.energy_reference)

                    self.results["energy"] = e_total_raw
                    self.results["forces"] = f_total
                    if bool(getattr(config, "SAVE_FORCE_VALIDATION_SNAPSHOTS", False)):
                        self.validation_state = capture_state(
                            atoms,
                            atoms_sub,
                            self.main_indices_active,
                            weights_sub,
                            self.weight_cutoff,
                            global_fix_mask,
                            f_mm_full,
                            f_ml_sub,
                            f_mm_sub,
                            f_total,
                            calculate_electric_field_force(atoms),
                        )

                    self.e_components = {
                        "E_total": e_total_raw,
                        "E_total_raw": e_total_raw,
                        "E_total_shifted": e_total_shifted,
                        "E_total_reference": float(self.energy_reference),
                        "E_MM_full": e_mm_full,
                        "E_ML_sub": e_ml_sub,
                        "E_MM_sub": e_mm_sub,
                        "E_MM_full_minus_E_MM_sub": e_mm_full - e_mm_sub,
                        "E_ML_R1": e_ml_R1,
                        "E_MM_R1": e_mm_R1,
                        "E_ML_R2": e_ml_R2,
                        "E_MM_R2": e_mm_R2,
                        "E_field": e_field,
                        "E_ML_sub_raw": e_ml_sub_raw,
                        "E_ML_MM_offset": float(self.ml_energy_offset or 0.0),
                        "E_correction": energy_correction,
                        "E_continuity_shift": float(self.energy_continuity_shift),
                        "force_closure_max_eV_A": force_closure_max,
                    }

                    # Persist the state after every successful evaluation so the next
                    # stage/restart calculator can inherit one global energy reference.
                    persistent_energy_continuity["energy_reference"] = float(self.energy_reference)
                    persistent_energy_continuity["continuity_shift"] = float(
                        self.energy_continuity_shift
                    )
                    persistent_energy_continuity["last_reported_energy"] = float(e_total_raw)
                    persistent_energy_continuity["last_mask_indices"] = tuple(
                        np.asarray(self.main_indices_active, dtype=int).tolist()
                    )
                    persistent_energy_continuity["ml_energy_offset"] = float(
                        self.ml_energy_offset or 0.0
                    )
                    persistent_energy_continuity["ml_energy_offset_natoms"] = int(
                        self.ml_energy_offset_natoms or len(atoms_sub)
                    )
                    self.step_counter += 1

            md_atoms = global_atoms_full.copy()

            # Select active NVT stage for this MD segment before velocity initialization.
            if simulation_start_step < local_EQ_STEPS:
                active_stage_name = "equilibration"
                active_TEMP = local_EQ_TEMP
                active_TIME_STEP = local_EQ_DT
                active_PACKMAN_ENABLED = local_EQ_PACKMAN
                active_RESTART_ENABLED = local_EQ_RESTART
                active_OUTPUT_ENABLED = local_EQ_OUTPUT
                active_stage_end = local_EQ_STEPS
            else:
                active_stage_name = "production"
                active_TEMP = local_PROD_TEMP
                active_TIME_STEP = local_PROD_DT
                active_PACKMAN_ENABLED = local_PROD_PACKMAN
                active_RESTART_ENABLED = local_PROD_RESTART
                active_OUTPUT_ENABLED = local_PROD_OUTPUT
                active_stage_end = local_TOTAL_MD_STEPS
            active_segment_steps = max(0, int(active_stage_end - simulation_start_step))
            if active_segment_steps <= 0:
                if rank == 0:
                    log("[STAGES] Requested equilibration/production MD steps are complete.")
                break
            if rank == 0:
                log("\n" + "=" * 60)
                log(f"[STAGE: {active_stage_name.upper()} NVT] segment start")
                log(f"  global step: {simulation_start_step} -> {active_stage_end}")
                log(f"  this segment steps: {active_segment_steps}")
                log(f"  target T: {active_TEMP} K")
                log(f"  timestep: {active_TIME_STEP} fs")
                log(f"  PACMAN updates: {'ENABLED' if active_PACKMAN_ENABLED else 'DISABLED'}")
                log(f"  restart checks: {'ENABLED' if active_RESTART_ENABLED else 'DISABLED'}")
                log(f"  regular output: {'ENABLED' if active_OUTPUT_ENABLED else 'DISABLED'}")
                log("=" * 60 + "\n")

            initial_velocity_mode = None
            inherited_initial_velocities = None
            if simulation_start_step == 0:
                # Defer velocity initialization until after optional FIRE minimization.
                # The old order generated Maxwell velocities first and then reset them
                # to zero at the end of minimization, so NVT started from zero velocity.
                initial_velocity_mode = str(
                    getattr(config, "INITIAL_VELOCITY_MODE", "maxwell")
                ).lower()
                if initial_velocity_mode == "inherit":
                    inherited_initial_velocities = md_atoms.get_velocities().copy()
                elif initial_velocity_mode != "maxwell":
                    raise ValueError(f"Unknown INITIAL_VELOCITY_MODE={initial_velocity_mode!r}")
            else:
                log("[AUTO-RESTART] Inheriting all velocities from the preceding segment")
                vel = md_atoms.get_velocities()
                vel[global_fix_mask] = 0.0
                md_atoms.set_velocities(vel)

                if rank == 0:
                    log("\n" + "-" * 60)
                    log("[RESTART] Inheriting preceding velocities")
                    log("-" * 60)

                    current_temp = calculate_temperature(md_atoms, global_fix_mask)
                    temp_deviation = abs(current_temp - active_TEMP)

                    log(
                        f"  Temperature before restart: {current_temp:.2f} K (target: {active_TEMP} K)"
                    )
                    log(f"  Temperature deviation: {temp_deviation:.2f} K")

                    if local_RESTART_NORMALIZE and temp_deviation > local_RESTART_MAX_DEVIATION:
                        log(
                            f"  [WARNING] Temperature deviation exceeds threshold {local_RESTART_MAX_DEVIATION} K; applying configured normalization"
                        )
                        normalize_velocities_to_temperature(md_atoms, active_TEMP, global_fix_mask)
                    else:
                        log(f"  [SUCCESS] Velocity inheritance complete")

                    log("-" * 60 + "\n")

                if rank == 0:
                    temp_check = calculate_temperature(md_atoms, global_fix_mask)
                    log(f"[Temperature Check] Temperature before restarted run: {temp_check:.2f} K")

            global _pre_restart_state
            if config.ENABLE_RESTART_VALIDATION and _pre_restart_state is not None:
                md_atoms.calc = MLMMCalculator(global_mm_calc, global_ml_calc)
                post_restart_state = {
                    "energy": md_atoms.get_potential_energy(),
                    "temperature": calculate_temperature(md_atoms, global_fix_mask),
                    "max_force": np.max(np.abs(md_atoms.get_forces()[~global_fix_mask])),
                    "positions": md_atoms.get_positions().copy(),
                    "velocities": md_atoms.get_velocities().copy(),
                }
                validate_restart(simulation_start_step, _pre_restart_state, post_restart_state)
                _pre_restart_state = None

            mlmm_calc = MLMMCalculator(global_mm_calc, global_ml_calc)
            md_atoms.calc = mlmm_calc

            # Stage 0: optional energy minimization (only once, before any NVT MD)
            if (
                simulation_start_step == 0
                and (not minimization_done)
                and local_MIN_STAGE
                and local_MIN_STEPS > 0
            ):
                if rank == 0:
                    log("\n" + "=" * 60)
                    log("[STAGE: MINIMIZATION] Starting AP-ML/MM energy minimization")
                    log("=" * 60)
                    log(f"  steps = {local_MIN_STEPS}, fmax = {local_MIN_FMAX:.4f} eV/A")
                try:
                    from ase.optimize import FIRE as ASE_FIRE

                    opt = ASE_FIRE(md_atoms, logfile=local_MIN_LOG if rank == 0 else None)
                    opt.run(fmax=local_MIN_FMAX, steps=local_MIN_STEPS)
                except Exception as opt_error:
                    if bool(getattr(config, "MINIMIZATION_FATAL_ON_FAIL", True)):
                        raise
                    if rank == 0:
                        log(
                            f"  [MINIMIZATION WARNING] minimization failed but continuing: {opt_error}"
                        )
                vel0 = md_atoms.get_velocities()
                if vel0 is None:
                    vel0 = np.zeros((len(md_atoms), 3), dtype=float)
                vel0[:] = 0.0
                md_atoms.set_velocities(vel0)
                minimization_done = True
                if rank == 0:
                    log("[STAGE: MINIMIZATION] Complete; MD velocities will now be initialized")
                    log("=" * 60 + "\n")

            # Initialize the first NVT velocities only after optional minimization.
            if simulation_start_step == 0:
                if initial_velocity_mode == "maxwell":
                    log(
                        "Initializing post-minimization velocities from Maxwell-Boltzmann distribution"
                    )
                    MaxwellBoltzmannDistribution(md_atoms, temperature_K=active_TEMP)
                else:
                    log("Restoring velocities inherited from the selected starting data file")
                    md_atoms.set_velocities(inherited_initial_velocities)
                vel = md_atoms.get_velocities()
                vel[global_fix_mask] = 0.0
                md_atoms.set_velocities(vel)
                log(
                    f"  Initial free-atom temperature for NVT: {calculate_temperature(md_atoms, global_fix_mask):.2f} K"
                )

            # The Calculator should normally inherit the committed mask above.  As a
            # final segment-boundary guard, synchronize files only here (never inside
            # calculate()) when no reusable committed mask exists.
            if simulation_start_step > 0:
                if rank == 0:
                    log(f"  [Energy Sync] Synchronizing energy state after restart...")

                if md_atoms.calc.in_sub_active is None:
                    boundary_mask = build_adaptive_mask_for_boundaries(
                        md_atoms,
                        sliding_state["current_ml_right"],
                        sliding_state["current_buf_right"],
                        local_WEIGHT_CUTOFF,
                        local_BULK_MOL_IDS,
                    )
                    ensure_subsystem_files_match_mask(
                        boundary_mask,
                        md_atoms,
                        global_mm_calc,
                        reason="segment start without committed active mask",
                        allow_regeneration=True,
                    )
                    committed_idx = np.where(boundary_mask)[0].astype(int)
                    persistent_energy_continuity["last_mask_indices"] = tuple(
                        committed_idx.tolist()
                    )
                    persistent_energy_continuity["ml_energy_offset"] = None
                    persistent_energy_continuity["ml_energy_offset_natoms"] = None
                    persistent_energy_continuity["force_alignment_pending"] = True
                    md_atoms.calc.last_sub_mask = boundary_mask.copy()
                    md_atoms.calc.in_sub_active = boundary_mask.copy()
                    md_atoms.calc.main_indices_active = committed_idx.copy()

                initial_energy = md_atoms.get_potential_energy()

                energy_state["last_energy"] = initial_energy
                energy_state["consecutive_anomalies"] = 0
                energy_state["cumulative_energy_diff"] = 0.0
                if rank == 0:
                    log(f"  [Energy Sync] Initial energy: {initial_energy:.2f} eV")
                    log(f"  [Energy Sync] Energy state synchronized")

            if simulation_start_step == 0:
                log("Initializing velocities for first run")

            if local_THERMO_TYPE.lower() == "langevin":
                log(
                    f"Initializing OFFICIAL ASE Langevin thermostat (T={active_TEMP} K, friction={local_LANGEVIN_FRIC} fs^-1)"
                )
                log(f"  ASE Langevin splitting integrator")
                log(
                    f"  Integrating {np.sum(~global_fix_mask)} mobile atoms; excluding {np.sum(global_fix_mask)} fixed atoms"
                )
                log(f"  Temperature statistics and thermostat act on mobile atoms")
                log(f"  Friction converted to inverse ASE time units")

                dyn = LangevinNVT_Compatible(
                    atoms=md_atoms,
                    timestep=active_TIME_STEP * units.fs,
                    temperature_K=active_TEMP,
                    friction=local_LANGEVIN_FRIC / units.fs,
                    fix_mask=global_fix_mask,
                    fixcm=False,
                )

                md_atoms.get_forces()

                initial_temp = calculate_temperature(md_atoms, global_fix_mask)
                log(f"  Initial temperature: {initial_temp:.2f} K (target: {active_TEMP} K)")
            elif local_THERMO_TYPE.lower() == "berendsen":
                log(
                    f"Initializing Berendsen thermostat (T={active_TEMP} K, taut={local_THERMOSTAT_TAU} fs)"
                )
                dyn = NVTBerendsen(
                    md_atoms,
                    timestep=active_TIME_STEP * units.fs,
                    temperature_K=active_TEMP,
                    taut=local_THERMOSTAT_TAU * units.fs,
                    fixcm=False,
                )
            else:
                raise ValueError(f"Unknown thermostat type: {local_THERMO_TYPE}")

            restart_triggered = [False]
            performance_last_dyn_step = [0]

            def record_md_performance():
                """Count completed integration steps only, including charge smoothing."""
                current_dyn_step = int(dyn.nsteps)
                if current_dyn_step <= performance_last_dyn_step[0]:
                    # ASE calls observers once at nsteps==0 before integrating.  Reset
                    # the wall-clock origin here so model setup and step-0 output are
                    # excluded from the pure-MD throughput measurement.
                    if current_dyn_step == 0:
                        performance_monitor.start_segment()
                    return
                if current_dyn_step != performance_last_dyn_step[0] + 1:
                    raise RuntimeError(
                        f"MD speed observer missed steps: previous={performance_last_dyn_step[0]}, "
                        f"current={current_dyn_step}"
                    )
                performance_last_dyn_step[0] = current_dyn_step
                step_completed = int(current_dyn_step + simulation_start_step)
                stage_origin = 0 if active_stage_name == "equilibration" else int(local_EQ_STEPS)
                stage_step = max(0, step_completed - stage_origin)
                remaining_steps = max(0, int(local_TOTAL_MD_STEPS - step_completed))
                performance_monitor.observe_step(
                    stage_name=active_stage_name,
                    global_step=step_completed,
                    stage_step=stage_step,
                    timestep_fs=active_TIME_STEP,
                    remaining_total_steps=remaining_steps,
                )

            def run_step():
                nonlocal just_restarted, is_first_step_after_restart
                nonlocal emergency_terminated, emergency_reason, emergency_step
                nonlocal \
                    charge_smoothing_active, \
                    charge_smoothing_step, \
                    q_old, \
                    q_new, \
                    delta_q, \
                    original_observers
                nonlocal restart_just_happened, consecutive_charge_rejects
                nonlocal pending_sliding_state
                global _pre_restart_state

                step = dyn.nsteps + simulation_start_step
                charge_smoothing_started_this_call = False
                charge_direct_updated_this_call = False
                charge_update_rejected_this_call = False
                charge_reject_fatal_reason = None

                if is_first_step_after_restart:
                    sync_energy = md_atoms.get_potential_energy()
                    energy_state["last_energy"] = sync_energy
                    energy_state["consecutive_anomalies"] = 0
                    energy_state["cumulative_energy_diff"] = 0.0
                    is_first_step_after_restart = False
                    restart_just_happened = True
                    log(
                        f"  [Restart] Skipping duplicate log for step {step}; synced last_energy = {sync_energy:.2f} eV"
                    )
                    return

                # ASE calls observers once at nsteps==0 for every newly constructed
                # dynamics object. At a normal equilibration->production boundary this
                # is the already-written previous global step, not a new MD step. Skip
                # charge updates, trajectory/log output and restart checks on it.
                if dyn.nsteps == 0 and simulation_start_step > 0:
                    sync_energy = md_atoms.get_potential_energy()
                    energy_state["last_energy"] = sync_energy
                    energy_state["consecutive_anomalies"] = 0
                    energy_state["cumulative_energy_diff"] = 0.0
                    log(
                        f"  [Stage Boundary] Skipping duplicate pre-step callback at global step {step}"
                    )
                    return

                charge_update_needed = False
                if restart_just_happened:
                    restart_just_happened = False
                    if not active_PACKMAN_ENABLED:
                        log(
                            f"  [Charge Update] {active_stage_name} stage PACMAN updates disabled by config."
                        )
                    elif bool(getattr(config, "PACKMAN_UPDATE_AFTER_RESTART", False)):
                        smoothing_enabled_cfg = bool(
                            getattr(config, "CHARGE_SMOOTHING_ENABLED", True)
                        )
                        smoothing_steps_cfg = max(
                            1, int(getattr(config, "CHARGE_SMOOTHING_STEPS", 1))
                        )
                        remaining_stage_steps = int(active_stage_end - step)
                        required_steps = smoothing_steps_cfg if smoothing_enabled_cfg else 0
                        if remaining_stage_steps < required_steps:
                            log(
                                f"  [Charge Update] Restart update postponed: {remaining_stage_steps} "
                                f"stage steps remain, smoothing requires {required_steps}."
                            )
                        else:
                            charge_update_needed = True
                            log(
                                f"\n  [Charge Update] Restart complete; executing configured immediate prediction"
                            )
                    else:
                        log(
                            f"  [Charge Update] Restart complete; next prediction follows PACKMAN_UPDATE_FREQ={local_PACKMAN_UPDATE} steps"
                        )
                elif (
                    active_PACKMAN_ENABLED
                    and rank == 0
                    and step > 0
                    and step % local_PACKMAN_UPDATE == 0
                    and not charge_smoothing_active
                ):
                    # Never start a smoothing window that would cross the current
                    # equilibration/production stage boundary.
                    smoothing_enabled_cfg = bool(getattr(config, "CHARGE_SMOOTHING_ENABLED", True))
                    smoothing_steps_cfg = max(1, int(getattr(config, "CHARGE_SMOOTHING_STEPS", 1)))
                    remaining_stage_steps = int(active_stage_end - step)
                    required_steps = smoothing_steps_cfg if smoothing_enabled_cfg else 0

                    if remaining_stage_steps < required_steps:
                        log(
                            f"  [Packman] Step {step}: charge update postponed because only "
                            f"{remaining_stage_steps} stage steps remain, but smoothing needs "
                            f"{required_steps} steps. It will resume in the next stage."
                        )
                    else:
                        charge_update_needed = True
                        log(f"\n  [Packman] Updating atomic charges at step {step}...")

                if charge_update_needed and not charge_smoothing_active:
                    q_old = md_atoms.arrays["mm_charges"].copy()

                    try:
                        packman_region = str(
                            getattr(config, "PACKMAN_PREDICT_REGION", "selective_full")
                        ).lower()
                        packman_prediction_indices = None
                        if packman_region in (
                            "subsystem",
                            "active_subsystem",
                            "ml_subsystem",
                            "ap_subsystem",
                        ):
                            if getattr(md_atoms.calc, "main_indices_active", None) is None:
                                raise RuntimeError(
                                    "PACKMAN_PREDICT_REGION=subsystem, but active AP subsystem indices are not available yet."
                                )
                            packman_prediction_indices = np.asarray(
                                md_atoms.calc.main_indices_active, dtype=int
                            )
                            active_mask_for_charge = np.zeros(len(md_atoms), dtype=bool)
                            active_mask_for_charge[packman_prediction_indices] = True
                            enforce_fixed_charges_outside_mask(md_atoms, active_mask_for_charge)
                            q_old = md_atoms.arrays["mm_charges"].copy()
                            fixed_q = np.asarray(md_atoms.arrays["fixed_mm_charges"], dtype=float)
                            source = str(
                                getattr(
                                    config,
                                    "PACKMAN_CHARGE_TARGET_SOURCE",
                                    "fixed_reference",
                                )
                            ).lower()
                            if source == "fixed_reference":
                                target_display = float(np.sum(fixed_q[packman_prediction_indices]))
                            else:
                                target_display = float(np.sum(q_old[packman_prediction_indices]))
                            log(
                                f"  [Packman] Subsystem-only prediction: {len(packman_prediction_indices)} atoms; "
                                f"target source={source}, target subsystem charge={target_display:.10f} e"
                            )
                        q_new = update_packman_charges(
                            md_atoms,
                            update_mm_charges=False,
                            save_to_file=True,
                            step=step,
                            prediction_indices=packman_prediction_indices,
                            target_total_charge=None,
                        )
                    except Exception as charge_error:
                        msg = str(charge_error)
                        is_rejected_update = (
                            "PACMAN charge update rejected" in msg
                            or "excessive charge jump" in msg
                            or "charge-conservation residual" in msg
                            or "element charge bounds violated" in msg
                        )
                        if is_rejected_update:
                            selected_action = str(
                                getattr(config, "CHARGE_UPDATE_REJECT_ACTION", "skip")
                            ).lower()
                        else:
                            selected_action = str(
                                getattr(config, "PACKMAN_PREDICTION_FAILURE_ACTION", "fatal")
                            ).lower()
                        if selected_action == "skip":
                            md_atoms.arrays["mm_charges"] = q_old.copy()
                            md_atoms.set_initial_charges(q_old.copy())
                            try:
                                global_mm_calc.update_full_system_charges(md_atoms, verbose=False)
                                if (
                                    global_mm_calc.calc_sub is not None
                                    and getattr(md_atoms.calc, "in_sub_active", None) is not None
                                ):
                                    atoms_sub = md_atoms[md_atoms.calc.in_sub_active].copy()
                                    global_mm_calc.update_subsystem_charges(
                                        atoms_sub, verbose=False
                                    )
                            except Exception as sync_error:
                                log(
                                    f"  [WARNING] LAMMPS synchronization failed while restoring charges: {sync_error}"
                                )
                            log("\n" + "=" * 60)
                            log("  [CHARGE UPDATE REJECTED]")
                            log("=" * 60)
                            log(f"    Step: {step}")
                            log(f"    Reason: {msg}")
                            log(
                                "    Previous charges retained; no charge smoothing; dynamics continues."
                            )
                            log(
                                "    MAX_TOTAL_CHARGE_CHANGE_PER_UPDATE controls the configured acceptance threshold."
                            )
                            log(
                                f"    Failure action: {selected_action}; rejection and prediction-failure actions are configured separately."
                            )
                            consecutive_charge_rejects += 1
                            max_rejects = int(
                                getattr(config, "CHARGE_UPDATE_MAX_CONSECUTIVE_REJECTS", 10) or 0
                            )
                            log(
                                f"    Consecutive rejection count: {consecutive_charge_rejects}"
                                + (f" / {max_rejects}" if max_rejects > 0 else "")
                            )
                            if max_rejects > 0 and consecutive_charge_rejects >= max_rejects:
                                charge_reject_fatal_reason = (
                                    f"PACMAN charge update rejected {consecutive_charge_rejects} consecutive times; "
                                    f"last reason: {msg}"
                                )
                                log(
                                    "    [FATAL] Consecutive charge rejections reached limit; saving emergency state and stopping."
                                )
                            log("=" * 60 + "\n")
                            charge_update_rejected_this_call = True
                            q_old = None
                            q_new = None
                            delta_q = None
                        else:
                            raise

                    if q_new is not None:
                        consecutive_charge_rejects = 0

                        md_atoms.arrays["mm_charges"] = q_old.copy()
                        md_atoms.set_initial_charges(q_old.copy())

                        total_charge_change = np.sum(np.abs(q_new - q_old))

                        smoothing_enabled = bool(getattr(config, "CHARGE_SMOOTHING_ENABLED", True))
                        smoothing_steps = int(getattr(config, "CHARGE_SMOOTHING_STEPS", 1))
                        if (not smoothing_enabled) or smoothing_steps <= 1:
                            md_atoms.arrays["mm_charges"] = q_new.copy()
                            md_atoms.set_initial_charges(q_new.copy())
                            global_mm_calc.update_full_system_charges(md_atoms, verbose=False)
                            if (
                                global_mm_calc.calc_sub is not None
                                and getattr(md_atoms.calc, "in_sub_active", None) is not None
                            ):
                                in_sub_active = md_atoms.calc.in_sub_active
                                atoms_sub = md_atoms[in_sub_active].copy()
                                global_mm_calc.update_subsystem_charges(atoms_sub, verbose=False)

                            log("\n" + "=" * 60)
                            log(f"  [CHARGE DIRECT UPDATE] Step {step}")
                            log("=" * 60)
                            log(f"    Total absolute charge change: {total_charge_change:.6f} e")
                            log(
                                "    Mode: DIRECT; predicted charges synchronized to full MM, subsystem MM and field"
                            )
                            log("=" * 60 + "\n")

                            save_dynamic_charge_snapshot(md_atoms)
                            charge_direct_updated_this_call = True
                            q_old = None
                            q_new = None
                            delta_q = None

                        elif total_charge_change < 1e-9:
                            log(f"  [Charge Smoothing] No charge change; committing directly")

                            md_atoms.arrays["mm_charges"] = q_new.copy()
                            md_atoms.set_initial_charges(q_new.copy())
                            global_mm_calc.update_full_system_charges(md_atoms, verbose=False)
                            if global_mm_calc.calc_sub is not None:
                                in_sub_active = md_atoms.calc.in_sub_active
                                atoms_sub = md_atoms[in_sub_active].copy()
                                global_mm_calc.update_subsystem_charges(atoms_sub, verbose=False)
                            save_dynamic_charge_snapshot(md_atoms)
                            charge_direct_updated_this_call = True

                            q_old = None
                            q_new = None
                            delta_q = None

                        if (
                            (not charge_direct_updated_this_call)
                            and q_old is not None
                            and q_new is not None
                        ):
                            delta_q = (q_new - q_old) / smoothing_steps

                            log("\n" + "=" * 60)
                            log(f"  [CHARGE SMOOTHING START] Step {step}")
                            log("=" * 60)
                            log(f"    Total absolute charge change: {total_charge_change:.6f} e")
                            log(f"    Smoothing interval: {smoothing_steps} steps")
                            log(f"    Mean change per step: {np.sum(np.abs(delta_q)):.6f} e")
                            log("=" * 60 + "\n")

                            original_observers = []
                            for observer in dyn.observers:
                                if observer[0] not in (run_step, record_md_performance):
                                    original_observers.append(observer)

                            dyn.observers.clear()
                            dyn.attach(run_step, interval=1)
                            dyn.attach(record_md_performance, interval=1)

                            charge_smoothing_active = True
                            charge_smoothing_step = 0

                            charge_smoothing_started_this_call = True

                            run_step_found = False
                            for observer in dyn.observers:
                                if observer[0] is run_step:
                                    run_step_found = True
                                    break

                            if not run_step_found:
                                log(f"  [WARNING] run_step not found in observers, reattaching...")
                                dyn.attach(run_step, interval=1)

                if charge_smoothing_active:
                    charge_smoothing_step += 1

                    current_q = q_old + delta_q * charge_smoothing_step
                    md_atoms.arrays["mm_charges"] = current_q.copy()
                    md_atoms.set_initial_charges(current_q.copy())

                    global_mm_calc.update_full_system_charges(md_atoms, verbose=False)
                    if global_mm_calc.calc_sub is not None:
                        in_sub_active = md_atoms.calc.in_sub_active
                        atoms_sub = md_atoms[in_sub_active].copy()
                        global_mm_calc.update_subsystem_charges(atoms_sub, verbose=False)

                    if config.SMOOTHING_LOG_OUTPUT and charge_smoothing_step % 10 == 0:
                        e_total = md_atoms.get_potential_energy()
                        temp = calculate_temperature(md_atoms, global_fix_mask)
                        log(
                            f"  [Smoothing Step {charge_smoothing_step:3d}/{config.CHARGE_SMOOTHING_STEPS}] "
                            f"E: {e_total:.2f} eV | T: {temp:.1f} K"
                        )

                    if charge_smoothing_step >= config.CHARGE_SMOOTHING_STEPS:
                        log("\n" + "=" * 60)
                        log(f"  [CHARGE SMOOTHING COMPLETE] Step {step}")
                        log("=" * 60)

                        target_charge = q_old + delta_q * config.CHARGE_SMOOTHING_STEPS
                        final_charge_diff = np.sum(
                            np.abs(md_atoms.arrays["mm_charges"] - target_charge)
                        )

                        md_atoms.arrays["mm_charges"] = target_charge.copy()
                        md_atoms.set_initial_charges(target_charge.copy())
                        global_mm_calc.update_full_system_charges(md_atoms, verbose=False)
                        if (
                            global_mm_calc.calc_sub is not None
                            and getattr(md_atoms.calc, "in_sub_active", None) is not None
                        ):
                            atoms_sub = md_atoms[md_atoms.calc.in_sub_active].copy()
                            global_mm_calc.update_subsystem_charges(atoms_sub, verbose=False)
                        save_dynamic_charge_snapshot(md_atoms)

                        if final_charge_diff < 1e-9:
                            log(f"  Final charges match target values")
                        else:
                            log(
                                f"  WARNING: final charge deviation: {final_charge_diff:.10f} e; exact target charges committed"
                            )

                        log("=" * 60 + "\n")

                        dyn.observers.clear()
                        dyn.attach(run_step, interval=1)
                        dyn.attach(record_md_performance, interval=1)
                        for observer in original_observers:
                            # ASE stores observers as (function, interval, args, kwargs).
                            # Reattach with the original positional and keyword arguments;
                            # passing the tuple/dict themselves as positional arguments
                            # would corrupt output callbacks after charge smoothing.
                            if len(observer) == 4:
                                func, interval, obs_args, obs_kwargs = observer
                                dyn.attach(
                                    func,
                                    interval=interval,
                                    *tuple(obs_args),
                                    **dict(obs_kwargs),
                                )
                            else:
                                func, interval = observer[:2]
                                dyn.attach(func, interval=interval)

                        charge_smoothing_active = False
                        charge_smoothing_step = 0
                        q_old = None
                        q_new = None
                        delta_q = None
                        original_observers = None

                e_total = md_atoms.get_potential_energy()
                temp = calculate_temperature(md_atoms, global_fix_mask)
                forces = md_atoms.get_forces()
                e_comps = md_atoms.calc.e_components
                write_li_drift_diagnostics(step, md_atoms, forces, md_atoms.calc)

                max_force = 0.0
                if len(forces[~global_fix_mask]) > 0:
                    max_force = np.max(np.abs(forces[~global_fix_mask]))

                force_emergency, force_reason = check_force_anomaly(forces, max_force, step)
                if force_emergency:
                    save_emergency_state(
                        md_atoms,
                        current_data_file,
                        step,
                        e_total,
                        temp,
                        max_force,
                        force_reason,
                        e_comps,
                    )
                    emergency_terminated = True
                    emergency_reason = force_reason
                    emergency_step = int(step)
                    # Stop ASE's current run.  The outer loop checks the flag
                    # immediately after dyn.run() and exits without stage transition.
                    dyn.max_steps = dyn.nsteps
                    return

                if charge_reject_fatal_reason is not None:
                    save_emergency_state(
                        md_atoms,
                        current_data_file,
                        step,
                        e_total,
                        temp,
                        max_force,
                        charge_reject_fatal_reason,
                        e_comps,
                    )
                    emergency_terminated = True
                    emergency_reason = str(charge_reject_fatal_reason)
                    emergency_step = int(step)
                    dyn.max_steps = dyn.nsteps
                    return

                if charge_smoothing_started_this_call or charge_direct_updated_this_call:
                    energy_state["last_energy"] = e_total
                    energy_state["consecutive_anomalies"] = 0
                    energy_state["cumulative_energy_diff"] = 0.0
                    if rank == 0:
                        if charge_direct_updated_this_call:
                            log(
                                f"  [Energy Sync] After direct charge update: last_energy = {e_total:.2f} eV"
                            )
                        else:
                            log(
                                f"  [Energy Sync] At charge-smoothing start: last_energy = {e_total:.2f} eV"
                            )
                else:
                    energy_emergency, new_energy_state = check_energy_anomaly(
                        e_total, energy_state, step
                    )
                    energy_state.update(new_energy_state)

                    if energy_emergency:
                        save_emergency_state(
                            md_atoms,
                            current_data_file,
                            step,
                            e_total,
                            temp,
                            max_force,
                            "energy_anomaly",
                            e_comps,
                        )
                        emergency_terminated = True
                        emergency_reason = "energy_anomaly"
                        emergency_step = int(step)
                        dyn.max_steps = dyn.nsteps
                        return

                if rank == 0 and bool(getattr(config, "SAVE_FORCE_VALIDATION_SNAPSHOTS", False)):
                    save_snapshot(
                        getattr(md_atoms.calc, "validation_state", None),
                        step,
                        config,
                        write_current_state_to_lammps_data,
                        current_velocities=md_atoms.get_velocities(),
                    )

                if rank == 0 and active_OUTPUT_ENABLED:
                    if step == 0 or step % local_LOG_FREQ == 0:
                        e_raw = e_comps.get("E_total_raw", e_comps["E_total"])
                        e_shift = e_comps.get("E_total_shifted", e_raw)
                        log_str = (
                            f"Step {step:4d} | E_shift: {e_shift:10.2f} eV "
                            f"| E_raw: {e_raw:10.2f} eV | T: {temp:6.1f} K "
                            f"| MaxF: {max_force:6.2f} eV/A"
                        )
                        log(log_str)

                    if step == 0 or step % local_LOG_FREQ == 0:
                        write_energy_log(
                            step,
                            e_comps,
                            temp,
                            local_LOG_FILE,
                            mode="w" if step == 0 else "a",
                        )

                    if step % local_TRAJ_FREQ == 0:
                        atoms_out = md_atoms.copy()
                        atoms_out.calc = None
                        if local_DUAL_TRAJ:
                            atoms_wrap = wrapped_atoms_copy(atoms_out)
                            write_lammps_trajectory(atoms_wrap, step, local_TRAJ_WRAP)
                            write_lammps_trajectory(atoms_out, step, local_TRAJ_UNWRAP)
                        else:
                            atoms_wrap = wrapped_atoms_copy(atoms_out)
                            write_lammps_trajectory(atoms_wrap, step, local_TRAJ_FILE)

                    if config.SAVE_SNAPSHOTS and step % config.SNAPSHOT_FREQ == 0:
                        snapshot_save_every = max(
                            1, int(getattr(config, "SNAPSHOT_SAVE_EVERY_N", 1))
                        )
                        snapshot_index = int(step // max(1, int(config.SNAPSHOT_FREQ)))
                        if snapshot_index % snapshot_save_every == 0:
                            os.makedirs(config.SNAPSHOTS_DIR, exist_ok=True)
                            snapshot_file = os.path.join(
                                config.SNAPSHOTS_DIR, f"snapshot_step_{step:08d}.data"
                            )
                            write_current_state_to_lammps_data(
                                md_atoms, current_data_file, snapshot_file
                            )
                            cleanup_old_files(
                                config.SNAPSHOTS_DIR,
                                prefix="snapshot_step_",
                                suffix=".data",
                                keep_last=getattr(config, "SNAPSHOT_KEEP_LAST", 0),
                            )
                            log(f"  [Snapshot] Saved to {snapshot_file}")
                        else:
                            log(
                                f"  [Snapshot] Step {step} skipped by SNAPSHOT_SAVE_EVERY_N={snapshot_save_every}"
                            )

                if active_RESTART_ENABLED and not charge_smoothing_active:
                    restart_reason = None
                    target_z_ml = sliding_state["current_ml_right"]
                    target_z_buf = sliding_state["current_buf_right"]
                    new_restart_mask = None
                    ap_calc = md_atoms.calc

                    # 0. Optional compatibility path only.  In the recommended
                    # physical policy AP_MASK_RESTART_ENABLED=False, so ordinary
                    # AP-mask jitter does not trigger reconstruction.  The active
                    # subsystem remains fixed until the non-reference molecule
                    # crossing test below requests a controlled segment restart.
                    if bool(getattr(config, "AP_MASK_RESTART_ENABLED", False)) and getattr(
                        ap_calc, "ap_restart_needed", False
                    ):
                        restart_reason = "ap_mask_changed"
                        new_restart_mask = ap_calc.ap_restart_new_mask.copy()
                        target_z_ml = sliding_state["current_ml_right"]
                        target_z_buf = sliding_state["current_buf_right"]
                        if rank == 0:
                            log("\n  [AP] Partition mask changed; requesting controlled restart")
                            log(
                                f"    Atoms with changed membership: {getattr(ap_calc, 'ap_restart_changed_atoms', 0)}"
                            )
                            log(
                                f"    New subsystem atom count: {int(np.sum(new_restart_mask))}/{len(md_atoms)}"
                            )

                    if restart_reason is None and SLIDING_BOUNDARY_ENABLED and step > 0:
                        effective_sliding_state = (
                            pending_sliding_state
                            if pending_sliding_state is not None
                            else sliding_state
                        )
                        new_sliding_state, new_z_ml, new_z_buf = execute_fixed_step_sliding(
                            effective_sliding_state, step
                        )

                        if (
                            new_z_ml != effective_sliding_state["current_ml_right"]
                            or new_z_buf != effective_sliding_state["current_buf_right"]
                        ):
                            pending_sliding_state = new_sliding_state.copy()
                            pending_distance = (
                                pending_sliding_state["total_slide_distance"]
                                - sliding_state["total_slide_distance"]
                            )
                            restart_threshold = max(
                                float(
                                    getattr(
                                        config,
                                        "SLIDING_RESTART_ACCUMULATED_DISTANCE",
                                        SLIDING_SINGLE_STEP_DISTANCE,
                                    )
                                ),
                                float(SLIDING_SINGLE_STEP_DISTANCE),
                            )
                            log(
                                "\n  [Sliding Boundary] Boundary displacement accumulated in pending state"
                            )
                            log(
                                f"    Committed ML outer boundary: {sliding_state['current_ml_right']:.4f} Å"
                            )
                            log(f"    Pending ML outer boundary: {new_z_ml:.4f} Å")
                            log(
                                f"    Accumulated pending displacement: {pending_distance:.4f} A / restart threshold {restart_threshold:.4f} Å"
                            )

                            if pending_distance + 1e-12 >= restart_threshold:
                                restart_reason = "sliding_boundary"
                                target_z_ml = pending_sliding_state["current_ml_right"]
                                target_z_buf = pending_sliding_state["current_buf_right"]
                                log(
                                    "    Pending displacement reached threshold; restart before committing to calculators"
                                )
                            else:
                                log(
                                    "    Pending displacement below threshold; subsystem reconstruction deferred"
                                )

                    # 2. Recommended physical restart trigger:
                    # only a non-reference MM molecule whose molecular center
                    # enters the pure-ML region requests a controlled restart.
                    # Reference molecules already present in ML+Buffer may move
                    # between Buffer and pure ML without restarting.
                    if (
                        restart_reason is None
                        and rank == 0
                        and step > 0
                        and step % local_RESTART_CHECK == 0
                    ):
                        dynamic_trigger_z = get_dynamic_restart_trigger_z(sliding_state)
                        dynamic_margin = 0.0  # get_dynamic_restart_trigger_z already applies RESTART_TRIGGER_MARGIN
                        need_restart = check_boundary_simple(
                            md_atoms,
                            global_reference_mol_ids_set,
                            z_trigger=dynamic_trigger_z,
                            trigger_margin=dynamic_margin,
                        )
                        if need_restart:
                            restart_reason = "adaptive_partition"
                            target_z_ml = sliding_state["current_ml_right"]
                            target_z_buf = sliding_state["current_buf_right"]
                            log(
                                "\n  [Boundary Check] Non-reference MM molecule entered the ML region; requesting restart"
                            )
                            log(f"    Current ML entry threshold: Z <= {dynamic_trigger_z:.4f} Å")

                    if restart_reason is not None:
                        restart_triggered[0] = True

                        if rank == 0:
                            log(f"  [Restart] Trigger: {restart_reason}")

                        write_current_state_to_lammps_data(
                            md_atoms, current_data_file, persistent_current_file
                        )
                        save_dynamic_charge_snapshot(md_atoms)

                        if pending_sliding_state is not None or new_restart_mask is None:
                            target_sliding_state = (
                                pending_sliding_state
                                if pending_sliding_state is not None
                                else sliding_state
                            )
                            target_z_ml = target_sliding_state["current_ml_right"]
                            target_z_buf = target_sliding_state["current_buf_right"]
                            new_restart_mask = build_adaptive_mask_for_boundaries(
                                md_atoms,
                                target_z_ml,
                                target_z_buf,
                                local_WEIGHT_CUTOFF,
                                local_BULK_MOL_IDS,
                            )

                        if rank == 0:
                            log(
                                f"  [Restart] Rebuilding subsystem at target boundary: ML={target_z_ml:.4f} Å, Buffer={target_z_buf:.4f} Å"
                            )
                            log(
                                f"  [Restart] New subsystem atom count: {int(np.sum(new_restart_mask))}/{len(md_atoms)}"
                            )
                        regenerate_subsystem_files(new_restart_mask, atoms_full=md_atoms)

                        # Commit the exact atom identity of the newly rebuilt subsystem.
                        # The next Calculator/segment must inherit this mask rather than
                        # recomputing membership from the first instantaneous geometry.
                        persistent_energy_continuity["last_mask_indices"] = tuple(
                            np.where(np.asarray(new_restart_mask, dtype=bool))[0]
                            .astype(int)
                            .tolist()
                        )

                        # The rebuilt subsystem has a new ML/MM absolute zero.  Do not
                        # reuse the old subsystem offset; force one boundary-energy
                        # alignment on the first successful evaluation of the next segment.
                        persistent_energy_continuity["ml_energy_offset"] = None
                        persistent_energy_continuity["ml_energy_offset_natoms"] = None
                        persistent_energy_continuity["force_alignment_pending"] = True
                        if global_mm_calc is not None:
                            global_mm_calc.reset_subsystem()

                        if config.SAVE_RESTART_FILES:
                            os.makedirs(config.RESTART_FILES_DIR, exist_ok=True)
                            restart_data_file = os.path.join(
                                config.RESTART_FILES_DIR,
                                f"c_FAN_system.current_step_{step:08d}.data",
                            )
                            restart_ml_data = os.path.join(
                                config.RESTART_FILES_DIR,
                                f"ml_subsystem_step_{step:08d}.data",
                            )
                            restart_ml_ff = os.path.join(
                                config.RESTART_FILES_DIR,
                                f"ml_subsystem_step_{step:08d}.ff",
                            )
                            restart_ml_xyz = os.path.join(
                                config.RESTART_FILES_DIR,
                                f"ml_subsystem_step_{step:08d}.xyz",
                            )

                            write_current_state_to_lammps_data(
                                md_atoms, current_data_file, restart_data_file
                            )
                            shutil.copy(SUBSYSTEM_DATA_FILE, restart_ml_data)
                            shutil.copy(SUBSYSTEM_FORCE_FIELD_FILE, restart_ml_ff)
                            shutil.copy(SUBSYSTEM_XYZ_FILE, restart_ml_xyz)
                            if os.path.exists(DYNAMIC_CHARGE_SNAPSHOT_FILE):
                                shutil.copy(
                                    DYNAMIC_CHARGE_SNAPSHOT_FILE,
                                    os.path.join(
                                        config.RESTART_FILES_DIR,
                                        f"dynamic_charges_step_{step:08d}.npy",
                                    ),
                                )
                            if os.path.exists(FIXED_CHARGE_REFERENCE_FILE):
                                shutil.copy(
                                    FIXED_CHARGE_REFERENCE_FILE,
                                    os.path.join(
                                        config.RESTART_FILES_DIR,
                                        f"fixed_charges_step_{step:08d}.npy",
                                    ),
                                )
                            if os.path.exists(ACTIVE_PARTITION_SNAPSHOT_FILE):
                                shutil.copy(
                                    ACTIVE_PARTITION_SNAPSHOT_FILE,
                                    os.path.join(
                                        config.RESTART_FILES_DIR,
                                        f"active_indices_step_{step:08d}.npy",
                                    ),
                                )
                            cleanup_restart_file_sets(
                                config.RESTART_FILES_DIR,
                                getattr(config, "RESTART_FILES_KEEP_LAST", 0),
                            )

                            log(f"  [Restart] State files saved to {config.RESTART_FILES_DIR}")

                        if config.ENABLE_RESTART_VALIDATION:
                            _pre_restart_state = {
                                "restart_reason": restart_reason,
                                "target_z_ml": f"{target_z_ml:.6f}",
                                "target_z_buf": f"{target_z_buf:.6f}",
                                "target_subsystem_atoms": int(np.sum(new_restart_mask)),
                                "energy": e_total,
                                "temperature": temp,
                                "max_force": max_force,
                                "positions": md_atoms.get_positions().copy(),
                                "velocities": md_atoms.get_velocities().copy(),
                            }

                        atoms_out = md_atoms.copy()
                        atoms_out.calc = None
                        if local_DUAL_TRAJ:
                            atoms_wrap = wrapped_atoms_copy(atoms_out)
                            write_lammps_trajectory(atoms_wrap, step, local_TRAJ_WRAP)
                            write_lammps_trajectory(atoms_out, step, local_TRAJ_UNWRAP)
                        else:
                            atoms_wrap = wrapped_atoms_copy(atoms_out)
                            write_lammps_trajectory(atoms_wrap, step, local_TRAJ_FILE)

                        dyn.max_steps = dyn.nsteps
                elif active_RESTART_ENABLED:
                    if step > 0 and step % local_RESTART_CHECK == 0:
                        log(
                            f"  [Info] Charge smoothing active at step {step}; AP/sliding restart checks postponed"
                        )

            dyn.attach(run_step, interval=1)
            dyn.attach(record_md_performance, interval=1)

            if simulation_start_step == 0:
                log("Initial energy check...")
                md_atoms.get_potential_energy()

            if active_PACKMAN_ENABLED and bool(
                getattr(config, "PACKMAN_PREWARM_WORKER_BEFORE_MD", True)
            ):
                log("Pre-initializing PACMAN backend outside the pure-MD timing window...")
                preinitialize_packman_backend()

            log(
                f"Starting {active_stage_name} MD segment for {active_segment_steps} steps (starting at global step {simulation_start_step})"
            )
            performance_monitor.start_segment()
            try:
                dyn.run(active_segment_steps)
            finally:
                performance_monitor.pause_segment()

            # [CRITICAL FIX] Do not treat an emergency callback stop as a normal
            # stage completion or controlled AP restart.  In particular, do not
            # write persistent_current_file and do not reload the same bad frame.
            if emergency_terminated:
                if rank == 0:
                    log("\n" + "!" * 60)
                    log(
                        f"[EMERGENCY EXIT] Simulation stopped permanently at global step {emergency_step}"
                    )
                    log(f"[EMERGENCY EXIT] Reason: {emergency_reason}")
                    log(
                        "[EMERGENCY EXIT] No stage transition or automatic restart will be performed."
                    )
                    log("!" * 60 + "\n")
                break

            if restart_triggered[0]:
                if rank == 0:
                    log("\n" + "=" * 60)
                    log("RESTARTING WITH NEW ML SUBSYSTEM")
                    log("=" * 60 + "\n")
                simulation_start_step += dyn.nsteps

                if global_mm_calc is not None:
                    global_mm_calc.reset_subsystem()

                just_restarted = True

                is_first_step_after_restart = True

                continue

            else:
                # A stage boundary must never carry a partially applied PACMAN
                # charge transition into the next stage.
                if charge_smoothing_active:
                    raise RuntimeError(
                        "[Stage Boundary] PACMAN charge smoothing is still active at "
                        f"global step {simulation_start_step + dyn.nsteps}. "
                        "This indicates that a charge update was incorrectly started "
                        "too close to the equilibration/production boundary."
                    )
                simulation_start_step += dyn.nsteps
                if simulation_start_step < local_TOTAL_MD_STEPS:
                    if rank == 0:
                        log("\n" + "=" * 60)
                        log(
                            f"[STAGE TRANSITION] Completed {active_stage_name} segment at global step {simulation_start_step}"
                        )
                        log("Writing current state and continuing to next enabled stage.")
                        log("=" * 60 + "\n")
                        write_current_state_to_lammps_data(
                            md_atoms, current_data_file, persistent_current_file
                        )
                        save_dynamic_charge_snapshot(md_atoms)
                    current_data_file = persistent_current_file
                    global_atoms_full = None
                    if global_mm_calc is not None:
                        global_mm_calc.reset_subsystem()
                    continue
                else:
                    break

        if emergency_terminated:
            # A non-zero return code lets shell/job schedulers distinguish a
            # safety stop from successful completion, without printing a traceback.
            return 2

        if rank == 0 and "md_atoms" in locals():
            write_current_state_to_lammps_data(md_atoms, current_data_file, persistent_current_file)
            save_dynamic_charge_snapshot(md_atoms)

        if rank == 0:
            log("=" * 60)
            log("SIMULATION COMPLETED SUCCESSFULLY")
            log("=" * 60)
        return 0

    except Exception as e:
        print("\n" + "!" * 60, file=sys.stderr)
        print(f"FATAL ERROR", file=sys.stderr)
        print(f"ERROR TYPE: {type(e).__name__}", file=sys.stderr)
        print(f"ERROR MESSAGE: {e}", file=sys.stderr)
        print("!" * 60 + "\n", file=sys.stderr)

        import traceback

        traceback.print_exc()

        sys.exit(1)
    finally:
        performance_monitor.close()


if __name__ == "__main__":
    # Propagate main() return code to the shell/job scheduler:
    #   0 = completed successfully
    #   2 = controlled safety termination with emergency_state saved
    #   1 = unhandled fatal error
    sys.exit(main())
