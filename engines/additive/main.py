# -*- coding: utf-8 -*-
"Run adaptive ML/MM molecular dynamics with controlled subsystem reconstruction."

import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch

torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True


import linecache
import os
import shutil
import sys
import time
from typing import Optional, Set, Tuple

import numpy as np

from config import *
import config
from md_engine import FIREMinimization
from ml_calculator import MACECalculatorWrapper
from mm_calculator import LAMMPSCalculator
from utils import (
    _read_lammps_data_full,
    _select_complete_molecules_in_region,
    build_adaptive_region_mask,
    build_lj_parameter_array,
    calculate_atom_weights,
    calculate_electric_field_energy,
    calculate_electric_field_force,
    calculate_molecule_centers,
    calculate_smoothing_weights,
    check_atomic_overlap,
    comm,
    generate_partitioned_subsystem_files,
    initialize_subsystem_files,
    load_lj_parameters,
    rank,
    read_lammps_system,
    update_packman_charges,
    write_energy_log,
    write_lammps_trajectory,
)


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


linecache.updatecache = safe_linecache_updatecache


def log(msg: str):
    if rank == 0:
        print(f"[Main] {msg}", flush=True)


class MDPerformanceMonitor:
    """Measure MD throughput while ASE dynamics is actively integrating.

    The monitor deliberately excludes model/calculator startup, the initial
    energy check, minimization, and calculator rebuild time between controlled
    restart segments.  Work performed inside ``dyn.run`` -- force evaluation,
    PACMAN updates, logging, trajectory output, and diagnostics -- is included.
    """

    def __init__(self):
        self.enabled = bool(getattr(config, "MD_SPEED_MONITOR_ENABLED", True))
        self.report_ps = float(getattr(config, "MD_SPEED_REPORT_INTERVAL_PS", 1.0))
        self.output_file = str(getattr(config, "MD_SPEED_LOG_FILE", "md_speed.tsv"))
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
        self.segment_wall_start = None
        self.last_observe_wall = None
        self.report_index = 0
        self._rows_since_flush = 0
        self._fh = None

        if self.enabled and rank == 0:
            existed = os.path.exists(self.output_file) and os.path.getsize(self.output_file) > 0
            self._fh = open(self.output_file, "a", encoding="utf-8", buffering=1)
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
        """Resume active MD timing immediately before ``dyn.run``."""
        if not self.enabled:
            return
        now = time.perf_counter()
        self.segment_wall_start = now
        self.last_observe_wall = now

    def pause_segment(self):
        """Pause timing immediately after ``dyn.run``.

        Normally the last callback already accounts for nearly all active wall
        time.  The small tail between the callback and dyn.run return is included
        here in the current interval and cumulative totals.
        """
        if not self.enabled or self.segment_wall_start is None:
            return
        now = time.perf_counter()
        if self.last_observe_wall is not None:
            tail = max(0.0, now - self.last_observe_wall)
            self.total_active_wall_s += tail
            self.interval_active_wall_s += tail
        self.segment_wall_start = None
        self.last_observe_wall = None

    @staticmethod
    def _metrics(sim_fs, wall_s, steps):
        if wall_s <= 0.0 or sim_fs <= 0.0 or steps <= 0:
            return 0.0, 0.0, 0.0
        # simulated ns / wall day: fs * 1e-6 ns/fs * 86400 s/day / wall_s
        ns_day = sim_fs * 0.0864 / wall_s
        steps_s = steps / wall_s
        ms_step = 1000.0 * wall_s / steps
        return ns_day, steps_s, ms_step

    def observe_step(
        self,
        *,
        stage_name,
        global_step,
        stage_step,
        timestep_fs,
        remaining_total_steps=None,
    ):
        """Record one completed MD integration step."""
        if not self.enabled:
            return
        now = time.perf_counter()
        if self.last_observe_wall is None:
            self.last_observe_wall = now
        elapsed = max(0.0, now - self.last_observe_wall)
        self.last_observe_wall = now

        self.total_active_wall_s += elapsed
        self.interval_active_wall_s += elapsed
        self.total_steps += 1
        self.interval_steps += 1
        self.total_sim_fs += float(timestep_fs)
        self.interval_sim_fs += float(timestep_fs)

        report_fs = self.report_ps * 1000.0
        # Typical dt divides 1 ps exactly.  >= also handles arbitrary dt safely.
        if self.interval_sim_fs + 1e-12 < report_fs:
            return

        self.report_index += 1
        ins_ns_day, ins_steps_s, ins_ms_step = self._metrics(
            self.interval_sim_fs, self.interval_active_wall_s, self.interval_steps
        )
        cum_ns_day, cum_steps_s, cum_ms_step = self._metrics(
            self.total_sim_fs, self.total_active_wall_s, self.total_steps
        )
        remain_s = -1.0
        remain_h = -1.0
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
                    f"[MD speed] stage={stage_name}, sim={self.total_sim_fs / 1000.0:.3f} ps, "
                    f"last {self.interval_sim_fs / 1000.0:.3f} ps: {ins_ns_day:.6f} ns/day, "
                    f"{ins_steps_s:.3f} steps/s, {ins_ms_step:.3f} ms/step; "
                    f"cumulative: {cum_ns_day:.6f} ns/day{eta}"
                )

        # Reset the reporting window.  For non-divisible dt this reports the
        # first completed step crossing the requested simulated-time interval.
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


def count_lammps_data_atoms(data_file: str):
    """Return the atom count declared in a LAMMPS data file."""
    try:
        with open(data_file, "r", encoding="latin-1") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[1] == "atoms":
                    return int(parts[0])
    except Exception:
        return None
    return None


def build_fixed_atom_mask(atoms, mode: str = None, log_details: bool = True) -> np.ndarray:
    """Build the frozen-atom mask using the same policy as subtraction."""
    mode = str(mode or getattr(config, "FIX_ATOM_SELECTION_MODE", "bulk_box")).lower().strip()
    n = len(atoms)
    if mode in ("none", "off", "false", "0"):
        return np.zeros(n, dtype=bool)
    pos = atoms.get_positions()
    in_box = (
        (pos[:, 0] >= FIX_XLO)
        & (pos[:, 0] <= FIX_XHI)
        & (pos[:, 1] >= FIX_YLO)
        & (pos[:, 1] <= FIX_YHI)
        & (pos[:, 2] >= FIX_ZLO)
        & (pos[:, 2] <= FIX_ZHI)
    )
    in_z = (pos[:, 2] >= FIX_ZLO) & (pos[:, 2] <= FIX_ZHI)
    mol_ids = atoms.arrays.get("original_mol", atoms.arrays.get("mol", np.zeros(n, dtype=int)))
    bulk = np.isin(mol_ids, list(BULK_MOL_IDS))
    if mode == "box":
        mask = in_box
    elif mode in ("bulk_box", "bulk_region", "bulk"):
        mask = bulk & in_box
    elif mode in ("bulk_z", "bulk_below_z", "bulk_slab"):
        mask = bulk & in_z
    else:
        raise ValueError(f"Unknown FIX_ATOM_SELECTION_MODE={mode!r}")
    if rank == 0 and log_details:
        log(f"Fixed atom mode: {mode}; selected {int(mask.sum())}/{n} atoms")
    return np.asarray(mask, dtype=bool)


def verify_additive_partition_files(active_mask: np.ndarray, reason: str = "runtime") -> None:
    """Hard guard: calculator code may never rebuild partition files in-place."""
    expected_h = int(np.sum(active_mask))
    expected_m = int(len(active_mask) - expected_h)
    actual_h = count_lammps_data_atoms(HYBRID_DATA_FILE)
    actual_m = count_lammps_data_atoms(MM_REGION_DATA_FILE)
    if actual_h != expected_h or actual_m != expected_m:
        raise RuntimeError(
            "[Additive Sub Sync] Runtime partition mismatch detected. In-place rebuilding is forbidden. "
            f"Reason={reason}; active mask expects hybrid/mm={expected_h}/{expected_m}, "
            f"files declare {actual_h}/{actual_m}. A controlled segment-boundary rebuild is required."
        )


# Restart / persistence helpers
def backup_current_files(step: int, current_data_file: str):
    if rank != 0:
        return
    suffix = f".bak_step{step}"
    files_to_backup = [
        current_data_file,
        FULL_STATE_DATA_FILE,
        DYNAMIC_CHARGE_SNAPSHOT_FILE,
        FIXED_CHARGE_REFERENCE_FILE,
        ACTIVE_PARTITION_SNAPSHOT_FILE,
        HYBRID_DATA_FILE,
        HYBRID_FORCE_FIELD_FILE,
        HYBRID_XYZ_FILE,
        MM_REGION_DATA_FILE,
        MM_REGION_FORCE_FIELD_FILE,
    ]
    for filename in files_to_backup:
        if os.path.exists(filename):
            shutil.copy(filename, filename + suffix)
            log(f"  [Backup] Created {filename}{suffix}")


def save_active_partition_snapshot(
    active_mask, snapshot_file: str = ACTIVE_PARTITION_SNAPSHOT_FILE
):
    if rank != 0:
        return
    mask = np.asarray(active_mask, dtype=bool)
    indices = np.where(mask)[0].astype(np.int64)
    np.save(snapshot_file, indices)
    log(f"  [Partition] Saved committed hybrid indices: {snapshot_file} ({len(indices)} atoms)")


def load_active_partition_snapshot(
    natoms: int, snapshot_file: str = ACTIVE_PARTITION_SNAPSHOT_FILE
):
    if not os.path.exists(snapshot_file):
        return None
    indices = np.asarray(np.load(snapshot_file), dtype=int)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= int(natoms)):
        raise RuntimeError(f"Invalid active partition snapshot: {snapshot_file}")
    if len(np.unique(indices)) != len(indices):
        raise RuntimeError(f"Duplicate atom indices in active partition snapshot: {snapshot_file}")
    mask = np.zeros(int(natoms), dtype=bool)
    mask[indices] = True
    if rank == 0:
        log(
            f"  [Partition] Restored committed hybrid indices from {snapshot_file} ({len(indices)} atoms)"
        )
    return mask


def save_fixed_charge_reference(
    atoms, reference_file: str = FIXED_CHARGE_REFERENCE_FILE, overwrite: bool = False
):
    """Persist the immutable force-field charge vector once."""
    if rank != 0:
        return
    if os.path.exists(reference_file) and not overwrite:
        return
    charges = np.asarray(
        atoms.arrays.get(
            "fixed_mm_charges",
            atoms.arrays.get("mm_charges", atoms.get_initial_charges()),
        ),
        dtype=float,
    )
    if len(charges) != len(atoms):
        raise RuntimeError("Cannot save fixed charge reference: length mismatch.")
    np.save(reference_file, charges)
    log(f"  [Charges] Saved immutable fixed-charge reference: {reference_file}")


def validate_fixed_charge_reference_source(
    source_data_file: str = LAMMPS_DATA_FILE,
    reference_file: str = FIXED_CHARGE_REFERENCE_FILE,
):
    """Refuse to reuse a fixed-charge vector from a different input system."""
    if not os.path.exists(source_data_file) or not os.path.exists(reference_file):
        return
    _, _, _, atoms_dict, _, _, _, _, _, _ = _read_lammps_data_full(source_data_file)
    source_q = np.asarray([float(a.get("charge", 0.0)) for a in atoms_dict], dtype=float)
    reference_q = np.asarray(np.load(reference_file), dtype=float)
    if source_q.shape != reference_q.shape:
        raise RuntimeError(
            f"Fixed-charge reference does not match {source_data_file}: "
            f"{len(reference_q)} vs {len(source_q)} atoms."
        )
    max_diff = float(np.max(np.abs(source_q - reference_q))) if len(source_q) else 0.0
    if max_diff > 1.0e-10:
        raise RuntimeError(
            f"Fixed-charge reference differs from original data by max {max_diff:.6e} e. "
            f"Delete {reference_file} only after confirming {source_data_file} is the intended force-field input."
        )
    if rank == 0:
        log(f"  [Charges] Fixed-charge reference matches original data (max diff={max_diff:.3e} e)")


def restore_fixed_charge_reference(atoms, reference_file: str = FIXED_CHARGE_REFERENCE_FILE):
    """Load the original force-field charges without changing current dynamic q."""
    if not os.path.exists(reference_file):
        raise FileNotFoundError(
            f"Immutable fixed-charge reference is missing: {reference_file}. "
            f"Recreate it from the original LAMMPS data file, not from a PACMAN-updated restart."
        )
    charges = np.asarray(np.load(reference_file), dtype=float)
    if len(charges) != len(atoms):
        raise RuntimeError(
            f"Fixed-charge reference length mismatch ({len(charges)} vs {len(atoms)})."
        )
    atoms.arrays["fixed_mm_charges"] = charges.copy()
    if rank == 0:
        log(f"  [Charges] Restored immutable fixed-charge reference from {reference_file}")
    return atoms


def save_dynamic_charge_snapshot(atoms, snapshot_file: str = DYNAMIC_CHARGE_SNAPSHOT_FILE):
    if rank != 0:
        return
    try:
        charges = np.asarray(
            atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float
        )
    except Exception:
        return
    np.save(snapshot_file, charges)
    log(f"  [Charges] Saved dynamic charge snapshot: {snapshot_file}")


def restore_dynamic_charge_snapshot(atoms, snapshot_file: str = DYNAMIC_CHARGE_SNAPSHOT_FILE):
    if not os.path.exists(snapshot_file):
        return atoms
    try:
        charges = np.asarray(np.load(snapshot_file), dtype=float)
        if len(charges) != len(atoms):
            if rank == 0:
                log(
                    f"  [Charges] Snapshot length mismatch ({len(charges)} vs {len(atoms)}); "
                    "skipping restore."
                )
            return atoms
        # LAMMPS electrostatics reads mm_charges.  Restoring only initial_charges
        # created two different charge states after restart.
        atoms.arrays["mm_charges"] = charges.copy()
        atoms.set_initial_charges(charges.copy())
        if rank == 0:
            log(
                f"  [Charges] Restored dynamic charges to initial_charges and mm_charges from {snapshot_file}"
            )
    except Exception as exc:
        if rank == 0:
            log(f"  [Charges] Failed to restore dynamic charges: {exc}")
    return atoms


def enforce_fixed_charges_outside_mask(atoms, active_mask):
    """Ensure PACMAN charges never leak from a former AP atom into pure MM."""
    mask = np.asarray(active_mask, dtype=bool)
    if len(mask) != len(atoms):
        raise RuntimeError("Charge/partition mask length mismatch.")
    fixed = np.asarray(atoms.arrays.get("fixed_mm_charges"), dtype=float)
    current = np.asarray(
        atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float
    ).copy()
    outside = ~mask
    max_reset = float(np.max(np.abs(current[outside] - fixed[outside]))) if np.any(outside) else 0.0
    n_reset = (
        int(np.sum(np.abs(current[outside] - fixed[outside]) > 1.0e-12)) if np.any(outside) else 0
    )
    current[outside] = fixed[outside]
    atoms.arrays["mm_charges"] = current.copy()
    atoms.set_initial_charges(current.copy())
    if rank == 0 and n_reset:
        log(
            f"  [Charges] Reset {n_reset} atoms outside committed AP subsystem to fixed charges; "
            f"max reset={max_reset:.6f} e"
        )
    return atoms


def validate_loaded_dynamic_charges(atoms, active_mask):
    """Validate an inherited charge state and reset/fail before force evaluation."""
    mask = np.asarray(active_mask, dtype=bool)
    fixed = np.asarray(atoms.arrays["fixed_mm_charges"], dtype=float)
    current = np.asarray(atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float)
    tol = float(getattr(config, "RESTART_CHARGE_VALIDATION_TOL", 1.0e-8))
    reasons = []

    if current.shape != fixed.shape or len(current) != len(mask):
        reasons.append("shape mismatch")
    else:
        if not np.all(np.isfinite(current)):
            reasons.append("non-finite charge detected")
        if abs(float(np.sum(current) - np.sum(fixed))) > tol:
            reasons.append(
                f"full-system Q mismatch: current={np.sum(current):.10f}, fixed={np.sum(fixed):.10f}"
            )
        if abs(float(np.sum(current[mask]) - np.sum(fixed[mask]))) > tol:
            reasons.append(
                f"AP-region Q mismatch: current={np.sum(current[mask]):.10f}, fixed={np.sum(fixed[mask]):.10f}"
            )
        abs_limit = float(getattr(config, "CHARGE_ABSOLUTE_MAX", np.inf))
        if np.any(np.abs(current) > abs_limit):
            reasons.append(f"absolute |q| exceeds {abs_limit:.6f} e")
        if bool(getattr(config, "CHARGE_ELEMENT_BOUNDS_ENABLED", True)):
            symbols = np.asarray(atoms.get_chemical_symbols())
            for elem, bounds in dict(getattr(config, "CHARGE_ELEMENT_BOUNDS", {})).items():
                lo, hi = float(bounds[0]), float(bounds[1])
                idx = np.where(symbols == str(elem))[0]
                if len(idx) and np.any((current[idx] < lo) | (current[idx] > hi)):
                    vals = current[idx]
                    reasons.append(
                        f"{elem} bounds violated: observed=[{np.min(vals):.6f},{np.max(vals):.6f}], "
                        f"allowed=[{lo:.6f},{hi:.6f}]"
                    )

    if not reasons:
        if rank == 0:
            log(
                f"  [Charges] Loaded dynamic state validated: Q={np.sum(current):.10f} e, "
                f"Q_AP={np.sum(current[mask]):.10f} e"
            )
        return atoms

    action = str(getattr(config, "INVALID_RESTART_CHARGE_ACTION", "reset_to_fixed")).lower()
    message = "; ".join(reasons)
    if action == "fatal":
        raise RuntimeError(f"Invalid inherited dynamic charges: {message}")
    if action not in ("reset", "reset_to_fixed", "fixed"):
        raise ValueError(f"Unknown INVALID_RESTART_CHARGE_ACTION={action!r}")

    atoms.arrays["mm_charges"] = fixed.copy()
    atoms.set_initial_charges(fixed.copy())
    if rank == 0:
        log(
            f"  [Charges] Invalid inherited dynamic state; reset all charges to fixed reference: {message}"
        )
        save_dynamic_charge_snapshot(atoms)
    return atoms


def write_current_state_to_lammps_data(atoms, original_data_file: str, output_file: str):
    """Persist positions, velocities, and the current dynamic MM charges."""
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

    # ASE Atoms has no box-origin field.  atoms.wrap() assumes a zero lower bound,
    # which is wrong for the present LAMMPS boxes (xlo/ylo/zlo may be nonzero).
    # Wrap explicitly into the original data-file bounds without mutating atoms.
    current_pos = np.asarray(atoms.get_positions(wrap=False), dtype=float).copy()
    boxlo = np.array([box_bounds["xlo"], box_bounds["ylo"], box_bounds["zlo"]], dtype=float)
    boxhi = np.array([box_bounds["xhi"], box_bounds["yhi"], box_bounds["zhi"]], dtype=float)
    boxlen = boxhi - boxlo
    current_pos = boxlo + np.mod(current_pos - boxlo, boxlen)
    current_vel = atoms.get_velocities()
    if current_vel is None:
        current_vel = np.zeros((len(atoms), 3), dtype=float)
    mm_charges = np.asarray(atoms.arrays.get("mm_charges", np.zeros(len(atoms))), dtype=float)

    for i, atom_dict in enumerate(atoms_dict):
        atom_dict["x"] = float(current_pos[i, 0])
        atom_dict["y"] = float(current_pos[i, 1])
        atom_dict["z"] = float(current_pos[i, 2])
        atom_dict["vx"] = float(current_vel[i, 0])
        atom_dict["vy"] = float(current_vel[i, 1])
        atom_dict["vz"] = float(current_vel[i, 2])
        atom_dict["charge"] = float(mm_charges[i])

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

    save_dynamic_charge_snapshot(atoms)
    log(f"  [Write] Successfully updated {output_file}")


def write_li_drift_diagnostics(step, atoms, total_forces, calculator):
    if rank != 0 or not bool(getattr(config, "SAVE_LI_DRIFT_DIAGNOSTICS", True)):
        return
    freq = max(int(getattr(config, "LI_DRIFT_DIAGNOSTICS_FREQ", LOG_FREQ)), 1)
    if int(step) % freq != 0:
        return
    symbols = np.asarray(atoms.get_chemical_symbols())
    li_idx = np.where(symbols == "Li")[0]
    if len(li_idx) == 0:
        return

    positions = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    charges = np.asarray(atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float)
    weights = np.asarray(
        getattr(calculator, "current_atom_weights", np.zeros(len(atoms))), dtype=float
    )
    comps = getattr(calculator, "force_components", {})
    f_mm = np.asarray(comps.get("mm_full", np.zeros_like(total_forces)), dtype=float)
    f_ap = np.asarray(comps.get("ap_correction", np.zeros_like(total_forces)), dtype=float)
    f_field = np.asarray(comps.get("field", np.zeros_like(total_forces)), dtype=float)
    f_total = np.asarray(total_forces, dtype=float)

    li_w = weights[li_idx]
    n_ml = int(np.sum(li_w >= 1.0 - BUFFER_WEIGHT_CUTOFF))
    n_buf = int(np.sum((li_w > BUFFER_WEIGHT_CUTOFF) & (li_w < 1.0 - BUFFER_WEIGHT_CUTOFF)))
    n_mm = int(len(li_idx) - n_ml - n_buf)
    total_norm = np.linalg.norm(f_total[li_idx], axis=1)

    columns = [
        "step",
        "n_Li",
        "n_Li_ML",
        "n_Li_Buffer",
        "n_Li_MM",
        "Li_z_min",
        "Li_z_mean",
        "Li_z_max",
        "Li_q_min",
        "Li_q_mean",
        "Li_q_max",
        "Li_Fz_total_mean",
        "Li_Fz_MMfull_mean",
        "Li_Fz_APcorr_mean",
        "Li_Fz_field_mean",
        "Li_force_norm_max",
        "Li_force_norm_mean",
    ]
    values = [
        str(int(step)),
        str(len(li_idx)),
        str(n_ml),
        str(n_buf),
        str(n_mm),
        f"{np.min(positions[li_idx, 2]):.10f}",
        f"{np.mean(positions[li_idx, 2]):.10f}",
        f"{np.max(positions[li_idx, 2]):.10f}",
        f"{np.min(charges[li_idx]):.10f}",
        f"{np.mean(charges[li_idx]):.10f}",
        f"{np.max(charges[li_idx]):.10f}",
        f"{np.mean(f_total[li_idx, 2]):.10f}",
        f"{np.mean(f_mm[li_idx, 2]):.10f}",
        f"{np.mean(f_ap[li_idx, 2]):.10f}",
        f"{np.mean(f_field[li_idx, 2]):.10f}",
        f"{np.max(total_norm):.10f}",
        f"{np.mean(total_norm):.10f}",
    ]
    outfile = str(getattr(config, "LI_DRIFT_DIAGNOSTICS_FILE", "li_drift_diagnostics.tsv"))
    write_header = not os.path.exists(outfile) or os.path.getsize(outfile) == 0
    with open(outfile, "a", encoding="utf-8") as fh:
        if write_header:
            fh.write("\t".join(columns) + "\n")
        fh.write("\t".join(values) + "\n")


# Partition helpers
def build_partition_state(atoms, z_ml: float = None, z_buf: float = None):
    z_ml = Z_ML_BOUNDARY if z_ml is None else float(z_ml)
    z_buf = Z_BUFFER_BOUNDARY if z_buf is None else float(z_buf)
    mol_centers = calculate_molecule_centers(atoms)
    weight_dict = calculate_smoothing_weights(
        mol_centers,
        z_ml,
        z_buf,
        BUFFER_WEIGHT_CUTOFF,
    )
    atom_weights = calculate_atom_weights(atoms, weight_dict)
    hybrid_mask = build_adaptive_region_mask(atoms, atom_weights)
    mm_mask = ~hybrid_mask
    return atom_weights, hybrid_mask, mm_mask


def regenerate_subsystem_files(current_data_file: str, hybrid_mask: np.ndarray):
    if rank != 0:
        return
    log("\n" + "=" * 60)
    log("[AUTO-RESTART] Regenerating additive subsystem files")
    log("=" * 60)
    n_hybrid, n_mm = generate_partitioned_subsystem_files(current_data_file, hybrid_mask)
    log(f"  Hybrid region file regenerated: {HYBRID_DATA_FILE} ({n_hybrid} atoms)")
    log(f"  MM region file regenerated:     {MM_REGION_DATA_FILE} ({n_mm} atoms)")
    log("=" * 60 + "\n")


def check_boundary_simple(atoms, reference_mol_ids_set: Set[int], z_trigger: float = 40.0) -> bool:
    if rank != 0:
        return False

    mol_centers = calculate_molecule_centers(atoms)
    needs_restart = False
    log(f"  [Check] Scanning for molecules outside reference set inside Z < {z_trigger}...")

    for mol_id, z_center in mol_centers:
        mol_id = int(mol_id)
        if mol_id in reference_mol_ids_set:
            continue
        if z_center <= z_trigger:
            log(
                f"  [ALERT] Molecule {mol_id} entered the tracked hybrid window (Z={z_center:.2f} <= {z_trigger})!"
            )
            needs_restart = True

    return needs_restart


def calculate_temperature_free_atoms(atoms, fix_mask) -> float:
    """Temperature excluding fixed atoms; used for logging and restart checks."""
    free = ~np.asarray(fix_mask, dtype=bool)
    if not np.any(free):
        return 0.0
    sub = atoms[free].copy()
    sub.set_velocities(atoms.get_velocities()[free])
    return float(sub.get_temperature())


def zero_fixed_velocities(atoms, fix_mask):
    """Remove spurious kinetic energy from fixed atoms after initialization/restart."""
    try:
        v = atoms.get_velocities()
        if v is not None:
            v[np.asarray(fix_mask, dtype=bool)] = 0.0
            atoms.set_velocities(v)
    except Exception:
        pass


def cleanup_old_files(directory: str, prefix: str = None, suffix: str = None, keep_last: int = 0):
    if keep_last <= 0 or not os.path.isdir(directory):
        return
    files = []
    for name in os.listdir(directory):
        if prefix and not name.startswith(prefix):
            continue
        if suffix and not name.endswith(suffix):
            continue
        files.append(os.path.join(directory, name))
    files.sort(key=os.path.getmtime)
    for old_file in files[:-keep_last]:
        try:
            os.remove(old_file)
        except Exception:
            pass


def save_structure_snapshot(atoms, current_data_file: str, step: int):
    if rank != 0 or not bool(getattr(config, "SAVE_SNAPSHOTS", True)):
        return
    freq = int(getattr(config, "SNAPSHOT_FREQ", TRAJ_FREQ))
    if freq <= 0 or step % freq != 0:
        return
    every_n = int(getattr(config, "SNAPSHOT_SAVE_EVERY_N", 1) or 1)
    if (step // freq) % every_n != 0:
        return
    out_dir = getattr(config, "SNAPSHOTS_DIR", "snapshots")
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, f"snapshot_step_{step:08d}.data")
    atoms_out = atoms.copy()
    atoms_out.calc = None
    write_current_state_to_lammps_data(atoms_out, current_data_file, out_file)
    cleanup_old_files(
        out_dir,
        prefix="snapshot_step_",
        suffix=".data",
        keep_last=int(getattr(config, "SNAPSHOT_KEEP_LAST", 0) or 0),
    )


def save_restart_file_set(atoms, current_data_file: str, step: int):
    """Save a complete additive restart set, following the subtractive workflow.

    The set contains the full current data file plus the active hybrid/MM-region
    subsystem data and force-field files.  This makes restarts reproducible even
    when the AP mask changed at the controlled restart point.
    """
    if rank != 0 or not bool(getattr(config, "SAVE_RESTART_FILES", True)):
        return
    out_dir = getattr(config, "RESTART_FILES_DIR", "restart_files")
    os.makedirs(out_dir, exist_ok=True)
    atoms_out = atoms.copy()
    atoms_out.calc = None
    restart_data = os.path.join(out_dir, f"c_FAN_system.current_step_{step:08d}.data")
    write_current_state_to_lammps_data(atoms_out, current_data_file, restart_data)

    copies = [
        (FIXED_CHARGE_REFERENCE_FILE, f"fixed_mm_charges_step_{step:08d}.npy"),
        (ACTIVE_PARTITION_SNAPSHOT_FILE, f"active_hybrid_indices_step_{step:08d}.npy"),
        (HYBRID_DATA_FILE, f"ml_subsystem_step_{step:08d}.data"),
        (HYBRID_FORCE_FIELD_FILE, f"ml_subsystem_step_{step:08d}.ff"),
        (HYBRID_XYZ_FILE, f"ml_subsystem_step_{step:08d}.xyz"),
        (MM_REGION_DATA_FILE, f"mm_subsystem_step_{step:08d}.data"),
        (MM_REGION_FORCE_FIELD_FILE, f"mm_subsystem_step_{step:08d}.ff"),
    ]
    for src, dst_name in copies:
        if os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, dst_name))

    keep_last = int(getattr(config, "RESTART_FILES_KEEP_LAST", 0) or 0)
    if keep_last > 0:
        for prefix, suffix in [
            ("c_FAN_system.current_step_", ".data"),
            ("ml_subsystem_step_", ".data"),
            ("ml_subsystem_step_", ".ff"),
            ("ml_subsystem_step_", ".xyz"),
            ("mm_subsystem_step_", ".data"),
            ("mm_subsystem_step_", ".ff"),
            ("fixed_mm_charges_step_", ".npy"),
            ("active_hybrid_indices_step_", ".npy"),
        ]:
            cleanup_old_files(out_dir, prefix=prefix, suffix=suffix, keep_last=keep_last)
    log(f"  [Restart] Complete additive restart set saved to {out_dir}")


def execute_fixed_step_sliding(sliding_state: dict, step: int) -> tuple[dict, bool]:
    """Advance pending AP boundaries at fixed intervals; default disabled in config."""
    if not bool(getattr(config, "SLIDING_BOUNDARY_ENABLED", False)):
        return sliding_state, False
    freq = int(getattr(config, "SLIDING_EXECUTION_FREQ", 1000))
    if freq <= 0 or step <= 0 or step % freq != 0:
        return sliding_state, False
    distance = float(getattr(config, "SLIDING_SINGLE_STEP_DISTANCE", 0.01))
    max_total = float(getattr(config, "SLIDING_MAX_TOTAL_DISTANCE", 50.0))
    new_state = dict(sliding_state)
    if new_state.get("total_slide_distance", 0.0) + distance > max_total + 1e-12:
        return sliding_state, False
    new_state["current_ml_right"] += distance
    new_state["current_buf_right"] += distance
    new_state["total_slide_distance"] = new_state.get("total_slide_distance", 0.0) + distance
    if rank == 0:
        log(
            f"  [Sliding] pending boundary advanced at step {step}: ML={new_state['current_ml_right']:.4f} Å, Buffer={new_state['current_buf_right']:.4f} Å, total={new_state['total_slide_distance']:.4f} Å"
        )
    return new_state, True


# The Calculator
from ase.calculators.calculator import Calculator


class AdditiveMLMMCalculator(Calculator):
    """ASE calculator implementing the additive AP-ML/MM energy expression."""

    implemented_properties = ["energy", "forces"]

    def __init__(
        self,
        mm_calc_ref,
        ml_calc_ref,
        fix_mask,
        current_data_file,
        persistent_state=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mm_calc = mm_calc_ref
        self.ml_calc = ml_calc_ref
        self.fix_mask = np.asarray(fix_mask, dtype=bool)
        self.current_data_file = current_data_file
        self.persistent_state = persistent_state if persistent_state is not None else {}
        self.step_counter = 0
        self.current_atom_weights = None

        self.in_hybrid_active = None
        self.main_indices_hybrid_active = None
        self.in_mm_region_active = None
        self.main_indices_mm_region_active = None

        self.hybrid_mask = None
        self.mm_mask = None
        self.last_hybrid_mask = None
        self.full_lj_array = None
        self.lj_params = load_lj_parameters(LAMMPS_FORCE_FIELD)
        self.e_components = {}
        # ML and MM absolute energies use different zero points.  These constants
        # only shift logged/aligned ML energies; they never change ML forces.
        self.ml_energy_offset = None
        self.ml_energy_offset_natoms = None
        self.energy_reference = self.persistent_state.get("energy_reference", None)
        self.energy_continuity_shift = float(
            self.persistent_state.get("continuity_shift", 0.0) or 0.0
        )
        self._previous_reported_energy = self.persistent_state.get("last_reported_energy", None)
        self._continuity_alignment_pending = bool(
            self.persistent_state.get("force_alignment_pending", False)
        )
        self.z_ml_boundary = float(Z_ML_BOUNDARY)
        self.z_buffer_boundary = float(Z_BUFFER_BOUNDARY)
        self.ap_restart_needed = False
        self.ap_restart_new_mask = None
        self.ap_restart_changed_atoms = 0

        # Restore the exact committed segment mask.  The current geometry may
        # produce a different candidate mask, but the active LAMMPS/MACE atom
        # lists remain fixed until a controlled segment-boundary rebuild.
        saved = self.persistent_state.get("last_mask_indices", None)
        if saved is not None:
            idx = np.asarray(saved, dtype=int)
            valid = (
                idx.ndim == 1
                and len(idx) > 0
                and np.all(idx >= 0)
                and len(np.unique(idx)) == len(idx)
            )
            if valid:
                n_full = int(self.persistent_state.get("full_natoms", np.max(idx) + 1))
                if np.all(idx < n_full):
                    mask = np.zeros(n_full, dtype=bool)
                    mask[idx] = True
                    if count_lammps_data_atoms(HYBRID_DATA_FILE) == len(
                        idx
                    ) and count_lammps_data_atoms(MM_REGION_DATA_FILE) == n_full - len(idx):
                        self.last_hybrid_mask = mask.copy()
                        self.in_hybrid_active = mask.copy()
                        self.main_indices_hybrid_active = idx.copy()
                        self.in_mm_region_active = ~mask
                        self.main_indices_mm_region_active = np.where(~mask)[0]
                        self.hybrid_mask = mask.copy()
                        self.mm_mask = ~mask
                        if rank == 0:
                            log(
                                f"  [Sub Sync] Inherited committed additive mask: hybrid/mm={len(idx)}/{n_full - len(idx)}"
                            )

        # Reuse the ML/MM offset only when the exact committed subsystem is reused.
        saved_offset = self.persistent_state.get("ml_energy_offset", None)
        saved_n = self.persistent_state.get("ml_energy_offset_natoms", None)
        if (
            self.in_hybrid_active is not None
            and saved_offset is not None
            and int(saved_n or -1) == int(np.sum(self.in_hybrid_active))
        ):
            self.ml_energy_offset = float(saved_offset)
            self.ml_energy_offset_natoms = int(saved_n)
        self.reset()

    def _ensure_lj_cache(self, atoms):
        if self.full_lj_array is None or len(self.full_lj_array) != len(atoms):
            self.full_lj_array = build_lj_parameter_array(atoms, self.lj_params)

    def _update_partition_if_needed(self, atoms):
        """Update AP weights while keeping segment membership immutable."""
        if self.step_counter % AP_UPDATE_FREQ != 0 and self.in_hybrid_active is not None:
            return
        atom_weights, candidate_hybrid, candidate_mm = build_partition_state(
            atoms, self.z_ml_boundary, self.z_buffer_boundary
        )
        self.current_atom_weights = atom_weights

        if self.in_hybrid_active is None:
            # This is legal only at a segment boundary.  main() has already
            # synchronized the files and stored the committed mask.
            self.in_hybrid_active = candidate_hybrid.copy()
            self.last_hybrid_mask = candidate_hybrid.copy()
            self.main_indices_hybrid_active = np.where(candidate_hybrid)[0]
            self.in_mm_region_active = ~candidate_hybrid
            self.main_indices_mm_region_active = np.where(~candidate_hybrid)[0]
            self.hybrid_mask = candidate_hybrid.copy()
            self.mm_mask = ~candidate_hybrid
        elif not np.array_equal(candidate_hybrid, self.last_hybrid_mask):
            changed = int(np.sum(candidate_hybrid != self.last_hybrid_mask))
            self.ap_restart_changed_atoms = changed
            self.ap_restart_new_mask = candidate_hybrid.copy()
            self.ap_restart_needed = False  # jitter alone never triggers restart
            if rank == 0:
                log(
                    f"  [AP] Candidate mask changed for {changed} atoms; active additive partition remains fixed until physical boundary restart."
                )

        # Always use the committed active atom lists.
        self.in_hybrid_active = self.last_hybrid_mask.copy()
        self.main_indices_hybrid_active = np.where(self.in_hybrid_active)[0]
        self.in_mm_region_active = ~self.in_hybrid_active
        self.main_indices_mm_region_active = np.where(self.in_mm_region_active)[0]
        self.hybrid_mask = self.in_hybrid_active
        self.mm_mask = self.in_mm_region_active

        if rank == 0:
            w = self.current_atom_weights[self.main_indices_hybrid_active]
            n_ml = int(np.sum(w >= 1.0 - BUFFER_WEIGHT_CUTOFF))
            n_buf = int(np.sum((w > BUFFER_WEIGHT_CUTOFF) & (w < 1.0 - BUFFER_WEIGHT_CUTOFF)))
            log(
                f"  Weights updated on committed partition: {n_ml} ML, {n_buf} buffer, {len(w)} hybrid atoms"
            )

    def calculate(
        self,
        atoms=None,
        properties=["energy", "forces"],
        system_changes=[
            "positions",
            "numbers",
            "cell",
            "pbc",
            "initial_charges",
            "charges",
        ],
    ):
        super().calculate(atoms, properties, system_changes)
        self.e_components = {}

        self._update_partition_if_needed(atoms)
        self._ensure_lj_cache(atoms)
        verify_additive_partition_files(
            self.in_hybrid_active, reason="before additive force evaluation"
        )

        # Fallback for first step
        if self.in_hybrid_active is None or self.main_indices_hybrid_active is None:
            atom_weights, hybrid_mask, mm_mask = build_partition_state(
                atoms, self.z_ml_boundary, self.z_buffer_boundary
            )
            self.current_atom_weights = atom_weights
            self.in_hybrid_active = hybrid_mask.copy()
            self.main_indices_hybrid_active = np.where(hybrid_mask)[0]
            self.in_mm_region_active = mm_mask.copy()
            self.main_indices_mm_region_active = np.where(mm_mask)[0]
            self.hybrid_mask = self.in_hybrid_active
            self.mm_mask = self.in_mm_region_active
            self.last_hybrid_mask = hybrid_mask.copy()

        # --- 1. Slice Atoms and Set Tags (CRITICAL STEP) ---

        # Get the global indices (GUARANTEED to be in sync with current_atom_weights)
        indices_hybrid = self.main_indices_hybrid_active
        indices_mm = self.main_indices_mm_region_active

        # Slice atoms
        atoms_hybrid = atoms[self.in_hybrid_active].copy()
        atoms_hybrid.set_cell(atoms.get_cell())
        atoms_hybrid.pbc = atoms.pbc
        # Store global atom indices in tags for force mapping
        atoms_hybrid.set_tags(indices_hybrid)

        atoms_mm = atoms[self.in_mm_region_active].copy()
        atoms_mm.set_cell(atoms.get_cell())
        atoms_mm.pbc = atoms.pbc
        # Store global atom indices in tags for force mapping
        atoms_mm.set_tags(indices_mm)

        # --- 2. Calculate ---
        e_mm_region, f_mm_region, _ = self.mm_calc.calculate_mm_region(atoms_mm)
        e_mm_hybrid, f_mm_hybrid, pe_atom_mm_hybrid = self.mm_calc.calculate_subsystem(atoms_hybrid)
        e_ml_hybrid_raw, f_ml_hybrid, pe_atom_ml_hybrid_raw = self.ml_calc.calculate_subsystem(
            atoms_hybrid
        )

        # [ENERGY ZERO ALIGNMENT]
        # MACE/ML and LAMMPS/MM absolute energies have different arbitrary zero
        # points.  Following the subtractive script, apply a constant ML shift for
        # energy decomposition and md_log only.  Forces and dynamics are unchanged.
        if bool(getattr(config, "ML_MM_ENERGY_ALIGN_ENABLED", True)):
            reset_offset = self.ml_energy_offset is None or self.ml_energy_offset_natoms != len(
                atoms_hybrid
            )
            if reset_offset:
                self.ml_energy_offset = float(e_mm_hybrid - e_ml_hybrid_raw)
                self.ml_energy_offset_natoms = len(atoms_hybrid)
                if rank == 0:
                    log(
                        f"  [Energy Align] ML zero shifted by {self.ml_energy_offset:.6f} eV "
                        f"for active hybrid subsystem with {len(atoms_hybrid)} atoms. "
                        f"E_ML_raw={e_ml_hybrid_raw:.6f}, E_MM_hybrid={e_mm_hybrid:.6f}"
                    )
            per_atom_offset = float(self.ml_energy_offset) / max(1, len(atoms_hybrid))
            pe_atom_ml_hybrid = pe_atom_ml_hybrid_raw + per_atom_offset
            e_ml_hybrid = float(e_ml_hybrid_raw + float(self.ml_energy_offset))
        else:
            self.ml_energy_offset = 0.0
            self.ml_energy_offset_natoms = len(atoms_hybrid)
            pe_atom_ml_hybrid = pe_atom_ml_hybrid_raw
            e_ml_hybrid = float(e_ml_hybrid_raw)

        # --- 3. Get Weights and Masks (committed atom order) ---
        # Weights and indices are now always in sync
        weights_hybrid = self.current_atom_weights[indices_hybrid]

        # Explicit mask definitions
        mask_R1_hybrid = weights_hybrid >= (1.0 - BUFFER_WEIGHT_CUTOFF)
        mask_R2_hybrid = (weights_hybrid > BUFFER_WEIGHT_CUTOFF) & (
            weights_hybrid < (1.0 - BUFFER_WEIGHT_CUTOFF)
        )

        # Detailed buffer debug print
        if rank == 0 and self.step_counter % 100 == 0:
            print(f"  [Buffer Diagnostics]")
            print(f"    Total hybrid atoms: {len(weights_hybrid)}")
            print(f"    R1 (P >= {1.0 - BUFFER_WEIGHT_CUTOFF:.4f}): {np.sum(mask_R1_hybrid)} atoms")
            print(
                f"    R2 ({BUFFER_WEIGHT_CUTOFF:.4f} < P < {1.0 - BUFFER_WEIGHT_CUTOFF:.4f}): {np.sum(mask_R2_hybrid)} atoms"
            )
            print(f"    Weight distribution:")
            print(f"      - 0.0-0.2: {np.sum((weights_hybrid > 0.0) & (weights_hybrid <= 0.2))}")
            print(f"      - 0.2-0.4: {np.sum((weights_hybrid > 0.2) & (weights_hybrid <= 0.4))}")
            print(f"      - 0.4-0.6: {np.sum((weights_hybrid > 0.4) & (weights_hybrid <= 0.6))}")
            print(f"      - 0.6-0.8: {np.sum((weights_hybrid > 0.6) & (weights_hybrid <= 0.8))}")
            print(f"      - 0.8-1.0: {np.sum((weights_hybrid > 0.8) & (weights_hybrid <= 1.0))}")

        # --- 4. Energy Logic ---
        mm_atomic_energies_valid = len(pe_atom_mm_hybrid) == len(atoms_hybrid) and not np.allclose(
            pe_atom_mm_hybrid, 0.0
        )
        if not mm_atomic_energies_valid:
            sum_ml = np.sum(pe_atom_ml_hybrid)
            if rank == 0 and self.step_counter % 500 == 0:
                log("  [Info] LAMMPS pe/atom unavailable; using conservative repartitioning.")
            if abs(sum_ml) > 1.0e-12:
                pe_atom_mm_hybrid = e_mm_hybrid * (pe_atom_ml_hybrid / sum_ml)
            else:
                pe_atom_mm_hybrid = np.full(
                    len(atoms_hybrid), e_mm_hybrid / max(len(atoms_hybrid), 1)
                )

        hybrid_internal_atomic = (
            1.0 - weights_hybrid
        ) * pe_atom_mm_hybrid + weights_hybrid * pe_atom_ml_hybrid
        e_hybrid_internal = float(np.sum(hybrid_internal_atomic))

        # Explicit R1/R2 calculation
        e_ml_R1 = (
            float(np.sum(pe_atom_ml_hybrid[mask_R1_hybrid])) if np.any(mask_R1_hybrid) else 0.0
        )
        e_mm_R1 = (
            float(np.sum(pe_atom_mm_hybrid[mask_R1_hybrid])) if np.any(mask_R1_hybrid) else 0.0
        )
        e_ml_R2 = (
            float(np.sum(pe_atom_ml_hybrid[mask_R2_hybrid])) if np.any(mask_R2_hybrid) else 0.0
        )
        e_mm_R2 = (
            float(np.sum(pe_atom_mm_hybrid[mask_R2_hybrid])) if np.any(mask_R2_hybrid) else 0.0
        )

        e_mm_full, f_mm_full, _ = self.mm_calc.calculate_full_system(atoms)
        e_cross = e_mm_full - e_mm_hybrid - e_mm_region

        # --- 5. Force Assembly ---
        # Keep the additive split for diagnostics, but propagate MD with the
        # algebraically identical direct expression.  This removes unnecessary
        # cancellation through the separate MM-region force array.
        f_cross_hybrid = f_mm_full[indices_hybrid] - f_mm_hybrid
        f_cross_mm = f_mm_full[indices_mm] - f_mm_region
        f_hybrid_internal = f_mm_hybrid + weights_hybrid[:, None] * (f_ml_hybrid - f_mm_hybrid)

        f_split = np.zeros((len(atoms), 3), dtype=float)
        f_split[indices_hybrid] = f_hybrid_internal + f_cross_hybrid
        f_split[indices_mm] = f_mm_region + f_cross_mm

        f_total = f_mm_full.copy()
        f_total[indices_hybrid] += weights_hybrid[:, None] * (f_ml_hybrid - f_mm_hybrid)

        closure_max = float(np.max(np.abs(f_total - f_split))) if len(atoms) else 0.0
        if bool(getattr(config, "ADDITIVE_FORCE_CLOSURE_CHECK", True)):
            closure_tol = float(getattr(config, "ADDITIVE_FORCE_CLOSURE_TOL", 1.0e-8))
            if not np.isfinite(closure_max) or closure_max > closure_tol:
                raise RuntimeError(
                    f"Additive force closure failed: max|F_direct-F_split|={closure_max:.6e} eV/A, "
                    f"tolerance={closure_tol:.6e} eV/A"
                )

        # Add external field and retain a force-source decomposition for Li diagnostics.
        f_ap_correction = np.zeros_like(f_total)
        f_ap_correction[indices_hybrid] = weights_hybrid[:, None] * (f_ml_hybrid - f_mm_hybrid)
        f_field = calculate_electric_field_force(atoms)
        self.force_components = {
            "mm_full": f_mm_full.copy(),
            "ap_correction": f_ap_correction,
            "field": f_field.copy(),
        }
        f_total += f_field
        f_total[self.fix_mask] = 0.0

        # --- Finalize ---
        e_field = float(calculate_electric_field_energy(atoms))
        e_total_base = float(e_mm_region + e_hybrid_internal + e_cross + e_field)

        alignment_delta = 0.0
        alignment_applied = False
        if self._continuity_alignment_pending:
            if self._previous_reported_energy is None:
                raise RuntimeError(
                    "Energy continuity alignment requested without previous reported energy."
                )
            old_shift = float(self.energy_continuity_shift)
            unaligned = e_total_base + old_shift
            alignment_delta = float(self._previous_reported_energy) - unaligned
            self.energy_continuity_shift = old_shift + alignment_delta
            self._continuity_alignment_pending = False
            self.persistent_state["force_alignment_pending"] = False
            alignment_applied = True
            if rank == 0:
                log(
                    f"  [Energy Continuity] Applied segment shift {alignment_delta:+.6f} eV; cumulative={self.energy_continuity_shift:+.6f} eV"
                )

        e_total_raw = float(e_total_base + self.energy_continuity_shift)
        if self.energy_reference is None:
            self.energy_reference = float(e_total_raw)
            if rank == 0:
                log(f"  [Energy Reference] E_total_reference set to {self.energy_reference:.6f} eV")
        e_total_shifted = float(e_total_raw - float(self.energy_reference))

        self.results["energy"] = e_total_raw
        self.results["forces"] = f_total

        self.e_components = {
            "E_total": e_total_raw,
            "E_total_raw": e_total_raw,
            "E_total_shifted": e_total_shifted,
            "E_total_reference": float(self.energy_reference),
            "E_MM_full": float(e_mm_full),
            "E_MM_region": float(e_mm_region),
            "E_hybrid_internal": e_hybrid_internal,
            "E_cross": float(e_cross),
            "force_closure_max_eV_A": closure_max,
            "E_MM_crossdiff": float(e_cross),
            "E_MM_full_minus_E_MM_hybrid_minus_E_MM_region": float(e_cross),
            "E_ML_hybrid": float(e_ml_hybrid),
            "E_ML_hybrid_raw": float(e_ml_hybrid_raw),
            "E_ML_MM_offset": float(self.ml_energy_offset or 0.0),
            "E_MM_hybrid": float(e_mm_hybrid),
            "E_ML_R1": e_ml_R1,
            "E_MM_R1": e_mm_R1,
            "E_ML_R2": e_ml_R2,
            "E_MM_R2": e_mm_R2,
            "E_field": e_field,
            "E_total_base": e_total_base,
            "E_continuity_shift": float(self.energy_continuity_shift),
            "alignment_applied": int(alignment_applied),
            "alignment_delta": float(alignment_delta),
            "subsystem_natoms": int(len(atoms_hybrid)),
            "segment_id": int(self.persistent_state.get("segment_id", 0)),
            "restart_reason": str(self.persistent_state.get("restart_reason", "none")),
        }

        self.persistent_state["energy_reference"] = float(self.energy_reference)
        self.persistent_state["continuity_shift"] = float(self.energy_continuity_shift)
        self.persistent_state["last_reported_energy"] = float(e_total_raw)
        self.persistent_state["last_mask_indices"] = tuple(
            np.asarray(indices_hybrid, dtype=int).tolist()
        )
        self.persistent_state["full_natoms"] = int(len(atoms))
        self.persistent_state["ml_energy_offset"] = float(self.ml_energy_offset or 0.0)
        self.persistent_state["ml_energy_offset_natoms"] = int(
            self.ml_energy_offset_natoms or len(atoms_hybrid)
        )

        if rank == 0 and self.step_counter % 100 == 0:
            log(
                "  [Diagnostics] "
                f"E_MM_region={e_mm_region:.4f} eV, "
                f"E_hybrid_internal={e_hybrid_internal:.4f} eV, "
                f"E_cross={e_cross:.4f} eV, "
                f"E_total_raw={e_total_raw:.4f} eV, "
                f"E_total_shifted={e_total_shifted:.4f} eV"
            )

        self.step_counter += 1


def _stage_bool(name: str, default: bool = True) -> bool:
    return bool(getattr(config, name, default))


def build_md_stage_plan():
    """Build minimization-independent MD stages using subtractive parameter names."""
    plan = []
    if bool(
        getattr(
            config,
            "ENABLE_EQUILIBRATION_STAGE",
            getattr(config, "STABILIZATION_ENABLED", False),
        )
    ):
        plan.append(
            {
                "name": "equilibration",
                "steps": int(
                    getattr(
                        config,
                        "EQUILIBRATION_STEPS",
                        getattr(config, "STABILIZATION_STEPS", 0),
                    )
                ),
                "temperature": float(getattr(config, "EQUILIBRATION_TEMPERATURE", TEMPERATURE)),
                "timestep": float(getattr(config, "EQUILIBRATION_TIME_STEP", TIME_STEP)),
                "thermostat": str(
                    getattr(config, "EQUILIBRATION_THERMOSTAT_TYPE", THERMOSTAT_TYPE)
                ).lower(),
                "friction": float(
                    getattr(config, "EQUILIBRATION_LANGEVIN_FRICTION", LANGEVIN_FRICTION)
                ),
                "tau": float(getattr(config, "EQUILIBRATION_THERMOSTAT_TAU", THERMOSTAT_TAU)),
                "packman_update_enabled": bool(
                    getattr(config, "EQUILIBRATION_PACKMAN_UPDATE_ENABLED", True)
                ),
                "restart_check_enabled": bool(
                    getattr(config, "EQUILIBRATION_RESTART_CHECK_ENABLED", True)
                ),
                "output_enabled": bool(getattr(config, "EQUILIBRATION_OUTPUT_ENABLED", True)),
            }
        )
    if bool(
        getattr(
            config,
            "ENABLE_PRODUCTION_STAGE",
            getattr(config, "PRODUCTION_ENABLED", True),
        )
    ):
        plan.append(
            {
                "name": "production",
                "steps": int(getattr(config, "PRODUCTION_STEPS", SIMULATION_STEPS)),
                "temperature": float(getattr(config, "PRODUCTION_TEMPERATURE", TEMPERATURE)),
                "timestep": float(getattr(config, "PRODUCTION_TIME_STEP", TIME_STEP)),
                "thermostat": str(
                    getattr(config, "PRODUCTION_THERMOSTAT_TYPE", THERMOSTAT_TYPE)
                ).lower(),
                "friction": float(
                    getattr(config, "PRODUCTION_LANGEVIN_FRICTION", LANGEVIN_FRICTION)
                ),
                "tau": float(getattr(config, "PRODUCTION_THERMOSTAT_TAU", THERMOSTAT_TAU)),
                "packman_update_enabled": bool(
                    getattr(config, "PRODUCTION_PACKMAN_UPDATE_ENABLED", True)
                ),
                "restart_check_enabled": bool(
                    getattr(config, "PRODUCTION_RESTART_CHECK_ENABLED", True)
                ),
                "output_enabled": bool(getattr(config, "PRODUCTION_OUTPUT_ENABLED", True)),
            }
        )
    return [x for x in plan if x["steps"] > 0]


def create_stage_dynamics(md_atoms, stage, units):
    """Create an ASE NVT dynamics object for one named stage."""
    thermostat = stage["thermostat"].lower()
    if thermostat == "langevin":
        from ase.md.langevin import Langevin

        log(
            f"Initializing {stage['name']} Langevin stage "
            f"(steps={stage['steps']}, T={stage['temperature']} K, "
            f"dt={stage['timestep']} fs, friction={stage['friction']} fs^-1)"
        )
        return Langevin(
            md_atoms,
            timestep=stage["timestep"] * units.fs,
            temperature_K=stage["temperature"],
            friction=stage["friction"],
            fixcm=bool(getattr(config, "THERMOSTAT_FIXCM", False)),
        )
    if thermostat == "berendsen":
        from ase.md.nvtberendsen import NVTBerendsen

        log(
            f"Initializing {stage['name']} Berendsen stage "
            f"(steps={stage['steps']}, T={stage['temperature']} K, "
            f"dt={stage['timestep']} fs, taut={stage['tau']} fs)"
        )
        return NVTBerendsen(
            md_atoms,
            timestep=stage["timestep"] * units.fs,
            temperature_K=stage["temperature"],
            taut=stage["tau"] * units.fs,
            fixcm=bool(getattr(config, "THERMOSTAT_FIXCM", False)),
        )
    raise ValueError(f"Unknown thermostat type for stage {stage['name']}: {stage['thermostat']}")


def run_optional_minimization(md_atoms, fix_mask, current_data_file: str) -> None:
    """Run optional ASE FIRE minimization using the current additive calculator."""
    if not bool(getattr(config, "MINIMIZATION_ENABLED", True)):
        log("[Stage:minimization] disabled by config.")
        return
    steps = int(getattr(config, "MINIMIZATION_STEPS", 0))
    if steps <= 0:
        log("[Stage:minimization] skipped because MINIMIZATION_STEPS <= 0.")
        return
    from ase.optimize import FIRE as ASEFIRE

    log(
        f"[Stage:minimization] starting FIRE minimization: "
        f"steps={steps}, fmax={float(getattr(config, 'MINIMIZATION_F_TOL', 0.05)):.4f} eV/A"
    )
    optimizer = ASEFIRE(md_atoms, logfile="minimization.log")
    optimizer.run(fmax=float(getattr(config, "MINIMIZATION_F_TOL", 0.05)), steps=steps)
    zero_fixed_velocities(md_atoms, fix_mask)
    if bool(getattr(config, "MINIMIZATION_SAVE_RESTART", True)):
        write_current_state_to_lammps_data(md_atoms, current_data_file, FULL_STATE_DATA_FILE)
    log("[Stage:minimization] completed.")


# Main workflow
def main():
    log("=" * 60)
    log("STARTING ADDITIVE ADAPTIVE AP-ML/MM SIMULATION")
    log(f"THERMOSTAT: {THERMOSTAT_TYPE.upper()} (T={TEMPERATURE} K)")
    log("=" * 60)

    if MPI_ENABLED:
        comm.Barrier()

    current_data_file = FULL_STATE_DATA_FILE

    # Create the immutable charge reference only from the original force-field
    # data file. Never derive it from a PACMAN-updated current/restart data file.
    if rank == 0 and not os.path.exists(FIXED_CHARGE_REFERENCE_FILE):
        if not os.path.exists(LAMMPS_DATA_FILE):
            raise FileNotFoundError(
                f"Cannot create {FIXED_CHARGE_REFERENCE_FILE}: original data file "
                f"{LAMMPS_DATA_FILE} is missing."
            )
        fixed_source_atoms = read_lammps_system(LAMMPS_DATA_FILE)
        save_fixed_charge_reference(fixed_source_atoms, overwrite=True)
    if MPI_ENABLED:
        comm.Barrier()
    validate_fixed_charge_reference_source()

    # Declare variables for emergency save access
    global_atoms_full = None
    md_atoms = None

    if rank == 0 and not os.path.exists(current_data_file) and os.path.exists(LAMMPS_DATA_FILE):
        shutil.copy(LAMMPS_DATA_FILE, current_data_file)
        log(f"[INIT] Created persistent current-state file: {current_data_file}")

    if MPI_ENABLED:
        comm.Barrier()

    if rank == 0:
        required_files = [
            HYBRID_DATA_FILE,
            HYBRID_FORCE_FIELD_FILE,
            HYBRID_XYZ_FILE,
            MM_REGION_DATA_FILE,
            MM_REGION_FORCE_FIELD_FILE,
        ]
        if not all(os.path.exists(name) for name in required_files):
            log("\n" + "!" * 60)
            log("[INIT] Additive subsystem files are missing!")
            log("[INIT] Running automatic subsystem initialization...")
            log("!" * 60 + "\n")
            initialize_subsystem_files()
        else:
            log("[INIT] Found all additive subsystem files.")

    if MPI_ENABLED:
        comm.Barrier()

    try:
        global_reference_mol_ids_set: Optional[Set[int]] = None
        global_atoms_full = None
        global_fix_mask = None
        global_mm_calc = None
        global_ml_calc = None
        simulation_start_step = 0
        just_restarted = False
        minimization_done = False
        stage_progress = {}
        performance_monitor = MDPerformanceMonitor()
        total_requested_md_steps = sum(int(x["steps"]) for x in build_md_stage_plan())
        persistent_energy_continuity = {
            "energy_reference": None,
            "continuity_shift": 0.0,
            "last_reported_energy": None,
            "last_mask_indices": None,
            "full_natoms": None,
            "ml_energy_offset": None,
            "ml_energy_offset_natoms": None,
            "force_alignment_pending": False,
            "segment_id": 0,
            "restart_reason": "initial",
        }
        sliding_state = {
            "current_ml_right": float(getattr(config, "SLIDING_INITIAL_ML_RIGHT", Z_ML_BOUNDARY)),
            "current_buf_right": float(
                getattr(config, "SLIDING_INITIAL_BUFFER_RIGHT", Z_BUFFER_BOUNDARY)
            ),
            "total_slide_distance": 0.0,
            "committed_slide_distance": 0.0,
        }

        while True:
            if global_atoms_full is None:
                log(f"Loading full system from {current_data_file}")
            else:
                log(f"[AUTO-RESTART] Re-loading system from {current_data_file}")
            global_atoms_full = read_lammps_system(current_data_file)
            restore_fixed_charge_reference(global_atoms_full)
            if os.path.abspath(current_data_file) == os.path.abspath(FULL_STATE_DATA_FILE):
                restore_dynamic_charge_snapshot(global_atoms_full)
            log(f"System loaded: {len(global_atoms_full)} atoms")

            if np.any(global_atoms_full.get_masses() <= 0):
                raise ValueError("Invalid atomic masses detected.")

            global_fix_mask = build_fixed_atom_mask(global_atoms_full)

            velocities = global_atoms_full.get_velocities()
            if rank == 0 and len(velocities[~global_fix_mask]) > 0:
                avg_abs_vel = np.mean(np.abs(velocities[~global_fix_mask]))
                log(f"[Velocity Check] Average velocity of free atoms: {avg_abs_vel:.6f} A/fs")
                temp_atoms = global_atoms_full.copy()
                temp_atoms.set_masses(global_atoms_full.get_masses())
                temp_atoms.set_velocities(velocities)
                initial_temp = temp_atoms.get_temperature()
                log(f"[Temperature Check] System temperature after loading: {initial_temp:.2f} K")

            # Establish/reuse the committed additive partition before any
            # calculator performs a force evaluation.  Runtime calculate() is
            # forbidden from rebuilding these files.
            saved_idx = persistent_energy_continuity.get("last_mask_indices", None)
            committed_mask = None
            partition_snapshot_loaded = False
            if saved_idx is not None:
                idx = np.asarray(saved_idx, dtype=int)
                if (
                    idx.ndim == 1
                    and len(idx) > 0
                    and np.all(idx >= 0)
                    and np.all(idx < len(global_atoms_full))
                    and len(np.unique(idx)) == len(idx)
                ):
                    committed_mask = np.zeros(len(global_atoms_full), dtype=bool)
                    committed_mask[idx] = True
            if committed_mask is None:
                committed_mask = load_active_partition_snapshot(len(global_atoms_full))
                partition_snapshot_loaded = committed_mask is not None
            if committed_mask is None:
                _, committed_mask, _ = build_partition_state(
                    global_atoms_full,
                    sliding_state["current_ml_right"],
                    sliding_state["current_buf_right"],
                )

            # A former AP atom must not retain a PACMAN charge after it is outside
            # the committed hybrid subsystem. This also repairs older restart files.
            enforce_fixed_charges_outside_mask(global_atoms_full, committed_mask)
            validate_loaded_dynamic_charges(global_atoms_full, committed_mask)

            expected_h = int(np.sum(committed_mask))
            expected_m = int(len(committed_mask) - expected_h)
            files_count_match = (
                count_lammps_data_atoms(HYBRID_DATA_FILE) == expected_h
                and count_lammps_data_atoms(MM_REGION_DATA_FILE) == expected_m
            )
            # On a fresh Python process, equal counts do not prove equal membership.
            # Rebuild once from the persisted exact mask before creating calculators.
            if (not files_count_match) or (saved_idx is None):
                log(
                    "[Sub Sync] Segment-boundary synchronization of exact additive partition membership"
                )
                regenerate_subsystem_files(current_data_file, committed_mask)
            if MPI_ENABLED:
                comm.Barrier()
            save_active_partition_snapshot(committed_mask)
            if MPI_ENABLED:
                comm.Barrier()
            verify_additive_partition_files(committed_mask, reason="segment start")
            persistent_energy_continuity["last_mask_indices"] = tuple(
                np.where(committed_mask)[0].tolist()
            )
            persistent_energy_continuity["full_natoms"] = int(len(global_atoms_full))

            log("Initializing LAMMPS MM calculator")
            global_mm_calc = LAMMPSCalculator(
                full_data_file=current_data_file,
                full_ff_file=LAMMPS_FORCE_FIELD,
                hybrid_data_file=HYBRID_DATA_FILE,
                hybrid_ff_file=HYBRID_FORCE_FIELD_FILE,
                mm_region_data_file=MM_REGION_DATA_FILE,
                mm_region_ff_file=MM_REGION_FORCE_FIELD_FILE,
            )

            if global_ml_calc is None:
                log("Initializing MACE ML calculator")
                global_ml_calc = MACECalculatorWrapper(MACE_MODEL_PATH)
            else:
                log("Re-using existing MACE calculator")

            # Reference molecules are exactly those in the committed hybrid
            # subsystem for this segment.  Candidate AP masks do not redefine them.
            mol_ids_all = np.asarray(
                global_atoms_full.arrays.get(
                    "original_mol",
                    global_atoms_full.arrays.get(
                        "mol", np.zeros(len(global_atoms_full), dtype=int)
                    ),
                )
            )
            committed_idx = np.asarray(persistent_energy_continuity["last_mask_indices"], dtype=int)
            global_reference_mol_ids_set = set(
                int(x) for x in np.unique(mol_ids_all[committed_idx])
            )
            log("\n" + "=" * 60)
            log("[Reference] Updating committed ML+Buffer reference molecule IDs")
            log("=" * 60)
            log(
                f"[Reference] Tracking {len(global_reference_mol_ids_set)} molecule IDs. "
                f"ML trigger: z <= {sliding_state['current_ml_right']:.4f} A; "
                f"buffer outer: z <= {sliding_state['current_buf_right']:.4f} A."
            )

            from ase import units
            from ase.constraints import FixAtoms
            from ase.md.velocitydistribution import MaxwellBoltzmannDistribution

            md_atoms = global_atoms_full.copy()

            # Use official ASE FixAtoms constraint
            fix_constraint = FixAtoms(mask=global_fix_mask)
            md_atoms.set_constraint(fix_constraint)
            log(
                f"  [Constraint] Added official FixAtoms constraint for {np.sum(global_fix_mask)} atoms"
            )

            if simulation_start_step == 0:
                log("Initializing velocities for first run")
                # Initialize velocities with force_temp=True for exact target temperature
                initial_md_temperature = (
                    float(getattr(config, "EQUILIBRATION_TEMPERATURE", TEMPERATURE))
                    if bool(getattr(config, "ENABLE_EQUILIBRATION_STAGE", False))
                    else float(getattr(config, "PRODUCTION_TEMPERATURE", TEMPERATURE))
                )
                MaxwellBoltzmannDistribution(
                    md_atoms, temperature_K=initial_md_temperature, force_temp=True
                )
                zero_fixed_velocities(md_atoms, global_fix_mask)
                log(
                    f"  [Velocity] Initialized velocities; fixed-atom velocities zeroed, target free-atom temperature: {initial_md_temperature} K"
                )
            else:
                log("[AUTO-RESTART] Reusing velocities loaded from data file")
                if rank == 0:
                    temp_check = calculate_temperature_free_atoms(md_atoms, global_fix_mask)
                    log(f"[Temperature Check] Temperature before restarted run: {temp_check:.2f} K")
                restart_target_temperature = (
                    float(getattr(config, "EQUILIBRATION_TEMPERATURE", TEMPERATURE))
                    if int(stage_progress.get("equilibration", 0))
                    < int(getattr(config, "EQUILIBRATION_STEPS", 0))
                    else float(getattr(config, "PRODUCTION_TEMPERATURE", TEMPERATURE))
                )
                if bool(getattr(config, "RESTART_TEMPERATURE_NORMALIZATION", False)):
                    threshold = float(getattr(config, "RESTART_MAX_TEMPERATURE_DEVIATION", 50.0))
                    if abs(temp_check - restart_target_temperature) > threshold:
                        log(
                            f"[Restart Temperature] Normalizing velocities to {restart_target_temperature} K"
                        )
                        MaxwellBoltzmannDistribution(
                            md_atoms,
                            temperature_K=restart_target_temperature,
                            force_temp=True,
                        )
                        zero_fixed_velocities(md_atoms, global_fix_mask)
                else:
                    log(
                        "[AUTO-RESTART] 100% inheriting previous velocities; no temperature normalization"
                    )

            additive_calc = AdditiveMLMMCalculator(
                global_mm_calc,
                global_ml_calc,
                fix_mask=global_fix_mask,
                current_data_file=current_data_file,
                persistent_state=persistent_energy_continuity,
            )
            md_atoms.calc = additive_calc
            additive_calc.z_ml_boundary = sliding_state["current_ml_right"]
            additive_calc.z_buffer_boundary = sliding_state["current_buf_right"]

            if simulation_start_step == 0 and not minimization_done:
                run_optional_minimization(md_atoms, global_fix_mask, current_data_file)
                minimization_done = True
                # Reinitialize velocities after minimization so the stabilization stage
                # starts from the requested temperature rather than optimizer velocities.
                if bool(getattr(config, "REINITIALIZE_VELOCITIES_AFTER_MINIMIZATION", True)):
                    target_temp_after_min = float(
                        getattr(config, "EQUILIBRATION_TEMPERATURE", TEMPERATURE)
                    )
                    MaxwellBoltzmannDistribution(
                        md_atoms, temperature_K=target_temp_after_min, force_temp=True
                    )
                    zero_fixed_velocities(md_atoms, global_fix_mask)
                    log(
                        f"  [Velocity] Reinitialized after minimization to {target_temp_after_min} K"
                    )

            stage_plan = build_md_stage_plan()
            if not stage_plan:
                log("[Stage] No enabled MD stages; only initialization/minimization was performed.")
                break

            restart_triggered = [False]
            restart_reason = ["none"]
            charge_smoothing_state = {
                "active": False,
                "step": 0,
                "nsteps": int(getattr(config, "CHARGE_SMOOTHING_STEPS", 1)),
                "q_old": None,
                "q_new": None,
            }

            def run_step():
                nonlocal just_restarted
                step = dyn.nsteps + simulation_start_step

                # Apply one charge-smoothing increment before force evaluation.
                if charge_smoothing_state["active"]:
                    charge_smoothing_state["step"] += 1
                    s = charge_smoothing_state["step"]
                    n = max(int(charge_smoothing_state["nsteps"]), 1)
                    q_old = charge_smoothing_state["q_old"]
                    q_new = charge_smoothing_state["q_new"]
                    alpha = min(1.0, s / n)
                    q_cur = q_old + alpha * (q_new - q_old)
                    md_atoms.arrays["mm_charges"] = q_cur.copy()
                    md_atoms.set_initial_charges(q_cur.copy())
                    if s >= n:
                        charge_smoothing_state["active"] = False
                        save_dynamic_charge_snapshot(md_atoms)
                        log(
                            f"  [Charge smoothing] completed at step {step}; dynamic snapshot synchronized"
                        )

                remaining_stage_steps = int(active_stage.get("global_end", step) - step)
                smoothing_steps_required = max(int(getattr(config, "CHARGE_SMOOTHING_STEPS", 1)), 1)
                charge_update_due = (
                    active_stage.get("packman_update_enabled", True)
                    and not charge_smoothing_state["active"]
                    and rank == 0
                    and step > 0
                    and step % PACKMAN_UPDATE_FREQ == 0
                )
                if (
                    charge_update_due
                    and bool(getattr(config, "CHARGE_SMOOTHING_ENABLED", True))
                    and smoothing_steps_required > remaining_stage_steps
                ):
                    log(
                        f"  [Packman] Step {step}: charge update postponed because only "
                        f"{remaining_stage_steps} stage steps remain, but smoothing needs "
                        f"{smoothing_steps_required} steps. It will resume in the next stage."
                    )
                    charge_update_due = False

                if charge_update_due:
                    mode = str(getattr(config, "PACKMAN_PREDICT_REGION", "selective")).lower()
                    prediction_indices = None
                    if mode in ("subsystem", "hybrid", "ap", "ml_buffer"):
                        # Predict only the active additive AP hybrid region.  All atoms outside
                        # this index set keep their existing/fixed charges.  This mirrors the
                        # subtractive script's subsystem prediction mode.
                        if getattr(additive_calc, "main_indices_hybrid_active", None) is None:
                            additive_calc._update_partition_if_needed(md_atoms)
                        prediction_indices = np.asarray(
                            additive_calc.main_indices_hybrid_active, dtype=int
                        ).copy()
                    elif mode in (
                        "full",
                        "all",
                        "full_system",
                        "selective",
                        "selective_full",
                        "surface_selective",
                    ):
                        prediction_indices = None
                    else:
                        log(
                            f"  [Packman] Unknown PACKMAN_PREDICT_REGION={mode!r}; using selective mode."
                        )

                    log(
                        f"  [Packman] Updating dynamic charges at step {step} (mode={mode}, predicted atoms={len(prediction_indices) if prediction_indices is not None else 'auto'})..."
                    )
                    try:
                        smoothing_enabled = bool(
                            getattr(
                                config,
                                "CHARGE_SMOOTHING_ENABLED",
                                getattr(config, "ENABLE_CHARGE_SMOOTHING", False),
                            )
                        )
                        smoothing_steps = int(getattr(config, "CHARGE_SMOOTHING_STEPS", 1))
                        # Explicit subsystem prediction computes its target from
                        # fixed_mm_charges inside update_packman_charges. Full/selective
                        # modes conserve the immutable full-system reference total.
                        if prediction_indices is not None and bool(
                            getattr(
                                config,
                                "PACKMAN_SUBSYSTEM_CHARGE_MATCH_FIXED_TOTAL",
                                True,
                            )
                        ):
                            target_total_charge = None
                        else:
                            target_total_charge = float(np.sum(md_atoms.arrays["fixed_mm_charges"]))
                        if smoothing_enabled and smoothing_steps > 1:
                            q_old = md_atoms.arrays.get(
                                "mm_charges", md_atoms.get_initial_charges()
                            ).copy()
                            q_new = update_packman_charges(
                                md_atoms,
                                update_mm_charges=False,
                                save_to_file=True,
                                step=step,
                                prediction_indices=prediction_indices,
                                target_total_charge=target_total_charge,
                            )
                            # The prediction function updated initial_charges for diagnostic output; restore
                            # the old instantaneous charges and let the smoothing state apply q_old -> q_new.
                            md_atoms.arrays["mm_charges"] = q_old.copy()
                            md_atoms.set_initial_charges(q_old.copy())
                            charge_smoothing_state.update(
                                {
                                    "active": True,
                                    "step": 0,
                                    "nsteps": smoothing_steps,
                                    "q_old": q_old,
                                    "q_new": q_new.copy(),
                                }
                            )
                            log(
                                f"  [Charge smoothing] started: {smoothing_steps} steps, total |dq|={np.sum(np.abs(q_new - q_old)):.6f} e"
                            )
                        else:
                            update_packman_charges(
                                md_atoms,
                                update_mm_charges=True,
                                save_to_file=True,
                                step=step,
                                prediction_indices=prediction_indices,
                                target_total_charge=target_total_charge,
                            )
                            save_dynamic_charge_snapshot(md_atoms)
                    except RuntimeError as charge_error:
                        if (
                            "PACMAN charge update rejected" in str(charge_error)
                            and getattr(config, "CHARGE_UPDATE_REJECT_ACTION", "skip") == "skip"
                        ):
                            log(
                                f"  [Packman] Charge update rejected at step {step}; keeping previous charges. {charge_error}"
                            )
                        else:
                            raise

                e_total = md_atoms.get_potential_energy()
                temp = calculate_temperature_free_atoms(md_atoms, global_fix_mask)
                forces = md_atoms.get_forces()
                e_comps = md_atoms.calc.e_components
                write_li_drift_diagnostics(step, md_atoms, forces, md_atoms.calc)

                max_force = 0.0
                if len(forces[~global_fix_mask]) > 0:
                    max_force = float(np.max(np.abs(forces[~global_fix_mask])))

                if rank == 0:
                    log(
                        f"[{active_stage.get('name', 'md')}] Step {step:6d} | "
                        f"E_shift: {e_comps.get('E_total_shifted', e_comps['E_total']):10.2f} eV | "
                        f"E_raw: {e_comps.get('E_total_raw', e_comps['E_total']):10.2f} eV | "
                        f"E_cross: {e_comps['E_cross']:9.2f} eV | "
                        f"T: {temp:7.2f} K | "
                        f"MaxF: {max_force:8.3f} eV/A"
                    )

                    # Fixed: Use LOG_FILE and LOG_FREQ directly from config
                    if active_stage.get("output_enabled", True) and (
                        step == 0 or step % LOG_FREQ == 0
                    ):
                        write_energy_log(
                            step,
                            e_comps,
                            log_file=LOG_FILE,
                            temperature=temp,
                            mode="w" if step == 0 else "a",
                        )

                    if active_stage.get("output_enabled", True) and step % TRAJ_FREQ == 0:
                        atoms_out = md_atoms.copy()
                        atoms_out.calc = None
                        atoms_out.wrap()
                        write_lammps_trajectory(atoms_out, step, TRAJ_FILE)
                    if active_stage.get("output_enabled", True):
                        save_structure_snapshot(md_atoms, current_data_file, step)

                if just_restarted:
                    if rank == 0:
                        log(
                            "  [Cooldown] Skipping boundary check on the first step after a restart."
                        )
                    just_restarted = False
                else:
                    if not active_stage.get("restart_check_enabled", True):
                        return
                    if charge_smoothing_state["active"]:
                        if rank == 0 and step % RESTART_CHECK_INTERVAL == 0:
                            log(
                                "  [Info] Charge smoothing active; AP/sliding restart checks postponed."
                            )
                        return
                    # Optional fixed-step sliding boundary.  Default OFF.  A sliding update
                    # only causes a controlled restart after accumulated pending distance
                    # reaches SLIDING_RESTART_ACCUMULATED_DISTANCE.
                    if rank == 0 and step > 0:
                        new_state, slid = execute_fixed_step_sliding(sliding_state, step)
                        if slid:
                            pending = new_state["total_slide_distance"] - sliding_state.get(
                                "committed_slide_distance", 0.0
                            )
                            threshold = max(
                                float(
                                    getattr(
                                        config,
                                        "SLIDING_RESTART_ACCUMULATED_DISTANCE",
                                        0.05,
                                    )
                                ),
                                float(getattr(config, "SLIDING_SINGLE_STEP_DISTANCE", 0.01)),
                            )
                            sliding_state.update(new_state)
                            if pending + 1e-12 >= threshold:
                                log(
                                    f"  [Decision] Sliding boundary accumulated {pending:.4f} Å; controlled partition restart required."
                                )
                                restart_triggered[0] = True
                                restart_reason[0] = "sliding_boundary"
                    if (
                        (not restart_triggered[0])
                        and rank == 0
                        and step > 0
                        and step % RESTART_CHECK_INTERVAL == 0
                    ):
                        trigger_z = (
                            sliding_state["current_ml_right"]
                            - float(getattr(config, "RESTART_TRIGGER_MARGIN", 0.0))
                            if bool(getattr(config, "DYNAMIC_RESTART_TRIGGER_ENABLED", True))
                            else RESTART_TRIGGER_Z
                        )
                        need_restart = check_boundary_simple(
                            md_atoms,
                            global_reference_mol_ids_set,
                            z_trigger=trigger_z,
                        )
                        if need_restart:
                            log(
                                "  [Decision] MM-region molecule entered ML core; controlled partition restart required!"
                            )
                            restart_triggered[0] = True
                            restart_reason[0] = "adaptive_partition"
                    if restart_triggered[0]:
                        atoms_out = md_atoms.copy()
                        atoms_out.calc = None
                        atoms_out.wrap()
                        write_lammps_trajectory(atoms_out, step, TRAJ_FILE)
                        backup_current_files(step, current_data_file)
                        write_current_state_to_lammps_data(
                            md_atoms, current_data_file, FULL_STATE_DATA_FILE
                        )
                        # The complete restart set is saved after subsystem files are
                        # regenerated below, so that full.data, ml_subsystem.*,
                        # and mm_subsystem.* correspond to the same AP mask.
                        dyn.max_steps = dyn.nsteps

            active_stage = {}

            if simulation_start_step == 0:
                log("Initial energy check...")
                md_atoms.get_potential_energy()

            # Run enabled MD stages in order.  If a controlled AP restart is
            # triggered inside a stage, save progress and rebuild calculators
            # before resuming the same stage.
            for stage in stage_plan:
                stage_name = stage["name"]
                total_stage_steps = int(stage["steps"])
                done_stage_steps = int(stage_progress.get(stage_name, 0))
                remaining_steps = total_stage_steps - done_stage_steps
                if remaining_steps <= 0:
                    log(f"[Stage:{stage_name}] already completed; skipping.")
                    continue
                active_stage.clear()
                active_stage.update(stage)
                active_stage["steps"] = remaining_steps

                active_stage["global_start"] = int(simulation_start_step)
                active_stage["global_end"] = int(simulation_start_step + remaining_steps)
                dyn = create_stage_dynamics(md_atoms, active_stage, units)
                dyn.attach(run_step, interval=1)

                def record_md_performance():
                    global_step_now = int(simulation_start_step + dyn.nsteps)
                    stage_step_now = int(done_stage_steps + dyn.nsteps)
                    remaining_after_step = max(
                        0,
                        total_requested_md_steps - performance_monitor.total_steps - 1,
                    )
                    performance_monitor.observe_step(
                        stage_name=stage_name,
                        global_step=global_step_now,
                        stage_step=stage_step_now,
                        timestep_fs=float(active_stage["timestep"]),
                        remaining_total_steps=remaining_after_step,
                    )

                # Attach after run_step so the measured interval includes the full
                # AP-ML/MM callback, PACMAN update, diagnostics, and file output.
                dyn.attach(record_md_performance, interval=1)

                log(
                    f"[Stage:{stage_name}] starting {remaining_steps} remaining steps "
                    f"(completed {done_stage_steps}/{total_stage_steps}, global step {simulation_start_step})"
                )
                performance_monitor.start_segment()
                try:
                    dyn.run(remaining_steps)
                finally:
                    # Excludes calculator/subsystem rebuild time between MD segments.
                    performance_monitor.pause_segment()
                if charge_smoothing_state["active"]:
                    raise RuntimeError(
                        f"PACMAN charge smoothing attempted to cross the {stage_name} stage boundary. "
                        "The update should have been postponed; refusing to continue with a partial charge state."
                    )
                stage_progress[stage_name] = done_stage_steps + dyn.nsteps
                simulation_start_step += dyn.nsteps

                if restart_triggered[0]:
                    break

            if restart_triggered[0]:
                if rank == 0:
                    log("\n" + "=" * 60)
                    log("RESTARTING WITH UPDATED ADDITIVE PARTITION")
                    log("=" * 60 + "\n")
                restart_step = simulation_start_step
                # Commit sliding boundary and regenerate additive subsystem files from the saved state.
                sliding_state["committed_slide_distance"] = sliding_state.get(
                    "total_slide_distance", 0.0
                )
                restart_atom_weights, restart_hybrid_mask, _ = build_partition_state(
                    md_atoms,
                    sliding_state["current_ml_right"],
                    sliding_state["current_buf_right"],
                )
                regenerate_subsystem_files(FULL_STATE_DATA_FILE, restart_hybrid_mask)
                if MPI_ENABLED:
                    comm.Barrier()
                save_active_partition_snapshot(restart_hybrid_mask)
                if MPI_ENABLED:
                    comm.Barrier()
                verify_additive_partition_files(
                    restart_hybrid_mask, reason="after controlled rebuild"
                )
                persistent_energy_continuity["last_mask_indices"] = tuple(
                    np.where(restart_hybrid_mask)[0].tolist()
                )
                persistent_energy_continuity["full_natoms"] = int(len(md_atoms))
                persistent_energy_continuity["ml_energy_offset"] = None
                persistent_energy_continuity["ml_energy_offset_natoms"] = None
                persistent_energy_continuity["force_alignment_pending"] = True
                persistent_energy_continuity["segment_id"] = (
                    int(persistent_energy_continuity.get("segment_id", 0)) + 1
                )
                persistent_energy_continuity["restart_reason"] = restart_reason[0]
                save_restart_file_set(md_atoms, FULL_STATE_DATA_FILE, restart_step)
                current_data_file = FULL_STATE_DATA_FILE
                global_mm_calc = None
                just_restarted = True
                if MPI_ENABLED:
                    comm.Barrier()
                continue
            break

        performance_monitor.close()
        if rank == 0:
            log("=" * 60)
            log("SIMULATION COMPLETED SUCCESSFULLY")
            log("=" * 60)

    except Exception as exc:
        try:
            if "performance_monitor" in locals():
                performance_monitor.close()
        except Exception:
            pass
        print("\n" + "!" * 60, file=sys.stderr)
        print("FATAL ERROR", file=sys.stderr)
        print(f"ERROR TYPE: {type(exc).__name__}", file=sys.stderr)
        print(f"ERROR MESSAGE: {exc}", file=sys.stderr)
        print("!" * 60 + "\n", file=sys.stderr)

        # EMERGENCY SAVE PROCEDURE
        if rank == 0:
            try:
                log("\n" + "!" * 60)
                log("[EMERGENCY] Attempting to save current system state...")
                log("!" * 60)

                atoms_to_save = None
                if md_atoms is not None:
                    atoms_to_save = md_atoms
                    log("  [EMERGENCY] Using active MD atoms object.")
                elif global_atoms_full is not None:
                    atoms_to_save = global_atoms_full
                    log("  [EMERGENCY] Using last loaded full system.")

                if atoms_to_save is not None:
                    emergency_file = "EMERGENCY_SAVE_state.lmp"
                    write_current_state_to_lammps_data(
                        atoms_to_save, current_data_file, emergency_file
                    )

                    backup_suffix = "bak_emergency"
                    files_to_backup = [
                        current_data_file,
                        FULL_STATE_DATA_FILE,
                        DYNAMIC_CHARGE_SNAPSHOT_FILE,
                        FIXED_CHARGE_REFERENCE_FILE,
                        ACTIVE_PARTITION_SNAPSHOT_FILE,
                    ]
                    for f in files_to_backup:
                        if os.path.exists(f):
                            shutil.copy(f, f"{f}.{backup_suffix}")
                            log(f"  [Backup] Created {f}.{backup_suffix}")

                    log("  [EMERGENCY] State saved successfully.")
                    log("!" * 60 + "\n")
                else:
                    log("  [EMERGENCY] No atoms object available to save.")

            except Exception as save_exc:
                print(f"  [WARNING] Emergency save failed: {save_exc}", file=sys.stderr)
                import traceback

                traceback.print_exc()

        import traceback

        traceback.print_exc()
        if MPI_ENABLED:
            comm.Abort(1)
        sys.exit(1)


if __name__ == "__main__":
    main()
