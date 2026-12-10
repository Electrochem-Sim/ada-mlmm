"""Optional, read-only capture of force components for independent validation."""

from pathlib import Path
import json
import shutil

import numpy as np


def capture_state(
    full,
    sub,
    indices,
    weights,
    cutoff,
    fixed_mask,
    f_mm_full,
    f_ml_sub,
    f_mm_sub,
    f_total,
    field,
):
    """Copy one evaluated state without changing calculator or atom arrays."""
    indices = np.asarray(indices, dtype=int)
    weights = np.asarray(weights, dtype=float)
    internal = np.asarray(f_mm_full, dtype=float).copy()
    internal[indices] += weights[:, None] * (f_ml_sub - f_mm_sub)
    labels = np.zeros(len(indices), dtype=int)
    labels[weights >= 1.0 - cutoff] = 1
    labels[(weights > cutoff) & (weights < 1.0 - cutoff)] = 2
    arrays = {
        "full_symbols": np.asarray(full.get_chemical_symbols(), dtype=str),
        "full_positions": full.get_positions().copy(),
        "full_cell": np.asarray(full.cell).copy(),
        "full_boxlo": np.asarray(
            full.info.get("lammps_boxlo", [0.0, 0.0, 0.0]), dtype=float
        ).copy(),
        "full_pbc": full.pbc.copy(),
        "full_charges": np.asarray(full.arrays["mm_charges"]).copy(),
        "full_mol": np.asarray(full.arrays["mol"]).copy(),
        "full_types": np.asarray(full.arrays["type"]).copy(),
        "full_velocities": (
            full.get_velocities().copy()
            if full.get_velocities() is not None
            else np.zeros((len(full), 3))
        ),
        "full_fixed_mask": np.asarray(fixed_mask, dtype=bool).copy(),
        "sub_symbols": np.asarray(sub.get_chemical_symbols(), dtype=str),
        "sub_positions": sub.get_positions().copy(),
        "sub_cell": np.asarray(sub.cell).copy(),
        "sub_pbc": sub.pbc.copy(),
        "sub_charges": np.asarray(sub.arrays["mm_charges"]).copy(),
        "sub_indices": indices.copy(),
        "sub_weights": weights.copy(),
        "sub_region_labels": labels,
        "F_AP_total_full": np.asarray(f_total).copy(),
        "F_AP_internal_full": internal,
        "F_field_full": np.asarray(field).copy(),
        "F_MM_full_internal": np.asarray(f_mm_full).copy(),
        "F_ML_sub_internal": np.asarray(f_ml_sub).copy(),
        "F_MM_sub_internal": np.asarray(f_mm_sub).copy(),
    }
    return {"arrays": arrays, "full": full.copy(), "sub": sub.copy()}


def save_snapshot(state, step, config, write_state, current_velocities=None):
    """Write atom arrays and matching topology/field files for one MD step."""
    if not getattr(config, "SAVE_FORCE_VALIDATION_SNAPSHOTS", False):
        return
    frequency = int(getattr(config, "VALIDATION_SNAPSHOT_FREQ", 100))
    if frequency <= 0:
        raise ValueError("VALIDATION_SNAPSHOT_FREQ must be positive")
    if state is None or int(step) % frequency:
        return
    folder = Path(getattr(config, "VALIDATION_OUTPUT_DIR", "validation_snapshots"))
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"snapshot_{int(step):010d}"
    target = folder / (stem + ".npz")
    if target.exists():
        return  # Stage/restart callbacks can revisit the same global step.
    # Force evaluations can occur between the two velocity half steps.
    # Refresh only diagnostic copies with completed-step velocities.
    if current_velocities is not None:
        velocities = np.asarray(current_velocities, dtype=float)
        state = dict(state)
        state["arrays"] = dict(state["arrays"])
        state["arrays"]["full_velocities"] = velocities.copy()
        state["full"] = state["full"].copy()
        state["full"].set_velocities(velocities)
        state["sub"] = state["sub"].copy()
        state["sub"].set_velocities(velocities[state["arrays"]["sub_indices"]])
    sub_data = getattr(config, "SUBSYSTEM_DATA_FILE", "ml_subsystem.data")
    sub_ff = getattr(config, "SUBSYSTEM_FORCE_FIELD_FILE", "ml_subsystem.ff")
    write_state(state["full"], config.LAMMPS_DATA_FILE, str(folder / (stem + "_full.data")))
    write_state(state["sub"], sub_data, str(folder / (stem + "_sub.data")))
    shutil.copyfile(sub_ff, folder / (stem + "_sub.ff"))
    metadata = {
        "step": int(step),
        "charge_label": getattr(config, "CHARGE_VALIDATION_MODE", "predicted_subsystem"),
        "full_data": stem + "_full.data",
        "sub_data": stem + "_sub.data",
        "sub_ff": stem + "_sub.ff",
        "z_ml": float(config.Z_ML_BOUNDARY),
        "z_buffer": float(config.Z_BUFFER_BOUNDARY),
        "force_convention": "raw internal components; propagated total excludes fixed atoms",
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    np.savez_compressed(target, step=int(step), **state["arrays"])
    keep = int(getattr(config, "VALIDATION_SNAPSHOT_KEEP_LAST", 0))
    if keep > 0:
        for old in sorted(folder.glob("snapshot_*.npz"))[:-keep]:
            for suffix in (".npz", ".json", "_full.data", "_sub.data", "_sub.ff"):
                path = folder / (old.stem + suffix)
                if path.exists():
                    path.unlink()
