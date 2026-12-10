# -*- coding: utf-8 -*-
"Read topology, select complete molecules, compute adaptive weights and update charges."

import numpy as np
import sys
import os
import importlib.util
import logging
import torch
from ase import Atoms
from config import *
import config
import gc
import atexit
import multiprocessing as mp
import queue
import traceback

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Element mapping is controlled by config.FORCE_LAMMPS_TYPE_TO_ELEMENT.
# Global variable to store corrected symbols
_global_correct_symbols = None

# Count accepted PACMAN charge updates in the current Python process.
# This is used so CHARGE_HISTORY_SAVE_EVERY_N_UPDATES means every N
# accepted PACMAN updates, not every N MD steps.
_charge_history_update_counter = 0


# MPI Initialization (with dummy serial mode fallback)
class DummyMPIComm:
    """Dummy MPI communicator for serial mode"""

    def Barrier(self):
        pass

    def bcast(self, data, root=0):
        return data

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def Abort(self, errorcode=1):
        sys.exit(errorcode)


# Try to initialize real MPI, fall back to dummy if not available
try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    MPI_ENABLED_RUNTIME = MPI_ENABLED and (size > 1)
except ImportError:
    comm = DummyMPIComm()
    rank = 0
    size = 1
    MPI_ENABLED_RUNTIME = False

# PACMAN Charge Model Initialization
PMCHARGE_AVAILABLE = False
pmcharge = None
chkpt = None
device_pm = None


def _load_pmcharge_module(pacman_root):
    """Load the configured ASE adapter before any unrelated installed PACMAN."""
    import inspect

    root = os.path.abspath(os.path.expanduser(str(pacman_root)))
    path = os.path.join(root, "PACMANCharge", "pmcharge.py")
    if not os.path.isfile(path):
        raise ImportError(f"PACMAN ASE adapter not found: {path}; set PACMAN_ROOT to the bundled PACMAN-charge-public-release directory.")
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    spec = importlib.util.spec_from_file_location("_ada_mlmm_pmcharge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        inspect.signature(module.predict).bind(atoms=None, charge_type="DDEC6", chkpt=None)
    except (AttributeError, TypeError, ValueError) as exc:
        raise RuntimeError("PACMAN interface must support predict(atoms=..., charge_type=..., chkpt=...); use the bundled ASE adapter.") from exc
    if callable(getattr(module, "configure", None)):
        module.configure(
            root=root,
            model_path=getattr(config, "PMCHARGE_MODEL_PATH", None),
            normalizer_path=getattr(config, "PMCHARGE_NORMALIZER_PATH", None),
            atom_init=getattr(config, "PMCHARGE_ATOM_INIT", None),
            force_cpu=bool(getattr(config, "PACKMAN_FORCE_CPU", True)),
        )
    return module


def _initialize_pmcharge():
    global pmcharge, chkpt, device_pm, PMCHARGE_AVAILABLE
    if rank != 0:
        return

    print("\n" + "=" * 60)
    print("Initializing PMCharge Library")
    print("=" * 60)

    pacman_root = getattr(config, "PACMAN_ROOT", "")
    if pacman_root and pacman_root not in sys.path:
        sys.path.append(pacman_root)
    pmcharge = _load_pmcharge_module(pacman_root)
    PMCHARGE_AVAILABLE = True
    if not PMCHARGE_AVAILABLE:
        return
    if not os.path.exists(PMCHARGE_ATOM_INIT):
        logger.error(f"Error: File not found: {PMCHARGE_ATOM_INIT}")
        PMCHARGE_AVAILABLE = False
        return
    else:
        logger.info(f"Found atom_init.json at: {PMCHARGE_ATOM_INIT}")
    logger.info(f"Loading PMCharge model from: {PMCHARGE_MODEL_PATH}")
    device_pm = torch.device("cpu")
    logger.info(f"Using device for PMCharge: {device_pm} (CPU-only)")

    try:
        chkpt = torch.load(PMCHARGE_MODEL_PATH, map_location=device_pm)
        print("PMCharge model loaded successfully.")
    except Exception as e:
        logger.error(f"Failed to load PMCharge model: {e}")
        PMCHARGE_AVAILABLE = False


if rank == 0:
    _packman_mode_at_import = str(getattr(config, "PACKMAN_PREDICT_MODE", "direct")).lower()
    if _packman_mode_at_import in ("worker", "persistent_worker", "subprocess"):
        PMCHARGE_AVAILABLE = True
        logger.info(
            "PMCharge CPU worker/subprocess mode enabled: main MD process will not load PACMAN at import."
        )
    else:
        _initialize_pmcharge()


# Core Utility Functions
def read_lammps_system(data_file: str) -> Atoms:
    """Read a LAMMPS data file and preserve per-atom metadata."""
    if rank == 0:
        print(f"Reading LAMMPS data file: {data_file}")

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
    ) = _read_lammps_data_full(data_file)

    symbols = []
    positions = []
    velocities = []
    mol_ids = []
    charges = []
    atom_types = []

    for atom_dict in atoms_dict:
        atom_type = int(atom_dict["type"])
        atom_types.append(atom_type)
        if atom_type in FORCE_LAMMPS_TYPE_TO_ELEMENT:
            symbol = FORCE_LAMMPS_TYPE_TO_ELEMENT[atom_type]
        else:
            mass = masses[atom_type]
            symbol = _mass_to_element(mass)
        symbols.append(symbol)
        positions.append([atom_dict["x"], atom_dict["y"], atom_dict["z"]])

        if "vx" in atom_dict and "vy" in atom_dict and "vz" in atom_dict:
            velocities.append([atom_dict["vx"], atom_dict["vy"], atom_dict["vz"]])
        if "mol" in atom_dict:
            mol_ids.append(atom_dict["mol"])
        if "charge" in atom_dict:
            charges.append(atom_dict["charge"])

    cell_matrix = [
        [box_bounds["xhi"] - box_bounds["xlo"], 0.0, 0.0],
        [0.0, box_bounds["yhi"] - box_bounds["ylo"], 0.0],
        [0.0, 0.0, box_bounds["zhi"] - box_bounds["zlo"]],
    ]

    atoms = Atoms(symbols=symbols, positions=positions, cell=cell_matrix, pbc=True)
    atoms.arrays["atom_types"] = np.array(atom_types, dtype=int)

    if mol_ids:
        atoms.arrays["original_mol"] = np.array(mol_ids, dtype=int)
        if rank == 0:
            print("  Info: Successfully loaded original molecule IDs.")

    if velocities:
        atoms.set_velocities(np.array(velocities))
        if rank == 0:
            print("  Info: Successfully loaded velocities.")

    if charges:
        charges_np = np.array(charges, dtype=float)
        atoms.set_initial_charges(charges_np)
        atoms.arrays["mm_charges"] = charges_np.copy()
        atoms.arrays["fixed_mm_charges"] = charges_np.copy()
        if rank == 0:
            print("  Info: DUAL CHARGE SYSTEM INITIALIZED")
            print("        - initial_charges set (dynamic / external-field)")
            print("        - mm_charges set (current dynamic MM charges)")
            print(
                "        - fixed_mm_charges set (immutable reference; main.py restores it on restart)"
            )
            print(f"        - Mean initial charge: {np.mean(charges_np):.6f}")
    else:
        atoms.set_initial_charges(np.zeros(len(atoms), dtype=float))
        atoms.arrays["mm_charges"] = np.zeros(len(atoms), dtype=float)
        atoms.arrays["fixed_mm_charges"] = np.zeros(len(atoms), dtype=float)

    atoms.info["lammps_boxlo"] = np.array(
        [box_bounds["xlo"], box_bounds["ylo"], box_bounds["zlo"]], dtype=float
    )
    atoms.info["lammps_boxhi"] = np.array(
        [box_bounds["xhi"], box_bounds["yhi"], box_bounds["zhi"]], dtype=float
    )
    atoms.pbc = True

    global _global_correct_symbols
    _global_correct_symbols = symbols

    return atoms


def check_atomic_overlap(atoms: Atoms, min_dist_threshold: float = 0.5) -> tuple[bool, float]:
    if rank != 0:
        return False, 100.0

    positions = atoms.get_positions()
    num_atoms = len(positions)

    diff = positions[:, np.newaxis, :] - positions[np.newaxis, :, :]
    dist_matrix = np.linalg.norm(diff, axis=-1)
    upper_tri_mask = np.triu(np.ones_like(dist_matrix, dtype=bool), k=1)
    valid_distances = dist_matrix[upper_tri_mask]

    min_dist = np.min(valid_distances)
    overlap_detected = min_dist < min_dist_threshold

    return overlap_detected, min_dist


def update_packman_charges_legacy(atoms: Atoms) -> None:
    """Legacy initial-charge-only updater retained for reference; not used by MD."""
    if rank != 0:
        return
    if not PMCHARGE_AVAILABLE or pmcharge is None or chkpt is None:
        logger.warning("PMCharge not initialized. Skipping charge update.")
        return

    print("\n" + "=" * 60)
    print("UPDATING ML-PREDICTED CHARGES (FOR E-FIELD ONLY)")
    print("=" * 60)

    try:
        print(f"Input structure: {len(atoms)} atoms")
        print(f"  Elements: {set(atoms.get_chemical_symbols())}")

        new_charges = pmcharge.predict(atoms=atoms, charge_type="DDEC6", chkpt=chkpt)

        print(f"\nCharge prediction successful!")
        print(f"  Total charge: {np.sum(new_charges):.6f}")
        print(f"  Min charge: {np.min(new_charges):.6f}")
        print(f"  Max charge: {np.max(new_charges):.6f}")
        print(f"  Mean charge: {np.mean(new_charges):.6f}")
        print(f"  Std dev: {np.std(new_charges):.6f}")

        atoms.set_initial_charges(new_charges)

        print("  [SUCCESS] initial_charges updated")
        print("  [LOCKED] mm_charges remains untouched")
        print("=" * 60 + "\n")

    except Exception as e:
        logger.error(f"Failed to update charges: {e}")
        import traceback

        traceback.print_exc()


def calculate_electric_field_force_legacy(atoms: Atoms) -> np.ndarray:
    charges = atoms.get_initial_charges()
    e_field = np.array(E_FIELD)
    field_forces = charges[:, np.newaxis] * e_field[np.newaxis, :]
    return field_forces


def calculate_electric_field_energy_legacy(atoms: Atoms) -> float:
    charges = atoms.get_initial_charges()
    positions = atoms.get_positions()
    e_field = np.array(E_FIELD)

    dot_product = np.dot(positions, e_field)
    field_energy = -np.sum(charges * dot_product)

    return field_energy


def write_lammps_trajectory(atoms: Atoms, step: int, traj_file: str, mode: str = "a") -> None:
    if rank != 0:
        return
    from ase.io import write

    write(traj_file, atoms, format="extxyz", append=(mode == "a"))


def write_energy_log(
    step: int, energies: dict, log_file: str, temperature: float = None, mode: str = "a"
) -> None:
    """Write additive AP-ML/MM energy decomposition and restart-alignment state."""
    if rank != 0:
        return
    columns = [
        "Step",
        "Temperature",
        "E_total_raw",
        "E_total_shifted",
        "E_total_reference",
        "E_total_base",
        "E_MM_full",
        "E_MM_region",
        "E_MM_hybrid",
        "E_MM_crossdiff",
        "E_hybrid_internal",
        "E_cross",
        "E_ML_hybrid",
        "E_ML_hybrid_raw",
        "E_ML_MM_offset",
        "E_ML_R1",
        "E_MM_R1",
        "E_ML_R2",
        "E_MM_R2",
        "E_field",
        "E_continuity_shift",
        "alignment_applied",
        "alignment_delta",
        "subsystem_natoms",
        "force_closure_max_eV_A",
        "segment_id",
        "restart_reason",
    ]
    if mode == "w" or not os.path.exists(log_file):
        with open(log_file, "w", encoding="utf-8") as f:
            f.write("\t".join(columns) + "\n")
    values = [
        str(int(step)),
        f"{float(temperature if temperature is not None else 0.0):.2f}",
        f"{float(energies.get('E_total_raw', energies.get('E_total', 0.0))):.6f}",
        f"{float(energies.get('E_total_shifted', 0.0)):.6f}",
        f"{float(energies.get('E_total_reference', 0.0)):.6f}",
        f"{float(energies.get('E_total_base', energies.get('E_total_raw', 0.0))):.6f}",
        f"{float(energies.get('E_MM_full', 0.0)):.6f}",
        f"{float(energies.get('E_MM_region', 0.0)):.6f}",
        f"{float(energies.get('E_MM_hybrid', 0.0)):.6f}",
        f"{float(energies.get('E_MM_crossdiff', energies.get('E_cross', 0.0))):.6f}",
        f"{float(energies.get('E_hybrid_internal', 0.0)):.6f}",
        f"{float(energies.get('E_cross', 0.0)):.6f}",
        f"{float(energies.get('E_ML_hybrid', 0.0)):.6f}",
        f"{float(energies.get('E_ML_hybrid_raw', 0.0)):.6f}",
        f"{float(energies.get('E_ML_MM_offset', 0.0)):.6f}",
        f"{float(energies.get('E_ML_R1', 0.0)):.6f}",
        f"{float(energies.get('E_MM_R1', 0.0)):.6f}",
        f"{float(energies.get('E_ML_R2', 0.0)):.6f}",
        f"{float(energies.get('E_MM_R2', 0.0)):.6f}",
        f"{float(energies.get('E_field', 0.0)):.6f}",
        f"{float(energies.get('E_continuity_shift', 0.0)):.6f}",
        str(int(energies.get("alignment_applied", 0))),
        f"{float(energies.get('alignment_delta', 0.0)):.6f}",
        str(int(energies.get("subsystem_natoms", 0))),
        f"{float(energies.get('force_closure_max_eV_A', 0.0)):.6e}",
        str(int(energies.get("segment_id", 0))),
        str(energies.get("restart_reason", "none")),
    ]
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\t".join(values) + "\n")


# Mass to Element Mapping
def _mass_to_element(mass):
    mass_rounded = round(mass, 2)
    mass_table = {
        1.01: "H",
        1.008: "H",
        6.94: "Li",
        7.00: "Li",
        12.01: "C",
        12.00: "C",
        14.01: "N",
        14.00: "N",
        16.00: "O",
        15.99: "O",
        19.00: "F",
        18.99: "F",
        23.00: "Na",
        22.99: "Na",
        30.97: "P",
        31.00: "P",
        32.06: "S",
        32.00: "S",
        32.07: "S",
        35.45: "Cl",
        35.50: "Cl",
        39.10: "K",
        39.00: "K",
        79.90: "Br",
        80.00: "Br",
        126.90: "I",
        127.00: "I",
    }
    if mass_rounded in mass_table:
        return mass_table[mass_rounded]
    for m, symbol in mass_table.items():
        if abs(mass - m) < 0.1:
            return symbol
    print(f"Warning: Unknown mass {mass}, using 'X'")
    return "X"


# File I/O
def _read_lammps_data_full(filename):
    with open(filename, "r", encoding="latin-1") as f:
        lines = f.readlines()
    header = {}
    masses = {}
    atoms = []
    bonds = []
    angles = []
    dihedrals = []
    impropers = []
    state = "header"
    atom_style = None
    atom_cols = None
    box_bounds = {}
    i = 0
    velocity_dict = {}

    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("#"):
            i += 1
            continue
        if line.startswith("Masses"):
            state = "masses"
            i += 1
            continue
        elif line.startswith("Atoms"):
            state = "atoms"
            parts = line.split("#")
            if len(parts) > 1:
                atom_style = parts[1].strip().split()[0]
                if rank == 0:
                    print(f"  Detected LAMMPS atom style: {atom_style}")
            i += 1
            continue
        elif line.startswith("Bonds"):
            state = "bonds"
            i += 1
            continue
        elif line.startswith("Angles"):
            state = "angles"
            i += 1
            continue
        elif line.startswith("Dihedrals"):
            state = "dihedrals"
            i += 1
            continue
        elif line.startswith("Impropers"):
            state = "impropers"
            i += 1
            continue
        elif line.startswith("Velocities"):
            state = "velocities"
            i += 1
            continue
        if state == "header":
            low = line.lower()
            if "atoms" in low and not low.startswith("atom"):
                header["atoms"] = int(line.split()[0])
            elif "bonds" in low:
                header["bonds"] = int(line.split()[0])
            elif "angles" in low:
                header["angles"] = int(line.split()[0])
            elif "dihedrals" in low:
                header["dihedrals"] = int(line.split()[0])
            elif "impropers" in low:
                header["impropers"] = int(line.split()[0])
            elif "atom types" in low:
                header["atom_types"] = int(line.split()[0])
            elif "bond types" in low:
                header["bond_types"] = int(line.split()[0])
            elif "angle types" in low:
                header["angle_types"] = int(line.split()[0])
            elif "dihedral types" in low:
                header["dihedral_types"] = int(line.split()[0])
            elif "improper types" in low:
                header["improper_types"] = int(line.split()[0])
            elif "xlo xhi" in low:
                words = line.split()
                box_bounds["xlo"] = float(words[0])
                box_bounds["xhi"] = float(words[1])
            elif "ylo yhi" in low:
                words = line.split()
                box_bounds["ylo"] = float(words[0])
                box_bounds["yhi"] = float(words[1])
            elif "zlo zhi" in low:
                words = line.split()
                box_bounds["zlo"] = float(words[0])
                box_bounds["zhi"] = float(words[1])
            i += 1
            continue
        if state == "masses":
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 2:
                    t = int(parts[0])
                    m = float(parts[1])
                    masses[t] = m
            i += 1
        elif state == "atoms":
            if len(atoms) == 0:
                cols = line.split()
                atom_cols = len(cols)

            parts = line.split()
            if len(parts) < 5:
                i += 1
                continue

            atom = {"id": int(parts[0])}

            if atom_style == "full":
                if len(parts) >= 7:
                    atom["mol"] = int(parts[1])
                    atom["type"] = int(parts[2])
                    atom["charge"] = float(parts[3])
                    atom["x"] = float(parts[4])
                    atom["y"] = float(parts[5])
                    atom["z"] = float(parts[6])
                    if len(parts) >= 10:
                        atom["vx"] = float(parts[7])
                        atom["vy"] = float(parts[8])
                        atom["vz"] = float(parts[9])
            else:
                if atom_cols == 10:
                    atom["mol"] = int(parts[1])
                    atom["type"] = int(parts[2])
                    atom["charge"] = float(parts[3])
                    atom["x"] = float(parts[4])
                    atom["y"] = float(parts[5])
                    atom["z"] = float(parts[6])
                    atom["vx"] = float(parts[7])
                    atom["vy"] = float(parts[8])
                    atom["vz"] = float(parts[9])
                elif atom_cols == 7:
                    atom["mol"] = int(parts[1])
                    atom["type"] = int(parts[2])
                    atom["charge"] = float(parts[3])
                    atom["x"] = float(parts[4])
                    atom["y"] = float(parts[5])
                    atom["z"] = float(parts[6])

            if "type" in atom and "x" in atom:
                atoms.append(atom)
            i += 1
        elif state == "bonds":
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 4:
                    bonds.append(
                        {
                            "id": int(parts[0]),
                            "type": int(parts[1]),
                            "a1": int(parts[2]),
                            "a2": int(parts[3]),
                        }
                    )
            i += 1
        elif state == "angles":
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 5:
                    angles.append(
                        {
                            "id": int(parts[0]),
                            "type": int(parts[1]),
                            "a1": int(parts[2]),
                            "a2": int(parts[3]),
                            "a3": int(parts[4]),
                        }
                    )
            i += 1
        elif state == "dihedrals":
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 6:
                    dihedrals.append(
                        {
                            "id": int(parts[0]),
                            "type": int(parts[1]),
                            "a1": int(parts[2]),
                            "a2": int(parts[3]),
                            "a3": int(parts[4]),
                            "a4": int(parts[5]),
                        }
                    )
            i += 1
        elif state == "impropers":
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 6:
                    impropers.append(
                        {
                            "id": int(parts[0]),
                            "type": int(parts[1]),
                            "a1": int(parts[2]),
                            "a2": int(parts[3]),
                            "a3": int(parts[4]),
                            "a4": int(parts[5]),
                        }
                    )
            i += 1
        elif state == "velocities":
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 4:
                    atom_id = int(parts[0])
                    velocity_dict[atom_id] = {
                        "vx": float(parts[1]),
                        "vy": float(parts[2]),
                        "vz": float(parts[3]),
                    }
            i += 1

    if velocity_dict:
        for atom in atoms:
            aid = atom["id"]
            if aid in velocity_dict:
                atom["vx"] = velocity_dict[aid]["vx"]
                atom["vy"] = velocity_dict[aid]["vy"]
                atom["vz"] = velocity_dict[aid]["vz"]

    atoms = sorted(atoms, key=lambda a: a["id"])
    return (
        header,
        masses,
        box_bounds,
        atoms,
        bonds,
        angles,
        dihedrals,
        impropers,
        atom_style,
        atom_cols,
    )


def _select_complete_molecules_in_region(atoms, region):
    xmin, xmax, ymin, ymax, zmin, zmax = region
    initial_indices = []
    solution_mol_ids_in_region = set()

    for i, atom in enumerate(atoms):
        in_box = (
            xmin <= atom["x"] <= xmax and ymin <= atom["y"] <= ymax and zmin <= atom["z"] <= zmax
        )

        if in_box:
            initial_indices.append(i)
            if "mol" in atom:
                if atom["mol"] not in BULK_MOL_IDS:
                    solution_mol_ids_in_region.add(atom["mol"])

    final_indices = []
    for i, atom in enumerate(atoms):
        selected = False
        is_bulk = "mol" in atom and atom["mol"] in BULK_MOL_IDS
        in_box = (
            xmin <= atom["x"] <= xmax and ymin <= atom["y"] <= ymax and zmin <= atom["z"] <= zmax
        )

        if is_bulk and in_box:
            selected = True
        elif "mol" in atom and atom["mol"] in solution_mol_ids_in_region:
            selected = True

        if selected:
            final_indices.append(i)

    if rank == 0:
        print(f"  [Hybrid Init Logic]")
        print(f"  Atoms initially in box: {len(initial_indices)}")
        print(f"  Selected final atoms: {len(final_indices)}")

    return final_indices


def _build_new_atoms_with_global_indices(atoms, selected_global_indices):
    """
    CRITICAL: Build new atoms list and OVERWRITE the 'mol' field with GLOBAL INDICES + 1.
    This is how we pass the global index information to LAMMPS.
    """
    new_atoms = []
    old2new_id = {}

    for new_id, global_idx in enumerate(selected_global_indices, start=1):
        atom = atoms[global_idx].copy()
        old_id = atom["id"]
        atom["id"] = new_id
        # OVERWRITE mol with global index + 1 (LAMMPS doesn't allow 0)
        atom["mol"] = global_idx + 1
        new_atoms.append(atom)
        old2new_id[old_id] = new_id

    return new_atoms, old2new_id


def _remap_types(new_atoms):
    old_types = sorted(set(atom["type"] for atom in new_atoms))
    old2new_type = {old: new for new, old in enumerate(old_types, start=1)}
    for atom in new_atoms:
        atom["type"] = old2new_type[atom["type"]]
    return new_atoms, old2new_type, old_types


def _filter_topology(items, old2new_id, atom_keys=["a1", "a2", "a3", "a4"]):
    new_items = []
    for item in items:
        atoms_present = True
        for key in atom_keys:
            if key in item and item[key] not in old2new_id:
                atoms_present = False
                break
        if not atoms_present:
            continue
        new_item = item.copy()
        for key in atom_keys:
            if key in new_item:
                new_item[key] = old2new_id[new_item[key]]
        new_items.append(new_item)
    for new_id, item in enumerate(new_items, start=1):
        item["id"] = new_id
    return new_items


def _remap_item_types(items, type_key="type"):
    old_types_present = sorted(set(item[type_key] for item in items))
    old2new_item_type = {old: new for new, old in enumerate(old_types_present, start=1)}
    for item in items:
        item[type_key] = old2new_item_type[item[type_key]]
    return items, old2new_item_type, old_types_present


def _write_lammps_data_subsystem(
    filename,
    header,
    masses,
    box_bounds,
    atoms,
    bonds,
    angles,
    dihedrals,
    impropers,
    atom_style,
    atom_cols,
):
    """
    Writes LAMMPS data file where the 'mol' column contains GLOBAL INDICES + 1.
    """
    with open(filename, "w", encoding="latin-1") as f:
        f.write("LAMMPS data file for ML subsystem\n\n")
        f.write(f"{len(atoms)} atoms\n")
        f.write(f"{len(bonds)} bonds\n")
        f.write(f"{len(angles)} angles\n")
        f.write(f"{len(dihedrals)} dihedrals\n")
        f.write(f"{len(impropers)} impropers\n\n")

        atom_types = len(set(atom["type"] for atom in atoms))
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
            else:
                f.write(f"{int(t)} 1.0\n")
        f.write("\n")

        f.write("Atoms")
        if atom_style:
            f.write(f" # {atom_style}")
        f.write("\n\n")

        for atom in atoms:
            atom_id = int(atom["id"])
            atom_type = int(atom["type"])
            # This 'mol' now contains GLOBAL INDEX + 1
            mol_id = int(atom.get("mol", 0))
            charge = float(atom.get("charge", 0.0))
            charge_str = "0" if abs(charge) < 1e-9 else f"{charge:.6f}"
            x, y, z = float(atom["x"]), float(atom["y"]), float(atom["z"])

            if atom_style == "full":
                f.write(f"{atom_id} {mol_id} {atom_type} {charge_str} {x:.6f} {y:.6f} {z:.6f}\n")

        if bonds:
            f.write("\nBonds\n\n")
            for bond in bonds:
                f.write(
                    f"{int(bond['id'])} {int(bond['type'])} {int(bond['a1'])} {int(bond['a2'])}\n"
                )
        if angles:
            f.write("\nAngles\n\n")
            for angle in angles:
                f.write(
                    f"{int(angle['id'])} {int(angle['type'])} {int(angle['a1'])} {int(angle['a2'])} {int(angle['a3'])}\n"
                )
        if dihedrals:
            f.write("\nDihedrals\n\n")
            for dihedral in dihedrals:
                f.write(
                    f"{int(dihedral['id'])} {int(dihedral['type'])} {int(dihedral['a1'])} {int(dihedral['a2'])} {int(dihedral['a3'])} {int(dihedral['a4'])}\n"
                )
        if impropers:
            f.write("\nImpropers\n\n")
            for improper in impropers:
                f.write(
                    f"{int(improper['id'])} {int(improper['type'])} {int(improper['a1'])} {int(improper['a2'])} {int(improper['a3'])} {int(improper['a4'])}\n"
                )


def _convert_ff_line(line, mapping):
    original_line = line.rstrip("\n")
    if not original_line or original_line.startswith("#"):
        return original_line
    parts = original_line.split()
    if len(parts) == 0:
        return original_line
    cmd = parts[0].lower()

    def map_token(token, mapping_dict):
        if token.isdigit():
            old = int(token)
            if old in mapping_dict:
                return str(mapping_dict[old])
            else:
                return None
        elif token == "*":
            return token
        else:
            return token

    if cmd == "pair_coeff":
        if len(parts) < 3:
            return original_line
        new_i = map_token(parts[1], mapping["atom"])
        new_j = map_token(parts[2], mapping["atom"])
        if new_i is None or new_j is None:
            return None
        parts[1], parts[2] = new_i, new_j
        if new_i.isdigit() and new_j.isdigit() and int(new_i) > int(new_j):
            parts[1], parts[2] = new_j, new_i
        return " ".join(parts)
    elif cmd in ("bond_coeff", "angle_coeff", "dihedral_coeff", "improper_coeff"):
        if len(parts) < 2:
            return original_line
        key = cmd.split("_")[0]
        new_type = map_token(parts[1], mapping.get(key, {}))
        if new_type is None:
            return None
        parts[1] = new_type
        return " ".join(parts)
    else:
        return original_line


def _convert_force_field_subsystem(input_ff, output_ff, mapping):
    with (
        open(input_ff, "r", encoding="latin-1") as fin,
        open(output_ff, "w", encoding="latin-1") as fout,
    ):
        for line in fin:
            new_line = _convert_ff_line(line, mapping)
            if new_line is not None:
                fout.write(new_line + "\n")

    # Additive subsystem files are local correction terms.  Immediately convert
    # any pair_coeff style tags inherited from the full long-range settings to
    # coul/cut, matching the subtractive workflow and mm_calculator.py commands.
    if bool(getattr(config, "SUBSYSTEM_DISABLE_LONG_RANGE", True)):
        long_style = getattr(config, "SUBSYSTEM_LONG_STYLE", "lj/cut/coul/long")
        cut_style = getattr(config, "SUBSYSTEM_CUT_STYLE", "lj/cut/coul/cut")
        try:
            with open(output_ff, "r", encoding="latin-1") as f:
                content = f.read()
            content2 = content.replace(long_style, cut_style)
            if content2 != content:
                with open(output_ff, "w", encoding="latin-1") as f:
                    f.write(content2)
                logger.info(
                    "Converted subsystem force-field pair_coeff styles: %s -> %s in %s",
                    long_style,
                    cut_style,
                    output_ff,
                )
        except Exception as exc:
            logger.warning("Failed to post-convert subsystem force-field %s: %s", output_ff, exc)


def write_xyz_file_manual(
    new_atoms_dict, old_type_to_mass_map, old2new_atom_type, full_box_bounds, filename
):
    if rank != 0:
        return
    num_atoms = len(new_atoms_dict)

    xlo = full_box_bounds["xlo"]
    xhi = full_box_bounds["xhi"]
    ylo = full_box_bounds["ylo"]
    yhi = full_box_bounds["yhi"]
    zlo = full_box_bounds["zlo"]
    zhi = full_box_bounds["zhi"]

    xx = xhi - xlo
    yy = yhi - ylo
    zz = zhi - zlo

    lattice_str = f"{xx:.8f} 0.00000000 0.00000000 0.00000000 {yy:.8f} 0.00000000 0.00000000 0.00000000 {zz:.8f}"
    comment_line = f'Lattice="{lattice_str}" Properties=species:S:1:pos:R:3 pbc="T T T"'

    with open(filename, "w", encoding="latin-1") as f:
        f.write(f"{num_atoms}\n")
        f.write(f"{comment_line}\n")
        new2old_atom_type = {int(new_t): int(old_t) for old_t, new_t in old2new_atom_type.items()}
        for atom_dict in new_atoms_dict:
            current_new_type = int(atom_dict["type"])
            original_type = new2old_atom_type.get(current_new_type)
            mass = old_type_to_mass_map.get(original_type, 0.0)

            # FORCE_LAMMPS_TYPE_TO_ELEMENT is keyed by the original full-system
            # LAMMPS type, not by the compact remapped subsystem type.
            if original_type in FORCE_LAMMPS_TYPE_TO_ELEMENT:
                symbol = FORCE_LAMMPS_TYPE_TO_ELEMENT[original_type]
            else:
                symbol = _mass_to_element(mass)
            x = atom_dict["x"]
            y = atom_dict["y"]
            z = atom_dict["z"]

            f.write(f"{symbol:2s} {x:10.6f} {y:10.6f} {z:10.6f}\n")

    print(f"ML subsystem XYZ file written to: {filename}")
    print(f"  XYZ contains {num_atoms} atoms (matches data file)")


# Adaptive Partitioning (AP) Core Functions
def calculate_molecule_centers(atoms: Atoms) -> np.ndarray:
    """Return molecule IDs and PBC-aware mass-weighted z centers.

    Molecules crossing a periodic boundary are first unwrapped relative to one
    member atom using minimum-image displacement vectors.  This prevents an
    interfacial molecule split across zlo/zhi from being assigned spuriously to
    the middle of the simulation cell.
    """
    if "original_mol" not in atoms.arrays:
        raise ValueError("Atoms object missing 'original_mol' array for molecule IDs")

    mol_ids = np.asarray(atoms.arrays["original_mol"], dtype=int)
    positions = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    masses = np.asarray(atoms.get_masses(), dtype=float)
    unique_mol_ids = np.unique(mol_ids)
    mol_centers = np.zeros((len(unique_mol_ids), 2), dtype=float)

    for i, mol_id in enumerate(unique_mol_ids):
        indices = np.where(mol_ids == mol_id)[0]
        ref = int(indices[0])
        if len(indices) == 1:
            unwrapped = positions[indices].copy()
        else:
            disp = atoms.get_distances(ref, indices, mic=True, vector=True)
            unwrapped = positions[ref] + np.asarray(disp, dtype=float)
        local_masses = masses[indices]
        if np.sum(local_masses) > 0.0:
            center = np.average(unwrapped, axis=0, weights=local_masses)
        else:
            center = np.mean(unwrapped, axis=0)

        # Map the unwrapped center back into the physical LAMMPS z interval.
        # Without this, a molecule crossing zhi/zlo can receive a center near zhi
        # even though it is physically adjacent to the lower electrode/interface.
        cell_z = float(np.linalg.norm(np.asarray(atoms.get_cell(), dtype=float)[2]))
        boxlo_info = np.asarray(atoms.info.get("lammps_boxlo", [0.0, 0.0, 0.0]), dtype=float)
        zlo = float(boxlo_info[2])
        z_center = (
            zlo + np.mod(float(center[2]) - zlo, cell_z) if cell_z > 0.0 else float(center[2])
        )
        mol_centers[i, 0] = float(mol_id)
        mol_centers[i, 1] = z_center

    return mol_centers


def calculate_smoothing_weights(
    mol_centers: np.ndarray, z_ml: float, z_buf: float, weight_cutoff: float = 0.01
) -> dict:
    weight_dict = {}

    for mol_id, z_center in mol_centers:
        mol_id = int(np.round(mol_id))
        if z_center <= z_ml:
            P = 1.0
        elif z_center >= z_buf:
            P = 0.0
        else:
            alpha = (z_center - z_ml) / (z_buf - z_ml)
            # [CRITICAL FIX] THE CORRECT SMOOTHING FUNCTION
            # This goes from 1 (at alpha=0) to 0 (at alpha=1)
            P = 1.0 - (10 * alpha**3 - 15 * alpha**4 + 6 * alpha**5)

        if P < weight_cutoff:
            P = 0.0
        if P > (1.0 - weight_cutoff):
            P = 1.0

        weight_dict[mol_id] = P

    return weight_dict


def calculate_atom_weights(atoms: Atoms, weight_dict: dict) -> np.ndarray:
    if "original_mol" not in atoms.arrays:
        raise ValueError("Atoms object missing 'original_mol' array for molecule IDs")

    mol_ids = atoms.arrays["original_mol"]
    atom_weights = np.zeros(len(atoms))

    for i in range(len(atoms)):
        mol_id = int(mol_ids[i])
        atom_weights[i] = weight_dict.get(mol_id, 0.0)

    return atom_weights


def build_adaptive_region_mask(atoms: Atoms, atom_weights: np.ndarray) -> np.ndarray:
    """Build the hybrid-region mask from per-atom smoothing weights."""
    new_mask = np.asarray(atom_weights > BUFFER_WEIGHT_CUTOFF, dtype=bool)

    if "original_mol" not in atoms.arrays:
        return new_mask

    mol_ids = atoms.arrays["original_mol"]
    bulk_atom_mask = np.isin(mol_ids, list(BULK_MOL_IDS))
    if np.any(bulk_atom_mask):
        positions = atoms.get_positions()
        sub_bounds = np.array([[XLO_SUB, XHI_SUB], [YLO_SUB, YHI_SUB], [ZLO_SUB, ZHI_SUB]])
        bulk_in_region = np.all(
            (positions >= sub_bounds[:, 0]) & (positions <= sub_bounds[:, 1]), axis=1
        )
        new_mask = (atom_weights > BUFFER_WEIGHT_CUTOFF) & (
            ~bulk_atom_mask | (bulk_atom_mask & bulk_in_region)
        )
    return new_mask


def _write_partition_from_indices(
    selected_global_indices,
    output_data_file,
    output_ff_file,
    output_xyz_file,
    header,
    masses,
    box_bounds,
    atoms,
    bonds,
    angles,
    dihedrals,
    impropers,
    atom_style,
    atom_cols,
    full_ff_file,
):
    # Use the new function that writes global indices to mol column
    new_atoms, old2new_id = _build_new_atoms_with_global_indices(atoms, selected_global_indices)
    new_atoms, old2new_atom_type, old_atom_types_used = _remap_types(new_atoms)

    new_masses = {}
    for old_type in old_atom_types_used:
        new_type = old2new_atom_type[old_type]
        new_masses[new_type] = masses[old_type]

    new_bonds = _filter_topology(bonds, old2new_id, atom_keys=["a1", "a2"])
    new_angles = _filter_topology(angles, old2new_id, atom_keys=["a1", "a2", "a3"])
    new_dihedrals = _filter_topology(dihedrals, old2new_id, atom_keys=["a1", "a2", "a3", "a4"])
    new_impropers = _filter_topology(impropers, old2new_id, atom_keys=["a1", "a2", "a3", "a4"])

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

    _write_lammps_data_subsystem(
        output_data_file,
        header,
        new_masses,
        box_bounds,
        new_atoms,
        new_bonds,
        new_angles,
        new_dihedrals,
        new_impropers,
        atom_style,
        atom_cols,
    )

    mapping = {
        "atom": old2new_atom_type,
        "bond": old2new_bond_type,
        "angle": old2new_angle_type,
        "dihedral": old2new_dihedral_type,
        "improper": old2new_improper_type,
    }
    _convert_force_field_subsystem(full_ff_file, output_ff_file, mapping)

    if output_xyz_file is not None:
        write_xyz_file_manual(
            new_atoms_dict=new_atoms,
            old_type_to_mass_map=masses,
            old2new_atom_type=old2new_atom_type,
            full_box_bounds=box_bounds,
            filename=output_xyz_file,
        )

    return len(new_atoms)


def generate_partitioned_subsystem_files(
    source_data_file: str, hybrid_mask: np.ndarray
) -> tuple[int, int]:
    """Generate all additive region files with global index mapping."""
    if rank != 0:
        return 0, 0

    (
        header,
        masses,
        box_bounds,
        atoms,
        bonds,
        angles,
        dihedrals,
        impropers,
        atom_style,
        atom_cols,
    ) = _read_lammps_data_full(source_data_file)
    hybrid_mask = np.asarray(hybrid_mask, dtype=bool)
    if len(atoms) != len(hybrid_mask):
        raise ValueError(
            f"Partition mask length mismatch: {len(hybrid_mask)} (mask) vs {len(atoms)} (atoms)"
        )

    hybrid_global_indices = np.where(hybrid_mask)[0].tolist()
    mm_global_indices = np.where(~hybrid_mask)[0].tolist()
    if not hybrid_global_indices:
        raise ValueError("Hybrid region is empty.")

    n_hybrid = _write_partition_from_indices(
        hybrid_global_indices,
        HYBRID_DATA_FILE,
        HYBRID_FORCE_FIELD_FILE,
        HYBRID_XYZ_FILE,
        header,
        masses,
        box_bounds,
        atoms,
        bonds,
        angles,
        dihedrals,
        impropers,
        atom_style,
        atom_cols,
        LAMMPS_FORCE_FIELD,
    )
    n_mm = _write_partition_from_indices(
        mm_global_indices,
        MM_REGION_DATA_FILE,
        MM_REGION_FORCE_FIELD_FILE,
        None,
        header,
        masses,
        box_bounds,
        atoms,
        bonds,
        angles,
        dihedrals,
        impropers,
        atom_style,
        atom_cols,
        LAMMPS_FORCE_FIELD,
    )
    return n_hybrid, n_mm


def initialize_subsystem_files():
    """Generate the initial additive hybrid/MM region files with partition diagnostics."""
    if rank != 0:
        return

    print("\n" + "=" * 60)
    print("Initializing additive AP-ML/MM subsystem files")
    print("=" * 60)
    print(f"Reading full system data: {LAMMPS_DATA_FILE}")

    atoms_full = read_lammps_system(LAMMPS_DATA_FILE)

    print("\n" + "=" * 60)
    print("[Configuration]")
    print(f"  Z_ML_BOUNDARY:      {Z_ML_BOUNDARY}")
    print(f"  Z_BUFFER_BOUNDARY:  {Z_BUFFER_BOUNDARY}")
    print(f"  BUFFER_WEIGHT_CUTOFF: {BUFFER_WEIGHT_CUTOFF}")
    print("=" * 60)

    mol_centers = calculate_molecule_centers(atoms_full)

    print("\n" + "=" * 60)
    print("[Molecular Centers]")
    z_centers = mol_centers[:, 1]
    print(f"  Total molecules: {len(mol_centers)}")
    print(f"  Min Z center: {np.min(z_centers):.2f}")
    print(f"  Max Z center: {np.max(z_centers):.2f}")
    print(f"  Mean Z center: {np.mean(z_centers):.2f}")

    # Count molecules in different regions
    count_ml = np.sum(z_centers <= Z_ML_BOUNDARY)
    count_buffer = np.sum((z_centers > Z_ML_BOUNDARY) & (z_centers < Z_BUFFER_BOUNDARY))
    count_mm = np.sum(z_centers >= Z_BUFFER_BOUNDARY)

    print(f"\n  Molecule count by Z position:")
    print(f"    Z <= {Z_ML_BOUNDARY} (Pure ML): {count_ml} molecules")
    print(f"    {Z_ML_BOUNDARY} < Z < {Z_BUFFER_BOUNDARY} (Buffer): {count_buffer} molecules")
    print(f"    Z >= {Z_BUFFER_BOUNDARY} (Pure MM): {count_mm} molecules")
    print("=" * 60)

    weight_dict = calculate_smoothing_weights(
        mol_centers, Z_ML_BOUNDARY, Z_BUFFER_BOUNDARY, BUFFER_WEIGHT_CUTOFF
    )

    print("\n" + "=" * 60)
    print("[Adaptive Weights]")
    weights_list = list(weight_dict.values())
    print(f"  Min weight: {np.min(weights_list):.6f}")
    print(f"  Max weight: {np.max(weights_list):.6f}")

    count_p1 = np.sum(np.array(weights_list) >= (1.0 - BUFFER_WEIGHT_CUTOFF))
    count_p0 = np.sum(np.array(weights_list) <= BUFFER_WEIGHT_CUTOFF)
    count_pmid = len(weights_list) - count_p1 - count_p0

    print(f"\n  Molecules by weight:")
    print(f"    P >= {1.0 - BUFFER_WEIGHT_CUTOFF:.4f} (Pure ML): {count_p1}")
    print(
        f"    {BUFFER_WEIGHT_CUTOFF:.4f} < P < {1.0 - BUFFER_WEIGHT_CUTOFF:.4f} (Buffer): {count_pmid}"
    )
    print(f"    P <= {BUFFER_WEIGHT_CUTOFF:.4f} (Pure MM): {count_p0}")

    # Print first 10 molecules as example
    print(f"\n  First 10 molecules (example):")
    for i in range(min(10, len(mol_centers))):
        mol_id = int(mol_centers[i, 0])
        z = mol_centers[i, 1]
        w = weight_dict.get(mol_id, 0.0)
        print(f"    Mol {mol_id}: Z={z:.2f}, Weight={w:.6f}")
    print("=" * 60)

    atom_weights = calculate_atom_weights(atoms_full, weight_dict)
    hybrid_mask = build_adaptive_region_mask(atoms_full, atom_weights)

    n_hybrid, n_mm = generate_partitioned_subsystem_files(LAMMPS_DATA_FILE, hybrid_mask)

    weights_hybrid = atom_weights[hybrid_mask]
    n_ml = int(np.sum(weights_hybrid >= (1.0 - BUFFER_WEIGHT_CUTOFF)))
    n_buffer = int(
        np.sum(
            (weights_hybrid > BUFFER_WEIGHT_CUTOFF)
            & (weights_hybrid < (1.0 - BUFFER_WEIGHT_CUTOFF))
        )
    )

    print("\n[Verification]")
    print(f"  Hybrid region atoms: {n_hybrid}")
    print(f"    - Pure ML atoms:   {n_ml}")
    print(f"    - Buffer atoms:    {n_buffer}")
    print(f"  MM region atoms:     {n_mm}")
    print(f"  Total atoms:         {n_hybrid + n_mm}")
    print("=" * 60)
    print("Additive subsystem initialization complete!")
    print("=" * 60 + "\n")


# LJ Parameter Handling


def load_lj_parameters(ff_file: str) -> dict:
    """Load diagonal LJ parameters from a LAMMPS force-field file."""
    lj_params = {}
    encodings = ["utf-8", "latin-1", "cp1252", "gbk"]
    lines = None
    for encoding in encodings:
        try:
            with open(ff_file, "r", encoding=encoding) as f:
                lines = f.readlines()
            break
        except UnicodeDecodeError:
            continue
    if lines is None:
        raise ValueError(f"Failed to read force-field file: {ff_file}")

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 6 and parts[0].lower() == "pair_coeff":
            try:
                type_i = int(parts[1])
                type_j = int(parts[2])
                if type_i != type_j:
                    continue
                epsilon = float(parts[4])
                sigma = float(parts[5])
                lj_params[type_i] = (epsilon, sigma)
            except (ValueError, IndexError):
                continue

    if rank == 0:
        logger.info("Loaded LJ parameters for %d atom types from %s", len(lj_params), ff_file)
    return lj_params


def build_lj_parameter_array(atoms: Atoms, lj_params: dict) -> np.ndarray:
    """Map atom types in an ASE Atoms object to per-atom LJ parameters."""
    if len(atoms) == 0:
        return np.zeros((0, 2), dtype=float)
    if "atom_types" not in atoms.arrays:
        raise ValueError("Atoms object missing 'atom_types' array, cannot build LJ parameters.")

    params = np.zeros((len(atoms), 2), dtype=float)
    atom_types = atoms.arrays["atom_types"]
    missing = []
    for i, atom_type in enumerate(atom_types):
        atom_type = int(atom_type)
        if atom_type not in lj_params:
            missing.append(atom_type)
            continue
        params[i, 0] = lj_params[atom_type][0]
        params[i, 1] = lj_params[atom_type][1]

    if missing:
        raise KeyError(f"Missing LJ parameters for atom types: {sorted(set(missing))}")
    return params


# Backward-compatible alias
initialize_mlmm_files = initialize_subsystem_files

if __name__ == "__main__":
    print("Running utils.py in standalone mode...")
    initialize_subsystem_files()


# Additive workflow overrides imported from subtractive PACMAN/output logic
def get_global_correct_symbols():
    global _global_correct_symbols
    return np.array(_global_correct_symbols).copy() if _global_correct_symbols is not None else None


def get_subsystem_correct_symbols(main_system_indices):
    symbols = get_global_correct_symbols()
    if symbols is None:
        return None
    return symbols[np.asarray(main_system_indices, dtype=int)].copy()


def _get_process_rss_mb(pid: int = None) -> float:
    try:
        if pid is None:
            pid = os.getpid()
        with open(f"/proc/{int(pid)}/status", "r", encoding="latin-1") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def _force_packman_cpu_runtime() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PACMAN_FORCE_CPU"] = "1"
    os.environ["PACKMAN_SKIP_CUDA_CLEANUP"] = "1"
    try:
        torch.cuda.is_available = lambda: False
    except Exception:
        pass


def _packman_worker_cpu_cleanup() -> None:
    try:
        gc.collect()
    except Exception:
        pass


def _packman_worker_initialize_model() -> None:
    global pmcharge, chkpt, PMCHARGE_AVAILABLE
    _force_packman_cpu_runtime()
    if pmcharge is not None and chkpt is not None:
        return
    pacman_root_from_atom_init = (
        os.path.dirname(os.path.dirname(PMCHARGE_ATOM_INIT)) if PMCHARGE_ATOM_INIT else ""
    )
    configured_candidates = list(getattr(config, "PACMAN_ROOT_CANDIDATES", []))
    # PACMAN search paths are controlled from config.py.  The atom_init-derived
    # path is kept as a safe fallback when PMCHARGE_ATOM_INIT is moved together
    # with the PACMAN installation.
    for candidate in [
        getattr(config, "PACMAN_ROOT", ""),
        pacman_root_from_atom_init,
    ] + configured_candidates:
        if candidate and candidate not in sys.path:
            sys.path.append(candidate)
    pacman_root = getattr(config, "PACMAN_ROOT", "")
    pmcharge = _load_pmcharge_module(pacman_root)
    PMCHARGE_AVAILABLE = True
    if not os.path.exists(PMCHARGE_ATOM_INIT):
        raise RuntimeError(f"atom_init.json not found: {PMCHARGE_ATOM_INIT}")
    if not os.path.exists(PMCHARGE_MODEL_PATH):
        raise RuntimeError(f"PMCharge model not found: {PMCHARGE_MODEL_PATH}")
    try:
        torch.set_num_threads(int(getattr(config, "PACKMAN_WORKER_TORCH_THREADS", 1)))
    except Exception:
        pass
    chkpt = torch.load(PMCHARGE_MODEL_PATH, map_location=torch.device("cpu"))
    if hasattr(chkpt, "model"):
        chkpt.model = chkpt.model.to(torch.device("cpu"))
        chkpt.model.eval()
        for param in chkpt.model.parameters():
            param.requires_grad = False


def _predict_charges_direct(atoms_predict: Atoms) -> np.ndarray:
    if pmcharge is None or chkpt is None:
        _packman_worker_initialize_model()
    _force_packman_cpu_runtime()
    with torch.inference_mode():
        if hasattr(chkpt, "model"):
            chkpt.model.eval()
        return np.asarray(
            pmcharge.predict(atoms=atoms_predict, charge_type="DDEC6", chkpt=chkpt),
            dtype=np.float64,
        ).copy()


def _packman_short_lived_worker(atoms_predict: Atoms, result_q) -> None:
    try:
        _packman_worker_initialize_model()
        charges = _predict_charges_direct(atoms_predict)
        result_q.put(("ok", charges, os.getpid(), _get_process_rss_mb()))
    except Exception as exc:
        result_q.put(("error", repr(exc), traceback.format_exc()))
    finally:
        _packman_worker_cpu_cleanup()


def _predict_charges_short_subprocess(atoms_predict: Atoms, step: int = 0) -> np.ndarray:
    method = str(
        getattr(
            config,
            "PACKMAN_SUBPROCESS_START_METHOD",
            getattr(config, "PACKMAN_WORKER_START_METHOD", "spawn"),
        )
    ).lower()
    if method not in ("spawn", "fork", "forkserver"):
        method = "spawn"
    ctx = mp.get_context(method)
    q = ctx.Queue(maxsize=1)
    proc = ctx.Process(target=_packman_short_lived_worker, args=(atoms_predict, q), daemon=True)
    proc.start()
    timeout = float(
        getattr(
            config,
            "PACKMAN_SUBPROCESS_TIMEOUT",
            getattr(config, "PACKMAN_WORKER_PREDICT_TIMEOUT", 1800.0),
        )
    )
    try:
        result = q.get(timeout=timeout)
    except queue.Empty as exc:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        raise RuntimeError(f"PACMAN short-lived subprocess timeout at step {step}") from exc
    proc.join(timeout=5.0)
    if result[0] == "ok":
        _, charges, pid, rss = result
        if rank == 0 and bool(getattr(config, "PACKMAN_WORKER_LOG_MEMORY", True)):
            logger.info(
                "[PACMAN subprocess] step=%s, pid=%s, worker_RSS=%.1f MB, main_RSS=%.1f MB",
                step,
                pid,
                rss,
                _get_process_rss_mb(),
            )
        return np.asarray(charges, dtype=np.float64)
    raise RuntimeError(
        f"PACMAN subprocess prediction failed at step {step}: {result[1]}\n{result[2]}"
    )


_packman_worker_proc = None
_packman_worker_task_q = None
_packman_worker_result_q = None
_packman_worker_jobs_done = 0
_packman_worker_job_id = 0


def _packman_worker_loop(task_q, result_q):
    try:
        _packman_worker_initialize_model()
        result_q.put(("ready", os.getpid(), _get_process_rss_mb()))
    except Exception as exc:
        result_q.put(("error", repr(exc), traceback.format_exc()))
        return
    jobs_done = 0
    while True:
        task = task_q.get()
        if not task or task[0] == "stop":
            break
        _, job_id, atoms_predict = task
        try:
            charges = _predict_charges_direct(atoms_predict)
            jobs_done += 1
            result_q.put(("ok", job_id, charges, jobs_done, _get_process_rss_mb()))
            _packman_worker_cpu_cleanup()
        except Exception as exc:
            result_q.put(("error", job_id, repr(exc), traceback.format_exc()))


def _stop_packman_worker(reason: str = "requested") -> None:
    global \
        _packman_worker_proc, \
        _packman_worker_task_q, \
        _packman_worker_result_q, \
        _packman_worker_jobs_done
    proc = _packman_worker_proc
    try:
        if proc is not None and _packman_worker_task_q is not None:
            _packman_worker_task_q.put(("stop", reason))
    except Exception:
        pass
    try:
        if proc is not None:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)
    except Exception:
        pass
    _packman_worker_proc = None
    _packman_worker_task_q = None
    _packman_worker_result_q = None
    _packman_worker_jobs_done = 0


atexit.register(_stop_packman_worker)


def _ensure_packman_worker_started() -> None:
    global \
        _packman_worker_proc, \
        _packman_worker_task_q, \
        _packman_worker_result_q, \
        _packman_worker_jobs_done
    if _packman_worker_proc is not None and _packman_worker_proc.is_alive():
        return
    _stop_packman_worker("restart-before-start")
    method = str(getattr(config, "PACKMAN_WORKER_START_METHOD", "spawn")).lower()
    if method not in ("spawn", "fork", "forkserver"):
        method = "spawn"
    ctx = mp.get_context(method)
    _packman_worker_task_q = ctx.Queue(maxsize=2)
    _packman_worker_result_q = ctx.Queue(maxsize=2)
    _packman_worker_proc = ctx.Process(
        target=_packman_worker_loop,
        args=(_packman_worker_task_q, _packman_worker_result_q),
        daemon=True,
    )
    _packman_worker_proc.start()
    timeout = float(getattr(config, "PACKMAN_WORKER_START_TIMEOUT", 300.0))
    try:
        status = _packman_worker_result_q.get(timeout=timeout)
    except queue.Empty as exc:
        _stop_packman_worker("start-timeout")
        raise RuntimeError(f"PACMAN worker did not become ready within {timeout} s") from exc
    if not status or status[0] != "ready":
        _stop_packman_worker("start-failed")
        raise RuntimeError(f"PACMAN worker initialization failed: {status}")
    _packman_worker_jobs_done = 0
    if rank == 0 and bool(getattr(config, "PACKMAN_WORKER_LOG_MEMORY", True)):
        _, pid, rss = status
        logger.info("[PACMAN Worker] started pid=%s, RSS=%.1f MB, method=%s", pid, rss, method)


def _predict_charges_with_packman_worker(atoms_predict: Atoms, step: int = 0) -> np.ndarray:
    global _packman_worker_job_id, _packman_worker_jobs_done
    _ensure_packman_worker_started()
    _packman_worker_job_id += 1
    job_id = _packman_worker_job_id
    _packman_worker_task_q.put(("predict", job_id, atoms_predict))
    timeout = float(getattr(config, "PACKMAN_WORKER_PREDICT_TIMEOUT", 1800.0))
    try:
        result = _packman_worker_result_q.get(timeout=timeout)
    except queue.Empty as exc:
        _stop_packman_worker("predict-timeout")
        raise RuntimeError(f"PACMAN worker prediction timeout at step {step}") from exc
    if result[0] == "ok":
        _, result_job_id, charges, jobs_done, worker_rss = result
        if result_job_id != job_id:
            _stop_packman_worker("job-id-mismatch")
            raise RuntimeError("PACMAN worker job id mismatch")
        _packman_worker_jobs_done = int(jobs_done)
        if rank == 0 and bool(getattr(config, "PACKMAN_WORKER_LOG_MEMORY", True)):
            logger.info(
                "[PACMAN Worker] step=%s, worker_jobs=%s, worker_RSS=%.1f MB, main_RSS=%.1f MB",
                step,
                jobs_done,
                worker_rss,
                _get_process_rss_mb(),
            )
        max_jobs = int(getattr(config, "PACKMAN_WORKER_RESTART_EVERY_N_UPDATES", 500))
        mem_limit = float(getattr(config, "PACKMAN_WORKER_MEMORY_LIMIT_MB", 0.0))
        if max_jobs > 0 and _packman_worker_jobs_done >= max_jobs:
            _stop_packman_worker("max-jobs")
        elif mem_limit > 0.0 and worker_rss > mem_limit:
            _stop_packman_worker("memory-limit")
        return np.asarray(charges, dtype=np.float64)
    if result[0] == "error":
        _stop_packman_worker("predict-error")
        raise RuntimeError(
            f"PACMAN worker prediction failed at step {step}: {result[2]}\n{result[3]}"
        )
    _stop_packman_worker("unexpected-result")
    raise RuntimeError(f"Unexpected PACMAN worker result: {result}")


def _predict_charges_packman(atoms_predict: Atoms, step: int = 0) -> np.ndarray:
    mode = str(getattr(config, "PACKMAN_PREDICT_MODE", "direct")).lower()
    if mode in ("worker", "persistent_worker"):
        return _predict_charges_with_packman_worker(atoms_predict, step=step)
    if mode in ("subprocess", "short_subprocess", "one_shot"):
        return _predict_charges_short_subprocess(atoms_predict, step=step)
    return _predict_charges_direct(atoms_predict)


def clear_memory_ultimate():
    try:
        gc.collect()
    except Exception:
        pass


def update_packman_charges(
    atoms: Atoms,
    update_mm_charges: bool = True,
    save_to_file: bool = True,
    step: int = 0,
    prediction_indices=None,
    target_total_charge=None,
) -> np.ndarray:
    """Predict PACMAN charges and update the single charge array used by AP-ML/MM.

    Additive version now follows the subtractive logic:
      - ``PACKMAN_PREDICT_REGION = "full"`` predicts the whole system.
      - ``PACKMAN_PREDICT_REGION = "selective"`` predicts electrolyte + surface electrode.
      - ``PACKMAN_PREDICT_REGION = "subsystem"`` predicts explicit AP hybrid indices
        passed by main.py; atoms outside the AP subsystem keep fixed/current charges.

    ``target_total_charge`` controls charge conservation.  When omitted, the old
    full-system charge sum is conserved.  The correction is applied only to the
    predicted atoms, so fixed-charge atoms are not changed.
    """
    if rank != 0:
        return atoms.arrays.get("mm_charges", atoms.get_initial_charges()).copy()
    if not PMCHARGE_AVAILABLE:
        logger.warning("PMCharge unavailable. Skipping charge update.")
        return atoms.arrays.get("mm_charges", atoms.get_initial_charges()).copy()

    clear_memory_ultimate()
    print("\n" + "=" * 60)
    print(f"PACMAN CHARGE PREDICTION AT STEP {step} (ADDITIVE, MEMORY-SAFE MODE)")
    print("=" * 60)

    old_charges = np.asarray(
        atoms.arrays.get("mm_charges", atoms.get_initial_charges()), dtype=float
    ).copy()
    fixed_reference = np.asarray(
        atoms.arrays.get("fixed_mm_charges", old_charges), dtype=float
    ).copy()
    if fixed_reference.shape != old_charges.shape:
        raise RuntimeError("fixed_mm_charges shape mismatch; refusing charge update.")
    total_atoms = len(atoms)
    mode = str(getattr(config, "PACKMAN_PREDICT_REGION", "selective")).lower()
    explicit_indices_supplied = prediction_indices is not None

    if explicit_indices_supplied:
        predict_indices = np.asarray(prediction_indices, dtype=int)
        predict_indices = predict_indices[(predict_indices >= 0) & (predict_indices < total_atoms)]
        predict_indices = np.unique(predict_indices)
        predict_mask = np.zeros(total_atoms, dtype=bool)
        predict_mask[predict_indices] = True
        selection_label = "EXPLICIT/AP SUBSYSTEM MODE"
    elif mode in ("full", "all", "full_system"):
        predict_mask = np.ones(total_atoms, dtype=bool)
        predict_indices = np.arange(total_atoms, dtype=int)
        selection_label = "FULL-SYSTEM MODE"
    else:
        # default/selective: electrolyte + surface electrode, same as subtractive script.
        mol_key = (
            "original_mol"
            if "original_mol" in atoms.arrays
            else ("mol" if "mol" in atoms.arrays else None)
        )
        if mol_key is None:
            predict_mask = np.ones(total_atoms, dtype=bool)
        else:
            mol_ids = atoms.arrays[mol_key]
            z = atoms.get_positions()[:, 2]
            electrolyte_mask = ~np.isin(mol_ids, BULK_MOL_IDS)
            electrode_mask = np.isin(mol_ids, BULK_MOL_IDS)
            surface_electrode_mask = electrode_mask & (
                z > (FIX_ZHI - float(getattr(config, "PREDICT_ELECTRODE_THICKNESS", 2.0)))
            )
            predict_mask = electrolyte_mask | surface_electrode_mask
        predict_indices = np.where(predict_mask)[0]
        selection_label = "SELECTIVE FULL-SYSTEM MODE"

    if len(predict_indices) == 0:
        logger.warning("No atoms selected for charge prediction. Keeping old charges.")
        return old_charges.copy()

    atoms_predict = atoms[predict_mask].copy()
    atoms_predict.set_cell(atoms.get_cell())
    atoms_predict.pbc = atoms.pbc
    symbols = get_subsystem_correct_symbols(predict_indices)
    if symbols is not None:
        atoms_predict.set_chemical_symbols(symbols)

    print(f"  Prediction selection: {selection_label}")
    print(f"  Full system atoms:    {total_atoms}")
    print(
        f"  Predicted atoms:      {len(predict_indices)} ({len(predict_indices) / total_atoms * 100:.1f}%)"
    )
    print(f"  Fixed-charge atoms:   {total_atoms - len(predict_indices)}")
    print("  Device/backend:       according to PACKMAN_PREDICT_MODE")

    new_sub = np.asarray(_predict_charges_packman(atoms_predict, step=step), dtype=np.float64)
    if len(new_sub) != len(predict_indices):
        raise RuntimeError(
            f"PACMAN returned {len(new_sub)} charges for {len(predict_indices)} predicted atoms."
        )
    if not np.all(np.isfinite(new_sub)):
        raise RuntimeError(
            "PACMAN charge update rejected: predicted charges contain NaN or Inf."
        )

    # Atoms outside a partial prediction region must remain at immutable
    # force-field charges.  Starting from the previous dynamic array allowed a
    # molecule that left the AP subsystem to carry PACMAN charges into the MM region.
    if len(predict_indices) < total_atoms:
        full_charges = fixed_reference.copy()
    else:
        full_charges = old_charges.copy()
    raw_pred_total = float(np.sum(new_sub))
    full_charges[predict_indices] = new_sub

    if bool(
        getattr(
            config,
            "F_CHARGE_CORRECTION_ENABLED",
            getattr(config, "ENABLE_F_CHARGE_CORRECTION", False),
        )
    ):
        symbols_np = get_global_correct_symbols()
        if symbols_np is not None:
            f_all = np.where(symbols_np == "F")[0]
            f_indices = np.intersect1d(f_all, predict_indices, assume_unique=False)
            if len(f_indices):
                f_charges = full_charges[f_indices]
                abnormal = f_charges > float(getattr(config, "F_CHARGE_PHYSICAL_THRESHOLD", -0.05))
                if np.any(abnormal):
                    normal = f_charges[~abnormal]
                    replacement = (
                        float(np.mean(normal))
                        if len(normal)
                        else float(getattr(config, "F_CHARGE_EMERGENCY_AVERAGE", -0.11))
                    )
                    full_charges[f_indices[abnormal]] = replacement
                    print(
                        f"  [F correction] corrected {int(np.sum(abnormal))} predicted F atoms to {replacement:.6f} e"
                    )
    else:
        print("  [F correction] disabled by config")

    # Charge conservation / normalization.  For explicit AP-subsystem prediction,
    # the authoritative target is the original force-field charge sum of exactly
    # the current predicted atoms.  It must not depend on the previous PACMAN state.
    explicit_subsystem_mode = explicit_indices_supplied and bool(
        getattr(config, "PACKMAN_SUBSYSTEM_CHARGE_MATCH_FIXED_TOTAL", True)
    )
    target_source = str(getattr(config, "PACKMAN_CHARGE_TARGET_SOURCE", "fixed_reference")).lower()
    if explicit_subsystem_mode:
        if target_source in ("fixed", "fixed_reference", "force_field", "forcefield"):
            target_predicted_charge = float(np.sum(fixed_reference[predict_indices]))
            charge_target_label = "predicted/AP region immutable force-field total"
        elif target_source in ("previous", "previous_dynamic", "old"):
            target_predicted_charge = float(np.sum(old_charges[predict_indices]))
            charge_target_label = "predicted/AP region previous dynamic total"
        else:
            raise ValueError(f"Unknown PACKMAN_CHARGE_TARGET_SOURCE={target_source!r}")
        current_predicted_charge = float(np.sum(full_charges[predict_indices]))
        delta_total = target_predicted_charge - current_predicted_charge
        target_total_charge = float(np.sum(fixed_reference))
    else:
        if target_total_charge is None:
            target_total_charge = float(np.sum(fixed_reference))
        else:
            target_total_charge = float(target_total_charge)
        delta_total = target_total_charge - float(np.sum(full_charges))
        target_predicted_charge = float(np.sum(full_charges[predict_indices]) + delta_total)
        current_predicted_charge = float(np.sum(full_charges[predict_indices]))
        charge_target_label = "full-system immutable total charge"

    per_atom_shift = delta_total / max(len(predict_indices), 1)
    full_charges[predict_indices] += per_atom_shift
    if not np.all(np.isfinite(full_charges)):
        raise RuntimeError(
            "PACMAN charge update rejected: normalized charges contain NaN or Inf."
        )

    print(f"  Charge target mode: {charge_target_label}")
    print(f"  Q_target_total(reference):       {target_total_charge:.10f} e")
    print(f"  Q_target_predicted_region:       {target_predicted_charge:.10f} e")
    print(f"  Q_pred_region_raw_after_Ffix:    {current_predicted_charge:.10f} e")
    print(f"  Q_packman_pred_raw:              {raw_pred_total:.10f} e")
    print(f"  Delta Q applied to predicted region: {delta_total:.10f} e")
    print(f"  per-atom shift:                  {per_atom_shift:.10f} e")
    if abs(per_atom_shift) > float(getattr(config, "PACKMAN_PER_ATOM_SHIFT_WARN", 0.05)):
        logger.warning(
            "PACMAN charge normalization per-atom shift is large: %.6f e",
            per_atom_shift,
        )
    print(f"  Total charge after normalization: {np.sum(full_charges):.10f} e")

    dq = np.abs(full_charges - old_charges)
    max_single = float(np.max(dq)) if len(dq) else 0.0
    total_abs = float(np.sum(dq))
    max_allowed = float(getattr(config, "MAX_SINGLE_ATOM_CHARGE_CHANGE", 1.0))
    total_allowed = float(getattr(config, "MAX_TOTAL_CHARGE_CHANGE_PER_UPDATE", 1000.0))
    print(
        f"  Charge safety: max |dq|={max_single:.6f} e / {max_allowed:.6f}; total |dq|={total_abs:.6f} e / {total_allowed:.6f}"
    )
    strict = bool(getattr(config, "STRICT_CHARGE_CHANGE_CHECK", True))
    if (max_single > max_allowed or total_abs > total_allowed) and strict:
        raise RuntimeError(
            f"PACMAN charge update rejected: excessive charge jump (max_single={max_single:.6f} e, total_abs={total_abs:.6f} e)"
        )

    # Exact target verification catches accidental correction of fixed atoms.
    conservation_tol = float(getattr(config, "PACKMAN_CHARGE_CONSERVATION_TOL", 1.0e-8))
    if explicit_subsystem_mode:
        conservation_error = float(np.sum(full_charges[predict_indices]) - target_predicted_charge)
    else:
        conservation_error = float(np.sum(full_charges) - target_total_charge)
    if abs(conservation_error) > conservation_tol:
        raise RuntimeError(
            f"PACMAN charge update rejected: charge-conservation residual={conservation_error:.6e} e "
            f"exceeds tolerance={conservation_tol:.6e} e"
        )

    symbols_all = np.asarray(atoms.get_chemical_symbols())
    abs_limit = float(getattr(config, "CHARGE_ABSOLUTE_MAX", np.inf))
    if np.any(np.abs(full_charges) > abs_limit):
        idx_bad = int(np.argmax(np.abs(full_charges)))
        raise RuntimeError(
            f"PACMAN charge update rejected: |q|={abs(full_charges[idx_bad]):.6f} e on "
            f"atom {idx_bad + 1} ({symbols_all[idx_bad]}) exceeds CHARGE_ABSOLUTE_MAX={abs_limit:.6f} e"
        )

    bound_violations = []
    if bool(getattr(config, "CHARGE_ELEMENT_BOUNDS_ENABLED", True)):
        for elem, bounds in dict(getattr(config, "CHARGE_ELEMENT_BOUNDS", {})).items():
            lo, hi = float(bounds[0]), float(bounds[1])
            idx_elem = np.where(symbols_all == str(elem))[0]
            if len(idx_elem) == 0:
                continue
            bad = idx_elem[(full_charges[idx_elem] < lo) | (full_charges[idx_elem] > hi)]
            if len(bad):
                vals = full_charges[bad]
                bound_violations.append(
                    f"{elem}: n={len(bad)}, range=[{np.min(vals):.6f},{np.max(vals):.6f}], allowed=[{lo:.6f},{hi:.6f}]"
                )
    if bound_violations:
        violation_msg = "; ".join(bound_violations)
        if str(getattr(config, "CHARGE_ELEMENT_BOUND_ACTION", "reject")).lower() == "reject":
            raise RuntimeError(
                f"PACMAN charge update rejected: element charge bounds violated: {violation_msg}"
            )
        logger.warning("PACMAN element charge bounds violated: %s", violation_msg)

    # Diagnostic polarization metrics. Delta dipole is origin-independent because
    # the accepted correction conserves the relevant total charge.
    positions_z = np.asarray(atoms.get_positions(wrap=False), dtype=float)[:, 2]
    delta_dipole_z = float(np.sum((full_charges - old_charges) * positions_z))
    dipole_warn = float(getattr(config, "CHARGE_DIPOLE_Z_WARN_CHANGE", np.inf))
    if abs(delta_dipole_z) > dipole_warn:
        logger.warning("Large charge dipole-z change at step %s: %.6f e*A", step, delta_dipole_z)

    mol_ids_diag = atoms.arrays.get("original_mol", atoms.arrays.get("mol", None))
    max_mol_q_dev = 0.0
    if mol_ids_diag is not None:
        mol_ids_diag = np.asarray(mol_ids_diag, dtype=int)
        for mol_id in np.unique(mol_ids_diag):
            mi = np.where(mol_ids_diag == mol_id)[0]
            max_mol_q_dev = max(
                max_mol_q_dev,
                abs(float(np.sum(full_charges[mi] - fixed_reference[mi]))),
            )

    diag_file = str(getattr(config, "CHARGE_DIAGNOSTICS_FILE", "charge_diagnostics.tsv"))
    if diag_file:
        li = full_charges[symbols_all == "Li"]
        ff = full_charges[symbols_all == "F"]
        header = (
            "step\tmode\tn_pred\tQ_total\tQ_reference\tQ_pred\tQ_pred_target\t"
            "per_atom_shift\tmax_abs_dq\tsum_abs_dq\tdelta_dipole_z_eA\t"
            "max_abs_molecule_Q_deviation\tLi_min\tLi_mean\tLi_max\tF_min\tF_mean\tF_max\n"
        )
        row = (
            f"{int(step)}\t{mode}\t{len(predict_indices)}\t{np.sum(full_charges):.10f}\t"
            f"{np.sum(fixed_reference):.10f}\t{np.sum(full_charges[predict_indices]):.10f}\t"
            f"{target_predicted_charge:.10f}\t{per_atom_shift:.10f}\t{max_single:.10f}\t"
            f"{total_abs:.10f}\t{delta_dipole_z:.10f}\t{max_mol_q_dev:.10f}\t"
            f"{(np.min(li) if len(li) else np.nan):.10f}\t{(np.mean(li) if len(li) else np.nan):.10f}\t"
            f"{(np.max(li) if len(li) else np.nan):.10f}\t{(np.min(ff) if len(ff) else np.nan):.10f}\t"
            f"{(np.mean(ff) if len(ff) else np.nan):.10f}\t{(np.max(ff) if len(ff) else np.nan):.10f}\n"
        )
        write_header = not os.path.exists(diag_file) or os.path.getsize(diag_file) == 0
        with open(diag_file, "a", encoding="utf-8") as fh:
            if write_header:
                fh.write(header)
            fh.write(row)

    atoms.set_initial_charges(full_charges.copy())
    if update_mm_charges:
        atoms.arrays["mm_charges"] = full_charges.copy()
        print("  [SUCCESS] initial_charges and mm_charges updated")
    else:
        print("  [SUCCESS] initial_charges updated; mm_charges unchanged by request")

    # Charge-history output cadence.  The config name says "N updates", so
    # this counter is incremented only after a PACMAN update passes all safety
    # checks and reaches this point.  Do not use `step % every`: when
    # PACKMAN_UPDATE_FREQ is a multiple of `every` (e.g. 100 and 10), that would
    # accidentally save every PACMAN update.
    global _charge_history_update_counter
    _charge_history_update_counter += 1

    if save_to_file and bool(getattr(config, "SAVE_CHARGE_HISTORY", True)):
        every = max(int(getattr(config, "CHARGE_HISTORY_SAVE_EVERY_N_UPDATES", 1) or 1), 1)
        save_first = bool(getattr(config, "CHARGE_HISTORY_SAVE_FIRST_UPDATE", True))
        save_this_update = (
            (every <= 1)
            or ((_charge_history_update_counter % every) == 0)
            or (save_first and _charge_history_update_counter == 1)
        )

        if save_this_update:
            out_dir = getattr(config, "CHARGE_HISTORY_DIR", "charge_history")
            os.makedirs(out_dir, exist_ok=True)
            charge_file = os.path.join(
                out_dir,
                f"charges_update_{_charge_history_update_counter:06d}_step_{int(step):08d}.npy",
            )
            np.save(charge_file, full_charges)
            print(
                f"  [Output] charge history saved: {charge_file} "
                f"(accepted_update={_charge_history_update_counter}, every={every})"
            )
            keep_last = int(getattr(config, "CHARGE_HISTORY_KEEP_LAST", 0) or 0)
            if keep_last > 0:
                try:
                    files = sorted(
                        [
                            os.path.join(out_dir, x)
                            for x in os.listdir(out_dir)
                            if x.startswith("charges_update_") and x.endswith(".npy")
                        ],
                        key=os.path.getmtime,
                    )
                    for old_file in files[:-keep_last]:
                        os.remove(old_file)
                except Exception as exc:
                    logger.warning("Failed to cleanup charge history: %s", exc)
        else:
            print(
                f"  [Output] charge history skipped: accepted_update="
                f"{_charge_history_update_counter}, CHARGE_HISTORY_SAVE_EVERY_N_UPDATES={every}"
            )

    clear_memory_ultimate()
    return full_charges.copy()


def _get_field_charges(atoms: Atoms) -> np.ndarray:
    if bool(getattr(config, "CROSS_USE_CURRENT_MM_CHARGES", True)) and "mm_charges" in atoms.arrays:
        return atoms.arrays["mm_charges"].copy()
    return atoms.get_initial_charges().copy()


def calculate_electric_field_force(atoms: Atoms) -> np.ndarray:
    charges = _get_field_charges(atoms)
    scale = float(getattr(config, "E_FIELD_SCALE", 1.0))
    e_field = np.array(E_FIELD, dtype=float) * scale
    return charges[:, np.newaxis] * e_field[np.newaxis, :]


def calculate_electric_field_energy(atoms: Atoms) -> float:
    charges = _get_field_charges(atoms)
    positions = atoms.get_positions()
    scale = float(getattr(config, "E_FIELD_SCALE", 1.0))
    e_field = np.array(E_FIELD, dtype=float) * scale
    return float(-np.sum(charges * np.dot(positions, e_field)))
