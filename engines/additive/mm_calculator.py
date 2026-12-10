# -*- coding: utf-8 -*-
"Evaluate full-system and subsystem MM energies and forces with LAMMPS."

import config
import ctypes
import logging
import os

import numpy as np
from ase import Atoms
from ase.calculators.lammpslib import LAMMPSlib

from config import *
from utils import rank

logger = logging.getLogger(__name__)


def _read_orthorhombic_box_origin(data_file: str) -> np.ndarray:
    """Read xlo/ylo/zlo from a LAMMPS data file."""
    bounds = {}
    with open(data_file, "r", encoding="latin-1") as fh:
        for raw in fh:
            parts = raw.split()
            if len(parts) >= 4 and parts[-2:] == ["xlo", "xhi"]:
                bounds["xlo"] = float(parts[0])
            elif len(parts) >= 4 and parts[-2:] == ["ylo", "yhi"]:
                bounds["ylo"] = float(parts[0])
            elif len(parts) >= 4 and parts[-2:] == ["zlo", "zhi"]:
                bounds["zlo"] = float(parts[0])
            if len(bounds) == 3:
                break
    missing = {"xlo", "ylo", "zlo"} - set(bounds)
    if missing:
        raise RuntimeError(
            f"Cannot read box lower bounds from {data_file}: missing {sorted(missing)}"
        )
    return np.array([bounds["xlo"], bounds["ylo"], bounds["zlo"]], dtype=float)


def _convert_subsystem_ff_long_to_cut(ff_file: str) -> str:
    """Create a temporary subsystem FF file with lj/cut/coul/long replaced by lj/cut/coul/cut.

    The additive full system keeps long-range electrostatics.  Hybrid/MM-region
    subsystem calculators are local correction terms and therefore must not
    invoke kspace.  This mirrors the subtractive implementation while keeping
    the additive force remapping path unchanged.
    """
    try:
        disable = bool(getattr(config, "SUBSYSTEM_DISABLE_LONG_RANGE", True))
    except Exception:
        disable = True
    if not disable:
        return ff_file
    long_style = getattr(config, "SUBSYSTEM_LONG_STYLE", "lj/cut/coul/long")
    cut_style = getattr(config, "SUBSYSTEM_CUT_STYLE", "lj/cut/coul/cut")
    out_file = f"tmp_additive_cut_{os.path.basename(ff_file)}_{os.getpid()}_{id(ff_file)}.ff"
    try:
        with (
            open(ff_file, "r", encoding="latin-1") as fin,
            open(out_file, "w", encoding="latin-1") as fout,
        ):
            for line in fin:
                fout.write(line.replace(long_style, cut_style))
        logger.info(
            "  Converted subsystem force-field pair_coeff styles: %s -> %s",
            ff_file,
            out_file,
        )
        return out_file
    except Exception as exc:
        logger.warning(
            "  Failed to convert subsystem FF %s to coul/cut (%s); using original file.",
            ff_file,
            exc,
        )
        return ff_file


# Unit conversion factors (LAMMPS real units -> ASE)
KCALMOL_PER_A_TO_EV_PER_A = KCALMOL_TO_EV


class LAMMPSCalculator:
    def __init__(
        self,
        full_data_file: str,
        full_ff_file: str,
        hybrid_data_file: str = HYBRID_DATA_FILE,
        hybrid_ff_file: str = HYBRID_FORCE_FIELD_FILE,
        mm_region_data_file: str = MM_REGION_DATA_FILE,
        mm_region_ff_file: str = MM_REGION_FORCE_FIELD_FILE,
    ):
        self.full_data_file = full_data_file
        self.full_ff_file = full_ff_file
        self.hybrid_data_file = hybrid_data_file
        self.hybrid_ff_file = hybrid_ff_file
        self.mm_region_data_file = mm_region_data_file
        self.mm_region_ff_file = mm_region_ff_file

        self.calc_full = None
        self.calc_hybrid = None
        self.calc_mm_region = None

        self.n_atoms_full = 0
        self.n_atoms_hybrid = 0
        self.n_atoms_mm_region = 0

        self.cell_full = None
        self.cell_hybrid = None
        self.cell_mm_region = None
        self.origin_full = None
        self.origin_hybrid = None
        self.origin_mm_region = None

        self._initial_corrected_pos_full = None

        # Direct-order validation flags.  Subsystem data files are written in the
        # exact ASE slice order; with atom sorting disabled, gather_atoms('f') and
        # pe/atom are already aligned with atoms_hybrid/atoms_mm.  The old mol-field
        # remap is therefore intentionally disabled by default.
        self._hybrid_order_validated = False
        self._mm_region_order_validated = False

        if rank == 0:
            logger.info("Initializing additive LAMMPS calculator (Robust Index Mapping)")

    def _build_cmds(self, data_file: str, ff_file: str, is_full_system: bool = True):
        """Build LAMMPS command list.

        Full system: long-range electrostatics + kspace.
        Additive sub-calculators (hybrid and MM-region): short-range only.
        """
        if is_full_system:
            cmds = [
                "bond_style      hybrid harmonic",
                "angle_style     hybrid harmonic",
                "dihedral_style  hybrid fourier",
                "pair_style      hybrid lj/cut/coul/long 8.0 12.0",
                "kspace_style    ewald 1e-4",
                "pair_modify     mix arithmetic",
                "special_bonds   amber",
                f"include {ff_file}",
                "neigh_modify    delay 0 every 1 check yes",
                "comm_modify     cutoff 15.0",
                "timestep        0.5",
                "variable pe equal pe",
                "compute pe_atom all pe/atom",
            ]
        else:
            ff_file_cut = _convert_subsystem_ff_long_to_cut(ff_file)
            cmds = [
                "bond_style      hybrid harmonic",
                "angle_style     hybrid harmonic",
                "dihedral_style  hybrid fourier",
                "pair_style      hybrid lj/cut/coul/cut 8.0 12.0",
                "pair_modify     mix arithmetic",
                "special_bonds   amber",
                f"include {ff_file_cut}",
                "neigh_modify    delay 0 every 1 check yes",
                "comm_modify     cutoff 15.0",
                "timestep        0.5",
                "variable pe equal pe",
                "compute pe_atom all pe/atom",
            ]
        return cmds

    def _initialize_calc(self, data_file: str, ff_file: str, atoms_ref: Atoms, name: str):
        if rank != 0:
            return None

        if rank == 0:
            logger.info("Initializing LAMMPS for %s system", name)

        n_atoms = len(atoms_ref)
        if name == "full":
            self.n_atoms_full = n_atoms
            self.cell_full = atoms_ref.get_cell().copy()
            self.origin_full = _read_orthorhombic_box_origin(data_file)
        elif name == "hybrid":
            self.n_atoms_hybrid = n_atoms
            self.cell_hybrid = atoms_ref.get_cell().copy()
            self.origin_hybrid = _read_orthorhombic_box_origin(data_file)
        elif name == "mm_region":
            self.n_atoms_mm_region = n_atoms
            self.cell_mm_region = atoms_ref.get_cell().copy()
            self.origin_mm_region = _read_orthorhombic_box_origin(data_file)
        else:
            raise ValueError(f"Unknown LAMMPS calculator label: {name}")

        custom_lammps_header = [
            "units real",
            "atom_style full",
            "boundary p p p",
            "atom_modify map array sort 0 0",
        ]

        calc = LAMMPSlib(
            lmpcmds=[],
            lammps_header=custom_lammps_header,
            log_file=f"lammps_{name}_rank{rank}.log" if rank == 0 else None,
            keep_alive=True,
            create_box=False,
            create_atoms=False,
            boundary=False,
        )

        calc.start_lammps()
        calc.lmp.command("echo none")
        calc.lmp.command(f"read_data {data_file}")
        calc.lmp.command("reset_atoms image all")

        if rank == 0:
            logger.info("  Executed ONE-TIME reset_atoms image all for %s system", name)

        if name == "full":
            corrected_pos_flat = np.array(calc.lmp.gather_atoms("x", 1, 3), dtype=np.float64)
            self._initial_corrected_pos_full = corrected_pos_flat.reshape(-1, 3)

        for cmd in self._build_cmds(data_file, ff_file, is_full_system=(name == "full")):
            calc.lmp.command(cmd)

        if rank == 0:
            logger.info("LAMMPS %s system initialized successfully", name)

        return calc

    def get_initial_corrected_positions(self, name: str):
        if name == "full":
            return self._initial_corrected_pos_full
        return None

    def _get_cell_for_system(self, name: str):
        if name == "full":
            return self.cell_full
        if name == "hybrid":
            return self.cell_hybrid
        if name == "mm_region":
            return self.cell_mm_region
        raise ValueError(f"Unknown cell request: {name}")

    def _get_origin_for_system(self, name: str):
        if name == "full":
            return self.origin_full
        if name == "hybrid":
            return self.origin_hybrid
        if name == "mm_region":
            return self.origin_mm_region
        raise ValueError(f"Unknown origin request: {name}")

    def _manual_wrap_positions(self, pos, cell, origin):
        """Wrap coordinates into a LAMMPS box with a nonzero lower bound."""
        origin = np.asarray(origin, dtype=float)
        inv_cell = np.linalg.inv(cell)
        frac = np.dot(np.asarray(pos, dtype=float) - origin, inv_cell)
        frac_wrapped = frac - np.floor(frac)
        return origin + np.dot(frac_wrapped, cell)

    def _scatter_coordinates_manually_wrapped(self, calc, atoms: Atoms, name: str):
        """Scatter coordinates after wrapping with the data-file box origin."""
        pos_raw = atoms.get_positions(wrap=False).copy()
        cell = self._get_cell_for_system(name)
        origin = self._get_origin_for_system(name)
        pos_wrapped = self._manual_wrap_positions(pos_raw, cell, origin)

        pos_flat = pos_wrapped.ravel()
        c_double_array = ctypes.c_double * len(pos_flat)
        c_pos = c_double_array(*pos_flat)
        calc.lmp.scatter_atoms("x", 1, 3, c_pos)

    @staticmethod
    def _get_mm_charges(atoms: Atoms) -> np.ndarray:
        if "mm_charges" in atoms.arrays:
            return np.asarray(atoms.arrays["mm_charges"], dtype=float)
        try:
            return np.asarray(atoms.get_initial_charges(), dtype=float)
        except Exception:
            return np.zeros(len(atoms), dtype=float)

    def _scatter_charges(self, calc, atoms: Atoms):
        charges = self._get_mm_charges(atoms).ravel()
        c_double_array = ctypes.c_double * len(charges)
        c_q = c_double_array(*charges)
        calc.lmp.scatter_atoms("q", 1, 1, c_q)

    def _direct_gather_forces(self, calc) -> np.ndarray:
        f_flat = np.array(calc.lmp.gather_atoms("f", 1, 3), dtype=np.float64)
        forces = f_flat.reshape(-1, 3)
        forces *= KCALMOL_PER_A_TO_EV_PER_A
        return forces

    def _extract_atomic_energies_ultimate(
        self, calc, natoms_expected: int, compute_id: str = "pe_atom"
    ):
        """Extract per-atom potential energies in LAMMPS internal/gather order.

        Important: the dump fallback writes `id c_pe_atom` sorted by atom id.  The
        existing additive force/energy remapping below consumes arrays in LAMMPS
        internal order (`gather_atoms` order), so the id-sorted dump values are
        converted back to internal order before returning.  This is the key point
        that prevents correct forces but scrambled per-atom energies.
        """
        if rank != 0 or calc is None:
            return np.zeros(int(natoms_expected), dtype=np.float64)

        try:
            natoms = int(calc.lmp.extract_global("natoms", 0))
            if natoms != int(natoms_expected):
                logger.warning(
                    "Atom count mismatch in extractor: LAMMPS=%s, Expected=%s",
                    natoms,
                    natoms_expected,
                )

            pe_ptr = calc.lmp.extract_compute(compute_id, 1, 1)
            if pe_ptr is None:
                raise ValueError("extract_compute returned NULL")

            pe_array_c = np.ctypeslib.as_array(
                ctypes.cast(pe_ptr, ctypes.POINTER(ctypes.c_double)),
                shape=(natoms,),
            )
            pe_atom_ev = pe_array_c.copy() * KCALMOL_TO_EV
            if not np.allclose(pe_atom_ev, 0.0):
                return pe_atom_ev
            logger.warning("  [pe/atom] extract_compute returned all zeros; trying dump fallback.")
        except Exception as exc:
            logger.warning("Ultimate extraction failed (%s), trying dump fallback...", exc)

        dump_filename = f"tmp_pe_dump_additive_{os.getpid()}_{id(calc)}.tmp"
        try:
            calc.lmp.command(f"dump dump_pe_tmp all custom 1 {dump_filename} id c_{compute_id}")
            calc.lmp.command("dump_modify dump_pe_tmp sort id")
            calc.lmp.command("run 0 pre yes post yes")
            calc.lmp.command("undump dump_pe_tmp")

            pe_by_id_kcal = np.zeros(int(natoms_expected), dtype=np.float64)
            filled = np.zeros(int(natoms_expected), dtype=bool)
            with open(dump_filename, "r", encoding="latin-1") as fh:
                for line in fh:
                    s = line.strip()
                    if not s or s.startswith("ITEM:") or s.startswith("#"):
                        continue
                    parts = s.split()
                    if len(parts) < 2:
                        continue
                    try:
                        atom_id = int(float(parts[0]))
                        pe_kcal = float(parts[1])
                    except ValueError:
                        continue
                    idx = atom_id - 1
                    if 0 <= idx < int(natoms_expected):
                        pe_by_id_kcal[idx] = pe_kcal
                        filled[idx] = True

            if not np.any(filled):
                raise RuntimeError("dump fallback produced no numeric id/c_pe_atom rows")
            if not np.all(filled):
                missing = np.where(~filled)[0][:10] + 1
                logger.warning(
                    "Fallback pe/atom dump missing %s atoms; first missing atom ids: %s",
                    int(np.sum(~filled)),
                    missing.tolist(),
                )

            ids_internal = np.array(calc.lmp.gather_atoms("id", 0, 1), dtype=np.int64).reshape(-1)
            if len(ids_internal) != int(natoms_expected):
                logger.warning(
                    "Fallback id-order conversion mismatch: len(ids_internal)=%s, Expected=%s. Returning id order as last resort.",
                    len(ids_internal),
                    natoms_expected,
                )
                return pe_by_id_kcal * KCALMOL_TO_EV

            pe_internal_kcal = np.zeros(int(natoms_expected), dtype=np.float64)
            for lmp_pos, atom_id in enumerate(ids_internal):
                idx = int(atom_id) - 1
                if 0 <= idx < int(natoms_expected):
                    pe_internal_kcal[lmp_pos] = pe_by_id_kcal[idx]
            logger.info("Fallback extraction successful.")
            return pe_internal_kcal * KCALMOL_TO_EV
        except Exception as exc_fallback:
            logger.critical("Fallback also failed: %s. Returning zeros.", exc_fallback)
            import traceback

            traceback.print_exc()
            return np.zeros(int(natoms_expected), dtype=np.float64)
        finally:
            try:
                if os.path.exists(dump_filename):
                    os.remove(dump_filename)
            except Exception:
                pass

    def _validate_direct_order(
        self,
        calc,
        atoms_sub: Atoms,
        forces: np.ndarray,
        atomic_energies: np.ndarray,
        energy: float,
        label: str,
    ) -> None:
        """Validate the direct-order subsystem mapping used by the subtractive script.

        The subsystem data writers preserve the order of atoms_sub.  With
        ``atom_modify sort 0 0`` in LAMMPS, raw ``gather_atoms('f')`` and
        ``extract_compute(pe_atom)`` arrays are already in this same order.
        Therefore we must not remap through the LAMMPS molecule column, because
        molecule IDs are physical molecule IDs rather than a guaranteed global
        atom-index map.
        """
        if rank != 0:
            return
        n = len(atoms_sub)
        if forces.shape != (n, 3):
            raise RuntimeError(
                f"[{label} Validation] force shape mismatch: forces.shape={forces.shape}, atoms={n}"
            )
        if len(atomic_energies) != n:
            raise RuntimeError(
                f"[{label} Validation] pe/atom length mismatch: len(pe_atom)={len(atomic_energies)}, atoms={n}"
            )
        try:
            ids_lmp = np.array(calc.lmp.gather_atoms("id", 0, 1), dtype=np.int64).reshape(-1)
            expected_ids = np.arange(1, n + 1, dtype=np.int64)
            if len(ids_lmp) != n or not np.array_equal(ids_lmp, expected_ids):
                bad = np.where(
                    ids_lmp[: min(len(ids_lmp), n)] != expected_ids[: min(len(ids_lmp), n)]
                )[0][:10]
                raise RuntimeError(
                    f"[{label} Validation] LAMMPS gather order is not sequential 1..N; "
                    f"len(ids_lmp)={len(ids_lmp)}, atoms={n}, first_bad_positions={bad.tolist()}, "
                    f"first_ids={ids_lmp[:10].tolist()}"
                )
        except Exception as exc:
            if bool(getattr(config, "SUB_FORCE_RAISE_ON_ORDER_VALIDATION_FAIL", True)):
                raise
            logger.warning(
                "[%s Validation] Could not strictly validate atom-id order: %s",
                label,
                exc,
            )

        pe_sum = float(np.sum(atomic_energies))
        tol_abs = float(getattr(config, "SUB_ENERGY_SUM_TOL_ABS", 1.0e-4))
        tol_rel = float(getattr(config, "SUB_ENERGY_SUM_TOL_REL", 1.0e-8))
        tol = max(tol_abs, tol_rel * max(1.0, abs(float(energy))))
        pe_err = pe_sum - float(energy)
        if not np.allclose(atomic_energies, 0.0) and abs(pe_err) > tol:
            msg = (
                f"[{label} Validation] pe/atom sum mismatch: sum(pe_atom)={pe_sum:.10f} eV, "
                f"E={float(energy):.10f} eV, diff={pe_err:.3e} eV, tol={tol:.3e}"
            )
            if bool(getattr(config, "SUB_ENERGY_RAISE_ON_SUM_MISMATCH", False)):
                raise RuntimeError(msg)
            logger.warning(msg + " ; pe/atom will be rescaled to conserve the LAMMPS total energy.")
        max_f = float(np.max(np.linalg.norm(forces, axis=1))) if n else 0.0
        logger.info(
            "[%s Validation] DIRECT-ORDER return OK: atoms=%d, max|F|=%.6e eV/A, E=%.10f eV, sum(pe_atom)=%.10f eV, pe_err=%.3e eV.",
            label,
            n,
            max_f,
            float(energy),
            pe_sum,
            pe_err,
        )

    def _finalize_direct_order_outputs(
        self,
        calc,
        atoms_sub: Atoms,
        forces: np.ndarray,
        atomic_energies: np.ndarray,
        energy: float,
        label: str,
        validate_attr: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return raw subsystem outputs in atoms_sub order, matching the subtractive path."""
        if len(forces) != len(atoms_sub):
            raise RuntimeError(
                f"[{label}] force length mismatch: len(forces)={len(forces)}, len(atoms)={len(atoms_sub)}"
            )
        if len(atomic_energies) != len(atoms_sub):
            raise RuntimeError(
                f"[{label}] pe/atom length mismatch: len(pe_atom)={len(atomic_energies)}, len(atoms)={len(atoms_sub)}"
            )

        if bool(getattr(config, "SUB_FORCE_VALIDATE_ON_FIRST_CALL", True)) and not getattr(
            self, validate_attr
        ):
            self._validate_direct_order(calc, atoms_sub, forces, atomic_energies, energy, label)
            setattr(self, validate_attr, True)

        # If the per-atom energy is available but differs slightly from the total
        # LAMMPS pe, rescale only the per-atom partition.  Forces are never remapped
        # or rescaled here.
        if not np.allclose(atomic_energies, 0.0):
            pe_sum = float(np.sum(atomic_energies))
            if abs(pe_sum) > 1.0e-12:
                tol_abs = float(getattr(config, "SUB_ENERGY_SUM_TOL_ABS", 1.0e-4))
                tol_rel = float(getattr(config, "SUB_ENERGY_SUM_TOL_REL", 1.0e-8))
                if abs(pe_sum - float(energy)) > max(
                    tol_abs, tol_rel * max(1.0, abs(float(energy)))
                ):
                    atomic_energies = atomic_energies * (float(energy) / pe_sum)
        return forces, atomic_energies

    def calculate_full_system(self, atoms: Atoms):
        if rank != 0:
            return 0.0, np.zeros((self.n_atoms_full, 3)), np.zeros(self.n_atoms_full)
        if len(atoms) == 0:
            return 0.0, np.zeros((0, 3)), np.zeros(0)

        if self.calc_full is None:
            self.calc_full = self._initialize_calc(
                self.full_data_file, self.full_ff_file, atoms, "full"
            )

        self._scatter_coordinates_manually_wrapped(self.calc_full, atoms, "full")
        self._scatter_charges(self.calc_full, atoms)
        self.calc_full.lmp.command("run 0 pre yes post yes")

        energy = self.calc_full.lmp.extract_variable("pe", None, 0) * KCALMOL_TO_EV
        forces = self._direct_gather_forces(self.calc_full)
        self.calc_full.lmp.command("variable dummy equal c_pe_atom[1]")
        self.calc_full.lmp.extract_variable("dummy", None, 0)
        atomic_energies = self._extract_atomic_energies_ultimate(self.calc_full, self.n_atoms_full)
        if np.allclose(atomic_energies, 0.0):
            self.calc_full.lmp.command("run 0 pre yes post yes")
            atomic_energies = self._extract_atomic_energies_ultimate(
                self.calc_full, self.n_atoms_full
            )
        return energy, forces, atomic_energies

    def calculate_subsystem(self, atoms_sub: Atoms):
        if rank != 0:
            return (
                0.0,
                np.zeros((self.n_atoms_hybrid, 3)),
                np.zeros(self.n_atoms_hybrid),
            )
        if len(atoms_sub) == 0:
            return 0.0, np.zeros((0, 3)), np.zeros(0)

        if self.calc_hybrid is None:
            self.calc_hybrid = self._initialize_calc(
                self.hybrid_data_file,
                self.hybrid_ff_file,
                atoms_sub,
                "hybrid",
            )

        self._scatter_coordinates_manually_wrapped(self.calc_hybrid, atoms_sub, "hybrid")
        self._scatter_charges(self.calc_hybrid, atoms_sub)
        self.calc_hybrid.lmp.command("run 0 pre yes post yes")

        energy = self.calc_hybrid.lmp.extract_variable("pe", None, 0) * KCALMOL_TO_EV
        forces = self._direct_gather_forces(self.calc_hybrid)
        self.calc_hybrid.lmp.command("variable dummy equal c_pe_atom[1]")
        self.calc_hybrid.lmp.extract_variable("dummy", None, 0)
        atomic_energies = self._extract_atomic_energies_ultimate(
            self.calc_hybrid, self.n_atoms_hybrid
        )
        if np.allclose(atomic_energies, 0.0):
            logger.warning("  [MM Hybrid] pe/atom still unavailable, re-executing run 0...")
            self.calc_hybrid.lmp.command("run 0 pre yes post yes")
            atomic_energies = self._extract_atomic_energies_ultimate(
                self.calc_hybrid, self.n_atoms_hybrid
            )

        forces, atomic_energies = self._finalize_direct_order_outputs(
            self.calc_hybrid,
            atoms_sub,
            forces,
            atomic_energies,
            energy,
            "MM Hybrid",
            "_hybrid_order_validated",
        )
        return energy, forces, atomic_energies

    def calculate_mm_region(self, atoms_mm: Atoms):
        if rank != 0:
            return (
                0.0,
                np.zeros((self.n_atoms_mm_region, 3)),
                np.zeros(self.n_atoms_mm_region),
            )
        if len(atoms_mm) == 0:
            return 0.0, np.zeros((0, 3)), np.zeros(0)

        if self.calc_mm_region is None:
            self.calc_mm_region = self._initialize_calc(
                self.mm_region_data_file,
                self.mm_region_ff_file,
                atoms_mm,
                "mm_region",
            )

        self._scatter_coordinates_manually_wrapped(self.calc_mm_region, atoms_mm, "mm_region")
        self._scatter_charges(self.calc_mm_region, atoms_mm)
        self.calc_mm_region.lmp.command("run 0 pre yes post yes")

        energy = self.calc_mm_region.lmp.extract_variable("pe", None, 0) * KCALMOL_TO_EV
        forces = self._direct_gather_forces(self.calc_mm_region)
        self.calc_mm_region.lmp.command("variable dummy equal c_pe_atom[1]")
        self.calc_mm_region.lmp.extract_variable("dummy", None, 0)
        atomic_energies = self._extract_atomic_energies_ultimate(
            self.calc_mm_region, self.n_atoms_mm_region
        )
        if np.allclose(atomic_energies, 0.0):
            logger.warning("  [MM Region] pe/atom still unavailable, re-executing run 0...")
            self.calc_mm_region.lmp.command("run 0 pre yes post yes")
            atomic_energies = self._extract_atomic_energies_ultimate(
                self.calc_mm_region, self.n_atoms_mm_region
            )

        forces, atomic_energies = self._finalize_direct_order_outputs(
            self.calc_mm_region,
            atoms_mm,
            forces,
            atomic_energies,
            energy,
            "MM Region",
            "_mm_region_order_validated",
        )
        return energy, forces, atomic_energies

    def update_full_system_charges(self, atoms: Atoms, verbose: bool = True):
        if rank == 0 and verbose:
            logger.info("Refreshing full-system MM charges in LAMMPS")
        if rank == 0 and self.calc_full is not None:
            self._scatter_charges(self.calc_full, atoms)

    def update_subsystem_charges(self, atoms_sub: Atoms):
        if rank == 0 and self.calc_hybrid is not None:
            self._scatter_charges(self.calc_hybrid, atoms_sub)

    def update_mm_region_charges(self, atoms_mm: Atoms):
        if rank == 0 and self.calc_mm_region is not None:
            self._scatter_charges(self.calc_mm_region, atoms_mm)
