"Evaluate full-system and subsystem MM energies and forces with LAMMPS."

import numpy as np
import config
import ctypes
import os
from ase import Atoms
from ase.calculators.lammpslib import LAMMPSlib
from config import *
from utils import rank
import logging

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


# Unit conversion factors (LAMMPS real units -> ASE)
KCALMOL_TO_EV = 0.0433641042591858
KCALMOL_PER_A_TO_EV_PER_A = KCALMOL_TO_EV


class LAMMPSCalculator:
    def __init__(
        self,
        full_data_file: str,
        full_ff_file: str,
        sub_data_file: str = "ml_subsystem.data",
        sub_ff_file: str = "ml_subsystem.ff",
    ):
        self.full_data_file = full_data_file
        self.full_ff_file = full_ff_file
        self.sub_data_file = sub_data_file
        self.sub_ff_file = sub_ff_file

        self.calc_full = None
        self.calc_sub = None
        self.n_atoms_full = 0
        self.n_atoms_sub = 0

        # Store cell for manual wrapping
        self.cell_full = None
        self.cell_sub = None
        self.origin_full = None
        self.origin_sub = None

        # Store the initial corrected positions to sync back to ASE
        self._initial_corrected_pos_full = None

        # [DIRECT-ORDER FIX] validation state for subsystem force/energy ordering
        self._sub_order_validated = False
        self._sub_validation_call = 0

        if rank == 0:
            logger.info("Initializing LAMMPS Calculator (MM CHARGE LOCKED MODE)")

    def _build_cmds(self, ff_file: str, is_full_system: bool) -> list:
        "Build cmds."
        if is_full_system:
            # Full System: Full long-range interactions
            cmds = [
                "bond_style      hybrid harmonic",
                "angle_style     hybrid harmonic",
                "dihedral_style  hybrid fourier",
                "pair_style      hybrid lj/cut/coul/long 8.0 12.0",
                "kspace_style    pppm 1e-4",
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
            cmds = [
                "bond_style      hybrid harmonic",
                "angle_style     hybrid harmonic",
                "dihedral_style  hybrid fourier",
                "pair_style      hybrid lj/cut/coul/cut 8.0 12.0",
                #                'kspace_style    ewald 1e-4',
                "pair_modify     mix arithmetic",
                "special_bonds   amber",
                f"include {ff_file}",
                "neigh_modify    delay 0 every 1 check yes",
                "comm_modify     cutoff 15.0",
                "timestep        0.5",
                "variable pe equal pe",
                "compute pe_atom all pe/atom",
            ]
        return cmds

    def _initialize_calc(self, data_file, ff_file, atoms_ref, name):
        if rank == 0:
            logger.info(f"Initializing LAMMPS for {name} system")

        n_atoms = len(atoms_ref)
        if name == "full":
            self.n_atoms_full = n_atoms
            self.cell_full = atoms_ref.get_cell().copy()
            self.origin_full = _read_orthorhombic_box_origin(data_file)
        else:
            self.n_atoms_sub = n_atoms
            self.cell_sub = atoms_ref.get_cell().copy()
            self.origin_sub = _read_orthorhombic_box_origin(data_file)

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

        # Read data file (one-time initialization)
        calc.lmp.command(f"read_data {data_file}")

        # [CRITICAL SYNC GUARD]
        # If ml_subsystem.data is stale, LAMMPS can read the old subsystem atom count
        # while main.py has already built atoms_sub from the new AP mask.  Stop here
        # with a clear error instead of continuing to a force-length mismatch.
        try:
            natoms_lmp = int(calc.lmp.extract_global("natoms", 0))
        except Exception:
            natoms_lmp = n_atoms
        if natoms_lmp != n_atoms:
            try:
                calc.lmp.close()
            except Exception:
                pass
            if name == "sub":
                self.calc_sub = None
                self.n_atoms_sub = 0
                self.cell_sub = None
                self._sub_order_validated = False
            raise RuntimeError(
                f"[LAMMPS Init Sync] {name} data file atom count mismatch: "
                f"LAMMPS read {natoms_lmp} atoms from {data_file}, "
                f"but ASE atoms_ref has {n_atoms}. "
                f"Regenerate ml_subsystem.data from the active AP mask before initializing LAMMPS."
            )

        calc.lmp.command("reset_atoms image all")

        if rank == 0:
            logger.info(f"  Executed ONE-TIME reset_atoms image all for {name} system")

        # Save corrected positions for full system
        if name == "full":
            corrected_pos_flat = np.array(calc.lmp.gather_atoms("x", 1, 3), dtype=np.float64)
            self._initial_corrected_pos_full = corrected_pos_flat.reshape(-1, 3)

        # Load force field
        for cmd in self._build_cmds(ff_file, is_full_system=(name == "full")):
            calc.lmp.command(cmd)

        # The data file may contain stale charges after an external restart or
        # restart validation reset. Scatter the authoritative ASE mm_charges into
        # this newly created LAMMPS instance and verify by gathering them back.
        self._scatter_and_verify_charges(calc, atoms_ref, name, verbose=(rank == 0))

        if rank == 0:
            logger.info(f"LAMMPS {name} system initialized successfully")

        return calc

    def reset_subsystem(self):
        "Reset subsystem."
        if self.calc_sub is not None:
            if rank == 0:
                logger.info("  [Reset] Closing previous subsystem LAMMPS calculator")

            try:
                self.calc_sub.lmp.close()
            except:
                pass

            del self.calc_sub
            self.calc_sub = None
            self.n_atoms_sub = 0
            self.cell_sub = None
            self.origin_sub = None
            self._sub_order_validated = False
            self._sub_validation_call = 0

    def get_initial_corrected_positions(self, name):
        if name == "full":
            return self._initial_corrected_pos_full
        return None

    def _manual_wrap_positions(self, pos, cell, origin):
        """Wrap positions into an orthorhombic LAMMPS box with nonzero lower bound."""
        origin = np.asarray(origin, dtype=float)
        inv_cell = np.linalg.inv(cell)
        frac = np.dot(np.asarray(pos, dtype=float) - origin, inv_cell)
        frac_wrapped = frac - np.floor(frac)
        return origin + np.dot(frac_wrapped, cell)

    def _scatter_coordinates_manually_wrapped(self, calc, atoms, name):
        """Scatter coordinates in input order after origin-aware wrapping."""
        pos_raw = atoms.get_positions(wrap=False).copy()
        if name == "full":
            cell, origin = self.cell_full, self.origin_full
        else:
            cell, origin = self.cell_sub, self.origin_sub
        pos_wrapped = self._manual_wrap_positions(pos_raw, cell, origin)
        pos_flat = pos_wrapped.ravel()
        c_double_array = ctypes.c_double * len(pos_flat)
        c_pos = c_double_array(*pos_flat)
        calc.lmp.scatter_atoms("x", 1, 3, c_pos)

    def _direct_gather_forces(self, calc):
        """
        [ORDER CRITICAL]
        Gather forces from LAMMPS.
        ORDER GUARANTEE: Forces are returned in the EXACT same order as
                         the atoms were scattered (i.e., the order of atoms_sub).
        """
        f_flat = np.array(calc.lmp.gather_atoms("f", 1, 3), dtype=np.float64)
        forces = f_flat.reshape(-1, 3)
        forces *= KCALMOL_PER_A_TO_EV_PER_A
        return forces

    def _extract_atomic_energies_ultimate(self, calc, natoms_expected, compute_id="pe_atom"):
        """
        Extract per-atom MM energies in the SAME LAMMPS internal/gather order
        used by gather_atoms('f') and gather_atoms('mol').

        This is critical for the existing force/energy remap below:
            lmp_pos -> main_idx from gather_atoms('mol')
            reordered_energies[ase_pos] = atomic_energies[lmp_pos]

        Therefore the fallback may dump "id c_pe_atom", but it must convert the
        id-sorted dump values back to LAMMPS internal/gather order before return.
        Returning id-sorted pe_atom directly would scramble E_MM_R1/E_MM_R2.
        """
        if rank != 0 or calc is None:
            return np.zeros(natoms_expected)

        # ---------- Path 1: original working path, extract_compute ----------
        try:
            natoms = int(calc.lmp.extract_global("natoms", 0))
            if natoms != int(natoms_expected):
                logger.warning(
                    f"Atom count mismatch in extractor: LAMMPS={natoms}, Expected={natoms_expected}"
                )

            pe_ptr = calc.lmp.extract_compute(compute_id, 1, 1)
            if pe_ptr is None:
                raise ValueError("extract_compute returned NULL")

            pe_array_c = np.ctypeslib.as_array(
                ctypes.cast(pe_ptr, ctypes.POINTER(ctypes.c_double)), shape=(natoms,)
            )

            pe_atom_ev = pe_array_c.copy() * KCALMOL_TO_EV

            # If nonzero, this is already in the same internal order as gather_atoms.
            if not np.allclose(pe_atom_ev, 0.0):
                return pe_atom_ev

            logger.warning("  [pe/atom] extract_compute returned all zeros; trying dump fallback.")

        except Exception as e:
            logger.warning(
                f"Ultimate extraction failed ({e}), trying FALLBACK (dump id c_pe_atom)..."
            )

        # ---------- Path 2: dump fallback, then convert id order -> internal order ----------
        dump_filename = f"tmp_pe_dump_{os.getpid()}_{id(calc)}.tmp"
        try:
            # dump is sorted by atom id for deterministic parsing
            calc.lmp.command(f"dump dump_pe_tmp all custom 1 {dump_filename} id c_{compute_id}")
            calc.lmp.command("dump_modify dump_pe_tmp sort id")
            calc.lmp.command("run 0 pre yes post yes")
            calc.lmp.command("undump dump_pe_tmp")

            # Build pe_by_id[atom_id - 1] from the dump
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
                    f"Fallback pe/atom dump missing {np.sum(~filled)} atoms; "
                    f"first missing atom ids: {missing.tolist()}"
                )

            # CRITICAL: convert atom-id order back to LAMMPS internal/gather order,
            # because the existing remap below indexes atomic_energies by lmp_pos.
            ids_internal = np.array(calc.lmp.gather_atoms("id", 0, 1), dtype=np.int64).reshape(-1)
            if len(ids_internal) != int(natoms_expected):
                logger.warning(
                    f"Fallback id-order conversion mismatch: len(ids_internal)={len(ids_internal)}, "
                    f"Expected={natoms_expected}. Returning id-order pe_atom as last resort."
                )
                return pe_by_id_kcal * KCALMOL_TO_EV

            pe_internal_kcal = np.zeros(int(natoms_expected), dtype=np.float64)
            for lmp_pos, atom_id in enumerate(ids_internal):
                idx = int(atom_id) - 1
                if 0 <= idx < int(natoms_expected):
                    pe_internal_kcal[lmp_pos] = pe_by_id_kcal[idx]

            logger.info("Fallback extraction successful.")
            return pe_internal_kcal * KCALMOL_TO_EV

        except Exception as e2:
            logger.critical(f"Fallback also failed: {e2}. Returning zeros.")
            import traceback

            traceback.print_exc()
            return np.zeros(int(natoms_expected), dtype=np.float64)

        finally:
            try:
                if os.path.exists(dump_filename):
                    os.remove(dump_filename)
            except Exception:
                pass

    def _scatter_and_verify_charges(
        self, calc, atoms: Atoms, name: str, verbose: bool = True
    ) -> bool:
        """Scatter authoritative ASE charges to one LAMMPS instance and verify them."""
        if rank != 0:
            return True
        charges = np.asarray(
            atoms.arrays.get("mm_charges", atoms.get_initial_charges()),
            dtype=np.float64,
        ).reshape(-1)
        try:
            natoms_lmp = int(calc.lmp.extract_global("natoms", 0))
        except Exception:
            natoms_lmp = len(charges)
        if natoms_lmp != len(charges):
            raise RuntimeError(
                f"[Charge Sync] {name} atom-count mismatch: LAMMPS={natoms_lmp}, charges={len(charges)}"
            )
        c_q = (ctypes.c_double * len(charges))(*charges.tolist())
        calc.lmp.scatter_atoms("q", 1, 1, c_q)
        gathered = np.asarray(calc.lmp.gather_atoms("q", 1, 1), dtype=np.float64).reshape(-1)
        if len(gathered) != len(charges):
            raise RuntimeError(
                f"[Charge Sync] {name} gathered charge length mismatch: {len(gathered)} vs {len(charges)}"
            )
        max_error = float(np.max(np.abs(gathered - charges))) if len(charges) else 0.0
        tol = float(getattr(config, "CHARGE_SYNC_VERIFY_TOL", 1.0e-8))
        if max_error > tol:
            msg = (
                f"[Charge Sync] {name} LAMMPS/ASE mismatch: max error={max_error:.6e} e "
                f"> tolerance={tol:.6e} e"
            )
            if bool(getattr(config, "CHARGE_SYNC_FATAL", True)):
                raise RuntimeError(msg)
            logger.warning(msg)
            return False
        if verbose:
            logger.info(f"  [Charge Sync] {name} charges synchronized; max error={max_error:.3e} e")
        return True

    def verify_charges(self, atoms: Atoms, name: str = "full") -> bool:
        """
        Verify that charges in LAMMPS match charges in the ASE Atoms object
        Returns True if charges match, False otherwise
        """
        if rank != 0:
            return True

        calc = self.calc_full if name == "full" else self.calc_sub
        if calc is None:
            return True

        try:
            # Read charges from LAMMPS
            q_lmp_flat = np.array(calc.lmp.gather_atoms("q", 1, 1), dtype=np.float64)
            q_lmp = q_lmp_flat.reshape(-1)

            # Read charges from ASE (prefer mm_charges, fall back to initial_charges)
            try:
                q_ase = atoms.arrays["mm_charges"].copy()
            except KeyError:
                q_ase = atoms.get_initial_charges().copy()

            # Calculate maximum error
            max_error = np.max(np.abs(q_lmp - q_ase))

            if max_error < 1e-6:
                logger.info(
                    f"  [Charge Verify] {name} system charges OK! Max error: {max_error:.10f} e"
                )
                return True
            else:
                logger.error(f"  [Charge Verify] {name} system charges MISMATCH!")
                logger.error(f"    Max error: {max_error:.10f} e")
                logger.error(f"    First 5 ASE charges: {q_ase[:5]}")
                logger.error(f"    First 5 LAMMPS charges: {q_lmp[:5]}")
                return False

        except Exception as e:
            logger.error(f"  [Charge Verify] Failed to verify charges: {e}")
            return False

    def update_full_system_charges(self, atoms: Atoms, verbose: bool = True) -> None:
        if rank != 0 or self.calc_full is None:
            return
        self._scatter_and_verify_charges(self.calc_full, atoms, "full", verbose=verbose)

    def update_subsystem_charges(self, atoms_sub: Atoms, verbose: bool = True) -> None:
        if rank != 0 or self.calc_sub is None:
            return
        self._scatter_and_verify_charges(self.calc_sub, atoms_sub, "sub", verbose=verbose)

    def calculate_full_system(self, atoms: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
        if rank != 0:
            return 0.0, np.zeros((self.n_atoms_full, 3)), np.zeros(self.n_atoms_full)

        if self.calc_full is None:
            self.calc_full = self._initialize_calc(
                self.full_data_file, self.full_ff_file, atoms, "full"
            )

        # Manual wrap, no image flags needed
        self._scatter_coordinates_manually_wrapped(self.calc_full, atoms, "full")

        self.calc_full.lmp.command("run 0 pre yes post yes")

        pe_lmp = self.calc_full.lmp.extract_variable("pe", None, 0)
        energy = pe_lmp * KCALMOL_TO_EV
        forces = self._direct_gather_forces(self.calc_full)

        self.calc_full.lmp.command("variable dummy equal c_pe_atom[1]")
        self.calc_full.lmp.extract_variable("dummy", None, 0)

        atomic_energies = self._extract_atomic_energies_ultimate(self.calc_full, self.n_atoms_full)

        return energy, forces, atomic_energies

    def _validate_subsystem_direct_order(
        self,
        atoms_sub: Atoms,
        forces: np.ndarray,
        atomic_energies: np.ndarray,
        energy: float,
    ) -> None:
        """Validate that LAMMPS subsystem force/pe_atom arrays are already in atoms_sub order.

        The old script tried to remap the raw arrays through the LAMMPS `mol` field.  Your
        strict F6751 test showed that the raw array position already matched atoms_sub, while
        the mol-field remap silently converted valid forces to zero.  This validator therefore
        checks the assumptions required by the direct-order path:
          1) lengths match atoms_sub;
          2) LAMMPS atom IDs are sequential 1..N, meaning raw gather order is the data-file
             order used to build atoms_sub;
          3) pe/atom sums to the subsystem total energy within tolerance.
        """
        if rank != 0:
            return

        n = len(atoms_sub)
        if forces.shape != (n, 3):
            raise RuntimeError(
                f"[MM Sub Validation] force shape mismatch: forces.shape={forces.shape}, atoms_sub={n}"
            )
        if len(atomic_energies) != n:
            raise RuntimeError(
                f"[MM Sub Validation] pe/atom length mismatch: len(pe_atom)={len(atomic_energies)}, atoms_sub={n}"
            )

        # With atom_modify sort 0 0 and subsystem data written in atoms_sub order, gather order
        # must be 1..N.  If this fails, direct-order return is unsafe and the run should stop.
        try:
            ids_lmp = np.array(self.calc_sub.lmp.gather_atoms("id", 0, 1), dtype=np.int64).reshape(
                -1
            )
            expected_ids = np.arange(1, n + 1, dtype=np.int64)
            if len(ids_lmp) != n or not np.array_equal(ids_lmp, expected_ids):
                bad = np.where(
                    ids_lmp[: min(len(ids_lmp), n)] != expected_ids[: min(len(ids_lmp), n)]
                )[0][:10]
                raise RuntimeError(
                    "[MM Sub Validation] LAMMPS gather order is not sequential 1..N. "
                    f"len(ids_lmp)={len(ids_lmp)}, atoms_sub={n}, first_bad_positions={bad.tolist()}, "
                    f"first_ids={ids_lmp[:10].tolist()}"
                )
        except Exception as exc:
            if bool(
                getattr(
                    __import__("config"),
                    "SUB_FORCE_RAISE_ON_ORDER_VALIDATION_FAIL",
                    True,
                )
            ):
                raise
            logger.warning(f"[MM Sub Validation] Could not strictly validate atom-id order: {exc}")

        pe_sum = float(np.sum(atomic_energies))
        tol_abs = float(getattr(__import__("config"), "SUB_ENERGY_SUM_TOL_ABS", 1.0e-4))
        tol_rel = float(getattr(__import__("config"), "SUB_ENERGY_SUM_TOL_REL", 1.0e-8))
        tol = max(tol_abs, tol_rel * max(1.0, abs(float(energy))))
        pe_err = abs(pe_sum - float(energy))
        if not np.allclose(atomic_energies, 0.0) and pe_err > tol:
            msg = (
                f"[MM Sub Validation] pe/atom sum mismatch: sum(pe_atom)={pe_sum:.10f} eV, "
                f"E_MM_sub={float(energy):.10f} eV, diff={pe_sum - float(energy):.3e} eV, tol={tol:.3e}"
            )
            if bool(getattr(__import__("config"), "SUB_ENERGY_RAISE_ON_SUM_MISMATCH", False)):
                raise RuntimeError(msg)
            logger.warning(msg + " ; rescaling pe/atom to conserve E_MM_sub.")

        max_f = float(np.max(np.linalg.norm(forces, axis=1))) if n else 0.0
        logger.info(
            f"[MM Sub Validation] DIRECT-ORDER force/energy return OK: atoms={n}, "
            f"max|F_sub|={max_f:.6e} eV/A, E_MM_sub={float(energy):.10f} eV, "
            f"sum(pe_atom)={pe_sum:.10f} eV, pe_err={pe_sum - float(energy):.3e} eV."
        )

    def calculate_subsystem(self, atoms_sub: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
        """
        Calculate subsystem MM energy/forces.

        **CRITICAL ORDER GUARANTEE**:
        1. Scatters coordinates in `atoms_sub` order.
        2. Uses raw gather order directly after validating that LAMMPS atom IDs are 1..N.
        3. Never remaps through the `mol` field; that path was proven to zero valid forces.
        """
        if rank != 0:
            return 0.0, np.zeros((self.n_atoms_sub, 3)), np.zeros(self.n_atoms_sub)

        if self.calc_sub is None:
            self.calc_sub = self._initialize_calc(
                self.sub_data_file, self.sub_ff_file, atoms_sub, "sub"
            )

        # Pass coordinates in atoms_sub order
        self._scatter_coordinates_manually_wrapped(self.calc_sub, atoms_sub, "sub")

        self.calc_sub.lmp.command("run 0 pre yes post yes")

        pe_lmp = self.calc_sub.lmp.extract_variable("pe", None, 0)
        energy = pe_lmp * KCALMOL_TO_EV

        # Gather forces: Order is LAMMPS internal order
        forces = self._direct_gather_forces(self.calc_sub)

        self.calc_sub.lmp.command("variable dummy equal c_pe_atom[1]")
        self.calc_sub.lmp.extract_variable("dummy", None, 0)

        atomic_energies = self._extract_atomic_energies_ultimate(self.calc_sub, self.n_atoms_sub)

        if np.allclose(atomic_energies, 0.0):
            if rank == 0:
                logger.warning("  pe/atom still unavailable, re-executing run 0...")
            self.calc_sub.lmp.command("run 0 pre yes post yes")
            atomic_energies = self._extract_atomic_energies_ultimate(
                self.calc_sub, self.n_atoms_sub
            )

        # [DIRECT-ORDER FIX] Return raw LAMMPS arrays directly.
        # The strict F6751 diagnosis showed that the raw gather_atoms('f') array already
        # follows atoms_sub order, while the old mol-field remap failed and silently wrote
        # zeros.  Therefore force and pe/atom are returned in direct order, with strong
        # validation during the first subsystem calculation.
        if len(forces) != len(atoms_sub):
            raise RuntimeError(
                f"[MM Sub] force length mismatch: len(forces)={len(forces)}, len(atoms_sub)={len(atoms_sub)}"
            )
        if len(atomic_energies) != len(atoms_sub):
            raise RuntimeError(
                f"[MM Sub] pe/atom length mismatch: len(pe_atom)={len(atomic_energies)}, len(atoms_sub)={len(atoms_sub)}"
            )

        if (
            bool(getattr(__import__("config"), "SUB_FORCE_VALIDATE_ON_FIRST_CALL", True))
            and not self._sub_order_validated
        ):
            self._validate_subsystem_direct_order(atoms_sub, forces, atomic_energies, energy)
            self._sub_order_validated = True

        # If pe/atom exists but tiny extraction mismatch remains, rescale it so that
        # sum(pe_atom) exactly equals the directly computed LAMMPS subsystem energy.
        if not np.allclose(atomic_energies, 0.0):
            pe_sum = float(np.sum(atomic_energies))
            if abs(pe_sum) > 1.0e-12:
                tol_abs = float(getattr(__import__("config"), "SUB_ENERGY_SUM_TOL_ABS", 1.0e-4))
                tol_rel = float(getattr(__import__("config"), "SUB_ENERGY_SUM_TOL_REL", 1.0e-8))
                if abs(pe_sum - float(energy)) > max(
                    tol_abs, tol_rel * max(1.0, abs(float(energy)))
                ):
                    atomic_energies = atomic_energies * (float(energy) / pe_sum)

        return energy, forces, atomic_energies
