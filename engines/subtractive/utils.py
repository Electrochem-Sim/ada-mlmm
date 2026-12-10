# -*- coding: utf-8 -*-
"Read topology, select complete molecules, compute adaptive weights and update charges."

import numpy as np
import sys
import os

os.environ.setdefault("PACMAN_FORCE_CPU", "1")
import importlib.util
import logging
import torch
import gc
import multiprocessing as mp
import queue
import time
import atexit
import traceback
from ase import Atoms
from ase.io.lammpsdata import read_lammps_data
import config
from config import *

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
_charge_history_update_counter = 0


# Centralized in config.py so a system-specific LAMMPS type order can be changed
# without editing utils.py / ml_calculator.py.
FORCE_LAMMPS_TYPE_TO_ELEMENT = dict(
    getattr(
        config,
        "FORCE_LAMMPS_TYPE_TO_ELEMENT",
        {
            1: "C",
            2: "C",
            3: "C",
            4: "O",
            5: "H",
            6: "H",
            7: "C",
            8: "H",
            9: "C",
            10: "N",
            11: "F",
            12: "N",
            13: "S",
            14: "S",
            15: "O",
            16: "F",
            17: "Li",
        },
    )
)


_global_correct_symbols = None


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
    if size > 1:
        raise RuntimeError(
            "This AP-ML/MM Python driver is not multi-rank safe: MACE/PACMAN states and "
            "dynamic charges are not broadcast across mpi4py ranks. Run exactly one Python "
            "process; use the configured CPU threads and one GPU within that process."
        )
except ImportError:
    comm = DummyMPIComm()
    rank = 0
    size = 1


def get_global_correct_symbols():
    "Get global correct symbols."
    global _global_correct_symbols
    return _global_correct_symbols.copy() if _global_correct_symbols is not None else None


def set_global_correct_symbols(symbols):
    "Set global correct symbols."
    global _global_correct_symbols
    _global_correct_symbols = np.array(symbols).copy()
    if rank == 0:
        logger.info(f"Validated global symbols for {len(_global_correct_symbols)} atoms")


def get_subsystem_correct_symbols(main_system_indices):
    "Get subsystem correct symbols."
    global _global_correct_symbols
    if _global_correct_symbols is None:
        return None
    return _global_correct_symbols[main_system_indices].copy()


# PACMAN Charge Model Initialization
PMCHARGE_AVAILABLE = False
pmcharge = None
chkpt = None
# PACMAN device is controlled by PACKMAN_FORCE_CPU. CPU is recommended so MACE
# keeps exclusive GPU access, but setting False genuinely enables CUDA when available.
_device_pm_force_cpu = bool(getattr(config, "PACKMAN_FORCE_CPU", True))
device_pm = torch.device(
    "cpu" if _device_pm_force_cpu else ("cuda" if torch.cuda.is_available() else "cpu")
)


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
    global pmcharge, chkpt, PMCHARGE_AVAILABLE
    if rank != 0:
        return

    print("\n" + "=" * 60)
    print(f"Initializing PMCharge Library (device={device_pm})")
    print("=" * 60)

    pacman_root = str(getattr(config, "PACMAN_ROOT", "external/PACMAN-charge"))
    if pacman_root not in sys.path:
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
    logger.info(f"Using device for PMCharge: {device_pm}; PACKMAN_FORCE_CPU={_device_pm_force_cpu}")

    try:
        # Load model with weights_only=True for security and memory efficiency
        chkpt = torch.load(PMCHARGE_MODEL_PATH, map_location=device_pm, weights_only=True)

        if hasattr(chkpt, "model"):
            chkpt.model = chkpt.model.to(device_pm)
            chkpt.model.eval()
            for param in chkpt.model.parameters():
                param.requires_grad = False

        print(f"PMCharge model loaded successfully on {device_pm}")
    except Exception as e:
        logger.error(f"Failed to load PMCharge model: {e}")
        PMCHARGE_AVAILABLE = False


# In persistent-worker mode the PACMAN model is loaded inside a long-lived
# child process, not in the MD process.  This avoids accumulating PACMAN/PyTorch
# CPU memory in the main MD process while avoiding the high cost of starting a
# fresh child for every charge update.
if rank == 0:
    _packman_mode_at_import = str(getattr(config, "PACKMAN_PREDICT_MODE", "direct")).lower()
    if _packman_mode_at_import in ("worker", "persistent_worker"):
        PMCHARGE_AVAILABLE = True
        logger.info(
            "PMCharge persistent-worker mode enabled: main MD process will not "
            "load the PACMAN model; the worker loads it once and is recycled."
        )
    else:
        _initialize_pmcharge()


# Persistent PACMAN worker process
_packman_worker_proc = None
_packman_worker_task_q = None
_packman_worker_result_q = None
_packman_worker_jobs_done = 0
_packman_worker_job_id = 0


def _get_process_rss_mb(pid: int = None) -> float:
    """Return RSS memory in MB for current process or a specific Linux pid."""
    try:
        if pid is None:
            pid = os.getpid()
        status_file = f"/proc/{int(pid)}/status"
        with open(status_file, "r", encoding="latin-1") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def _packman_worker_cpu_cleanup() -> None:
    """CPU-only cleanup for PACMAN worker; avoid touching CUDA from a worker process."""
    try:
        for _ in range(2):
            gc.collect(generation=2)
    except Exception:
        pass


def _force_packman_cpu_runtime() -> None:
    """Configure the PACMAN child process according to PACKMAN_FORCE_CPU."""
    force_cpu = bool(getattr(config, "PACKMAN_FORCE_CPU", True))
    os.environ["PACMAN_FORCE_CPU"] = "1" if force_cpu else "0"
    if not force_cpu:
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PACKMAN_SKIP_CUDA_CLEANUP"] = "1"
    try:
        torch.cuda.is_available = lambda: False
    except Exception:
        pass
    try:
        if pmcharge is not None:
            if hasattr(pmcharge, "torch"):
                pmcharge.torch.cuda.is_available = lambda: False
            if hasattr(pmcharge, "device"):
                pmcharge.device = torch.device("cpu")
    except Exception:
        pass


def _packman_worker_initialize_model() -> None:
    """Initialize PMCharge inside the worker process if it is not loaded yet."""
    global pmcharge, chkpt, PMCHARGE_AVAILABLE
    _force_packman_cpu_runtime()

    if PMCHARGE_AVAILABLE and pmcharge is not None and chkpt is not None:
        try:
            if hasattr(chkpt, "model"):
                chkpt.model.eval()
            return
        except Exception:
            pass

    PMCHARGE_AVAILABLE = False
    pmcharge = None
    chkpt = None

    pacman_root = str(getattr(config, "PACMAN_ROOT", "external/PACMAN-charge"))
    if pacman_root not in sys.path:
        sys.path.append(pacman_root)

    pmcharge = _load_pmcharge_module(pacman_root)
    PMCHARGE_AVAILABLE = True

    if not os.path.exists(PMCHARGE_ATOM_INIT):
        raise RuntimeError(f"atom_init.json not found: {PMCHARGE_ATOM_INIT}")
    if not os.path.exists(PMCHARGE_MODEL_PATH):
        raise RuntimeError(f"PACMAN model not found: {PMCHARGE_MODEL_PATH}")

    chkpt = torch.load(PMCHARGE_MODEL_PATH, map_location=device_pm, weights_only=True)
    if hasattr(chkpt, "model"):
        chkpt.model = chkpt.model.to(device_pm)
        chkpt.model.eval()
        for param in chkpt.model.parameters():
            param.requires_grad = False


def _packman_worker_loop(task_q, result_q):
    """Long-lived PACMAN worker.  It loads the model once, predicts many times, then exits on request."""
    _force_packman_cpu_runtime()
    try:
        torch.set_num_threads(int(getattr(config, "PACKMAN_WORKER_TORCH_THREADS", 1)))
    except Exception:
        pass

    try:
        _packman_worker_initialize_model()
        result_q.put(("ready", os.getpid(), _get_process_rss_mb()))
    except Exception as exc:
        result_q.put(("init_error", repr(exc), traceback.format_exc()))
        return

    jobs_done = 0
    while True:
        try:
            task = task_q.get()
        except (EOFError, KeyboardInterrupt):
            break

        if task is None:
            break

        command = task[0]
        if command == "stop":
            break

        if command != "predict":
            result_q.put(("error", None, f"Unknown worker command: {command}", ""))
            continue

        _, job_id, atoms_predict = task
        try:
            with torch.inference_mode():
                if hasattr(chkpt, "model"):
                    chkpt.model.eval()
                charges = pmcharge.predict(atoms=atoms_predict, charge_type="DDEC6", chkpt=chkpt)
                charges = np.asarray(charges, dtype=np.float64)

            jobs_done += 1
            # Clear temporary references inside the worker, but keep the model loaded.
            try:
                del atoms_predict
            except Exception:
                pass
            _packman_worker_cpu_cleanup()

            result_q.put(("ok", job_id, charges, jobs_done, _get_process_rss_mb()))
        except Exception as exc:
            result_q.put(("error", job_id, repr(exc), traceback.format_exc()))

    try:
        _packman_worker_cpu_cleanup()
    except Exception:
        pass


def _stop_packman_worker(reason: str = "requested") -> None:
    """Stop the persistent PACMAN worker, if any."""
    global \
        _packman_worker_proc, \
        _packman_worker_task_q, \
        _packman_worker_result_q, \
        _packman_worker_jobs_done

    proc = _packman_worker_proc
    task_q = _packman_worker_task_q
    if proc is not None:
        try:
            if task_q is not None:
                task_q.put(("stop", reason))
        except Exception:
            pass
        try:
            proc.join(timeout=5.0)
        except Exception:
            pass
        if getattr(proc, "is_alive", lambda: False)():
            try:
                proc.terminate()
                proc.join(timeout=5.0)
            except Exception:
                pass
            if getattr(proc, "is_alive", lambda: False)():
                try:
                    proc.kill()
                except Exception:
                    pass
    _packman_worker_proc = None
    _packman_worker_task_q = None
    _packman_worker_result_q = None
    _packman_worker_jobs_done = 0


atexit.register(_stop_packman_worker)


def _ensure_packman_worker_started() -> None:
    """Start the persistent worker if it is not alive."""
    global \
        _packman_worker_proc, \
        _packman_worker_task_q, \
        _packman_worker_result_q, \
        _packman_worker_jobs_done

    if _packman_worker_proc is not None and _packman_worker_proc.is_alive():
        return

    _stop_packman_worker("restart-before-start")

    start_method = str(getattr(config, "PACKMAN_WORKER_START_METHOD", "spawn")).lower()
    if start_method not in ("spawn", "fork", "forkserver"):
        start_method = "spawn"
    ctx = mp.get_context(start_method)
    _packman_worker_task_q = ctx.Queue(maxsize=2)
    _packman_worker_result_q = ctx.Queue(maxsize=2)
    _packman_worker_proc = ctx.Process(
        target=_packman_worker_loop,
        args=(_packman_worker_task_q, _packman_worker_result_q),
        daemon=True,
        name="PACMANChargeWorker",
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
        logger.info(f"[PACMAN Worker] started pid={pid}, RSS={rss:.1f} MB, method={start_method}")


def _predict_charges_with_packman_worker(atoms_predict: Atoms, step: int = 0) -> np.ndarray:
    """Predict charges using a persistent PACMAN worker and recycle it periodically."""
    global _packman_worker_job_id, _packman_worker_jobs_done

    _ensure_packman_worker_started()
    _packman_worker_job_id += 1
    job_id = _packman_worker_job_id

    timeout = float(getattr(config, "PACKMAN_WORKER_PREDICT_TIMEOUT", 1800.0))
    _packman_worker_task_q.put(("predict", job_id, atoms_predict))

    try:
        result = _packman_worker_result_q.get(timeout=timeout)
    except queue.Empty as exc:
        _stop_packman_worker("predict-timeout")
        raise RuntimeError(
            f"PACMAN worker prediction timeout at step {step} after {timeout} s"
        ) from exc

    if result[0] == "ok":
        _, result_job_id, charges, jobs_done, worker_rss = result
        if result_job_id != job_id:
            _stop_packman_worker("job-id-mismatch")
            raise RuntimeError(
                f"PACMAN worker job id mismatch: expected {job_id}, got {result_job_id}"
            )

        _packman_worker_jobs_done = int(jobs_done)

        if rank == 0 and bool(getattr(config, "PACKMAN_WORKER_LOG_MEMORY", True)):
            main_rss = _get_process_rss_mb()
            logger.info(
                f"[PACMAN Worker] step={step}, worker_jobs={jobs_done}, "
                f"worker_RSS={worker_rss:.1f} MB, main_RSS={main_rss:.1f} MB"
            )

        max_jobs = int(getattr(config, "PACKMAN_WORKER_RESTART_EVERY_N_UPDATES", 100))
        mem_limit = float(getattr(config, "PACKMAN_WORKER_MEMORY_LIMIT_MB", 0.0))
        if max_jobs > 0 and _packman_worker_jobs_done >= max_jobs:
            if rank == 0:
                logger.info(
                    f"[PACMAN Worker] reached {max_jobs} predictions; recycling worker to release memory."
                )
            _stop_packman_worker("max-jobs")
        elif mem_limit > 0.0 and worker_rss > mem_limit:
            if rank == 0:
                logger.warning(
                    f"[PACMAN Worker] RSS {worker_rss:.1f} MB exceeds limit {mem_limit:.1f} MB; recycling worker."
                )
            _stop_packman_worker("memory-limit")

        return np.asarray(charges, dtype=np.float64)

    if result[0] == "error":
        _, result_job_id, err, tb = result
        _stop_packman_worker("predict-error")
        raise RuntimeError(f"PACMAN worker prediction failed at step {step}: {err}\n{tb}")

    _stop_packman_worker("unexpected-result")
    raise RuntimeError(f"Unexpected PACMAN worker result at step {step}: {result}")


def _predict_charges_direct(atoms_predict: Atoms) -> np.ndarray:
    """Original in-process PACMAN prediction path."""
    if not PMCHARGE_AVAILABLE or pmcharge is None or chkpt is None:
        raise RuntimeError("PMCharge not initialized in direct mode")
    _force_packman_cpu_runtime()
    with torch.inference_mode():
        if hasattr(chkpt, "model"):
            chkpt.model.eval()
        charges = pmcharge.predict(atoms=atoms_predict, charge_type="DDEC6", chkpt=chkpt)
        return np.asarray(charges, dtype=np.float64).copy()


def _packman_short_lived_worker(atoms_predict: Atoms, result_q) -> None:
    """One-shot PACMAN prediction process: load/predict/return/exit."""
    try:
        _force_packman_cpu_runtime()
        try:
            torch.set_num_threads(int(getattr(config, "PACKMAN_WORKER_TORCH_THREADS", 1)))
        except Exception:
            pass
        _packman_worker_initialize_model()
        with torch.inference_mode():
            if hasattr(chkpt, "model"):
                chkpt.model.eval()
            charges = pmcharge.predict(atoms=atoms_predict, charge_type="DDEC6", chkpt=chkpt)
            charges = np.asarray(charges, dtype=np.float64).copy()
        result_q.put(("ok", charges, os.getpid(), _get_process_rss_mb()))
    except Exception as exc:
        result_q.put(("error", repr(exc), traceback.format_exc()))
    finally:
        try:
            del atoms_predict
        except Exception:
            pass
        _packman_worker_cpu_cleanup()


def _predict_charges_short_subprocess(atoms_predict: Atoms, step: int = 0) -> np.ndarray:
    """Predict charges in a short-lived subprocess, then let OS release all PACMAN memory."""
    start_method = str(config.PACKMAN_WORKER_START_METHOD).lower()
    if start_method not in ("spawn", "fork", "forkserver"):
        start_method = "spawn"
    timeout = float(config.PACKMAN_WORKER_PREDICT_TIMEOUT)
    ctx = mp.get_context(start_method)
    result_q = ctx.Queue(maxsize=1)
    proc = ctx.Process(
        target=_packman_short_lived_worker,
        args=(atoms_predict, result_q),
        daemon=True,
        name="PACMANChargeOneShot",
    )
    proc.start()
    try:
        result = result_q.get(timeout=timeout)
    except queue.Empty as exc:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5.0)
        if proc.is_alive() and hasattr(proc, "kill"):
            proc.kill()
        raise RuntimeError(
            f"PACMAN short-lived subprocess timeout at step {step} after {timeout} s"
        ) from exc
    finally:
        try:
            proc.join(timeout=5.0)
        except Exception:
            pass

    if result[0] != "ok":
        _, err, tb = result
        raise RuntimeError(f"PACMAN short-lived subprocess failed at step {step}: {err}\n{tb}")

    _, charges, pid, rss = result
    if rank == 0 and bool(config.PACKMAN_WORKER_LOG_MEMORY):
        logger.info(
            f"[PACMAN Subprocess] step={step}, pid={pid}, child_RSS={rss:.1f} MB, main_RSS={_get_process_rss_mb():.1f} MB"
        )
    return np.asarray(charges, dtype=np.float64).copy()


def preinitialize_packman_backend() -> None:
    """Initialize one-time PACMAN backend state before the timed MD region."""
    if rank != 0:
        return
    mode = str(getattr(config, "PACKMAN_PREDICT_MODE", "worker")).lower().strip()
    if mode in ("worker", "persistent_worker"):
        _ensure_packman_worker_started()
        return
    if mode in ("direct", "main", "inprocess"):
        if not PMCHARGE_AVAILABLE or pmcharge is None or chkpt is None:
            raise RuntimeError("PACMAN direct backend failed to initialize before MD.")
        return
    if mode in ("subprocess", "short_subprocess", "short_lived"):
        # A fresh model process is deliberately created at every update; there is
        # no persistent one-time state to prewarm outside the MD timing window.
        return
    raise ValueError(f"Unknown PACKMAN_PREDICT_MODE={mode!r}")


def _predict_charges_packman(atoms_predict: Atoms, step: int = 0) -> np.ndarray:
    """Select the PACMAN backend controlled only by PACKMAN_PREDICT_MODE."""
    mode = str(config.PACKMAN_PREDICT_MODE).lower().strip()

    if mode in ("worker", "persistent_worker"):
        return _predict_charges_with_packman_worker(atoms_predict, step=step)
    if mode in ("subprocess", "short_subprocess", "short_lived"):
        return _predict_charges_short_subprocess(atoms_predict, step=step)
    if mode in ("direct", "main", "inprocess"):
        return _predict_charges_direct(atoms_predict)
    raise ValueError(f"Unknown PACMAN prediction mode: {mode}")


def clear_memory_ultimate(touch_cuda=None):
    """Release temporary Python objects without disturbing MACE by default.

    PACMAN normally runs in a CPU worker. Calling ``torch.cuda.empty_cache()``
    from the main MD process at every charge update does not clean the worker;
    it only touches the GPU process that owns MACE and can reduce throughput.
    CUDA cleanup is therefore controlled explicitly by
    PACKMAN_MAIN_PROCESS_CUDA_CLEANUP and is disabled by default.
    """
    gc_cycles = max(0, int(getattr(config, "PACKMAN_MAIN_PROCESS_GC_CYCLES", 1)))
    for _ in range(gc_cycles):
        gc.collect(generation=2)

    if touch_cuda is None:
        touch_cuda = bool(getattr(config, "PACKMAN_MAIN_PROCESS_CUDA_CLEANUP", False))

    # Optional main-process GPU cleanup. Normally keep this disabled when MACE
    # owns the GPU and PACMAN runs in a CPU worker/subprocess.
    if touch_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()

        torch.cuda.empty_cache()

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.reset_accumulated_memory_stats()

        if hasattr(torch.cuda, "_clear_cuda_context_cache"):
            torch.cuda._clear_cuda_context_cache()

    # Resetting torch._dynamo can invalidate MACE compilation caches, so it is
    # performed only as part of an explicitly enabled CUDA cleanup experiment.
    if touch_cuda and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
        torch._dynamo.reset()


# Core Utility Functions
def read_lammps_system(data_file: str) -> Atoms:
    "Read topology-ordered atoms, velocities, charges and molecule identities."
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

    for atom_dict in atoms_dict:
        atom_type = atom_dict["type"]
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

    # Retain original topology identity for validation snapshots.
    atoms.arrays["type"] = np.asarray([row["type"] for row in atoms_dict], dtype=int)
    atoms.arrays["id"] = np.asarray([row["id"] for row in atoms_dict], dtype=int)
    if mol_ids:
        atoms.arrays["mol"] = np.array(mol_ids, dtype=int)
        if rank == 0:
            print(f"  Info: Successfully loaded molecule IDs.")

    if velocities:
        atoms.set_velocities(np.array(velocities))
        if rank == 0:
            print(f"  Info: Successfully loaded velocities.")

    if charges:
        charges_np = np.array(charges)

        # 1. Set initial_charges (will be updated by Packman)
        atoms.set_initial_charges(charges_np)

        # 2. Create mm_charges array (now also updated by Packman)
        atoms.arrays["mm_charges"] = charges_np.copy()

        if rank == 0:
            print(f"  Info: DUAL CHARGE SYSTEM INITIALIZED")
            print(f"        - initial_charges set (for E-field)")
            print(f"        - mm_charges set (for MM, now also updated)")
            print(f"        - Mean initial charge: {np.mean(charges_np):.6f}")

    atoms.pbc = True
    atoms.info["lammps_boxlo"] = np.array(
        [box_bounds["xlo"], box_bounds["ylo"], box_bounds["zlo"]], dtype=float
    )
    atoms.info["lammps_boxhi"] = np.array(
        [box_bounds["xhi"], box_bounds["yhi"], box_bounds["zhi"]], dtype=float
    )

    set_global_correct_symbols(symbols)

    atoms.set_chemical_symbols(get_global_correct_symbols())

    # Verify symbol assignments against the topology mapping
    if rank == 0:
        print(f"\n[Diagnostics] Global element symbol verification:")
        print(f"  Total atoms: {len(_global_correct_symbols)}")
        element_counts = {}
        for s in _global_correct_symbols:
            element_counts[s] = element_counts.get(s, 0) + 1
        print(f"  Element distribution: {element_counts}")
        print(f"  Li atoms: {element_counts.get('Li', 0)}")
        print(f"  F atoms: {element_counts.get('F', 0)}")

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


def extract_subsystem(atoms_full: Atoms) -> tuple[Atoms, np.ndarray, np.ndarray]:
    "Extract subsystem."
    sub_bounds = np.array([[XLO_SUB, XHI_SUB], [YLO_SUB, YHI_SUB], [ZLO_SUB, ZHI_SUB]])
    positions = atoms_full.get_positions()

    in_box = np.all((positions >= sub_bounds[:, 0]) & (positions <= sub_bounds[:, 1]), axis=1)

    if "mol" not in atoms_full.arrays:
        if rank == 0:
            logger.warning("No 'mol' array found. Falling back to direct spatial cut.")
        in_sub = in_box
    else:
        mol_ids = atoms_full.arrays["mol"]
        in_sub = np.zeros_like(in_box, dtype=bool)

        bulk_mask = np.isin(mol_ids, BULK_MOL_IDS)
        in_sub[bulk_mask & in_box] = True

        solution_atoms_in_box = in_box & (~bulk_mask)
        sol_mol_ids_in_region = np.unique(mol_ids[solution_atoms_in_box])
        sol_mol_mask = np.isin(mol_ids, sol_mol_ids_in_region)
        in_sub[sol_mol_mask] = True

        if rank == 0:
            print(f"\n  [Hybrid Selection Logic]")
            print(f"  Atoms initially in box: {np.sum(in_box)}")
            print(f"  Bulk atoms selected (spatial cut): {np.sum(bulk_mask & in_box)}")
            print(f"  Unique solution molecules found: {len(sol_mol_ids_in_region)}")
            print(f"  Total atoms after selection: {np.sum(in_sub)}")

    # Get explicit indices mapping from subsystem to full system
    main_system_indices = np.where(in_sub)[0]

    atoms_sub = atoms_full[in_sub].copy()
    atoms_sub.set_cell(atoms_full.get_cell())
    atoms_sub.pbc = atoms_full.pbc

    # Store mapping in atoms object for permanent tracking
    atoms_sub.arrays["main_system_indices"] = main_system_indices

    atoms_sub.arrays["correct_symbols"] = get_subsystem_correct_symbols(main_system_indices)

    atoms_sub.set_chemical_symbols(atoms_sub.arrays["correct_symbols"])

    return atoms_sub, in_sub, main_system_indices


def update_packman_charges(
    atoms: Atoms,
    update_mm_charges: bool = True,
    save_to_file: bool = True,
    step: int = 0,
    prediction_indices=None,
    target_total_charge=None,
) -> np.ndarray:
    """Predict PACMAN charges and update the single charge array used by AP-ML/MM.

    Subtractive AP-ML/MM charge logic:
      - ``PACKMAN_PREDICT_REGION = "full"`` predicts the whole system.
      - ``PACKMAN_PREDICT_REGION = "selective"`` predicts electrolyte + surface electrode.
      - ``PACKMAN_PREDICT_REGION = "subsystem"`` predicts explicit AP hybrid indices
        passed by main.py; atoms outside the AP subsystem keep fixed/current charges.

    ``target_total_charge`` controls charge conservation outside explicit AP mode.
    In explicit AP-subsystem mode, the default authoritative target is the immutable
    original force-field total of the currently predicted atoms.  The correction is
    applied only to predicted atoms, so fixed-charge atoms are never changed.
    """
    if rank != 0:
        return atoms.arrays.get("mm_charges", atoms.get_initial_charges()).copy()
    if not PMCHARGE_AVAILABLE:
        raise RuntimeError(
            "PACMAN prediction requested but PMCharge is unavailable or failed to initialize. "
            "The update must be handled by PACKMAN_PREDICTION_FAILURE_ACTION; it cannot be silently accepted."
        )

    clear_memory_ultimate()
    print("\n" + "=" * 60)
    print(f"PACMAN CHARGE PREDICTION AT STEP {step} (SUBTRACTIVE, MEMORY-SAFE MODE)")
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
            if bool(getattr(config, "KEEP_BULK_CHARGES_FIXED", True)):
                surface_electrode_mask = electrode_mask & (
                    z > (FIX_ZHI - float(getattr(config, "PREDICT_ELECTRODE_THICKNESS", 2.0)))
                )
                predict_mask = electrolyte_mask | surface_electrode_mask
            else:
                predict_mask = np.ones(total_atoms, dtype=bool)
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

    if bool(getattr(config, "F_CHARGE_CORRECTION_ENABLED", False)):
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
    explicit_subsystem_mode = bool(explicit_indices_supplied)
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
    """Return the same instantaneous charge array used by LAMMPS MM."""
    if "mm_charges" in atoms.arrays:
        return np.asarray(atoms.arrays["mm_charges"], dtype=float).copy()
    return np.asarray(atoms.get_initial_charges(), dtype=float).copy()


def calculate_electric_field_force(atoms: Atoms) -> np.ndarray:
    """Electric-field force for E_FIELD in V/Angstrom and q in elementary charge."""
    charges = _get_field_charges(atoms)
    scale = float(getattr(config, "E_FIELD_SCALE", 1.0))
    e_field = np.asarray(E_FIELD, dtype=float) * scale
    return charges[:, np.newaxis] * e_field[np.newaxis, :]


def calculate_electric_field_energy(atoms: Atoms) -> float:
    """Electric-field potential energy, -sum_i q_i r_i dot E, in eV."""
    charges = _get_field_charges(atoms)
    positions = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    scale = float(getattr(config, "E_FIELD_SCALE", 1.0))
    e_field = np.asarray(E_FIELD, dtype=float) * scale
    return -float(np.sum(charges * np.dot(positions, e_field)))


def write_lammps_trajectory(atoms: Atoms, step: int, traj_file: str, mode: str = "a") -> None:
    "Write lammps trajectory."
    if rank != 0:
        return
    from ase.io import write

    correct_symbols = get_global_correct_symbols()
    if correct_symbols is not None:
        atoms.set_chemical_symbols(correct_symbols)

        if step % 1000 == 0:
            print(f"\n[TRAJECTORY VERIFICATION] Step {step} - {os.path.basename(traj_file)}")
            element_counts = {}
            for s in correct_symbols:
                element_counts[s] = element_counts.get(s, 0) + 1
            print(f"  Element distribution: {element_counts}")
            print(f"  Li atoms: {element_counts.get('Li', 0)}")
            print(f"  F atoms: {element_counts.get('F', 0)}")

    write(traj_file, atoms, format="extxyz", append=(mode == "a"))


def write_energy_log(
    step: int, energies: dict, temperature: float, log_file: str, mode: str = "a"
) -> None:
    if rank != 0:
        return

    # E_MM_full_minus_E_MM_sub is intentionally placed immediately after E_MM_sub.
    # It is the most useful diagnostic for checking whether the full/sub MM common
    # bonded contribution is cancelling smoothly.
    e_mm_diff = energies.get(
        "E_MM_full_minus_E_MM_sub", energies["E_MM_full"] - energies["E_MM_sub"]
    )
    e_ml_raw = energies.get("E_ML_sub_raw", energies.get("E_ML_sub", 0.0))
    e_ml_offset = energies.get("E_ML_MM_offset", 0.0)
    e_corr = energies.get("E_correction", 0.0)
    e_cont_shift = energies.get("E_continuity_shift", 0.0)
    force_closure = energies.get("force_closure_max_eV_A", 0.0)

    # E_total_raw is the unmodified calculator energy.
    # E_total_shifted removes the first-frame constant reference and is the
    # preferred column for stability plots and paper figures.
    e_total_raw = energies.get("E_total_raw", energies.get("E_total", 0.0))
    e_total_shifted = energies.get("E_total_shifted", e_total_raw)
    e_total_reference = energies.get("E_total_reference", 0.0)

    header = (
        (
            "Step\tTemperature\tE_total_raw\tE_total_shifted\tE_total_reference\t"
            "E_MM_full\tE_ML_sub\tE_MM_sub\t"
            "E_MM_full_minus_E_MM_sub\tE_ML_R1\tE_MM_R1\tE_ML_R2\tE_MM_R2\t"
            "E_field\tE_ML_sub_raw\tE_ML_MM_offset\tE_correction\tE_continuity_shift\t"
            "force_closure_max_eV_A\n"
        )
        if mode == "w"
        else ""
    )

    line = (
        f"{step}\t{temperature:.2f}\t{e_total_raw:.6f}\t{e_total_shifted:.6f}\t{e_total_reference:.6f}\t"
        f"{energies['E_MM_full']:.6f}\t{energies['E_ML_sub']:.6f}\t"
        f"{energies['E_MM_sub']:.6f}\t{e_mm_diff:.6f}"
    )

    if "E_ML_R1" in energies:
        line += (
            f"\t{energies['E_ML_R1']:.6f}\t{energies['E_MM_R1']:.6f}"
            f"\t{energies['E_ML_R2']:.6f}\t{energies['E_MM_R2']:.6f}"
        )
    else:
        line += "\t0.000000\t0.000000\t0.000000\t0.000000"

    line += (
        f"\t{energies['E_field']:.6f}\t{e_ml_raw:.6f}\t{e_ml_offset:.6f}"
        f"\t{e_corr:.6f}\t{e_cont_shift:.6f}\t{force_closure:.10e}\n"
    )

    with open(log_file, mode) as f:
        if header:
            f.write(header)
        f.write(line)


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


def _select_atoms_region(atoms, region):
    return _select_complete_molecules_in_region(atoms, region)


def _build_new_atoms(atoms, selected_indices):
    new_atoms = []
    old2new_id = {}
    # Strictly follow selected_indices order to maintain mapping
    for new_id, idx in enumerate(selected_indices, start=1):
        atom = atoms[idx].copy()
        old_id = atom["id"]
        atom["id"] = new_id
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
    main_system_indices=None,
    current_charges=None,
):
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

        for i, atom in enumerate(atoms):
            atom_id = int(atom["id"])
            atom_type = int(atom["type"])

            if main_system_indices is not None and i < len(main_system_indices):
                mol_id = int(main_system_indices[i]) + 1
            else:
                mol_id = int(atom.get("mol", 0)) if "mol" in atom else 0

            if current_charges is not None and i < len(current_charges):
                charge = float(current_charges[i])
            else:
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

        if len(parts) >= 4 and parts[3] == "lj/cut/coul/long":
            parts[3] = "lj/cut/coul/cut"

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

    with open(output_ff, "r", encoding="latin-1") as f:
        content = f.read()

    content = content.replace("lj/cut/coul/long", "lj/cut/coul/cut")

    with open(output_ff, "w", encoding="latin-1") as f:
        f.write(content)


def write_xyz_file_manual(
    new_atoms_dict, old_type_to_mass_map, old2new_atom_type, full_box_bounds, filename
):
    "Write xyz file manual."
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
    comment_line = f'Lattice="{lattice_str}" Properties=species:S:1:pos:R:3:charge:R:1 pbc="T T T"'

    with open(filename, "w", encoding="latin-1") as f:
        f.write(f"{num_atoms}\n")
        f.write(f"{comment_line}\n")
        for atom_dict in new_atoms_dict:
            current_new_type = atom_dict["type"]
            mass = 0.0
            for old_t, new_t in old2new_atom_type.items():
                if new_t == current_new_type:
                    mass = old_type_to_mass_map[old_t]
                    break

            if current_new_type in FORCE_LAMMPS_TYPE_TO_ELEMENT:
                symbol = FORCE_LAMMPS_TYPE_TO_ELEMENT[current_new_type]
            else:
                symbol = _mass_to_element(mass)

            x = atom_dict["x"]
            y = atom_dict["y"]
            z = atom_dict["z"]
            charge = atom_dict.get("charge", 0.0)

            f.write(f"{symbol:2s} {x:10.6f} {y:10.6f} {z:10.6f} {charge:10.6f}\n")

    print(f"ML subsystem XYZ file written to: {filename}")
    print(f"  XYZ contains {num_atoms} atoms (matches data file)")


# Adaptive Partitioning (AP) Core Functions
def calculate_molecule_centers(atoms: Atoms) -> np.ndarray:
    """Return molecule IDs and PBC-aware mass-weighted z centers."""
    mol_key = (
        "original_mol"
        if "original_mol" in atoms.arrays
        else ("mol" if "mol" in atoms.arrays else None)
    )
    if mol_key is None:
        raise ValueError("Atoms object missing molecule ID array ('mol' or 'original_mol')")

    mol_ids = np.asarray(atoms.arrays[mol_key], dtype=int)
    positions = np.asarray(atoms.get_positions(wrap=False), dtype=float)
    masses = np.asarray(atoms.get_masses(), dtype=float)
    unique_mol_ids = np.unique(mol_ids)
    mol_centers = np.zeros((len(unique_mol_ids), 2), dtype=float)

    cell_z = float(np.linalg.norm(np.asarray(atoms.get_cell(), dtype=float)[2]))
    boxlo = np.asarray(atoms.info.get("lammps_boxlo", [0.0, 0.0, 0.0]), dtype=float)
    zlo = float(boxlo[2])

    for i, mol_id in enumerate(unique_mol_ids):
        indices = np.where(mol_ids == mol_id)[0]
        ref = int(indices[0])
        if len(indices) == 1:
            unwrapped = positions[indices].copy()
        else:
            disp = atoms.get_distances(ref, indices, mic=True, vector=True)
            unwrapped = positions[ref] + np.asarray(disp, dtype=float)
        local_masses = masses[indices]
        center = (
            np.average(unwrapped, axis=0, weights=local_masses)
            if np.sum(local_masses) > 0.0
            else np.mean(unwrapped, axis=0)
        )
        z_center = (
            zlo + np.mod(float(center[2]) - zlo, cell_z) if cell_z > 0.0 else float(center[2])
        )
        mol_centers[i] = (float(mol_id), z_center)
    return mol_centers


def calculate_smoothing_weights(
    mol_centers: np.ndarray,
    z_ml: float,
    z_buf: float,
    weight_cutoff: float = 0.01,
    tracked_mol_ids: set = None,
) -> dict:
    "Fixed weight calculation function:\n    1. All molecules (including tracked ones) use position-based weight calculation\n    2. Tracked molecules are only used for sliding boundary triggering\n    3. Strictly guarantees 0<P<1 smooth transition in buffer region"
    weight_dict = {}

    for mol_id, z_center in mol_centers:
        mol_id = int(np.round(mol_id))

        # All molecules follow the same position-based weight rule
        if z_center <= z_ml:
            P = 1.0
        elif z_center >= z_buf:
            P = 0.0
        else:
            alpha = (z_center - z_ml) / (z_buf - z_ml)
            # 5th order polynomial smoothing: ensures 1st and 2nd derivatives are continuous
            P = -6 * alpha**5 + 15 * alpha**4 - 10 * alpha**3 + 1

        # Numerical stability cutoff
        if P < weight_cutoff:
            P = 0.0
        if P > (1.0 - weight_cutoff):
            P = 1.0

        weight_dict[mol_id] = P

    return weight_dict


def calculate_atom_weights(atoms: Atoms, weight_dict: dict) -> np.ndarray:
    if "mol" not in atoms.arrays:
        raise ValueError("Atoms object missing 'mol' array for molecule IDs")

    mol_ids = atoms.arrays["mol"]
    atom_weights = np.zeros(len(atoms))

    for i in range(len(atoms)):
        mol_id = int(mol_ids[i])
        atom_weights[i] = weight_dict.get(mol_id, 0.0)

    return atom_weights


def extract_adaptive_subsystem(
    atoms: Atoms, weight_dict: dict, bulk_mol_ids: list
) -> tuple[Atoms, np.ndarray, np.ndarray]:
    "Extract adaptive subsystem."
    mol_ids = atoms.arrays["mol"]
    in_sub = np.zeros(len(atoms), dtype=bool)

    for i in range(len(atoms)):
        mol_id = int(mol_ids[i])
        P = weight_dict.get(mol_id, 0.0)

        if P > 0.0:
            if mol_id in bulk_mol_ids:
                in_sub[i] = True
            else:
                in_sub[i] = True

    main_system_indices = np.where(in_sub)[0]
    atoms_sub = atoms[in_sub].copy()
    atoms_sub.set_cell(atoms.get_cell())
    atoms_sub.pbc = atoms.pbc
    atoms_sub.arrays["main_system_indices"] = main_system_indices

    atoms_sub.arrays["correct_symbols"] = get_subsystem_correct_symbols(main_system_indices)

    atoms_sub.set_chemical_symbols(atoms_sub.arrays["correct_symbols"])

    return atoms_sub, in_sub, main_system_indices


# Initialize MLMM Files


def initialize_mlmm_files():
    if rank != 0:
        return
    print("\n" + "=" * 60)
    print("Initializing ML/MM Subsystem Files (EXACT SIMULATION MODE)")
    print("=" * 60)
    full_data_file = LAMMPS_DATA_FILE
    full_ff_file = LAMMPS_FORCE_FIELD
    ml_data_file = "ml_subsystem.data"
    ml_ff_file = "ml_subsystem.ff"
    ml_xyz_file = "ml_subsystem.xyz"

    print(f"Reading full system data: {full_data_file}")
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
    ) = _read_lammps_data_full(full_data_file)

    print("Converting to ASE Atoms for adaptive partitioning...")
    atoms_full = read_lammps_system(full_data_file)

    print(f"Calculating molecule centers and weights using simulation parameters...")
    mol_centers = calculate_molecule_centers(atoms_full)
    weight_dict = calculate_smoothing_weights(
        mol_centers, Z_ML_BOUNDARY, Z_BUFFER_BOUNDARY, BUFFER_WEIGHT_CUTOFF
    )

    atom_weights = calculate_atom_weights(atoms_full, weight_dict)

    print("Generating selection mask exactly as simulation will use...")
    mol_ids = atoms_full.arrays["mol"]
    new_mask = atom_weights > BUFFER_WEIGHT_CUTOFF

    bulk_mask = np.isin(mol_ids, BULK_MOL_IDS)
    if np.any(bulk_mask):
        positions = atoms_full.get_positions()
        sub_bounds = np.array([[XLO_SUB, XHI_SUB], [YLO_SUB, YHI_SUB], [ZLO_SUB, ZHI_SUB]])
        bulk_in_region = np.all(
            (positions >= sub_bounds[:, 0]) & (positions <= sub_bounds[:, 1]), axis=1
        )
        new_mask[bulk_mask] = bulk_in_region[bulk_mask]

        if rank == 0:
            total_bulk = np.sum(bulk_mask)
            selected_bulk = np.sum(new_mask & bulk_mask)
            print(
                f"  Bulk atoms: {selected_bulk}/{total_bulk} selected for AP subsystem from bulk/electrode region"
            )

    selected_indices = np.where(new_mask)[0].tolist()

    print(
        f"Selected {len(selected_indices)} atoms for ML region out of {len(atoms_full)} total atoms"
    )
    if not selected_indices:
        print("ERROR: No atoms selected! Check Z_ML_BOUNDARY and Z_BUFFER_BOUNDARY in config.py")
        sys.exit(1)

    final_weights = atom_weights[new_mask]
    ml_atoms_count = np.sum(final_weights > (1.0 - 1e-6))
    buffer_atoms_count = np.sum(
        (final_weights > BUFFER_WEIGHT_CUTOFF) & (final_weights < (1.0 - 1e-6))
    )
    print(f"Pure ML atoms (P=1): {ml_atoms_count}")
    print(f"Buffer atoms (0<P<1): {buffer_atoms_count}")
    print(f"Total atoms in subsystem: {ml_atoms_count + buffer_atoms_count}")

    new_atoms, old2new_id = _build_new_atoms(atoms_dict, selected_indices)
    new_atoms, old2new_atom_type, old_atom_types_used = _remap_types(new_atoms)

    print(f"\n[VERIFICATION]")
    print(f"Selected indices count: {len(selected_indices)}")
    print(f"New atoms list count: {len(new_atoms)}")
    if len(selected_indices) != len(new_atoms):
        print(f"ERROR: Mismatch in atom counts!")
        sys.exit(1)

    try:
        full_charges = atoms_full.arrays["mm_charges"].copy()
    except KeyError:
        full_charges = atoms_full.get_initial_charges().copy()
    subsystem_charges = full_charges[selected_indices]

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
            print(f"ERROR: Invalid angle atom ID detected!")
            sys.exit(1)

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
    print(f"ML subsystem LAMMPS data file written to: {ml_data_file}")
    print(f"  [SUCCESS] Subsystem charges updated to latest predicted values")

    mapping = {
        "atom": old2new_atom_type,
        "bond": old2new_bond_type,
        "angle": old2new_angle_type,
        "dihedral": old2new_dihedral_type,
        "improper": old2new_improper_type,
    }
    _convert_force_field_subsystem(full_ff_file, ml_ff_file, mapping)
    print(f"ML subsystem force field file written to: {ml_ff_file}")

    write_xyz_file_manual(
        new_atoms_dict=new_atoms,
        old_type_to_mass_map=masses,
        old2new_atom_type=old2new_atom_type,
        full_box_bounds=full_box_bounds,
        filename=ml_xyz_file,
    )

    print("=" * 60)
    print("ML/MM Subsystem File Initialization Complete!")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    print("Running utils.py in standalone mode...")
    initialize_mlmm_files()
