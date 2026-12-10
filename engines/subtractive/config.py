# -*- coding: utf-8 -*-
"Configure adaptive ML/MM geometry, dynamics, charge prediction, models and output."

import os
import sys


# 0. Environment paths and system identity

# PACMAN installation root.  utils.py reads this in both the main process and
# the worker/subprocess modes.  Modify this path when moving to another machine.
PACMAN_ROOT = os.environ.get("PACMAN_ROOT", "external/PACMAN-charge")
if PACMAN_ROOT not in sys.path:
    sys.path.append(PACMAN_ROOT)

# LAMMPS atom-type -> element-symbol map.  This must match the Masses/type order
# in the LAMMPS data file.  It is the central source used by utils.py and
# ml_calculator.py to avoid Li/F or other symbol swaps.
FORCE_LAMMPS_TYPE_TO_ELEMENT = {
    1: "C",
    2: "C",
    3: "C",
    4: "O",
    5: "H",
    6: "C",
    7: "H",
    8: "C",
    9: "N",
    10: "F",
    11: "N",
    12: "S",
    13: "S",
    14: "O",
    15: "F",
    16: "Li",
}

# Input files for the complete MM system.
LAMMPS_DATA_FILE = "snapshot_step_01000000.data"
LAMMPS_FORCE_FIELD = "c_FAN_system.in.settings"

# Persistent state. The fixed-charge reference is immutable and must always be
# generated from LAMMPS_DATA_FILE, never from a PACMAN-updated current file.
FULL_STATE_DATA_FILE = "c_FAN_system.current.data"
# Startup source for a NEW Python run:
#   "original"             : overwrite FULL_STATE_DATA_FILE from LAMMPS_DATA_FILE and
#                            discard stale dynamic-charge/AP-index snapshots (recommended).
#   "persistent_structure" : use the existing current data and snapshots as the initial
#                            structure of a new MD run. This is NOT a global-step continuation.
START_INPUT_MODE = "original"
# At global step 0: "maxwell" generates velocities at the active target temperature;
# "inherit" keeps velocities stored in the selected input data file.
INITIAL_VELOCITY_MODE = "maxwell"
DYNAMIC_CHARGE_SNAPSHOT_FILE = "c_FAN_system.current.mm_charges.npy"
FIXED_CHARGE_REFERENCE_FILE = "c_FAN_system.fixed_mm_charges.npy"
ACTIVE_PARTITION_SNAPSHOT_FILE = "c_FAN_system.active_subsystem_indices.npy"
SUBSYSTEM_DATA_FILE = "ml_subsystem.data"
SUBSYSTEM_FORCE_FIELD_FILE = "ml_subsystem.ff"
SUBSYSTEM_XYZ_FILE = "ml_subsystem.xyz"


# 1. Computing resources and global runtime switches

# GPU/CPU selection. These values are read by main.py/ml_calculator.py.
# MACE_DEVICE: "auto", "cuda", "cuda:0", or "cpu".
CUDA_VISIBLE_DEVICES = "0"
MACE_DEVICE = "auto"
LAMMPS_CPUS = 4
# This driver is single-Python-process only. LAMMPSlib/MACE/PACMAN states are not
# broadcast across mpi4py ranks; utils.py rejects multi-rank execution explicitly.

# PACMAN should normally stay CPU-only in worker/subprocess modes to avoid
# competing with MACE for GPU memory. This switch is honored by utils.py.
PACKMAN_FORCE_CPU = True
# Keep False when MACE occupies the GPU. Emptying/resetting the main process CUDA
# cache at every PACMAN update can slow MACE and perturb performance measurements.
# Enable only for a deliberate direct-mode PACMAN GPU memory-cleanup experiment.
PACKMAN_MAIN_PROCESS_CUDA_CLEANUP = False
# Number of full Python generation-2 GC passes before/after an accepted PACMAN
# prediction. Set 0 to disable; 1 is normally sufficient for the worker mode.
PACKMAN_MAIN_PROCESS_GC_CYCLES = 1
os.environ["PACMAN_FORCE_CPU"] = "1" if PACKMAN_FORCE_CPU else "0"


# 2. Simulation workflow: minimization, equilibration, production

# Legacy/global simulation length.  PRODUCTION_STEPS defaults to this value so
# old runs keep the same behavior unless the staged controls are changed.
SIMULATION_STEPS = 1_000_000

# Common MD controls.
TIME_STEP = 1.0  # fs
TEMPERATURE = 300  # K
THERMOSTAT_TYPE = "langevin"  # "langevin" or "berendsen"
LANGEVIN_FRICTION = 0.01  # fs^-1
THERMOSTAT_TAU = 10.0  # fs, used by Berendsen-style scaling

# Optional AP-ML/MM energy minimization stage.  This is not NVT dynamics.
ENABLE_MINIMIZATION_STAGE = True
MINIMIZATION_STEPS = 500
MINIMIZATION_F_TOL = 0.05  # eV/Angstrom
MINIMIZATION_LOG_FILE = "minimization.log"
MINIMIZATION_FATAL_ON_FAIL = True

# Optional NVT equilibration stage before production.
ENABLE_EQUILIBRATION_STAGE = True
EQUILIBRATION_STEPS = 10000
EQUILIBRATION_TEMPERATURE = 300

# Production NVT stage.  Enabled by default to preserve the original workflow.
ENABLE_PRODUCTION_STAGE = True
PRODUCTION_STEPS = 1000000
PRODUCTION_TEMPERATURE = 300

# Stage-specific controls. The main program reads these directly.
EQUILIBRATION_TIME_STEP = TIME_STEP
PRODUCTION_TIME_STEP = TIME_STEP
EQUILIBRATION_PACKMAN_UPDATE_ENABLED = True
PRODUCTION_PACKMAN_UPDATE_ENABLED = True
EQUILIBRATION_RESTART_CHECK_ENABLED = True
PRODUCTION_RESTART_CHECK_ENABLED = True
EQUILIBRATION_OUTPUT_ENABLED = True
PRODUCTION_OUTPUT_ENABLED = True


# 3. Logging, trajectories, and periodic snapshots

LOG_FREQ = 10  # write energy log every N MD steps
TRAJ_FREQ = 1000  # write trajectory every N MD steps

LOG_FILE = "md_log.lammps"
TRAJ_FILE = "md_traj.lammpstrj"

# Dual trajectory output: wrapped coordinates are convenient for visualization;
# unwrapped coordinates are convenient for diffusion/MSD analysis.
DUAL_TRAJECTORY_OUTPUT = True
TRAJ_FILE_WRAP = "md_traj_wrap.lammpstrj"
TRAJ_FILE_UNWRAP = "md_traj_unwrap.lammpstrj"

# Independent LAMMPS-data snapshots for restart-free visualization/analysis.
SNAPSHOTS_DIR = "snapshots"
SAVE_SNAPSHOTS = True
SNAPSHOT_FREQ = 10000
SNAPSHOT_SAVE_EVERY_N = 1  # save every N snapshot triggers
SNAPSHOT_KEEP_LAST = 1000  # 0/None disables cleanup


# 4. Geometry: AP regions, initial subsystem, fixed atoms, electric field

# AP weight boundaries along z.  Pure ML has weight 1 up to Z_ML_BOUNDARY;
# buffer smoothly decays from Z_ML_BOUNDARY to Z_BUFFER_BOUNDARY.
Z_ML_BOUNDARY = 44.0
Z_BUFFER_BOUNDARY = 50.0
AP_UPDATE_FREQ = 10
BUFFER_WEIGHT_CUTOFF = 0.001

# Initial rectangular subsystem selection.  Complete molecules are selected
# around this box during initialization/restart.
XLO_SUB = -1.0
XHI_SUB = 35.0
YLO_SUB = -1.0
YHI_SUB = 27.0
ZLO_SUB = 15.0
ZHI_SUB = 50.0

# Fixed atom selection.
# IMPORTANT:
# - These parameters control only atoms frozen by the MD integrator/thermostat.
# - AP/ML subsystem selection is controlled by XLO_SUB~ZHI_SUB and Z_ML/Z_BUFFER.
# - PACMAN fixed-charge atoms are controlled by PACKMAN_PREDICT_REGION and related
#   PACMAN settings; do not confuse them with frozen atoms.
#
# Recommended for electrode-supported half-cell models:
#   FIX_ATOM_SELECTION_MODE = "bulk_box"
# This freezes only atoms whose molecule ID is in BULK_MOL_IDS and whose position
# is inside the rectangular box below.  It avoids accidentally freezing
# electrolyte atoms that happen to enter the same spatial slab.
#
# Available modes:
#   "bulk_box" : freeze atoms with mol in BULK_MOL_IDS AND inside FIX_* box
#   "box"      : freeze all atoms inside FIX_* box, regardless of molecule ID
#   "bulk_z"   : freeze atoms with mol in BULK_MOL_IDS and FIX_ZLO <= z <= FIX_ZHI
#   "none"     : do not freeze any atoms
FIX_ATOM_SELECTION_MODE = "bulk_box"

FIX_XLO = -1.0
FIX_XHI = 35.0
FIX_YLO = -1.0
FIX_YHI = 27.0
FIX_ZLO = -1.0
FIX_ZHI = 16.6

# External electric field in V/Angstrom. For q in units of e, q*E is directly
# eV/Angstrom and -q r.E is directly eV. E_FIELD_SCALE is an explicit,
# actually-used multiplier for deliberate unit/scaling tests.
E_FIELD = [0.0, 0.0, 0.0]
E_FIELD_SCALE = 1.0

# Molecule IDs treated as bulk/reference groups by selection logic.
BULK_MOL_IDS = [1]


# 5. MACE model loading and ML energy handling

# Model path.  For MACE-MP or MACE-MH-1, this can be a downloaded foundation
# model path.  For local mode, this should be a single-head MACE model path.
MACE_MODEL_PATH = os.environ.get("MACE_MODEL_PATH", "models/2024-01-07-mace-128-L2_epoch-199.model")

# Loading modes:
#   "mace_mp"  : MACE-MP / mace_mp model, default here.
#   "mace_mh1" : MACE-MH-1 multi-head model; MACE_MH1_HEAD is required.
#   "local"    : ordinary local single-head MACECalculator(model_path=...).
#   "auto"     : infer mode from the filename.
MACE_MODEL_TYPE = "mace_mp"
MACE_DEFAULT_DTYPE = "float32"
MACE_DISPERSION = False

# Head used only when MACE_MODEL_TYPE = "mace_mh1".  Common heads include:
# omat_pbe, omol, spice_wB97M, rgd1_b3lyp, oc20_usemppbe, matpes_r2scan.
MACE_MH1_HEAD = "omat_pbe"

# Fallback for per-atom/node energies when a foundation model does not expose
# node energies in the expected format.  "uniform_total" preserves total energy.
MACE_ATOMIC_ENERGY_FALLBACK = "uniform_total"

# ML and MM have arbitrary absolute energy zero points.  This constant alignment
# affects reported/corrected energies only; forces are unchanged.
ML_MM_ENERGY_ALIGN_ENABLED = True


# 6. MM subsystem direct-order validation and force/energy safety checks

# Subsystem forces and pe/atom are always handled in direct atoms_sub order.
# The obsolete molecule-ID remap path has been removed rather than exposed as
# a nonfunctional configuration switch.

# First-call validation for subsystem force and pe/atom order.
SUB_FORCE_VALIDATE_ON_FIRST_CALL = True
SUB_FORCE_RAISE_ON_ORDER_VALIDATION_FAIL = True
SUB_ENERGY_SUM_TOL_ABS = 1.0e-4
SUB_ENERGY_SUM_TOL_REL = 1.0e-8
SUB_ENERGY_RAISE_ON_SUM_MISMATCH = False

# General force sanity checks.
FORCE_NAN_CHECK = True
MAX_FORCE_THRESHOLD = 1000.0  # eV/Angstrom
FORCE_EMERGENCY_TERMINATE = True

# Exact subtraction-force assembly check. The direct propagated force must equal
# F_MM_full + w(F_ML_sub-F_MM_sub) + F_field after applying the fixed-atom mask.
FORCE_ASSEMBLY_CLOSURE_TOL = 1.0e-10
FORCE_ASSEMBLY_CLOSURE_FATAL = True


# 7. PACMAN charge prediction: model paths, mode, region, safety

PMCHARGE_MODEL_PATH = os.environ.get(
    "PMCHARGE_MODEL_PATH", os.path.join(PACMAN_ROOT, "pth", "best_ddec", "ddec.pth")
)
PMCHARGE_ATOM_INIT = os.environ.get(
    "PMCHARGE_ATOM_INIT", os.path.join(PACMAN_ROOT, "model4pre", "atom_init.json")
)

PACKMAN_UPDATE_FREQ = 100
PACKMAN_UPDATE_AFTER_RESTART = False
# Start the persistent PACMAN worker before dyn.run(), so its one-time model load
# is excluded from pure-MD ns/day. Subprocess mode still counts per-update startup,
# because that cost is intrinsic to every charge update in that mode.
PACKMAN_PREWARM_WORKER_BEFORE_MD = True

# Prediction execution mode:
#   "worker"     : persistent CPU worker, recommended for long AP-ML/MM runs.
#   "subprocess" : fresh short-lived subprocess for each update; clean but slow.
#   "direct"     : in-main-process prediction; fastest but can grow memory.
PACKMAN_PREDICT_MODE = "worker"

PACKMAN_WORKER_START_METHOD = "spawn"  # spawn is safer after CUDA/MACE init
PACKMAN_WORKER_START_TIMEOUT = 300.0
PACKMAN_WORKER_PREDICT_TIMEOUT = 1800.0
PACKMAN_WORKER_RESTART_EVERY_N_UPDATES = 2000
PACKMAN_WORKER_MEMORY_LIMIT_MB = 0.0  # <=0 disables RSS-based recycling
PACKMAN_WORKER_LOG_MEMORY = True
PACKMAN_WORKER_TORCH_THREADS = 4

# Prediction region:
#   "full" / "full_system" : predict all atoms.
#   "selective_full"       : predict electrolyte + optionally electrode surface.
#   "subsystem"            : predict only the committed AP ML/Buffer subsystem.
PACKMAN_PREDICT_REGION = "subsystem"

# In subsystem mode the authoritative target is the immutable original
# force-field charge sum of the currently predicted atoms. "previous_dynamic"
# is retained only for controlled comparison and is not recommended.
PACKMAN_CHARGE_TARGET_SOURCE = "fixed_reference"  # fixed_reference / previous_dynamic
PACKMAN_CHARGE_CONSERVATION_TOL = 1.0e-8
PACKMAN_PER_ATOM_SHIFT_WARN = 0.05

# Selective-full electrode controls.
PREDICT_ELECTRODE_THICKNESS = 2.0
KEEP_BULK_CHARGES_FIXED = True

# Charge update safety and failure behavior.
STRICT_CHARGE_CHANGE_CHECK = True
CHARGE_UPDATE_REJECT_ACTION = "skip"  # skip / fatal
PACKMAN_PREDICTION_FAILURE_ACTION = "fatal"  # skip / fatal
CHARGE_UPDATE_MAX_CONSECUTIVE_REJECTS = 10
MAX_SINGLE_ATOM_CHARGE_CHANGE = 2.0
MAX_TOTAL_CHARGE_CHANGE_PER_UPDATE = 1000.0
CHARGE_ABSOLUTE_MAX = 2.5
CHARGE_ELEMENT_BOUNDS_ENABLED = True
CHARGE_ELEMENT_BOUNDS = {
    "Li": (-1.5, 1.5),
    "F": (-1.5, 1.5),
}
CHARGE_ELEMENT_BOUND_ACTION = "reject"  # reject / warn

# Validate inherited dynamic charges before calculators are initialized.
INVALID_RESTART_CHARGE_ACTION = "reset_to_fixed"  # reset_to_fixed / fatal
RESTART_CHARGE_VALIDATION_TOL = 1.0e-8
# Every newly created full/sub LAMMPS instance receives mm_charges by scatter,
# then gathers them back for an exact synchronization check.
CHARGE_SYNC_VERIFY_TOL = 1.0e-8
CHARGE_SYNC_FATAL = True

# Accepted-update diagnostics.
CHARGE_DIAGNOSTICS_FILE = "charge_diagnostics.tsv"
CHARGE_DIPOLE_Z_WARN_CHANGE = 100.0  # e*Angstrom, warning only
SAVE_LI_DRIFT_DIAGNOSTICS = True
LI_DRIFT_DIAGNOSTICS_FILE = "li_drift_diagnostics.tsv"
LI_DRIFT_DIAGNOSTICS_FREQ = LOG_FREQ

# F-specific correction for clearly unphysical PACMAN predictions.
F_CHARGE_CORRECTION_ENABLED = False
F_CHARGE_PHYSICAL_THRESHOLD = -0.05
F_CHARGE_EMERGENCY_AVERAGE = -0.11

# Smooth accepted charge updates over several MD steps.  Set disabled or steps<=1
# for immediate charge synchronization.
CHARGE_SMOOTHING_ENABLED = False
CHARGE_SMOOTHING_STEPS = 10
SMOOTHING_LOG_OUTPUT = True


# 8. Restart, AP-mask jitter, and sliding boundary controls

RESTART_CHECK_INTERVAL = 100
RESTART_TRIGGER_Z = 30.0

# AP-mask numerical changes alone do NOT trigger a restart.  During one MD
# segment, the active subsystem membership remains fixed and runtime calculator
# code is forbidden from rebuilding ml_subsystem.* in place.  A controlled
# segment restart is requested only when a non-reference MM molecule crosses
# into the pure-ML region (or when another explicitly enabled restart mechanism,
# such as sliding-boundary reconstruction, requests it).
AP_MASK_RESTART_ENABLED = False
AP_MASK_RESTART_MIN_CHANGED_ATOMS = 1  # minimum changed atoms when AP-mask restart is enabled

# Optional fixed-step sliding boundary.  Useful when the intended reaction zone
# should gradually follow an interface or migrating region.
SLIDING_BOUNDARY_ENABLED = False
SLIDING_EXECUTION_FREQ = 1000
SLIDING_SINGLE_STEP_DISTANCE = 0.01
SLIDING_MAX_TOTAL_DISTANCE = 50.0
SLIDING_INITIAL_ML_RIGHT = Z_ML_BOUNDARY
SLIDING_INITIAL_BUFFER_RIGHT = Z_BUFFER_BOUNDARY
SLIDING_RESTART_ACCUMULATED_DISTANCE = 0.05

# Keep restart trigger tied to the current ML boundary when sliding is used.
DYNAMIC_RESTART_TRIGGER_ENABLED = True
RESTART_TRIGGER_MARGIN = 0.0

# Restart temperature normalization is normally disabled to avoid artificial
# discontinuities; enable only when deliberately correcting restart temperature drift.
RESTART_TEMPERATURE_NORMALIZATION = False
RESTART_MAX_TEMPERATURE_DEVIATION = 50.0


# 9. Energy anomaly detection

ENERGY_ANOMALY_DETECTION_ENABLED = True
ENERGY_BALANCE_STEPS = 10_000
ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD = 100.0
ENERGY_SINGLE_STEP_WARNING_THRESHOLD = 30.0
ENERGY_MAX_CONSECUTIVE_ANOMALIES = 10
ENERGY_CONSECUTIVE_TOTAL_THRESHOLD = 150.0


# 10. Restart/checkpoint/history output controls

# Charge history output.
CHARGE_HISTORY_DIR = "charge_history"
SAVE_CHARGE_HISTORY = True
# Counted by accepted PACMAN updates, not raw MD steps.
CHARGE_HISTORY_SAVE_EVERY_N_UPDATES = 10
CHARGE_HISTORY_SAVE_FIRST_UPDATE = True
CHARGE_HISTORY_KEEP_LAST = 2000

# Restart file output: data/ff/xyz sets for controlled AP restarts.
RESTART_FILES_DIR = "restart_files"
SAVE_RESTART_FILES = True
RESTART_FILES_KEEP_LAST = 20

# Restart validation reports.
RESTART_VALIDATION_DIR = "restart_validation_results"
ENABLE_RESTART_VALIDATION = True
RESTART_VALIDATION_KEEP_LAST = 50


# 11. Pure-MD performance monitoring
# Starts immediately before each dyn.run() and pauses immediately after it.
# Excludes model/calculator startup, initial energy evaluation, minimization, and
# calculator rebuild time between controlled restarts. Includes all work inside
# MD: ML/MM force calls, PACMAN updates/smoothing, diagnostics and output.
MD_SPEED_MONITOR_ENABLED = True
MD_SPEED_REPORT_INTERVAL_PS = 1.0
MD_SPEED_LOG_FILE = "md_speed.tsv"
MD_SPEED_LOG_MODE = "overwrite"  # overwrite / append
MD_SPEED_PRINT_CONSOLE = True
MD_SPEED_FLUSH_EVERY = 1


def validate_config():
    """Fail early for invalid user-controlled settings."""
    if TIME_STEP <= 0 or EQUILIBRATION_TIME_STEP <= 0 or PRODUCTION_TIME_STEP <= 0:
        raise ValueError("All MD time steps must be > 0 fs.")
    if PACKMAN_UPDATE_FREQ <= 0:
        raise ValueError("PACKMAN_UPDATE_FREQ must be a positive integer.")
    if AP_UPDATE_FREQ <= 0 or RESTART_CHECK_INTERVAL <= 0:
        raise ValueError("AP_UPDATE_FREQ and RESTART_CHECK_INTERVAL must be positive.")
    if CHARGE_SMOOTHING_STEPS <= 0:
        raise ValueError("CHARGE_SMOOTHING_STEPS must be positive.")
    if MD_SPEED_REPORT_INTERVAL_PS <= 0:
        raise ValueError("MD_SPEED_REPORT_INTERVAL_PS must be > 0.")
    if Z_BUFFER_BOUNDARY <= Z_ML_BOUNDARY:
        raise ValueError("Z_BUFFER_BOUNDARY must be greater than Z_ML_BOUNDARY.")
    if CHARGE_UPDATE_REJECT_ACTION not in {"skip", "fatal"}:
        raise ValueError("CHARGE_UPDATE_REJECT_ACTION must be 'skip' or 'fatal'.")
    if PACKMAN_PREDICTION_FAILURE_ACTION not in {"skip", "fatal"}:
        raise ValueError("PACKMAN_PREDICTION_FAILURE_ACTION must be 'skip' or 'fatal'.")
    if PACKMAN_CHARGE_TARGET_SOURCE not in {"fixed_reference", "previous_dynamic"}:
        raise ValueError(
            "PACKMAN_CHARGE_TARGET_SOURCE must be fixed_reference or previous_dynamic."
        )
    if INVALID_RESTART_CHARGE_ACTION not in {"reset_to_fixed", "fatal"}:
        raise ValueError("INVALID_RESTART_CHARGE_ACTION must be reset_to_fixed or fatal.")
    if START_INPUT_MODE not in {"original", "persistent_structure"}:
        raise ValueError("START_INPUT_MODE must be original or persistent_structure.")
    if INITIAL_VELOCITY_MODE not in {"maxwell", "inherit"}:
        raise ValueError("INITIAL_VELOCITY_MODE must be maxwell or inherit.")
    if THERMOSTAT_TYPE.lower() not in {"langevin", "berendsen"}:
        raise ValueError("THERMOSTAT_TYPE must be langevin or berendsen.")
    if PACKMAN_PREDICT_MODE.lower() not in {
        "worker",
        "persistent_worker",
        "subprocess",
        "short_subprocess",
        "short_lived",
        "direct",
        "main",
        "inprocess",
    }:
        raise ValueError("PACKMAN_PREDICT_MODE must select worker, subprocess, or direct mode.")
    if CHARGE_ELEMENT_BOUND_ACTION not in {"reject", "warn"}:
        raise ValueError("CHARGE_ELEMENT_BOUND_ACTION must be reject or warn.")
    if MD_SPEED_FLUSH_EVERY <= 0:
        raise ValueError("MD_SPEED_FLUSH_EVERY must be a positive integer.")
    if MD_SPEED_LOG_MODE not in {"overwrite", "append"}:
        raise ValueError("MD_SPEED_LOG_MODE must be overwrite or append.")
    if LOG_FREQ <= 0 or TRAJ_FREQ <= 0 or SNAPSHOT_FREQ <= 0:
        raise ValueError("LOG_FREQ, TRAJ_FREQ, and SNAPSHOT_FREQ must be positive integers.")
    if FORCE_ASSEMBLY_CLOSURE_TOL < 0 or CHARGE_SYNC_VERIFY_TOL < 0:
        raise ValueError("Force-closure and charge-sync tolerances must be non-negative.")
    if len(E_FIELD) != 3:
        raise ValueError("E_FIELD must contain exactly three components in V/Angstrom.")
    if PACKMAN_MAIN_PROCESS_GC_CYCLES < 0:
        raise ValueError("PACKMAN_MAIN_PROCESS_GC_CYCLES must be >= 0.")


# Independent force-component snapshots are disabled for ordinary MD.
SAVE_FORCE_VALIDATION_SNAPSHOTS = False
VALIDATION_OUTPUT_DIR = "validation_snapshots"
VALIDATION_SNAPSHOT_FREQ = 100
VALIDATION_SNAPSHOT_KEEP_LAST = 0
CHARGE_VALIDATION_MODE = "predicted_subsystem"
VALIDATION_CHARGE_MODE = CHARGE_VALIDATION_MODE

# Optional per-run settings. Relative paths are resolved from the run directory.
PMCHARGE_NORMALIZER_PATH = os.environ.get("PMCHARGE_NORMALIZER_PATH", "")

import json as _json

_override_file = os.environ.get("ADA_MLMM_CONFIG")
if _override_file:
    with open(_override_file, encoding="utf-8") as _handle:
        _overrides = _json.load(_handle)
    if not isinstance(_overrides, dict):
        raise ValueError("ADA_MLMM_CONFIG must contain a JSON object")
    for _name, _value in _overrides.items():
        if not _name.isupper() or _name not in globals():
            raise ValueError(f"Unknown configuration key: {_name}")
        globals()[_name] = _value
if PACMAN_ROOT and PACMAN_ROOT not in sys.path:
    sys.path.append(PACMAN_ROOT)

validate_config()
