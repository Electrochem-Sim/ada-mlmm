"Configure adaptive ML/MM geometry, dynamics, charge prediction, models and output."

import os
import sys
import torch

# 1. Paths, system files, and atom-type mapping
# PACMAN root directory. All PACMAN imports in utils.py are controlled here.
PACMAN_ROOT = os.environ.get("PACMAN_ROOT", "external/PACMAN-charge")
PACMAN_ROOT_CANDIDATES = [PACMAN_ROOT]
if PACMAN_ROOT and PACMAN_ROOT not in sys.path:
    sys.path.append(PACMAN_ROOT)

# Forced LAMMPS atom-type -> element mapping.
# This avoids ASE atomic number 0 / mass-guessing errors when reading LAMMPS data.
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
# Backward-compatible alias for the common misspelling without the final T.
FORCE_LAMMPS_TYPE_TO_ELEMEN = FORCE_LAMMPS_TYPE_TO_ELEMENT

LAMMPS_DATA_FILE = "FAN_system_after_nvt_data"
LAMMPS_FORCE_FIELD = "c_FAN_system.in.settings"

# Persistent full-system state used for controlled restart / charge restart.
FULL_STATE_DATA_FILE = "c_FAN_system.current.data"
DYNAMIC_CHARGE_SNAPSHOT_FILE = "c_FAN_system.current.initial_charges.npy"
# Immutable force-field charge reference. Unlike the dynamic snapshot, this file
# must never be overwritten by PACMAN updates or controlled restarts.
FIXED_CHARGE_REFERENCE_FILE = "c_FAN_system.fixed_mm_charges.npy"
# Exact committed hybrid atom indices; required to reproduce topology/order on a
# fresh Python process restart even when region atom counts happen to match.
ACTIVE_PARTITION_SNAPSHOT_FILE = "c_FAN_system.active_hybrid_indices.npy"

# Additive partition files.  Hybrid = ML/Buffer subsystem; MM region = complement.
HYBRID_DATA_FILE = "ml_subsystem.data"
HYBRID_FORCE_FIELD_FILE = "ml_subsystem.ff"
HYBRID_XYZ_FILE = "ml_subsystem.xyz"
MM_REGION_DATA_FILE = "mm_subsystem.data"
MM_REGION_FORCE_FIELD_FILE = "mm_subsystem.ff"

# 2. Computing resources
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAMMPS_CPUS = 4
MPI_ENABLED = True

# PACMAN is normally kept CPU-only to avoid competing with MACE GPU memory.
os.environ.setdefault("PACMAN_FORCE_CPU", "1")
PACKMAN_FORCE_CPU = True

# 3. MD stages, thermostat, and basic output cadence
# Three-stage run control.  Each stage can be enabled/disabled independently.
# Stage 1: geometry/force relaxation with ASE FIRE on the additive AP-ML/MM calculator.
MINIMIZATION_ENABLED = True
MINIMIZATION_STEPS = 500
MINIMIZATION_F_TOL = 0.05
MINIMIZATION_LOG_EVERY = 10
MINIMIZATION_SAVE_RESTART = True

# Stage 2: short NVT stabilization before production.
STABILIZATION_ENABLED = True
STABILIZATION_STEPS = 10000
STABILIZATION_TEMPERATURE = 300
STABILIZATION_TIME_STEP = 0.5
STABILIZATION_THERMOSTAT_TYPE = "langevin"
STABILIZATION_LANGEVIN_FRICTION = 0.05
STABILIZATION_THERMOSTAT_TAU = 10.0
STABILIZATION_PACKMAN_UPDATE_ENABLED = False
STABILIZATION_RESTART_CHECK_ENABLED = True
STABILIZATION_OUTPUT_ENABLED = True

# Stage 3: production MD.
PRODUCTION_ENABLED = True
PRODUCTION_STEPS = 1_000_000
PRODUCTION_TEMPERATURE = 300
PRODUCTION_TIME_STEP = 1.0
PRODUCTION_THERMOSTAT_TYPE = "langevin"
PRODUCTION_LANGEVIN_FRICTION = 0.01
PRODUCTION_THERMOSTAT_TAU = 10.0
PRODUCTION_PACKMAN_UPDATE_ENABLED = True
PRODUCTION_RESTART_CHECK_ENABLED = True
PRODUCTION_OUTPUT_ENABLED = True

# Backward-compatible aliases used by older helper functions and output defaults.
SIMULATION_STEPS = PRODUCTION_STEPS
TIME_STEP = PRODUCTION_TIME_STEP
TEMPERATURE = PRODUCTION_TEMPERATURE
THERMOSTAT_TYPE = PRODUCTION_THERMOSTAT_TYPE  # 'langevin' or 'berendsen'
LANGEVIN_FRICTION = PRODUCTION_LANGEVIN_FRICTION  # fs^-1
THERMOSTAT_TAU = PRODUCTION_THERMOSTAT_TAU  # fs
# Leave False by default because the electrode is constrained. Enable only after
# checking that removing mobile-center-of-mass motion is physically appropriate.
THERMOSTAT_FIXCM = False

OUTPUT_FREQ = 1000  # legacy/general output cadence
LOG_FREQ = 10  # md_log write interval
TRAJ_FREQ = 1000  # trajectory write interval

LOG_FILE = "md_log.lammps"
TRAJ_FILE = "md_traj.lammpstrj"
DUAL_TRAJECTORY_OUTPUT = False
TRAJ_FILE_WRAP = "md_traj_wrap.lammpstrj"
TRAJ_FILE_UNWRAP = "md_traj_unwrap.lammpstrj"

# 4. AP-ML/MM geometry, fixed atoms, electric field, and additive MM settings
# Dynamic AP weights are based on molecule center z coordinates.
Z_ML_BOUNDARY = 44.0
Z_BUFFER_BOUNDARY = 50.0
AP_UPDATE_FREQ = 100
BUFFER_WEIGHT_CUTOFF = 0.01

# Initial rectangular subsystem selection.  Complete molecules in this box are
# selected when initial subsystem files are generated.
XLO_SUB = -1.0
XHI_SUB = 35.0
YLO_SUB = -1.0
YHI_SUB = 27.0
ZLO_SUB = 15.0
ZHI_SUB = 50.0

# Fixed atom region.  This affects dynamics/thermostat only; it is independent of
# AP region and independent of PACMAN fixed-charge selection.
FIX_XLO = -1.0
FIX_XHI = 35.0
FIX_YLO = -1.0
FIX_YHI = 27.0
FIX_ZLO = -1.0
FIX_ZHI = 16.6

# External electric field.  The code uses current mm_charges by default so the
# field is consistent with the MM electrostatics after PACMAN updates.
# E_FIELD is interpreted directly in V/A, numerically equivalent to eV/(e*A).
# E_FIELD_SCALE is applied identically to field energy and force.
E_FIELD = [0.0, 0.0, 0.0]
E_FIELD_SCALE = 1.0
# Deprecated compatibility constant; no longer used silently.
E_FIELD_CONVERSION = 0.000144
CROSS_USE_CURRENT_MM_CHARGES = True

# Molecule IDs treated as bulk electrode/support for selective charge prediction.
BULK_MOL_IDS = [1]

# Additive subsystem MM calculators are local internal terms and therefore use
# short-range Coulomb/LJ.  The full-system MM calculator keeps long-range settings.
SUBSYSTEM_DISABLE_LONG_RANGE = True
SUBSYSTEM_LONG_STYLE = "lj/cut/coul/long"
SUBSYSTEM_CUT_STYLE = "lj/cut/coul/cut"

# Deprecated direct cross-force constants retained for compatibility with older
# additive experiments.  Current main.py uses three LAMMPS systems:
# E_cross = E_MM_full - E_MM_hybrid - E_MM_region.
COULOMB_CONSTANT = 14.3996454784255
KCALMOL_TO_EV = 0.0433641042591858
CROSS_LJ_CUTOFF = 8.0
CROSS_COULOMB_CUTOFF = 12.0
CROSS_LJ_SWITCH_WIDTH = 1.0
CROSS_COULOMB_SWITCH_WIDTH = 1.0
MIN_INTERACTION_DISTANCE = 1.0e-8
CROSS_USE_DYNAMIC_ML_CHARGES = True
CROSS_USE_MM_CHARGES_FOR_MM_REGION = True

# Force/energy mapping validation.  The corrected additive path follows the
# subtractive direct-order logic and does not remap through molecule IDs.
USE_LAMMPS_MOL_REMAP = False
MM_SUB_DIRECT_ORDER_LOG_ONCE = True
STRICT_FORCE_REMAP_CHECK = True
STRICT_MACE_OUTPUT_CHECK = True
SUB_FORCE_VALIDATE_ON_FIRST_CALL = True
SUB_FORCE_RAISE_ON_ORDER_VALIDATION_FAIL = True
SUB_ENERGY_SUM_TOL_ABS = 1.0e-4
SUB_ENERGY_SUM_TOL_REL = 1.0e-8
SUB_ENERGY_RAISE_ON_SUM_MISMATCH = False

# Runtime algebraic closure check for additive force assembly. The actual MD
# force is evaluated through the direct subtractive-equivalent expression, while
# the split additive expression is retained and checked as a diagnostic.
ADDITIVE_FORCE_CLOSURE_CHECK = True
ADDITIVE_FORCE_CLOSURE_TOL = 1.0e-8

# 5. MACE/ML settings
MACE_MODEL_PATH = os.environ.get("MACE_MODEL_PATH", "models/2024-01-07-mace-128-L2_epoch-199.model")
MACE_MODEL_TYPE = "mace_mp"
MACE_DEFAULT_DTYPE = "float32"
MACE_DISPERSION = False
MACE_MH1_HEAD = "omat_pbe"
MACE_ATOMIC_ENERGY_FALLBACK = "uniform_total"
ML_MM_ENERGY_ALIGN_ENABLED = True

# 6. PACMAN charge prediction
PMCHARGE_MODEL_PATH = os.environ.get(
    "PMCHARGE_MODEL_PATH", os.path.join(PACMAN_ROOT, "pth", "best_ddec", "ddec.pth")
)
PMCHARGE_ATOM_INIT = os.environ.get(
    "PMCHARGE_ATOM_INIT", os.path.join(PACMAN_ROOT, "model4pre", "atom_init.json")
)

PACKMAN_UPDATE_FREQ = 100
PACKMAN_UPDATE_AFTER_RESTART = False

# Prediction backend: 'direct', 'subprocess', or 'worker'.
PACKMAN_PREDICT_MODE = "worker"
PACKMAN_PREDICT_IN_SUBPROCESS = True
PACKMAN_USE_PERSISTENT_WORKER = True
PACKMAN_WORKER_START_METHOD = "spawn"
PACKMAN_SUBPROCESS_START_METHOD = PACKMAN_WORKER_START_METHOD
PACKMAN_WORKER_START_TIMEOUT = 300.0
PACKMAN_WORKER_PREDICT_TIMEOUT = 1800.0
PACKMAN_SUBPROCESS_TIMEOUT = PACKMAN_WORKER_PREDICT_TIMEOUT
PACKMAN_WORKER_RESTART_EVERY_N_UPDATES = 2000
PACKMAN_WORKER_RESTART_EVERY = PACKMAN_WORKER_RESTART_EVERY_N_UPDATES
PACKMAN_WORKER_MEMORY_LIMIT_MB = 0.0
PACKMAN_WORKER_LOG_MEMORY = True
PACKMAN_MEMORY_LOG = PACKMAN_WORKER_LOG_MEMORY
PACKMAN_WORKER_TORCH_THREADS = 4
PACKMAN_TORCH_NUM_THREADS = PACKMAN_WORKER_TORCH_THREADS

# Charge-prediction region:
#   'full'      : predict all atoms.
#   'selective' : predict electrolyte + surface electrode; deep electrode fixed.
#   'subsystem' : predict active AP hybrid atoms only; all outside charges fixed.
PACKMAN_PREDICT_REGION = "subsystem"
PACKMAN_SUBSYSTEM_CHARGE_MATCH_FIXED_TOTAL = True
PREDICT_ELECTRODE_THICKNESS = 2.0
KEEP_BULK_CHARGES_FIXED = True

# Charge conservation and safety.
# In subsystem mode, normalize to the immutable force-field charge sum of the
# current predicted atoms, never to the previous dynamic charge history.
PACKMAN_CHARGE_TARGET_SOURCE = "fixed_reference"  # 'fixed_reference' or 'previous_dynamic'
STRICT_CHARGE_CHANGE_CHECK = True
CHARGE_UPDATE_REJECT_ACTION = "skip"
MAX_SINGLE_ATOM_CHARGE_CHANGE = 2.0
MAX_TOTAL_CHARGE_CHANGE_PER_UPDATE = 1000.0
PACKMAN_PER_ATOM_SHIFT_WARN = 0.05
PACKMAN_CHARGE_CONSERVATION_TOL = 1.0e-8

# Absolute, element-resolved guards catch sign flips that delta-q-only checks miss.
# Bounds are deliberately broad; tighten only after inspecting validated PACMAN data.
CHARGE_ABSOLUTE_MAX = 2.5
CHARGE_ELEMENT_BOUNDS_ENABLED = True
CHARGE_ELEMENT_BOUNDS = {
    "Li": (-1.5, 1.5),
    "F": (-1.5, 1.5),
}
CHARGE_ELEMENT_BOUND_ACTION = "reject"  # 'reject' or 'warn'

# Accepted-update diagnostics used to detect artificial charge polarization.
CHARGE_DIAGNOSTICS_FILE = "charge_diagnostics.tsv"
CHARGE_DIPOLE_Z_WARN_CHANGE = 100.0  # e*A per accepted update; warning only

# Per-step Li motion/force decomposition. This distinguishes charge/MM driving
# from the AP ML correction and from any external electric field.
SAVE_LI_DRIFT_DIAGNOSTICS = True
LI_DRIFT_DIAGNOSTICS_FILE = "li_drift_diagnostics.tsv"
LI_DRIFT_DIAGNOSTICS_FREQ = LOG_FREQ

# Validate inherited dynamic charges before any calculator is initialized.
INVALID_RESTART_CHARGE_ACTION = "reset_to_fixed"  # 'reset_to_fixed' or 'fatal'
RESTART_CHARGE_VALIDATION_TOL = 1.0e-8

F_CHARGE_CORRECTION_ENABLED = False
ENABLE_F_CHARGE_CORRECTION = F_CHARGE_CORRECTION_ENABLED
F_CHARGE_PHYSICAL_THRESHOLD = -0.05
F_CHARGE_EMERGENCY_AVERAGE = -0.11

# Charge smoothing is supported but can be set to 1/off for stricter instantaneous
# charge updates.
CHARGE_SMOOTHING_ENABLED = False
ENABLE_CHARGE_SMOOTHING = CHARGE_SMOOTHING_ENABLED
CHARGE_SMOOTHING_STEPS = 10
SMOOTHING_LOG_OUTPUT = True

# 7. Stability checks, restarts, sliding boundary, and saved outputs
FORCE_NAN_CHECK = True
MAX_FORCE_THRESHOLD = 1000.0
FORCE_EMERGENCY_TERMINATE = True

RESTART_CHECK_INTERVAL = 100
RESTART_WARNING_THRESHOLD = 1.0
RESTART_TRIGGER_Z = 30.0
DYNAMIC_RESTART_TRIGGER_ENABLED = True
RESTART_TRIGGER_MARGIN = 0.0

AP_MASK_RESTART_ENABLED = False
AP_MASK_RESTART_MIN_CHANGED_ATOMS = 10

SLIDING_BOUNDARY_ENABLED = False
SLIDING_EXECUTION_FREQ = 1000
SLIDING_SINGLE_STEP_DISTANCE = 0.01
SLIDING_MAX_TOTAL_DISTANCE = 50.0
SLIDING_INITIAL_ML_RIGHT = Z_ML_BOUNDARY
SLIDING_INITIAL_BUFFER_RIGHT = Z_BUFFER_BOUNDARY
SLIDING_RESTART_ACCUMULATED_DISTANCE = 0.05

ENERGY_ANOMALY_DETECTION_ENABLED = True
ENERGY_BALANCE_STEPS = 10000
ENERGY_SINGLE_STEP_EMERGENCY_THRESHOLD = 100.0
ENERGY_SINGLE_STEP_WARNING_THRESHOLD = 30.0
ENERGY_MAX_CONSECUTIVE_ANOMALIES = 10
ENERGY_CONSECUTIVE_TOTAL_THRESHOLD = 150.0

# Charge history.  This is counted by accepted PACMAN updates, not by raw MD step.
# Example: PACKMAN_UPDATE_FREQ=100 and CHARGE_HISTORY_SAVE_EVERY_N_UPDATES=10
# saves the 10th, 20th, 30th... accepted PACMAN updates, i.e. roughly
# MD steps 1000, 2000, 3000... if no update is rejected.
CHARGE_HISTORY_DIR = "charge_history"
SAVE_CHARGE_HISTORY = True
CHARGE_HISTORY_SAVE_EVERY_N_UPDATES = 10
CHARGE_HISTORY_SAVE_FIRST_UPDATE = True
CHARGE_HISTORY_KEEP_LAST = 2000

# Full structure snapshots independent of trajectory output.
SNAPSHOTS_DIR = "snapshots"
SAVE_SNAPSHOTS = True
SNAPSHOT_FREQ = 1000
SNAPSHOT_SAVE_EVERY_N = 1
SNAPSHOT_KEEP_LAST = 20

# Controlled-restart full data files.
RESTART_FILES_DIR = "restart_files"
SAVE_RESTART_FILES = True
RESTART_FILES_KEEP_LAST = 20

# Optional validation output placeholders, kept compatible with subtractive config.
RESTART_VALIDATION_DIR = "restart_validation_results"
ENABLE_RESTART_VALIDATION = False
RESTART_VALIDATION_KEEP_LAST = 50

# 11. Subtractive-workflow compatibility and controlled-restart policy
# These names/values mirror the validated subtractive AP-ML/MM workflow.  The
# additive driver treats them as authoritative; legacy additive names above are
# retained as aliases for backward compatibility.
ENABLE_MINIMIZATION_STAGE = True
MINIMIZATION_ENABLED = ENABLE_MINIMIZATION_STAGE
MINIMIZATION_FATAL_ON_FAIL = True

ENABLE_EQUILIBRATION_STAGE = True
EQUILIBRATION_STEPS = 10000
EQUILIBRATION_TEMPERATURE = 298
EQUILIBRATION_TIME_STEP = 1.0
EQUILIBRATION_THERMOSTAT_TYPE = "langevin"
EQUILIBRATION_LANGEVIN_FRICTION = 0.01
EQUILIBRATION_THERMOSTAT_TAU = 10.0
EQUILIBRATION_PACKMAN_UPDATE_ENABLED = True
EQUILIBRATION_RESTART_CHECK_ENABLED = True
EQUILIBRATION_OUTPUT_ENABLED = True

ENABLE_PRODUCTION_STAGE = True
PRODUCTION_ENABLED = ENABLE_PRODUCTION_STAGE
PRODUCTION_STEPS = 1_000_000
PRODUCTION_TEMPERATURE = 298
PRODUCTION_TIME_STEP = 1.0
PRODUCTION_THERMOSTAT_TYPE = "langevin"
PRODUCTION_LANGEVIN_FRICTION = 0.01
PRODUCTION_THERMOSTAT_TAU = 10.0
PRODUCTION_PACKMAN_UPDATE_ENABLED = True
PRODUCTION_RESTART_CHECK_ENABLED = True
PRODUCTION_OUTPUT_ENABLED = True

# Keep the same AP geometry/update cadence as the subtractive implementation.
Z_ML_BOUNDARY = 44.0
Z_BUFFER_BOUNDARY = 50.0
AP_UPDATE_FREQ = 10
BUFFER_WEIGHT_CUTOFF = 0.001

# Frozen atoms are selected in one authoritative way, matching subtraction.
FIX_ATOM_SELECTION_MODE = "bulk_box"

# AP-mask jitter alone never rebuilds or restarts.  Only the physical boundary
# test (a non-reference MM molecule entering the pure-ML region), or another
# explicitly enabled mechanism, may request a controlled segment restart.
AP_MASK_RESTART_ENABLED = False
AP_MASK_RESTART_MIN_CHANGED_ATOMS = 1
DYNAMIC_RESTART_TRIGGER_ENABLED = True
RESTART_TRIGGER_MARGIN = 0.0
RESTART_CHECK_INTERVAL = 100

# Restart states inherit positions, velocities, charges, and global step.
RESTART_TEMPERATURE_NORMALIZATION = False
RESTART_MAX_TEMPERATURE_DEVIATION = 50.0

# PACMAN smoothing must finish inside one named MD stage.
CHARGE_SMOOTHING_ENABLED = True
ENABLE_CHARGE_SMOOTHING = CHARGE_SMOOTHING_ENABLED
CHARGE_SMOOTHING_STEPS = 10

# the EQUILIBRATION_* / PRODUCTION_* names above preferentially.
STABILIZATION_ENABLED = ENABLE_EQUILIBRATION_STAGE
STABILIZATION_STEPS = EQUILIBRATION_STEPS
STABILIZATION_TEMPERATURE = EQUILIBRATION_TEMPERATURE
STABILIZATION_TIME_STEP = EQUILIBRATION_TIME_STEP
STABILIZATION_THERMOSTAT_TYPE = EQUILIBRATION_THERMOSTAT_TYPE
STABILIZATION_LANGEVIN_FRICTION = EQUILIBRATION_LANGEVIN_FRICTION
STABILIZATION_THERMOSTAT_TAU = EQUILIBRATION_THERMOSTAT_TAU
STABILIZATION_PACKMAN_UPDATE_ENABLED = EQUILIBRATION_PACKMAN_UPDATE_ENABLED
STABILIZATION_RESTART_CHECK_ENABLED = EQUILIBRATION_RESTART_CHECK_ENABLED
STABILIZATION_OUTPUT_ENABLED = EQUILIBRATION_OUTPUT_ENABLED

# 13. Pure-MD performance monitoring
# The timer starts immediately before each ASE dyn.run() segment and pauses as
# soon as dyn.run() returns. Therefore it excludes model/calculator startup,
# initial energy evaluation, FIRE minimization, and calculator rebuild time
# between controlled AP restarts. It includes all work performed during MD:
# AP-ML/MM force calls, PACMAN updates/smoothing, diagnostics, logs, and trajectory
# writes. This is the recommended end-to-end MD throughput for interval tests.
MD_SPEED_MONITOR_ENABLED = True
MD_SPEED_REPORT_INTERVAL_PS = 1.0
MD_SPEED_LOG_FILE = "md_speed.tsv"
MD_SPEED_PRINT_CONSOLE = True
MD_SPEED_FLUSH_EVERY = 1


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
