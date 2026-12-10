#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Preprocessing for additive AP-ML/MM.

This script builds the two region-specific coordinate/force-field sets required by the
additive workflow:
1. Hybrid region (ML + buffer): data, force-field, xyz.
2. Pure MM region: data, force-field.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    HYBRID_DATA_FILE,
    HYBRID_FORCE_FIELD_FILE,
    HYBRID_XYZ_FILE,
    MM_REGION_DATA_FILE,
    MM_REGION_FORCE_FIELD_FILE,
    LAMMPS_DATA_FILE,
    LAMMPS_FORCE_FIELD,
)
from utils import initialize_subsystem_files, rank


def log(msg: str):
    if rank == 0:
        print(f"[Preprocessing] {msg}", flush=True)


def main():
    log("=" * 60)
    log("ADDITIVE AP-ML/MM SUBSYSTEM PREPROCESSOR")
    log("=" * 60)

    if not os.path.exists(LAMMPS_DATA_FILE):
        log(f"ERROR: Missing LAMMPS data file: {LAMMPS_DATA_FILE}")
        return
    if not os.path.exists(LAMMPS_FORCE_FIELD):
        log(f"ERROR: Missing LAMMPS force-field file: {LAMMPS_FORCE_FIELD}")
        return

    initialize_subsystem_files()

    log("Generated files:")
    log(f"  Hybrid region: {HYBRID_DATA_FILE}, {HYBRID_FORCE_FIELD_FILE}, {HYBRID_XYZ_FILE}")
    log(f"  MM region:     {MM_REGION_DATA_FILE}, {MM_REGION_FORCE_FIELD_FILE}")
    log("Preprocessing complete.")


if __name__ == "__main__":
    main()
