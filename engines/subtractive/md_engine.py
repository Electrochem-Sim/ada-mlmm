# -*- coding: utf-8 -*-
"Provide fixed-atom-aware Langevin dynamics, minimization and temperature utilities."

import numpy as np
from ase import Atoms
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase import units
from ase.md.langevin import Langevin as AseLangevin


class VelocityVerletNVT:
    def __init__(
        self,
        atoms: Atoms,
        timestep: float,
        temperature: float,
        tau_thermo: float = 50.0,
        fix_mask: np.ndarray = None,
    ):
        """
        Initialize Velocity Verlet NVT MD engine
        :param atoms: ASE Atoms object of the system
        :param timestep: MD time step in femtoseconds (fs)
        :param temperature: Target temperature in Kelvin (K)
        :param tau_thermo: Thermostat coupling time in fs
        :param fix_mask: Boolean numpy array, True means atom is fixed (frozen)
        """
        self.atoms = atoms.copy()
        self.timestep = timestep  # Unit: fs
        self.temperature = temperature  # Unit: K
        self.tau_thermo = tau_thermo  # Unit: fs

        # Fix mask setup
        if fix_mask is None:
            self.fix_mask = np.zeros(len(atoms), dtype=bool)
        else:
            self.fix_mask = fix_mask.copy()

        self.move_mask = ~self.fix_mask  # True means atom is moving

        # Validate atomic masses
        self._validate_atomic_masses()
        # Initialize velocities
        self._initialize_velocities()

        # Explicitly zero out velocities for fixed atoms
        if np.any(self.fix_mask):
            vel = self.atoms.get_velocities()
            vel[self.fix_mask] = 0.0
            self.atoms.set_velocities(vel)

    def _validate_atomic_masses(self):
        """Check for valid non-zero atomic masses"""
        masses = self.atoms.get_masses()
        if np.any(masses <= 0) or len(masses) == 0:
            raise ValueError("Atoms object contains invalid masses (zero, negative, or empty)")

    def _initialize_velocities(self):
        """Initialize atomic velocities from Maxwell-Boltzmann distribution (only on moving atoms)"""
        # Create a temporary atoms object for velocity generation if we have fixed atoms
        if np.any(self.fix_mask):
            # Generate temp distribution
            temp_atoms = self.atoms.copy()
            MaxwellBoltzmannDistribution(temp_atoms, temperature_K=self.temperature)
            # Copy velocities only to moving atoms
            vel = self.atoms.get_velocities()
            vel[self.move_mask] = temp_atoms.get_velocities()[self.move_mask]
            self.atoms.set_velocities(vel)
        else:
            MaxwellBoltzmannDistribution(self.atoms, temperature_K=self.temperature)

    def remove_com_motion(self):
        """Remove center of mass translational motion to prevent system drift (only considers moving atoms)"""
        velocities = self.atoms.get_velocities()
        masses = self.atoms.get_masses()

        # Only consider moving atoms for COM calculation to avoid dragging fixed atoms
        m_mov = masses[self.move_mask]
        v_mov = velocities[self.move_mask]

        total_mass = np.sum(m_mov)
        if total_mass < 1e-6:
            return

        com_velocity = np.sum(m_mov[:, np.newaxis] * v_mov, axis=0) / total_mass
        velocities -= com_velocity

        # Re-zero fixed atoms
        velocities[self.fix_mask] = 0.0
        self.atoms.set_velocities(velocities)

    def remove_rotation(self):
        """Remove overall rotational motion (skipped if atoms are fixed, as it usually causes issues)"""
        pass  # Usually better not to remove rotation when having a fixed substrate

    def apply_berendsen_thermostat(self) -> None:
        """Apply Berendsen thermostat to maintain target temperature (only on moving atoms)"""
        # Calculate temperature only from moving atoms
        vel = self.atoms.get_velocities()
        masses = self.atoms.get_masses()

        m_mov = masses[self.move_mask]
        v_mov = vel[self.move_mask]

        # E_kin = 1/2 * m * v^2
        e_kin = 0.5 * np.sum(m_mov * np.sum(v_mov**2, axis=1))
        n_dof = 3 * len(m_mov) - 3  # Approx DOF
        if n_dof <= 0:
            return

        current_temp = (2 * e_kin) / (n_dof * units.kB)

        # Avoid division by zero at very low temperatures
        if current_temp < 1e-6:
            return

        # Calculate velocity scaling factor
        scale_factor = np.sqrt(
            1 + (self.temperature / current_temp - 1) * (self.timestep / self.tau_thermo)
        )

        # Apply scaling only to moving atoms
        vel[self.move_mask] *= scale_factor
        self.atoms.set_velocities(vel)

    def step_first_half(self, forces_total: np.ndarray) -> None:
        """
        First half of Velocity Verlet integration
        Update velocity to t+dt/2, position to t+dt
        :param forces_total: Total forces on atoms at time t (unit: eV/Angstrom)
        """
        # Convert time step from fs to ASE internal time units
        dt_ase = self.timestep * units.fs
        # Get atomic masses (unit: amu, ASE internal unit)
        masses = self.atoms.get_masses()[:, np.newaxis]

        # Get current velocities and positions
        velocities = self.atoms.get_velocities()
        positions = self.atoms.get_positions()

        # Update velocity to t+dt/2: v(t+dt/2) = v(t) + 0.5 * dt * a(t)
        # Only update moving atoms
        velocities[self.move_mask] += (
            0.5 * dt_ase * forces_total[self.move_mask] / masses[self.move_mask]
        )

        # Update position to t+dt: r(t+dt) = r(t) + dt * v(t+dt/2)
        positions[self.move_mask] += dt_ase * velocities[self.move_mask]

        # Update atoms object
        self.atoms.set_positions(positions)
        self.atoms.set_velocities(velocities)

    def step_second_half(self, forces_total: np.ndarray, step: int = 0) -> None:
        """
        Second half of Velocity Verlet integration
        Update velocity to t+dt using forces at t+dt, apply thermostat
        :param forces_total: Total forces on atoms at time t+dt (unit: eV/Angstrom)
        :param step: Current MD step number
        """
        # Convert time step from fs to ASE internal time units
        dt_ase = self.timestep * units.fs
        # Get atomic masses
        masses = self.atoms.get_masses()[:, np.newaxis]

        # Get current velocities (at t+dt/2)
        velocities = self.atoms.get_velocities()

        # Update velocity to t+dt: v(t+dt) = v(t+dt/2) + 0.5 * dt * a(t+dt)
        velocities[self.move_mask] += (
            0.5 * dt_ase * forces_total[self.move_mask] / masses[self.move_mask]
        )

        self.atoms.set_velocities(velocities)

        # Apply thermostat to maintain NVT ensemble
        self.apply_berendsen_thermostat()


class FIREMinimization:
    def __init__(
        self,
        atoms: Atoms,
        mm_calc,
        f_tol: float = 0.05,
        max_steps: int = 1000,
        fix_mask: np.ndarray = None,
    ):
        """
        FIRE energy minimizer for initial structure relaxation
        :param atoms: ASE Atoms object
        :param mm_calc: LAMMPS MM calculator for force/energy calculation
        :param f_tol: Maximum force tolerance for convergence (eV/Angstrom)
        :param max_steps: Maximum minimization steps
        :param fix_mask: Boolean numpy array, True means atom is fixed
        """
        self.atoms = atoms.copy()
        self.mm_calc = mm_calc
        self.f_tol = f_tol
        self.max_steps = max_steps

        if fix_mask is None:
            self.fix_mask = np.zeros(len(atoms), dtype=bool)
        else:
            self.fix_mask = fix_mask
        self.move_mask = ~self.fix_mask

        # FIRE algorithm parameters
        self.dt_init = 0.1 * units.fs
        self.dt_max = 1.0 * units.fs
        self.n_min = 5
        self.f_inc = 1.1
        self.f_dec = 0.5
        self.alpha_init = 0.1
        self.f_alpha = 0.99

    def run(self) -> Atoms:
        """Run FIRE minimization and return relaxed atoms object"""
        dt = self.dt_init
        alpha = self.alpha_init
        n_neg = 0
        velocities = np.zeros_like(self.atoms.get_positions())
        masses = self.atoms.get_masses()[:, np.newaxis]

        for step in range(self.max_steps):
            # Calculate forces at current position
            _, forces, _ = self.mm_calc.calculate_full_system(self.atoms)

            # Zero out forces on fixed atoms to prevent them from moving
            forces[self.fix_mask] = 0.0

            max_force = 0.0
            if len(forces[self.move_mask]) > 0:
                max_force = np.max(
                    np.abs(forces[self.move_mask])
                )  # Check max force only on moving parts

            # Check for convergence
            if max_force < self.f_tol:
                print(
                    f"[Minimizer] Converged at step {step}, max force (moving): {max_force:.4f} eV/Angstrom"
                )
                break

            # Calculate power (only on moving atoms)
            power = np.sum(forces[self.move_mask] * velocities[self.move_mask])

            # Update velocities
            velocities[self.move_mask] += dt * forces[self.move_mask] / masses[self.move_mask]

            # FIRE algorithm logic
            if power > 0:
                n_neg += 1
                if n_neg > self.n_min:
                    dt = min(dt * self.f_inc, self.dt_max)
                    alpha *= self.f_alpha
            else:
                n_neg = 0
                dt *= self.f_dec
                alpha = self.alpha_init
                velocities[self.move_mask] = 0.0

            # Apply velocity mixing
            norm_f = np.linalg.norm(forces[self.move_mask])
            norm_v = np.linalg.norm(velocities[self.move_mask])
            if norm_f > 1e-10 and norm_v > 1e-10:
                velocities[self.move_mask] = (1 - alpha) * velocities[
                    self.move_mask
                ] + alpha * forces[self.move_mask] / norm_f * norm_v

            # Update positions
            positions = self.atoms.get_positions()
            positions[self.move_mask] += dt * velocities[self.move_mask]
            boxlo = np.asarray(self.atoms.info.get("lammps_boxlo", [0.0, 0.0, 0.0]), dtype=float)
            cell = np.asarray(self.atoms.get_cell(), dtype=float)
            inv_cell = np.linalg.inv(cell)
            frac = np.dot(positions - boxlo, inv_cell)
            positions_wrapped = boxlo + np.dot(frac - np.floor(frac), cell)
            self.atoms.set_positions(positions_wrapped)

            # Print progress every 50 steps
            if step % 50 == 0:
                print(f"[Minimizer] Step {step}, max force (moving): {max_force:.4f} eV/Angstrom")

        if step == self.max_steps - 1:
            print(
                f"[Minimizer] Reached max steps {self.max_steps}, final max force (moving): {max_force:.4f} eV/Angstrom"
            )

        return self.atoms


def _log(msg):
    """Internal log function for MD engine (only prints on rank 0)"""
    from utils import rank

    if rank == 0:
        print(f"[MD Engine] {msg}", flush=True)


def calculate_temperature(atoms: Atoms, fix_mask: np.ndarray = None) -> float:
    """
    Compute the mobile-atom diagnostic temperature using the supplied 3N-3 convention
    Preserves original large-mass method logic, does not affect existing thermostat
    """
    if fix_mask is None:
        fix_mask = np.zeros(len(atoms), dtype=bool)

    move_mask = ~fix_mask
    n_moving = np.sum(move_mask)

    if n_moving < 3:
        return 0.0

    velocities = atoms.get_velocities()[move_mask]
    masses = atoms.get_masses()[move_mask]

    # Calculate kinetic energy
    e_kin = 0.5 * np.sum(masses * np.sum(velocities**2, axis=1))

    # Degrees of freedom: 3N - 3
    n_dof = 3 * n_moving - 3
    temperature = (2 * e_kin) / (n_dof * units.kB)

    return temperature


def normalize_velocities_to_temperature(
    atoms: Atoms, target_temp: float, fix_mask: np.ndarray = None
) -> None:
    """
    Renormalize velocities to target temperature
    Only acts on moving atoms, preserves velocity distribution shape
    """
    if fix_mask is None:
        fix_mask = np.zeros(len(atoms), dtype=bool)

    move_mask = ~fix_mask
    n_moving = np.sum(move_mask)

    if n_moving < 3:
        return

    current_temp = calculate_temperature(atoms, fix_mask)

    if current_temp < 1e-6:
        _log(f"  [WARNING] Current temperature is zero, skipping normalization")
        return

    # Calculate scaling factor
    scale_factor = np.sqrt(target_temp / current_temp)

    # Apply scaling
    velocities = atoms.get_velocities()
    velocities[move_mask] *= scale_factor
    atoms.set_velocities(velocities)

    # Verify
    new_temp = calculate_temperature(atoms, fix_mask)
    _log(
        f"  [SUCCESS] Velocities normalized: {current_temp:.2f} K -> {new_temp:.2f} K (target: {target_temp} K)"
    )


class LangevinNVT_Compatible(AseLangevin):
    "ASE Langevin integrator with frozen atoms excluded from stochastic motion."

    def __init__(
        self,
        atoms,
        timestep,
        temperature_K,
        friction,
        fix_mask=None,
        fixcm=False,
        rng=None,
        **kwargs,
    ):

        if fix_mask is None:
            self.fix_mask = np.zeros(len(atoms), dtype=bool)
        else:
            self.fix_mask = fix_mask.copy()
        self.move_mask = ~self.fix_mask
        self.n_moving = np.sum(self.move_mask)

        super().__init__(
            atoms=atoms,
            timestep=timestep,
            temperature_K=temperature_K,
            friction=friction,
            fixcm=fixcm,
            rng=rng,
            **kwargs,
        )

        self.updatevars()

    def updatevars(self):

        super().updatevars()

        if self.n_moving == len(self.atoms):
            return

        self.sigma = np.sqrt(2 * self.temp * self.fr / self.masses)
        self.sigma[self.fix_mask] = 0.0

        dt = self.dt
        fr = self.fr
        self.c3 = np.sqrt(dt) * self.sigma / 2.0 - dt**1.5 * fr * self.sigma / 8.0
        self.c5 = dt**1.5 * self.sigma / (2 * np.sqrt(3))
        self.c4 = fr / 2.0 * self.c5

    def step(self, forces=None):

        if self.n_moving == len(self.atoms):
            return super().step(forces)

        atoms = self.atoms
        natoms = len(atoms)

        if forces is None:
            forces = atoms.get_forces(md=True)

        self.v = atoms.get_velocities()

        xi = self.rng.standard_normal(size=(natoms, 3))
        eta = self.rng.standard_normal(size=(natoms, 3))
        xi[self.fix_mask] = 0.0
        eta[self.fix_mask] = 0.0

        for constraint in self.atoms.constraints:
            if hasattr(constraint, "redistribute_forces_md"):
                constraint.redistribute_forces_md(atoms, xi, rand=True)
                constraint.redistribute_forces_md(atoms, eta, rand=True)

        self.comm.broadcast(xi, 0)
        self.comm.broadcast(eta, 0)

        self.rnd_pos = self.c5 * eta
        self.rnd_vel = self.c3 * xi - self.c4 * eta

        if self.fix_com:
            factor = np.sqrt(self.n_moving / (self.n_moving - 1.0))

            sum_rnd_pos = self.rnd_pos[self.move_mask].sum(axis=0) / self.n_moving
            sum_rnd_vel = (self.rnd_vel[self.move_mask] * self.masses[self.move_mask]).sum(
                axis=0
            ) / (self.masses[self.move_mask] * self.n_moving)

            self.rnd_pos[self.move_mask] -= sum_rnd_pos
            self.rnd_vel[self.move_mask] -= sum_rnd_vel
            self.rnd_pos[self.move_mask] *= factor
            self.rnd_vel[self.move_mask] *= factor

        self.v[self.move_mask] += (
            self.c1 * forces[self.move_mask] / self.masses[self.move_mask]
            - self.c2 * self.v[self.move_mask]
            + self.rnd_vel[self.move_mask]
        )

        x = atoms.get_positions()
        x_new = x.copy()
        x_new[self.move_mask] += self.dt * self.v[self.move_mask] + self.rnd_pos[self.move_mask]
        atoms.set_positions(x_new)

        self.v = (atoms.get_positions() - x - self.rnd_pos) / self.dt
        self.v[self.fix_mask] = 0.0

        forces = atoms.get_forces(md=True)

        self.v[self.move_mask] += (
            self.c1 * forces[self.move_mask] / self.masses[self.move_mask]
            - self.c2 * self.v[self.move_mask]
            + self.rnd_vel[self.move_mask]
        )

        self.v[self.fix_mask] = 0.0

        atoms.set_momenta(self.v * self.masses)

        return forces
