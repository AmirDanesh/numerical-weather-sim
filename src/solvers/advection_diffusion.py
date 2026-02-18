"""
Advection-Diffusion Equation Solver.

This module implements solvers for the advection-diffusion equation,
which describes the transport and spreading of scalar quantities
(temperature, moisture, pollutants) in a fluid.
"""

from typing import Tuple, Optional
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.grid import Grid2D
from core.state import AtmosphericState
from core.constants import PhysicalConstants, EARTH_CONSTANTS
from solvers.base_solver import BaseSolver, StencilOperations
from solvers.time_integration import create_integrator


class AdvectionDiffusionSolver(BaseSolver):
    """
    Solver for the 2D Advection-Diffusion Equation.
    
    Solves the equation:
        ∂φ/∂t + u ∂φ/∂x + v ∂φ/∂y = κ ∇²φ + S
    
    where:
        φ: scalar quantity (temperature, concentration, etc.)
        u, v: advecting velocity field
        κ: diffusion coefficient
        S: source/sink term
    
    The solver can operate with:
        - Fixed velocity field (external advection)
        - Coupled with shallow water (internal advection)
    
    Attributes:
        grid: Computational grid
        diffusion: Diffusion coefficient κ (m²/s)
        advection_scheme: 'central', 'upwind', or 'lax_wendroff'
    """
    
    def __init__(
        self,
        grid: Grid2D,
        constants: Optional[PhysicalConstants] = None,
        use_gpu: bool = False,
        num_threads: int = 0,
        diffusion: float = 100.0,
        advection_scheme: str = 'central',
        time_scheme: str = 'rk4',
        **kwargs
    ):
        """
        Initialize the advection-diffusion solver.
        
        Args:
            grid: Computational grid
            constants: Physical constants
            use_gpu: Enable GPU acceleration
            num_threads: Number of CPU threads
            diffusion: Diffusion coefficient (m²/s)
            advection_scheme: Advection discretization scheme
            time_scheme: Time integration scheme
        """
        super().__init__(grid, constants, use_gpu, num_threads, **kwargs)
        
        self.diffusion = diffusion
        self.advection_scheme = advection_scheme.lower()
        self.time_scheme = time_scheme
        
        # Velocity field (can be set externally)
        self._u = grid.zeros()
        self._v = grid.zeros()
        
        # Source term (optional)
        self._source = None
        
        # Grid parameters
        self._dx = grid.dx
        self._dy = grid.dy
        
        # Create time integrator
        self._integrator = create_integrator(
            time_scheme,
            self._compute_scalar_tendency
        )
    
    def set_velocity(self, u: np.ndarray, v: np.ndarray) -> None:
        """
        Set the advecting velocity field.
        
        Args:
            u: x-velocity component
            v: y-velocity component
        """
        self._u = u.astype(self.dtype)
        self._v = v.astype(self.dtype)
    
    def set_source(self, source: np.ndarray) -> None:
        """
        Set source/sink term.
        
        Args:
            source: Source term array (units: [φ]/s)
        """
        self._source = source.astype(self.dtype)
    
    def _compute_scalar_tendency(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute tendency for scalar field stored in h.
        
        For the advection-diffusion solver, we use the h field
        to store the scalar quantity being advected.
        
        Returns:
            (dφ/dt, 0, 0) - only scalar tendency is non-zero
        """
        phi = state.h  # Scalar field stored in h
        u = self._u
        v = self._v
        kappa = self.diffusion
        dx = self._dx
        dy = self._dy
        
        # Compute advection term
        if self.advection_scheme == 'upwind':
            dphi_dt = self._advection_upwind(phi, u, v, dx, dy)
        elif self.advection_scheme == 'lax_wendroff':
            dphi_dt = self._advection_lax_wendroff(phi, u, v, dx, dy)
        else:  # central
            dphi_dt = self._advection_central(phi, u, v, dx, dy)
        
        # Add diffusion term
        if kappa > 0:
            laplacian = StencilOperations.laplacian_2nd(phi, dx, dy)
            dphi_dt += kappa * laplacian
        
        # Add source term
        if self._source is not None:
            dphi_dt += self._source
        
        # Return as tendencies (scalar in h, no velocity changes)
        return dphi_dt, np.zeros_like(phi), np.zeros_like(phi)
    
    def _advection_central(
        self,
        phi: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        dx: float,
        dy: float
    ) -> np.ndarray:
        """
        Compute advection using central differences.
        
        Returns: -u ∂φ/∂x - v ∂φ/∂y
        """
        dphidx = StencilOperations.gradient_x_2nd(phi, dx)
        dphidy = StencilOperations.gradient_y_2nd(phi, dy)
        return -(u * dphidx + v * dphidy)
    
    def _advection_upwind(
        self,
        phi: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        dx: float,
        dy: float
    ) -> np.ndarray:
        """
        Compute advection using upwind differencing.
        
        Upwind schemes are more stable but more diffusive.
        """
        # X-direction upwind
        phi_plus_x = np.roll(phi, -1, axis=1)
        phi_minus_x = np.roll(phi, 1, axis=1)
        
        forward_x = (phi_plus_x - phi) / dx
        backward_x = (phi - phi_minus_x) / dx
        dphidx = np.where(u > 0, backward_x, forward_x)
        
        # Y-direction upwind
        phi_plus_y = np.roll(phi, -1, axis=0)
        phi_minus_y = np.roll(phi, 1, axis=0)
        
        forward_y = (phi_plus_y - phi) / dy
        backward_y = (phi - phi_minus_y) / dy
        dphidy = np.where(v > 0, backward_y, forward_y)
        
        return -(u * dphidx + v * dphidy)
    
    def _advection_lax_wendroff(
        self,
        phi: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        dx: float,
        dy: float
    ) -> np.ndarray:
        """
        Compute advection using Lax-Wendroff scheme.
        
        Second-order in time and space with less numerical diffusion.
        Note: This is a simplified 1D-split version.
        """
        # First-order terms (central)
        dphidx = StencilOperations.gradient_x_2nd(phi, dx)
        dphidy = StencilOperations.gradient_y_2nd(phi, dy)
        
        # Second-order corrections
        d2phidx2 = (
            np.roll(phi, -1, axis=1) - 2*phi + np.roll(phi, 1, axis=1)
        ) / (dx**2)
        d2phidy2 = (
            np.roll(phi, -1, axis=0) - 2*phi + np.roll(phi, 1, axis=0)
        ) / (dy**2)
        
        # Lax-Wendroff tendency (assuming constant velocity)
        # Note: This is dt-dependent, so we use a simplified form
        advection = -(u * dphidx + v * dphidy)
        correction = 0.5 * (u**2 * d2phidx2 + v**2 * d2phidy2)
        
        return advection + correction
    
    def compute_tendencies(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute tendencies (interface for base solver).
        """
        return self._compute_scalar_tendency(state)
    
    def step(
        self,
        state: AtmosphericState,
        dt: float
    ) -> AtmosphericState:
        """
        Advance state by one time step.
        """
        import time
        start_time = time.perf_counter()
        
        new_state = self._integrator.step(state, dt)
        
        self._step_count += 1
        self._total_compute_time += time.perf_counter() - start_time
        
        return new_state
    
    def solve_steady_state(
        self,
        initial_guess: np.ndarray,
        max_iterations: int = 10000,
        tolerance: float = 1e-6
    ) -> np.ndarray:
        """
        Solve for steady-state solution (∂φ/∂t = 0).
        
        Uses iterative relaxation to find the steady state.
        
        Args:
            initial_guess: Initial field
            max_iterations: Maximum iterations
            tolerance: Convergence tolerance
            
        Returns:
            Steady-state solution
        """
        phi = initial_guess.copy()
        dx, dy = self._dx, self._dy
        kappa = self.diffusion
        
        # For steady state with diffusion, use SOR iteration
        omega = 1.5  # Over-relaxation parameter
        
        for iteration in range(max_iterations):
            phi_old = phi.copy()
            
            # Interior point update (Gauss-Seidel with SOR)
            for j in range(1, self.grid.ny - 1):
                for i in range(1, self.grid.nx - 1):
                    # Advection contribution
                    u_ij = self._u[j, i]
                    v_ij = self._v[j, i]
                    
                    if kappa > 0:
                        # Central difference for diffusion
                        phi_new = (
                            kappa * (
                                (phi[j, i+1] + phi[j, i-1]) / dx**2 +
                                (phi[j+1, i] + phi[j-1, i]) / dy**2
                            )
                        ) / (2 * kappa * (1/dx**2 + 1/dy**2))
                        
                        # Apply SOR
                        phi[j, i] = (1 - omega) * phi[j, i] + omega * phi_new
            
            # Check convergence
            diff = np.max(np.abs(phi - phi_old))
            if diff < tolerance:
                print(f"Converged after {iteration + 1} iterations")
                break
        
        return phi
    
    def compute_peclet_number(self) -> float:
        """
        Compute grid Peclet number.
        
        Pe = |u| * Δx / κ
        
        Large Peclet numbers indicate advection-dominated flow.
        """
        max_speed = max(np.max(np.abs(self._u)), np.max(np.abs(self._v)))
        min_dx = min(self._dx, self._dy)
        
        if self.diffusion > 0:
            return max_speed * min_dx / self.diffusion
        else:
            return float('inf')
    
    def info(self) -> str:
        """Return solver information."""
        pe = self.compute_peclet_number()
        return (
            f"AdvectionDiffusionSolver:\n"
            f"  Grid: {self.grid.nx} x {self.grid.ny}\n"
            f"  Advection scheme: {self.advection_scheme}\n"
            f"  Time scheme: {self.time_scheme}\n"
            f"  Diffusion coefficient: {self.diffusion} m²/s\n"
            f"  Grid Peclet number: {pe:.2f}\n"
            f"  Steps computed: {self._step_count}"
        )


class CoupledAdvectionSolver(AdvectionDiffusionSolver):
    """
    Advection-Diffusion solver coupled with shallow water dynamics.
    
    Uses the velocity field from a shallow water simulation to
    advect additional scalar quantities (tracers, temperature, etc.).
    """
    
    def __init__(
        self,
        grid: Grid2D,
        shallow_water_solver,
        **kwargs
    ):
        """
        Initialize coupled solver.
        
        Args:
            grid: Computational grid
            shallow_water_solver: ShallowWaterSolver instance
            **kwargs: Additional arguments for advection-diffusion solver
        """
        super().__init__(grid, **kwargs)
        self.sw_solver = shallow_water_solver
    
    def step(
        self,
        state: AtmosphericState,
        scalar_field: np.ndarray,
        dt: float
    ) -> Tuple[AtmosphericState, np.ndarray]:
        """
        Advance both shallow water and scalar fields.
        
        Args:
            state: Atmospheric state (shallow water)
            scalar_field: Scalar field to advect
            dt: Time step
            
        Returns:
            (new_state, new_scalar_field)
        """
        # Update velocity field from current state
        self.set_velocity(state.u, state.v)
        
        # Advance shallow water
        new_state = self.sw_solver.step(state, dt)
        
        # Create temporary state for scalar
        scalar_state = AtmosphericState(
            grid=self.grid,
            h=scalar_field.copy(),
            u=self.grid.zeros(),
            v=self.grid.zeros()
        )
        
        # Advance scalar
        new_scalar_state = super().step(scalar_state, dt)
        
        return new_state, new_scalar_state.h
