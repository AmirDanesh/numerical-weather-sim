"""
Shallow Water Equations Solver.

This module implements a numerical solver for the 2D shallow water
equations, which are a fundamental model for atmospheric and oceanic
dynamics.

The shallow water equations describe the evolution of a thin layer
of fluid under the influence of gravity, rotation, and horizontal
pressure gradients.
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
from solvers.time_integration import (
    TimeIntegrator, create_integrator,
    RK4Integrator
)


class ShallowWaterSolver(BaseSolver):
    """
    Solver for the 2D Shallow Water Equations.
    
    Solves the system:
        ∂h/∂t + ∂(hu)/∂x + ∂(hv)/∂y = 0
        ∂u/∂t + u ∂u/∂x + v ∂u/∂y - fv = -g ∂h/∂x + ν∇²u
        ∂v/∂t + u ∂v/∂x + v ∂v/∂y + fu = -g ∂h/∂y + ν∇²v
    
    where:
        h: fluid height
        u, v: velocity components
        f: Coriolis parameter
        g: gravity
        ν: viscosity (diffusion coefficient)
    
    Attributes:
        grid: Computational grid
        constants: Physical constants
        use_nonlinear: Include nonlinear advection terms
        diffusion: Diffusion coefficient for momentum
        spatial_order: Order of spatial discretization
    """
    
    def __init__(
        self,
        grid: Grid2D,
        constants: Optional[PhysicalConstants] = None,
        use_gpu: bool = False,
        num_threads: int = 0,
        use_nonlinear: bool = True,
        diffusion: float = 0.0,
        spatial_order: int = 2,
        time_scheme: str = 'rk4',
        mean_height: float = 1000.0,
        **kwargs
    ):
        """
        Initialize the shallow water solver.
        
        Args:
            grid: Computational grid
            constants: Physical constants
            use_gpu: Enable GPU acceleration
            num_threads: Number of CPU threads
            use_nonlinear: Include nonlinear advection terms
            diffusion: Diffusion/viscosity coefficient (m²/s)
            spatial_order: Order of spatial discretization (2 or 4)
            time_scheme: Time integration scheme name
            mean_height: Mean fluid height for linearized dynamics
        """
        super().__init__(grid, constants, use_gpu, num_threads, **kwargs)
        
        self.use_nonlinear = use_nonlinear
        self.diffusion = diffusion
        self.spatial_order = spatial_order
        self.mean_height = mean_height
        self.time_scheme = time_scheme
        
        # Create time integrator
        self._integrator = create_integrator(time_scheme, self.compute_tendencies)
        
        # Precompute constants for efficiency
        self._g = self.constants.gravity
        self._f = self.constants.coriolis_parameter
        self._dx = self.grid.dx
        self._dy = self.grid.dy
        self._inv_dx = 1.0 / self._dx
        self._inv_dy = 1.0 / self._dy
        self._inv_2dx = 0.5 / self._dx
        self._inv_2dy = 0.5 / self._dy
        
        # Set up GPU kernels if needed
        if self.use_gpu and self._gpu_available:
            self._setup_gpu_kernels()
    
    def _setup_gpu_kernels(self) -> None:
        """Set up GPU kernels for stencil operations."""
        try:
            from parallel.gpu_kernels import create_shallow_water_kernels
            self._gpu_kernels = create_shallow_water_kernels(
                self.grid.shape,
                self._dx, self._dy,
                self._g, self._f
            )
        except ImportError:
            print("Warning: GPU kernels not available, using CuPy array operations")
            self._gpu_kernels = None
    
    def compute_tendencies(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute time tendencies for shallow water equations.
        
        Args:
            state: Current atmospheric state
            
        Returns:
            Tuple of (dh/dt, du/dt, dv/dt) arrays
        """
        if self.use_gpu and self._gpu_available:
            return self._compute_tendencies_gpu(state)
        else:
            return self._compute_tendencies_cpu(state)
    
    def _compute_tendencies_cpu(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute tendencies on CPU."""
        h = state.h
        u = state.u
        v = state.v
        
        g = self._g
        f = self._f
        dx = self._dx
        dy = self._dy
        
        # Choose gradient function based on spatial order
        if self.spatial_order >= 4:
            grad_x = StencilOperations.gradient_x_4th
            grad_y = StencilOperations.gradient_y_4th
        else:
            grad_x = StencilOperations.gradient_x_2nd
            grad_y = StencilOperations.gradient_y_2nd
        
        # Continuity equation: ∂h/∂t = -∂(hu)/∂x - ∂(hv)/∂y
        hu = h * u
        hv = h * v
        dh_dt = -grad_x(hu, dx) - grad_y(hv, dy)
        
        # Momentum equations
        # Pressure gradient force
        dhdx = grad_x(h, dx)
        dhdy = grad_y(h, dy)
        
        # Initialize tendencies with pressure gradient and Coriolis
        du_dt = -g * dhdx + f * v
        dv_dt = -g * dhdy - f * u
        
        # Nonlinear advection terms
        if self.use_nonlinear:
            # u ∂u/∂x + v ∂u/∂y
            du_dt -= u * grad_x(u, dx) + v * grad_y(u, dy)
            # u ∂v/∂x + v ∂v/∂y
            dv_dt -= u * grad_x(v, dx) + v * grad_y(v, dy)
        
        # Diffusion terms
        if self.diffusion > 0:
            laplacian = StencilOperations.laplacian_2nd
            du_dt += self.diffusion * laplacian(u, dx, dy)
            dv_dt += self.diffusion * laplacian(v, dx, dy)
        
        return dh_dt, du_dt, dv_dt
    
    def _compute_tendencies_gpu(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute tendencies on GPU using CuPy."""
        import cupy as cp
        
        # Transfer to GPU
        h = cp.asarray(state.h)
        u = cp.asarray(state.u)
        v = cp.asarray(state.v)
        
        g = self._g
        f = self._f
        dx = self._dx
        dy = self._dy
        
        # Continuity equation
        hu = h * u
        hv = h * v
        dhu_dx = (cp.roll(hu, -1, axis=1) - cp.roll(hu, 1, axis=1)) / (2 * dx)
        dhv_dy = (cp.roll(hv, -1, axis=0) - cp.roll(hv, 1, axis=0)) / (2 * dy)
        dh_dt = -(dhu_dx + dhv_dy)
        
        # Pressure gradient
        dhdx = (cp.roll(h, -1, axis=1) - cp.roll(h, 1, axis=1)) / (2 * dx)
        dhdy = (cp.roll(h, -1, axis=0) - cp.roll(h, 1, axis=0)) / (2 * dy)
        
        # Momentum with Coriolis
        du_dt = -g * dhdx + f * v
        dv_dt = -g * dhdy - f * u
        
        # Nonlinear terms
        if self.use_nonlinear:
            dudx = (cp.roll(u, -1, axis=1) - cp.roll(u, 1, axis=1)) / (2 * dx)
            dudy = (cp.roll(u, -1, axis=0) - cp.roll(u, 1, axis=0)) / (2 * dy)
            dvdx = (cp.roll(v, -1, axis=1) - cp.roll(v, 1, axis=1)) / (2 * dx)
            dvdy = (cp.roll(v, -1, axis=0) - cp.roll(v, 1, axis=0)) / (2 * dy)
            
            du_dt -= u * dudx + v * dudy
            dv_dt -= u * dvdx + v * dvdy
        
        # Diffusion
        if self.diffusion > 0:
            d2udx2 = (cp.roll(u, -1, axis=1) - 2*u + cp.roll(u, 1, axis=1)) / (dx**2)
            d2udy2 = (cp.roll(u, -1, axis=0) - 2*u + cp.roll(u, 1, axis=0)) / (dy**2)
            d2vdx2 = (cp.roll(v, -1, axis=1) - 2*v + cp.roll(v, 1, axis=1)) / (dx**2)
            d2vdy2 = (cp.roll(v, -1, axis=0) - 2*v + cp.roll(v, 1, axis=0)) / (dy**2)
            
            du_dt += self.diffusion * (d2udx2 + d2udy2)
            dv_dt += self.diffusion * (d2vdx2 + d2vdy2)
        
        # Transfer back to CPU
        return dh_dt.get(), du_dt.get(), dv_dt.get()
    
    def step(
        self,
        state: AtmosphericState,
        dt: float
    ) -> AtmosphericState:
        """
        Advance state by one time step.
        
        Args:
            state: Current atmospheric state
            dt: Time step (seconds)
            
        Returns:
            New atmospheric state
        """
        import time
        start_time = time.perf_counter()
        
        # Use the configured time integrator
        new_state = self._integrator.step(state, dt)
        
        # Apply boundary conditions if needed
        self._apply_boundary_conditions(new_state)
        
        # Update statistics
        self._step_count += 1
        self._total_compute_time += time.perf_counter() - start_time
        
        return new_state
    
    def run(
        self,
        initial_state: AtmosphericState,
        dt: float,
        total_time: float,
        output_interval: Optional[float] = None,
        progress_callback=None
    ) -> list:
        """
        Run simulation for specified total time.
        
        Args:
            initial_state: Initial atmospheric state
            dt: Time step (seconds)
            total_time: Total simulation time (seconds)
            output_interval: Interval for saving output states
            progress_callback: Optional callback function(state, step, time)
            
        Returns:
            List of (time, state) tuples at output intervals
        """
        num_steps = int(total_time / dt)
        output_steps = int(output_interval / dt) if output_interval else num_steps
        
        outputs = [(0.0, initial_state.copy())]
        state = initial_state.copy()
        
        for step in range(num_steps):
            state = self.step(state, dt)
            
            # Check for numerical instability
            if np.any(np.isnan(state.h)) or np.any(np.isnan(state.u)):
                raise RuntimeError(f"Numerical instability at step {step}")
            
            # Save output
            if (step + 1) % output_steps == 0:
                outputs.append((state.time, state.copy()))
            
            # Progress callback
            if progress_callback:
                progress_callback(state, step + 1, state.time)
        
        return outputs
    
    def compute_diagnostics(self, state: AtmosphericState) -> dict:
        """
        Compute diagnostic quantities.
        
        Args:
            state: Atmospheric state
            
        Returns:
            Dictionary of diagnostic values
        """
        return {
            'time': state.time,
            'total_mass': state.total_mass(),
            'total_energy': state.total_energy_integral(),
            'total_enstrophy': state.total_enstrophy(),
            'max_speed': state.max_speed(),
            'mean_height': state.mean_height(),
            'max_vorticity': float(np.max(np.abs(state.vorticity))),
        }
    
    def info(self) -> str:
        """Return solver information."""
        backend = "GPU (CuPy)" if self.use_gpu else "CPU (NumPy)"
        return (
            f"ShallowWaterSolver:\n"
            f"  Backend: {backend}\n"
            f"  Grid: {self.grid.nx} x {self.grid.ny}\n"
            f"  Time scheme: {self._integrator.name}\n"
            f"  Spatial order: {self.spatial_order}\n"
            f"  Nonlinear: {self.use_nonlinear}\n"
            f"  Diffusion: {self.diffusion} m²/s\n"
            f"  Coriolis parameter: {self._f:.2e} 1/s\n"
            f"  Steps computed: {self._step_count}\n"
            f"  Mean step time: {self.mean_step_time*1000:.3f} ms"
        )


class LinearShallowWaterSolver(ShallowWaterSolver):
    """
    Linearized Shallow Water Equations Solver.
    
    Solves the linearized system about a mean state, which is
    useful for studying wave dynamics and stability analysis.
    
    The equations are:
        ∂h'/∂t + H₀(∂u/∂x + ∂v/∂y) = 0
        ∂u/∂t - fv = -g ∂h'/∂x
        ∂v/∂t + fu = -g ∂h'/∂y
    
    where h' is the perturbation height and H₀ is the mean height.
    """
    
    def __init__(self, *args, **kwargs):
        """Initialize linearized solver."""
        super().__init__(*args, use_nonlinear=False, **kwargs)
    
    def _compute_tendencies_cpu(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute linearized tendencies."""
        h = state.h
        u = state.u
        v = state.v
        
        g = self._g
        f = self._f
        dx = self._dx
        dy = self._dy
        H0 = self.mean_height  # Mean height
        
        # Linearized continuity
        dudx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dx)
        dvdy = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2 * dy)
        dh_dt = -H0 * (dudx + dvdy)
        
        # Pressure gradient
        dhdx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) / (2 * dx)
        dhdy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) / (2 * dy)
        
        # Linearized momentum
        du_dt = -g * dhdx + f * v
        dv_dt = -g * dhdy - f * u
        
        # Diffusion
        if self.diffusion > 0:
            laplacian = StencilOperations.laplacian_2nd
            du_dt += self.diffusion * laplacian(u, dx, dy)
            dv_dt += self.diffusion * laplacian(v, dx, dy)
        
        return dh_dt, du_dt, dv_dt
