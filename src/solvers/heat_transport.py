"""
Heat transport solver for weather simulation.

This module implements a solver for the heat equation
with advection, diffusion, and source terms.
"""

import numpy as np
from typing import Tuple, Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.grid import Grid2D
from core.state import AtmosphericState
from core.constants import PhysicalConstants, EARTH_CONSTANTS
from solvers.base_solver import BaseSolver
from solvers.time_integration import create_integrator


class HeatTransportSolver(BaseSolver):
    """
    Solver for heat transport equation.
    
    Solves:
        ∂T/∂t + u ∂T/∂x + v ∂T/∂y = α ∇²T + Q
    
    where:
        T: temperature field
        u, v: velocity components (advection)
        α: thermal diffusivity
        Q: heat source/sink
    
    Attributes:
        thermal_diffusivity: Thermal diffusivity coefficient (m²/s)
        heat_source: Heat source function Q(x, y, t)
    """
    
    def __init__(
        self,
        grid: Grid2D,
        constants: Optional[PhysicalConstants] = None,
        use_gpu: bool = False,
        num_threads: int = 0,
        thermal_diffusivity: float = 1.0e-5,
        time_scheme: str = 'rk4',
        **kwargs
    ):
        """
        Initialize heat transport solver.
        
        Args:
            grid: Computational grid
            constants: Physical constants
            use_gpu: Enable GPU acceleration
            num_threads: Number of CPU threads
            thermal_diffusivity: Thermal diffusivity (m²/s)
            time_scheme: Time integration scheme
        """
        super().__init__(grid, constants, use_gpu, num_threads, **kwargs)
        
        self.thermal_diffusivity = thermal_diffusivity
        self.time_scheme = time_scheme
        
        # Create time integrator
        self._integrator = create_integrator(time_scheme, self.compute_tendencies)
        
        # Precompute grid constants
        self._dx = self.grid.dx
        self._dy = self.grid.dy
        self._inv_dx = 1.0 / self._dx
        self._inv_dy = 1.0 / self._dy
        self._inv_dx2 = 1.0 / (self._dx * self._dx)
        self._inv_dy2 = 1.0 / (self._dy * self._dy)
        
        # Heat source (can be set externally)
        self._heat_source = None
    
    def set_heat_source(self, source_func):
        """
        Set heat source function.
        
        Args:
            source_func: Function Q(x, y, t) returning heat source array
        """
        self._heat_source = source_func
    
    def compute_tendencies(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute time tendencies for heat equation.
        
        For heat transport, we use the temperature field stored in
        state.h (height field reinterpreted as temperature).
        
        Args:
            state: Current state (h = temperature)
            
        Returns:
            Tuple of (dT/dt, du/dt, dv/dt)
        """
        T = state.h  # Temperature field
        u = state.u  # Velocity x
        v = state.v  # Velocity y
        
        ny, nx = T.shape
        dT_dt = np.zeros_like(T)
        
        # Diffusion term: α ∇²T
        dT_dt[1:-1, 1:-1] = self.thermal_diffusivity * (
            (T[1:-1, 2:] - 2*T[1:-1, 1:-1] + T[1:-1, :-2]) * self._inv_dx2 +
            (T[2:, 1:-1] - 2*T[1:-1, 1:-1] + T[:-2, 1:-1]) * self._inv_dy2
        )
        
        # Advection term: -u ∂T/∂x - v ∂T/∂y
        # Using upwind scheme for stability
        dT_dx = np.zeros_like(T)
        dT_dy = np.zeros_like(T)
        
        # Central differences for advection
        dT_dx[1:-1, 1:-1] = (T[1:-1, 2:] - T[1:-1, :-2]) * 0.5 * self._inv_dx
        dT_dy[1:-1, 1:-1] = (T[2:, 1:-1] - T[:-2, 1:-1]) * 0.5 * self._inv_dy
        
        dT_dt -= u * dT_dx + v * dT_dy
        
        # Heat source term
        if self._heat_source is not None:
            X, Y = self.grid.meshgrid()
            Q = self._heat_source(X, Y, state.time)
            dT_dt += Q
        
        # Apply periodic boundary conditions
        dT_dt[0, :] = dT_dt[-2, :]
        dT_dt[-1, :] = dT_dt[1, :]
        dT_dt[:, 0] = dT_dt[:, -2]
        dT_dt[:, -1] = dT_dt[:, 1]
        
        # Velocity tendencies (zero for pure heat transport)
        du_dt = np.zeros_like(u)
        dv_dt = np.zeros_like(v)
        
        return dT_dt, du_dt, dv_dt
    
    def step(
        self,
        state: AtmosphericState,
        dt: float
    ) -> AtmosphericState:
        """
        Advance state by one time step.
        
        Args:
            state: Current state (h = temperature)
            dt: Time step
            
        Returns:
            New state
        """
        return self._integrator.step(state, dt)
    
    def compute_statistics(self, state: AtmosphericState) -> dict:
        """
        Compute temperature statistics.
        
        Args:
            state: Current state
            
        Returns:
            Dictionary of statistics
        """
        T = state.h
        
        return {
            'T_min': float(np.min(T)),
            'T_max': float(np.max(T)),
            'T_mean': float(np.mean(T)),
            'T_std': float(np.std(T)),
            'heat_content': float(np.sum(T) * self._dx * self._dy)
        }


def create_gaussian_heat_source(
    center_x: float,
    center_y: float,
    amplitude: float = 1.0,
    width: float = 1000.0
):
    """
    Create a Gaussian heat source function.
    
    Args:
        center_x: X coordinate of source center
        center_y: Y coordinate of source center
        amplitude: Heat source amplitude
        width: Gaussian width
        
    Returns:
        Heat source function Q(X, Y, t)
    """
    def source(X, Y, t):
        r2 = (X - center_x)**2 + (Y - center_y)**2
        return amplitude * np.exp(-r2 / (2 * width**2))
    
    return source


def create_time_varying_source(
    base_source,
    frequency: float = 1.0
):
    """
    Create a time-varying heat source.
    
    Args:
        base_source: Base source function Q(X, Y, t)
        frequency: Oscillation frequency
        
    Returns:
        Time-varying source function
    """
    def source(X, Y, t):
        return base_source(X, Y, t) * (1 + 0.5 * np.sin(2 * np.pi * frequency * t))
    
    return source
