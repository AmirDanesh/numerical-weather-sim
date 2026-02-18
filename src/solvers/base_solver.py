"""
Base solver interface for atmospheric simulations.

This module defines the abstract base class for all numerical solvers,
providing a consistent interface for different physical models.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Optional, Callable, Dict, Any
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.grid import Grid2D, Grid3D
from core.state import AtmosphericState
from core.constants import PhysicalConstants, EARTH_CONSTANTS


class BaseSolver(ABC):
    """
    Abstract base class for atmospheric numerical solvers.
    
    This class defines the interface that all solvers must implement,
    ensuring consistency across different physical models and
    numerical methods.
    
    Attributes:
        grid: Computational grid
        constants: Physical constants
        use_gpu: Whether to use GPU acceleration
        dtype: Data type for computations
    """
    
    def __init__(
        self,
        grid: Grid2D,
        constants: Optional[PhysicalConstants] = None,
        use_gpu: bool = False,
        num_threads: int = 0,
        **kwargs
    ):
        """
        Initialize the base solver.
        
        Args:
            grid: Computational grid
            constants: Physical constants (default: Earth atmosphere)
            use_gpu: Whether to use GPU acceleration
            num_threads: Number of CPU threads (0 = auto-detect)
            **kwargs: Additional solver-specific parameters
        """
        self.grid = grid
        self.constants = constants or EARTH_CONSTANTS
        self.use_gpu = use_gpu
        self.num_threads = num_threads
        self.dtype = grid.dtype
        
        # Statistics and diagnostics
        self._step_count = 0
        self._total_compute_time = 0.0
        self._diagnostics: Dict[str, Any] = {}
        
        # Initialize backend
        self._setup_backend()
    
    def _setup_backend(self) -> None:
        """Set up computational backend (CPU/GPU)."""
        if self.use_gpu:
            try:
                import cupy as cp
                self.xp = cp  # Array module (NumPy-like)
                self._gpu_available = True
            except ImportError:
                print("Warning: CuPy not available, falling back to CPU")
                self.xp = np
                self.use_gpu = False
                self._gpu_available = False
        else:
            self.xp = np
            self._gpu_available = False
        
        # Set up Numba threading if using CPU
        if not self.use_gpu and self.num_threads > 0:
            try:
                import numba
                numba.set_num_threads(self.num_threads)
            except ImportError:
                pass
    
    @abstractmethod
    def compute_tendencies(
        self,
        state: AtmosphericState
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute time tendencies (dh/dt, du/dt, dv/dt).
        
        This method must be implemented by concrete solver classes.
        
        Args:
            state: Current atmospheric state
            
        Returns:
            Tuple of (dh_dt, du_dt, dv_dt) arrays
        """
        pass
    
    def step(
        self,
        state: AtmosphericState,
        dt: float
    ) -> AtmosphericState:
        """
        Advance the state by one time step.
        
        Default implementation uses forward Euler. Subclasses can
        override for higher-order time integration.
        
        Args:
            state: Current atmospheric state
            dt: Time step (seconds)
            
        Returns:
            New atmospheric state after time step
        """
        import time
        start_time = time.perf_counter()
        
        # Compute tendencies
        dh_dt, du_dt, dv_dt = self.compute_tendencies(state)
        
        # Forward Euler update
        new_state = state.copy()
        new_state.h = state.h + dt * dh_dt
        new_state.u = state.u + dt * du_dt
        new_state.v = state.v + dt * dv_dt
        new_state.time = state.time + dt
        
        # Apply boundary conditions
        self._apply_boundary_conditions(new_state)
        
        # Update statistics
        self._step_count += 1
        self._total_compute_time += time.perf_counter() - start_time
        
        return new_state
    
    def _apply_boundary_conditions(self, state: AtmosphericState) -> None:
        """
        Apply boundary conditions to state.
        
        Default implementation handles periodic BCs (which are
        naturally handled by numpy roll operations in stencils).
        Subclasses can override for other BC types.
        """
        # Periodic BCs are handled automatically by stencil operations
        # For non-periodic BCs, subclasses should override this method
        pass
    
    def to_device(self, arr: np.ndarray) -> np.ndarray:
        """Transfer array to computation device (GPU if enabled)."""
        if self.use_gpu and self._gpu_available:
            import cupy as cp
            return cp.asarray(arr)
        return arr
    
    def to_host(self, arr: np.ndarray) -> np.ndarray:
        """Transfer array from device to host (CPU)."""
        if self.use_gpu and self._gpu_available:
            import cupy as cp
            if isinstance(arr, cp.ndarray):
                return arr.get()
        return arr
    
    def check_cfl(self, state: AtmosphericState, dt: float) -> Tuple[float, bool]:
        """
        Check CFL stability condition.
        
        Args:
            state: Current atmospheric state
            dt: Proposed time step
            
        Returns:
            Tuple of (CFL number, is_stable)
        """
        cfl = state.compute_cfl(dt)
        is_stable = cfl <= 1.0
        return cfl, is_stable
    
    def compute_stable_dt(
        self,
        state: AtmosphericState,
        cfl_target: float = 0.5
    ) -> float:
        """
        Compute a stable time step.
        
        Args:
            state: Current atmospheric state
            cfl_target: Target CFL number
            
        Returns:
            Recommended time step
        """
        return state.compute_stable_dt(cfl_target)
    
    @property
    def step_count(self) -> int:
        """Number of time steps computed."""
        return self._step_count
    
    @property
    def mean_step_time(self) -> float:
        """Mean computation time per step (seconds)."""
        if self._step_count == 0:
            return 0.0
        return self._total_compute_time / self._step_count
    
    def reset_statistics(self) -> None:
        """Reset solver statistics."""
        self._step_count = 0
        self._total_compute_time = 0.0
        self._diagnostics = {}
    
    def info(self) -> str:
        """Return solver information string."""
        backend = "GPU (CuPy)" if self.use_gpu else "CPU (NumPy/Numba)"
        return (
            f"{self.__class__.__name__}:\n"
            f"  Backend: {backend}\n"
            f"  Grid: {self.grid.nx} x {self.grid.ny}\n"
            f"  Steps computed: {self._step_count}\n"
            f"  Mean step time: {self.mean_step_time*1000:.3f} ms"
        )


class StencilOperations:
    """
    Collection of stencil operations for finite difference methods.
    
    Provides efficient implementations of common stencil operations
    used in atmospheric simulations.
    """
    
    @staticmethod
    def gradient_x_2nd(field: np.ndarray, dx: float) -> np.ndarray:
        """
        Compute x-gradient using 2nd-order central differences.
        
        Args:
            field: 2D field array
            dx: Grid spacing in x
            
        Returns:
            x-gradient array
        """
        return (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2 * dx)
    
    @staticmethod
    def gradient_y_2nd(field: np.ndarray, dy: float) -> np.ndarray:
        """
        Compute y-gradient using 2nd-order central differences.
        
        Args:
            field: 2D field array
            dy: Grid spacing in y
            
        Returns:
            y-gradient array
        """
        return (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2 * dy)
    
    @staticmethod
    def laplacian_2nd(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """
        Compute Laplacian using 2nd-order central differences.
        
        Args:
            field: 2D field array
            dx: Grid spacing in x
            dy: Grid spacing in y
            
        Returns:
            Laplacian array
        """
        d2_dx2 = (
            np.roll(field, -1, axis=1) - 2 * field + np.roll(field, 1, axis=1)
        ) / (dx**2)
        d2_dy2 = (
            np.roll(field, -1, axis=0) - 2 * field + np.roll(field, 1, axis=0)
        ) / (dy**2)
        return d2_dx2 + d2_dy2
    
    @staticmethod
    def divergence_2nd(
        u: np.ndarray,
        v: np.ndarray,
        dx: float,
        dy: float
    ) -> np.ndarray:
        """
        Compute divergence using 2nd-order central differences.
        
        Args:
            u: x-velocity component
            v: y-velocity component
            dx: Grid spacing in x
            dy: Grid spacing in y
            
        Returns:
            Divergence array
        """
        du_dx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dx)
        dv_dy = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) / (2 * dy)
        return du_dx + dv_dy
    
    @staticmethod
    def curl_2nd(
        u: np.ndarray,
        v: np.ndarray,
        dx: float,
        dy: float
    ) -> np.ndarray:
        """
        Compute vertical component of curl (vorticity).
        
        Args:
            u: x-velocity component
            v: y-velocity component
            dx: Grid spacing in x
            dy: Grid spacing in y
            
        Returns:
            Vorticity array
        """
        dv_dx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) / (2 * dx)
        du_dy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dy)
        return dv_dx - du_dy
    
    @staticmethod
    def gradient_x_4th(field: np.ndarray, dx: float) -> np.ndarray:
        """
        Compute x-gradient using 4th-order central differences.
        
        Args:
            field: 2D field array
            dx: Grid spacing in x
            
        Returns:
            x-gradient array
        """
        return (
            -np.roll(field, -2, axis=1) + 8*np.roll(field, -1, axis=1)
            - 8*np.roll(field, 1, axis=1) + np.roll(field, 2, axis=1)
        ) / (12 * dx)
    
    @staticmethod
    def gradient_y_4th(field: np.ndarray, dy: float) -> np.ndarray:
        """
        Compute y-gradient using 4th-order central differences.
        
        Args:
            field: 2D field array
            dy: Grid spacing in y
            
        Returns:
            y-gradient array
        """
        return (
            -np.roll(field, -2, axis=0) + 8*np.roll(field, -1, axis=0)
            - 8*np.roll(field, 1, axis=0) + np.roll(field, 2, axis=0)
        ) / (12 * dy)
    
    @staticmethod
    def upwind_gradient_x(
        field: np.ndarray,
        velocity: np.ndarray,
        dx: float
    ) -> np.ndarray:
        """
        Compute x-gradient using upwind differencing.
        
        Args:
            field: Field to differentiate
            velocity: Advecting velocity
            dx: Grid spacing
            
        Returns:
            Upwind gradient array
        """
        forward = (np.roll(field, -1, axis=1) - field) / dx
        backward = (field - np.roll(field, 1, axis=1)) / dx
        return np.where(velocity > 0, backward, forward)
    
    @staticmethod
    def upwind_gradient_y(
        field: np.ndarray,
        velocity: np.ndarray,
        dy: float
    ) -> np.ndarray:
        """
        Compute y-gradient using upwind differencing.
        
        Args:
            field: Field to differentiate
            velocity: Advecting velocity
            dy: Grid spacing
            
        Returns:
            Upwind gradient array
        """
        forward = (np.roll(field, -1, axis=0) - field) / dy
        backward = (field - np.roll(field, 1, axis=0)) / dy
        return np.where(velocity > 0, backward, forward)
