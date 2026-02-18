"""
CPU Parallelization with Numba JIT Compilation.

This module provides highly optimized CPU implementations of
stencil operations using Numba's JIT compiler and parallel
execution capabilities.
"""

import numpy as np
from typing import Tuple
import os

# Try to import numba, provide fallback if not available
try:
    import numba
    from numba import jit, prange, njit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Create dummy decorators
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    
    prange = range


# ============================================================================
# Numba JIT-compiled stencil operations
# ============================================================================

@njit(parallel=True, cache=True, fastmath=True)
def _gradient_x_2nd_numba(field: np.ndarray, dx: float, result: np.ndarray) -> None:
    """
    Compute x-gradient using 2nd-order central differences.
    Parallelized with Numba.
    """
    ny, nx = field.shape
    inv_2dx = 0.5 / dx
    
    for j in prange(ny):
        for i in range(nx):
            ip1 = (i + 1) % nx  # Periodic BC
            im1 = (i - 1 + nx) % nx
            result[j, i] = (field[j, ip1] - field[j, im1]) * inv_2dx


@njit(parallel=True, cache=True, fastmath=True)
def _gradient_y_2nd_numba(field: np.ndarray, dy: float, result: np.ndarray) -> None:
    """
    Compute y-gradient using 2nd-order central differences.
    Parallelized with Numba.
    """
    ny, nx = field.shape
    inv_2dy = 0.5 / dy
    
    for j in prange(ny):
        jp1 = (j + 1) % ny  # Periodic BC
        jm1 = (j - 1 + ny) % ny
        for i in range(nx):
            result[j, i] = (field[jp1, i] - field[jm1, i]) * inv_2dy


@njit(parallel=True, cache=True, fastmath=True)
def _laplacian_2nd_numba(
    field: np.ndarray,
    dx: float,
    dy: float,
    result: np.ndarray
) -> None:
    """
    Compute Laplacian using 2nd-order central differences.
    Parallelized with Numba.
    """
    ny, nx = field.shape
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    
    for j in prange(ny):
        jp1 = (j + 1) % ny
        jm1 = (j - 1 + ny) % ny
        for i in range(nx):
            ip1 = (i + 1) % nx
            im1 = (i - 1 + nx) % nx
            
            d2_dx2 = (field[j, ip1] - 2.0 * field[j, i] + field[j, im1]) * inv_dx2
            d2_dy2 = (field[jp1, i] - 2.0 * field[j, i] + field[jm1, i]) * inv_dy2
            result[j, i] = d2_dx2 + d2_dy2


@njit(parallel=True, cache=True, fastmath=True)
def _gradient_x_4th_numba(field: np.ndarray, dx: float, result: np.ndarray) -> None:
    """
    Compute x-gradient using 4th-order central differences.
    Parallelized with Numba.
    """
    ny, nx = field.shape
    inv_12dx = 1.0 / (12.0 * dx)
    
    for j in prange(ny):
        for i in range(nx):
            ip2 = (i + 2) % nx
            ip1 = (i + 1) % nx
            im1 = (i - 1 + nx) % nx
            im2 = (i - 2 + nx) % nx
            
            result[j, i] = (
                -field[j, ip2] + 8.0*field[j, ip1]
                - 8.0*field[j, im1] + field[j, im2]
            ) * inv_12dx


@njit(parallel=True, cache=True, fastmath=True)
def _gradient_y_4th_numba(field: np.ndarray, dy: float, result: np.ndarray) -> None:
    """
    Compute y-gradient using 4th-order central differences.
    Parallelized with Numba.
    """
    ny, nx = field.shape
    inv_12dy = 1.0 / (12.0 * dy)
    
    for j in prange(ny):
        jp2 = (j + 2) % ny
        jp1 = (j + 1) % ny
        jm1 = (j - 1 + ny) % ny
        jm2 = (j - 2 + ny) % ny
        for i in range(nx):
            result[j, i] = (
                -field[jp2, i] + 8.0*field[jp1, i]
                - 8.0*field[jm1, i] + field[jm2, i]
            ) * inv_12dy


@njit(parallel=True, cache=True, fastmath=True)
def _shallow_water_tendencies_numba(
    h: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    g: float,
    f: float,
    dx: float,
    dy: float,
    diffusion: float,
    use_nonlinear: bool,
    dh_dt: np.ndarray,
    du_dt: np.ndarray,
    dv_dt: np.ndarray
) -> None:
    """
    Compute shallow water tendencies with full parallelization.
    
    This is the core computational kernel for the shallow water solver.
    """
    ny, nx = h.shape
    inv_2dx = 0.5 / dx
    inv_2dy = 0.5 / dy
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    
    for j in prange(ny):
        jp1 = (j + 1) % ny
        jm1 = (j - 1 + ny) % ny
        
        for i in range(nx):
            ip1 = (i + 1) % nx
            im1 = (i - 1 + nx) % nx
            
            # Local values
            h_ij = h[j, i]
            u_ij = u[j, i]
            v_ij = v[j, i]
            
            # Gradients of h
            dhdx = (h[j, ip1] - h[j, im1]) * inv_2dx
            dhdy = (h[jp1, i] - h[jm1, i]) * inv_2dy
            
            # Gradients of hu, hv for continuity
            hu_ip1 = h[j, ip1] * u[j, ip1]
            hu_im1 = h[j, im1] * u[j, im1]
            hv_jp1 = h[jp1, i] * v[jp1, i]
            hv_jm1 = h[jm1, i] * v[jm1, i]
            
            dhu_dx = (hu_ip1 - hu_im1) * inv_2dx
            dhv_dy = (hv_jp1 - hv_jm1) * inv_2dy
            
            # Continuity equation
            dh_dt[j, i] = -(dhu_dx + dhv_dy)
            
            # Pressure gradient and Coriolis
            du_dt[j, i] = -g * dhdx + f * v_ij
            dv_dt[j, i] = -g * dhdy - f * u_ij
            
            # Nonlinear advection
            if use_nonlinear:
                dudx = (u[j, ip1] - u[j, im1]) * inv_2dx
                dudy = (u[jp1, i] - u[jm1, i]) * inv_2dy
                dvdx = (v[j, ip1] - v[j, im1]) * inv_2dx
                dvdy = (v[jp1, i] - v[jm1, i]) * inv_2dy
                
                du_dt[j, i] -= u_ij * dudx + v_ij * dudy
                dv_dt[j, i] -= u_ij * dvdx + v_ij * dvdy
            
            # Diffusion
            if diffusion > 0:
                lap_u = (
                    (u[j, ip1] - 2.0*u_ij + u[j, im1]) * inv_dx2 +
                    (u[jp1, i] - 2.0*u_ij + u[jm1, i]) * inv_dy2
                )
                lap_v = (
                    (v[j, ip1] - 2.0*v_ij + v[j, im1]) * inv_dx2 +
                    (v[jp1, i] - 2.0*v_ij + v[jm1, i]) * inv_dy2
                )
                du_dt[j, i] += diffusion * lap_u
                dv_dt[j, i] += diffusion * lap_v


@njit(parallel=True, cache=True, fastmath=True)
def _advection_upwind_numba(
    phi: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dx: float,
    dy: float,
    result: np.ndarray
) -> None:
    """
    Compute advection using upwind scheme with Numba parallelization.
    """
    ny, nx = phi.shape
    inv_dx = 1.0 / dx
    inv_dy = 1.0 / dy
    
    for j in prange(ny):
        jp1 = (j + 1) % ny
        jm1 = (j - 1 + ny) % ny
        
        for i in range(nx):
            ip1 = (i + 1) % nx
            im1 = (i - 1 + nx) % nx
            
            u_ij = u[j, i]
            v_ij = v[j, i]
            phi_ij = phi[j, i]
            
            # X-direction upwind
            if u_ij > 0:
                dphidx = (phi_ij - phi[j, im1]) * inv_dx
            else:
                dphidx = (phi[j, ip1] - phi_ij) * inv_dx
            
            # Y-direction upwind
            if v_ij > 0:
                dphidy = (phi_ij - phi[jm1, i]) * inv_dy
            else:
                dphidy = (phi[jp1, i] - phi_ij) * inv_dy
            
            result[j, i] = -(u_ij * dphidx + v_ij * dphidy)


# ============================================================================
# Wrapper functions with NumPy fallback
# ============================================================================

def parallel_gradient_x(
    field: np.ndarray,
    dx: float,
    order: int = 2
) -> np.ndarray:
    """
    Compute x-gradient with parallel execution.
    
    Args:
        field: 2D field array
        dx: Grid spacing
        order: Finite difference order (2 or 4)
        
    Returns:
        x-gradient array
    """
    result = np.empty_like(field)
    
    if NUMBA_AVAILABLE:
        if order >= 4:
            _gradient_x_4th_numba(field, dx, result)
        else:
            _gradient_x_2nd_numba(field, dx, result)
    else:
        # NumPy fallback
        if order >= 4:
            result = (
                -np.roll(field, -2, axis=1) + 8*np.roll(field, -1, axis=1)
                - 8*np.roll(field, 1, axis=1) + np.roll(field, 2, axis=1)
            ) / (12 * dx)
        else:
            result = (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2 * dx)
    
    return result


def parallel_gradient_y(
    field: np.ndarray,
    dy: float,
    order: int = 2
) -> np.ndarray:
    """
    Compute y-gradient with parallel execution.
    
    Args:
        field: 2D field array
        dy: Grid spacing
        order: Finite difference order (2 or 4)
        
    Returns:
        y-gradient array
    """
    result = np.empty_like(field)
    
    if NUMBA_AVAILABLE:
        if order >= 4:
            _gradient_y_4th_numba(field, dy, result)
        else:
            _gradient_y_2nd_numba(field, dy, result)
    else:
        # NumPy fallback
        if order >= 4:
            result = (
                -np.roll(field, -2, axis=0) + 8*np.roll(field, -1, axis=0)
                - 8*np.roll(field, 1, axis=0) + np.roll(field, 2, axis=0)
            ) / (12 * dy)
        else:
            result = (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2 * dy)
    
    return result


def parallel_laplacian(
    field: np.ndarray,
    dx: float,
    dy: float
) -> np.ndarray:
    """
    Compute Laplacian with parallel execution.
    
    Args:
        field: 2D field array
        dx: Grid spacing in x
        dy: Grid spacing in y
        
    Returns:
        Laplacian array
    """
    result = np.empty_like(field)
    
    if NUMBA_AVAILABLE:
        _laplacian_2nd_numba(field, dx, dy, result)
    else:
        # NumPy fallback
        d2_dx2 = (
            np.roll(field, -1, axis=1) - 2*field + np.roll(field, 1, axis=1)
        ) / (dx**2)
        d2_dy2 = (
            np.roll(field, -1, axis=0) - 2*field + np.roll(field, 1, axis=0)
        ) / (dy**2)
        result = d2_dx2 + d2_dy2
    
    return result


def parallel_shallow_water_tendency(
    h: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    g: float,
    f: float,
    dx: float,
    dy: float,
    diffusion: float = 0.0,
    use_nonlinear: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute shallow water tendencies with parallel execution.
    
    Args:
        h, u, v: State arrays
        g: Gravity
        f: Coriolis parameter
        dx, dy: Grid spacings
        diffusion: Diffusion coefficient
        use_nonlinear: Include nonlinear terms
        
    Returns:
        Tuple of (dh_dt, du_dt, dv_dt)
    """
    dh_dt = np.empty_like(h)
    du_dt = np.empty_like(u)
    dv_dt = np.empty_like(v)
    
    if NUMBA_AVAILABLE:
        _shallow_water_tendencies_numba(
            h, u, v, g, f, dx, dy, diffusion, use_nonlinear,
            dh_dt, du_dt, dv_dt
        )
    else:
        # NumPy fallback
        inv_2dx = 0.5 / dx
        inv_2dy = 0.5 / dy
        
        # Continuity
        hu = h * u
        hv = h * v
        dh_dt = -(
            (np.roll(hu, -1, axis=1) - np.roll(hu, 1, axis=1)) * inv_2dx +
            (np.roll(hv, -1, axis=0) - np.roll(hv, 1, axis=0)) * inv_2dy
        )
        
        # Pressure gradient and Coriolis
        dhdx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * inv_2dx
        dhdy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * inv_2dy
        du_dt = -g * dhdx + f * v
        dv_dt = -g * dhdy - f * u
        
        # Nonlinear
        if use_nonlinear:
            dudx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) * inv_2dx
            dudy = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) * inv_2dy
            dvdx = (np.roll(v, -1, axis=1) - np.roll(v, 1, axis=1)) * inv_2dx
            dvdy = (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0)) * inv_2dy
            
            du_dt -= u * dudx + v * dudy
            dv_dt -= u * dvdx + v * dvdy
        
        # Diffusion
        if diffusion > 0:
            du_dt += diffusion * parallel_laplacian(u, dx, dy)
            dv_dt += diffusion * parallel_laplacian(v, dx, dy)
    
    return dh_dt, du_dt, dv_dt


class NumbaStencils:
    """
    Collection of Numba-optimized stencil operations.
    
    This class provides a convenient interface to the Numba-compiled
    stencil functions with automatic thread management.
    """
    
    def __init__(self, num_threads: int = 0):
        """
        Initialize Numba stencils.
        
        Args:
            num_threads: Number of threads (0 = auto-detect)
        """
        self.num_threads = num_threads
        if NUMBA_AVAILABLE and num_threads > 0:
            numba.set_num_threads(num_threads)
        
        self._enabled = NUMBA_AVAILABLE
    
    @property
    def is_available(self) -> bool:
        """Check if Numba is available."""
        return self._enabled
    
    def gradient_x(self, field: np.ndarray, dx: float, order: int = 2) -> np.ndarray:
        """Compute x-gradient."""
        return parallel_gradient_x(field, dx, order)
    
    def gradient_y(self, field: np.ndarray, dy: float, order: int = 2) -> np.ndarray:
        """Compute y-gradient."""
        return parallel_gradient_y(field, dy, order)
    
    def laplacian(self, field: np.ndarray, dx: float, dy: float) -> np.ndarray:
        """Compute Laplacian."""
        return parallel_laplacian(field, dx, dy)
    
    def shallow_water_tendency(
        self,
        h: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        g: float,
        f: float,
        dx: float,
        dy: float,
        diffusion: float = 0.0,
        use_nonlinear: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute shallow water tendencies."""
        return parallel_shallow_water_tendency(
            h, u, v, g, f, dx, dy, diffusion, use_nonlinear
        )
    
    def info(self) -> str:
        """Return information about Numba configuration."""
        if NUMBA_AVAILABLE:
            threads = numba.get_num_threads()
            return (
                f"NumbaStencils:\n"
                f"  Numba version: {numba.__version__}\n"
                f"  Threads: {threads}\n"
                f"  Parallel: enabled\n"
                f"  Cache: enabled"
            )
        else:
            return "NumbaStencils: Numba not available, using NumPy fallback"
