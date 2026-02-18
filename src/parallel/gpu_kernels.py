"""
GPU Kernels for Weather Simulation using CuPy.

This module provides GPU-accelerated implementations of stencil
operations using CuPy (CUDA Python).
"""

import numpy as np
from typing import Tuple, Optional

# Try to import CuPy
try:
    import cupy as cp
    from cupy import RawKernel
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = None


# ============================================================================
# CUDA Kernel Source Code
# ============================================================================

GRADIENT_X_KERNEL = """
extern "C" __global__
void gradient_x_2nd(
    const double* field,
    double* result,
    const int nx,
    const int ny,
    const double inv_2dx
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i < nx && j < ny) {
        int idx = j * nx + i;
        int ip1 = j * nx + ((i + 1) % nx);
        int im1 = j * nx + ((i - 1 + nx) % nx);
        
        result[idx] = (field[ip1] - field[im1]) * inv_2dx;
    }
}
"""

GRADIENT_Y_KERNEL = """
extern "C" __global__
void gradient_y_2nd(
    const double* field,
    double* result,
    const int nx,
    const int ny,
    const double inv_2dy
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i < nx && j < ny) {
        int idx = j * nx + i;
        int jp1 = ((j + 1) % ny) * nx + i;
        int jm1 = ((j - 1 + ny) % ny) * nx + i;
        
        result[idx] = (field[jp1] - field[jm1]) * inv_2dy;
    }
}
"""

LAPLACIAN_KERNEL = """
extern "C" __global__
void laplacian_2nd(
    const double* field,
    double* result,
    const int nx,
    const int ny,
    const double inv_dx2,
    const double inv_dy2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i < nx && j < ny) {
        int idx = j * nx + i;
        int ip1 = j * nx + ((i + 1) % nx);
        int im1 = j * nx + ((i - 1 + nx) % nx);
        int jp1 = ((j + 1) % ny) * nx + i;
        int jm1 = ((j - 1 + ny) % ny) * nx + i;
        
        double d2_dx2 = (field[ip1] - 2.0 * field[idx] + field[im1]) * inv_dx2;
        double d2_dy2 = (field[jp1] - 2.0 * field[idx] + field[jm1]) * inv_dy2;
        
        result[idx] = d2_dx2 + d2_dy2;
    }
}
"""

SHALLOW_WATER_KERNEL = """
extern "C" __global__
void shallow_water_tendency(
    const double* h,
    const double* u,
    const double* v,
    double* dh_dt,
    double* du_dt,
    double* dv_dt,
    const int nx,
    const int ny,
    const double g,
    const double f,
    const double inv_2dx,
    const double inv_2dy,
    const double inv_dx2,
    const double inv_dy2,
    const double diffusion,
    const int use_nonlinear
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i < nx && j < ny) {
        int idx = j * nx + i;
        int ip1 = j * nx + ((i + 1) % nx);
        int im1 = j * nx + ((i - 1 + nx) % nx);
        int jp1 = ((j + 1) % ny) * nx + i;
        int jm1 = ((j - 1 + ny) % ny) * nx + i;
        
        double h_ij = h[idx];
        double u_ij = u[idx];
        double v_ij = v[idx];
        
        // Continuity equation
        double hu_ip1 = h[ip1] * u[ip1];
        double hu_im1 = h[im1] * u[im1];
        double hv_jp1 = h[jp1] * v[jp1];
        double hv_jm1 = h[jm1] * v[jm1];
        
        dh_dt[idx] = -((hu_ip1 - hu_im1) * inv_2dx + (hv_jp1 - hv_jm1) * inv_2dy);
        
        // Pressure gradient and Coriolis
        double dhdx = (h[ip1] - h[im1]) * inv_2dx;
        double dhdy = (h[jp1] - h[jm1]) * inv_2dy;
        
        du_dt[idx] = -g * dhdx + f * v_ij;
        dv_dt[idx] = -g * dhdy - f * u_ij;
        
        // Nonlinear advection
        if (use_nonlinear) {
            double dudx = (u[ip1] - u[im1]) * inv_2dx;
            double dudy = (u[jp1] - u[jm1]) * inv_2dy;
            double dvdx = (v[ip1] - v[im1]) * inv_2dx;
            double dvdy = (v[jp1] - v[jm1]) * inv_2dy;
            
            du_dt[idx] -= u_ij * dudx + v_ij * dudy;
            dv_dt[idx] -= u_ij * dvdx + v_ij * dvdy;
        }
        
        // Diffusion
        if (diffusion > 0) {
            double lap_u = (u[ip1] - 2.0*u_ij + u[im1]) * inv_dx2 +
                           (u[jp1] - 2.0*u_ij + u[jm1]) * inv_dy2;
            double lap_v = (v[ip1] - 2.0*v_ij + v[im1]) * inv_dx2 +
                           (v[jp1] - 2.0*v_ij + v[jm1]) * inv_dy2;
            
            du_dt[idx] += diffusion * lap_u;
            dv_dt[idx] += diffusion * lap_v;
        }
    }
}
"""


class GPUStencils:
    """
    GPU-accelerated stencil operations using CuPy.
    
    This class provides CUDA kernel-based implementations of
    common stencil operations for atmospheric simulations.
    """
    
    def __init__(
        self,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        block_size: Tuple[int, int] = (16, 16),
        device_id: int = 0
    ):
        """
        Initialize GPU stencils.
        
        Args:
            nx, ny: Grid dimensions
            dx, dy: Grid spacings
            block_size: CUDA thread block size
            device_id: GPU device ID
        """
        if not CUPY_AVAILABLE:
            raise RuntimeError("CuPy is not available. Install with: pip install cupy-cuda12x")
        
        self.nx = nx
        self.ny = ny
        self.dx = dx
        self.dy = dy
        self.block_size = block_size
        self.device_id = device_id
        
        # Set GPU device
        cp.cuda.Device(device_id).use()
        
        # Precompute constants
        self._inv_2dx = 0.5 / dx
        self._inv_2dy = 0.5 / dy
        self._inv_dx2 = 1.0 / (dx * dx)
        self._inv_dy2 = 1.0 / (dy * dy)
        
        # Compute grid dimensions
        self.grid_size = (
            (nx + block_size[0] - 1) // block_size[0],
            (ny + block_size[1] - 1) // block_size[1]
        )
        
        # Compile kernels
        self._compile_kernels()
        
        # Allocate workspace arrays
        self._allocate_workspace()
    
    def _compile_kernels(self) -> None:
        """Compile CUDA kernels."""
        self._gradient_x_kernel = RawKernel(
            GRADIENT_X_KERNEL, 'gradient_x_2nd'
        )
        self._gradient_y_kernel = RawKernel(
            GRADIENT_Y_KERNEL, 'gradient_y_2nd'
        )
        self._laplacian_kernel = RawKernel(
            LAPLACIAN_KERNEL, 'laplacian_2nd'
        )
        self._sw_kernel = RawKernel(
            SHALLOW_WATER_KERNEL, 'shallow_water_tendency'
        )
    
    def _allocate_workspace(self) -> None:
        """Allocate GPU workspace arrays."""
        self._workspace = {
            'temp1': cp.empty((self.ny, self.nx), dtype=cp.float64),
            'temp2': cp.empty((self.ny, self.nx), dtype=cp.float64),
            'temp3': cp.empty((self.ny, self.nx), dtype=cp.float64),
        }
    
    def to_gpu(self, arr: np.ndarray) -> 'cp.ndarray':
        """Transfer array to GPU."""
        return cp.asarray(arr)
    
    def to_cpu(self, arr: 'cp.ndarray') -> np.ndarray:
        """Transfer array to CPU."""
        return arr.get()
    
    def gradient_x(
        self,
        field: 'cp.ndarray',
        result: Optional['cp.ndarray'] = None
    ) -> 'cp.ndarray':
        """
        Compute x-gradient on GPU.
        
        Args:
            field: Input field (GPU array)
            result: Output array (optional)
            
        Returns:
            x-gradient array on GPU
        """
        if result is None:
            result = cp.empty_like(field)
        
        self._gradient_x_kernel(
            self.grid_size,
            self.block_size,
            (field, result, self.nx, self.ny, self._inv_2dx)
        )
        return result
    
    def gradient_y(
        self,
        field: 'cp.ndarray',
        result: Optional['cp.ndarray'] = None
    ) -> 'cp.ndarray':
        """
        Compute y-gradient on GPU.
        """
        if result is None:
            result = cp.empty_like(field)
        
        self._gradient_y_kernel(
            self.grid_size,
            self.block_size,
            (field, result, self.nx, self.ny, self._inv_2dy)
        )
        return result
    
    def laplacian(
        self,
        field: 'cp.ndarray',
        result: Optional['cp.ndarray'] = None
    ) -> 'cp.ndarray':
        """
        Compute Laplacian on GPU.
        """
        if result is None:
            result = cp.empty_like(field)
        
        self._laplacian_kernel(
            self.grid_size,
            self.block_size,
            (field, result, self.nx, self.ny, self._inv_dx2, self._inv_dy2)
        )
        return result
    
    def shallow_water_tendency(
        self,
        h: 'cp.ndarray',
        u: 'cp.ndarray',
        v: 'cp.ndarray',
        g: float,
        f: float,
        diffusion: float = 0.0,
        use_nonlinear: bool = True
    ) -> Tuple['cp.ndarray', 'cp.ndarray', 'cp.ndarray']:
        """
        Compute shallow water tendencies on GPU.
        
        Args:
            h, u, v: State arrays (GPU)
            g: Gravity
            f: Coriolis parameter
            diffusion: Diffusion coefficient
            use_nonlinear: Include nonlinear terms
            
        Returns:
            Tuple of (dh_dt, du_dt, dv_dt) on GPU
        """
        dh_dt = cp.empty_like(h)
        du_dt = cp.empty_like(u)
        dv_dt = cp.empty_like(v)
        
        self._sw_kernel(
            self.grid_size,
            self.block_size,
            (h, u, v, dh_dt, du_dt, dv_dt,
             self.nx, self.ny,
             g, f,
             self._inv_2dx, self._inv_2dy,
             self._inv_dx2, self._inv_dy2,
             diffusion,
             1 if use_nonlinear else 0)
        )
        
        return dh_dt, du_dt, dv_dt
    
    def synchronize(self) -> None:
        """Synchronize GPU operations."""
        cp.cuda.Stream.null.synchronize()
    
    def memory_info(self) -> dict:
        """Get GPU memory information."""
        mempool = cp.get_default_memory_pool()
        return {
            'used_bytes': mempool.used_bytes(),
            'total_bytes': mempool.total_bytes(),
            'device_name': cp.cuda.runtime.getDeviceProperties(self.device_id)['name'].decode()
        }
    
    def info(self) -> str:
        """Return GPU information string."""
        mem = self.memory_info()
        return (
            f"GPUStencils:\n"
            f"  Device: {mem['device_name']}\n"
            f"  Grid: {self.nx} x {self.ny}\n"
            f"  Block size: {self.block_size}\n"
            f"  Memory used: {mem['used_bytes'] / 1024**2:.1f} MB\n"
            f"  CuPy version: {cp.__version__}"
        )


def create_shallow_water_kernels(
    shape: Tuple[int, int],
    dx: float,
    dy: float,
    g: float,
    f: float,
    block_size: Tuple[int, int] = (16, 16)
) -> Optional[GPUStencils]:
    """
    Factory function to create GPU kernels for shallow water solver.
    
    Args:
        shape: Grid shape (ny, nx)
        dx, dy: Grid spacings
        g: Gravity
        f: Coriolis parameter
        block_size: CUDA block size
        
    Returns:
        GPUStencils instance or None if GPU not available
    """
    if not CUPY_AVAILABLE:
        return None
    
    ny, nx = shape
    return GPUStencils(nx, ny, dx, dy, block_size)


# ============================================================================
# CuPy array-based operations (alternative to raw kernels)
# ============================================================================

class CuPyStencils:
    """
    GPU stencil operations using CuPy array operations.
    
    This class provides GPU acceleration using CuPy's NumPy-like
    interface, which is easier to use but may be slightly slower
    than custom CUDA kernels for some operations.
    """
    
    def __init__(self, device_id: int = 0):
        """Initialize CuPy stencils."""
        if not CUPY_AVAILABLE:
            raise RuntimeError("CuPy is not available")
        
        self.device_id = device_id
        cp.cuda.Device(device_id).use()
    
    def to_gpu(self, arr: np.ndarray) -> 'cp.ndarray':
        """Transfer to GPU."""
        return cp.asarray(arr)
    
    def to_cpu(self, arr: 'cp.ndarray') -> np.ndarray:
        """Transfer to CPU."""
        return arr.get()
    
    def gradient_x(self, field: 'cp.ndarray', dx: float) -> 'cp.ndarray':
        """Compute x-gradient using CuPy."""
        return (cp.roll(field, -1, axis=1) - cp.roll(field, 1, axis=1)) / (2 * dx)
    
    def gradient_y(self, field: 'cp.ndarray', dy: float) -> 'cp.ndarray':
        """Compute y-gradient using CuPy."""
        return (cp.roll(field, -1, axis=0) - cp.roll(field, 1, axis=0)) / (2 * dy)
    
    def laplacian(self, field: 'cp.ndarray', dx: float, dy: float) -> 'cp.ndarray':
        """Compute Laplacian using CuPy."""
        d2_dx2 = (
            cp.roll(field, -1, axis=1) - 2*field + cp.roll(field, 1, axis=1)
        ) / (dx**2)
        d2_dy2 = (
            cp.roll(field, -1, axis=0) - 2*field + cp.roll(field, 1, axis=0)
        ) / (dy**2)
        return d2_dx2 + d2_dy2
    
    def shallow_water_tendency(
        self,
        h: 'cp.ndarray',
        u: 'cp.ndarray',
        v: 'cp.ndarray',
        g: float,
        f: float,
        dx: float,
        dy: float,
        diffusion: float = 0.0,
        use_nonlinear: bool = True
    ) -> Tuple['cp.ndarray', 'cp.ndarray', 'cp.ndarray']:
        """Compute shallow water tendencies using CuPy."""
        # Continuity
        hu = h * u
        hv = h * v
        dh_dt = -(self.gradient_x(hu, dx) + self.gradient_y(hv, dy))
        
        # Pressure gradient and Coriolis
        dhdx = self.gradient_x(h, dx)
        dhdy = self.gradient_y(h, dy)
        du_dt = -g * dhdx + f * v
        dv_dt = -g * dhdy - f * u
        
        # Nonlinear
        if use_nonlinear:
            dudx = self.gradient_x(u, dx)
            dudy = self.gradient_y(u, dy)
            dvdx = self.gradient_x(v, dx)
            dvdy = self.gradient_y(v, dy)
            
            du_dt -= u * dudx + v * dudy
            dv_dt -= u * dvdx + v * dvdy
        
        # Diffusion
        if diffusion > 0:
            du_dt += diffusion * self.laplacian(u, dx, dy)
            dv_dt += diffusion * self.laplacian(v, dx, dy)
        
        return dh_dt, du_dt, dv_dt
