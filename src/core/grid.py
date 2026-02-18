"""
Grid data structures for atmospheric simulations.

This module provides efficient grid representations for 2D and 3D
atmospheric simulations with optimized memory layouts.
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional, Literal
import numpy as np
from enum import Enum


class BoundaryCondition(Enum):
    """Enumeration of supported boundary conditions."""
    PERIODIC = "periodic"
    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    OPEN = "open"


@dataclass
class Grid2D:
    """
    2D Cartesian grid for atmospheric simulations.
    
    This class provides an efficient representation of a 2D uniform
    Cartesian grid with support for various boundary conditions and
    memory layouts optimized for different computational backends.
    
    Attributes:
        nx: Number of grid points in x-direction
        ny: Number of grid points in y-direction
        dx: Grid spacing in x-direction (meters)
        dy: Grid spacing in y-direction (meters)
        x_origin: X-coordinate of grid origin (meters)
        y_origin: Y-coordinate of grid origin (meters)
        bc_x: Boundary condition in x-direction
        bc_y: Boundary condition in y-direction
        dtype: Data type for grid arrays
        memory_layout: Memory layout ('C' for row-major, 'F' for column-major)
    """
    
    nx: int
    ny: int
    dx: float = 1000.0
    dy: float = 1000.0
    x_origin: float = 0.0
    y_origin: float = 0.0
    bc_x: BoundaryCondition = BoundaryCondition.PERIODIC
    bc_y: BoundaryCondition = BoundaryCondition.PERIODIC
    dtype: np.dtype = field(default_factory=lambda: np.float64)
    memory_layout: Literal['C', 'F'] = 'C'
    
    # Cached coordinate arrays
    _x: Optional[np.ndarray] = field(default=None, repr=False)
    _y: Optional[np.ndarray] = field(default=None, repr=False)
    _X: Optional[np.ndarray] = field(default=None, repr=False)
    _Y: Optional[np.ndarray] = field(default=None, repr=False)
    
    def __post_init__(self):
        """Validate grid parameters after initialization."""
        if self.nx < 3:
            raise ValueError("nx must be at least 3 for meaningful stencils")
        if self.ny < 3:
            raise ValueError("ny must be at least 3 for meaningful stencils")
        if self.dx <= 0:
            raise ValueError("dx must be positive")
        if self.dy <= 0:
            raise ValueError("dy must be positive")
        
        # Convert dtype if string
        if isinstance(self.dtype, str):
            object.__setattr__(self, 'dtype', np.dtype(self.dtype))
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Return grid shape as (ny, nx) for array compatibility."""
        return (self.ny, self.nx)
    
    @property
    def size(self) -> int:
        """Return total number of grid points."""
        return self.nx * self.ny
    
    @property
    def Lx(self) -> float:
        """Domain length in x-direction (meters)."""
        return self.nx * self.dx
    
    @property
    def Ly(self) -> float:
        """Domain length in y-direction (meters)."""
        return self.ny * self.dy
    
    @property
    def x(self) -> np.ndarray:
        """1D array of x-coordinates."""
        if self._x is None:
            object.__setattr__(
                self, '_x',
                np.linspace(
                    self.x_origin,
                    self.x_origin + self.Lx - self.dx,
                    self.nx,
                    dtype=self.dtype
                )
            )
        return self._x
    
    @property
    def y(self) -> np.ndarray:
        """1D array of y-coordinates."""
        if self._y is None:
            object.__setattr__(
                self, '_y',
                np.linspace(
                    self.y_origin,
                    self.y_origin + self.Ly - self.dy,
                    self.ny,
                    dtype=self.dtype
                )
            )
        return self._y
    
    @property
    def X(self) -> np.ndarray:
        """2D array of x-coordinates (meshgrid)."""
        if self._X is None:
            X, Y = np.meshgrid(self.x, self.y, indexing='xy')
            object.__setattr__(self, '_X', X.astype(self.dtype))
            object.__setattr__(self, '_Y', Y.astype(self.dtype))
        return self._X
    
    @property
    def Y(self) -> np.ndarray:
        """2D array of y-coordinates (meshgrid)."""
        if self._Y is None:
            X, Y = np.meshgrid(self.x, self.y, indexing='xy')
            object.__setattr__(self, '_X', X.astype(self.dtype))
            object.__setattr__(self, '_Y', Y.astype(self.dtype))
        return self._Y
    
    def zeros(self) -> np.ndarray:
        """Create a zero-filled array with grid shape."""
        return np.zeros(self.shape, dtype=self.dtype, order=self.memory_layout)
    
    def ones(self) -> np.ndarray:
        """Create a one-filled array with grid shape."""
        return np.ones(self.shape, dtype=self.dtype, order=self.memory_layout)
    
    def empty(self) -> np.ndarray:
        """Create an empty array with grid shape."""
        return np.empty(self.shape, dtype=self.dtype, order=self.memory_layout)
    
    def full(self, value: float) -> np.ndarray:
        """Create an array filled with specified value."""
        return np.full(self.shape, value, dtype=self.dtype, order=self.memory_layout)
    
    def random(self, seed: Optional[int] = None) -> np.ndarray:
        """Create array with random values in [0, 1)."""
        rng = np.random.default_rng(seed)
        arr = rng.random(self.shape)
        if self.memory_layout == 'F':
            arr = np.asfortranarray(arr)
        return arr.astype(self.dtype)
    
    def copy_array(self, arr: np.ndarray) -> np.ndarray:
        """Create a copy with proper memory layout."""
        return np.array(arr, dtype=self.dtype, order=self.memory_layout, copy=True)
    
    def cell_area(self) -> float:
        """Area of a single grid cell (m^2)."""
        return self.dx * self.dy
    
    def total_area(self) -> float:
        """Total domain area (m^2)."""
        return self.Lx * self.Ly
    
    def get_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get i, j index arrays."""
        j, i = np.mgrid[0:self.ny, 0:self.nx]
        return i, j
    
    def apply_periodic_bc(self, arr: np.ndarray) -> np.ndarray:
        """Apply periodic boundary conditions to array (in-place)."""
        # This is a no-op for interior points as periodicity is
        # handled by indexing in stencil operations
        return arr
    
    def memory_usage_mb(self) -> float:
        """Estimate memory usage for one field array in MB."""
        return self.size * np.dtype(self.dtype).itemsize / (1024 * 1024)
    
    def info(self) -> str:
        """Return formatted string with grid information."""
        return (
            f"Grid2D:\n"
            f"  Dimensions: {self.nx} x {self.ny}\n"
            f"  Grid spacing: dx={self.dx}m, dy={self.dy}m\n"
            f"  Domain size: {self.Lx/1000:.1f}km x {self.Ly/1000:.1f}km\n"
            f"  Total points: {self.size:,}\n"
            f"  Memory per field: {self.memory_usage_mb():.2f} MB\n"
            f"  Boundary conditions: x={self.bc_x.value}, y={self.bc_y.value}\n"
            f"  Data type: {self.dtype}"
        )


@dataclass
class Grid3D:
    """
    3D Cartesian grid for atmospheric simulations.
    
    Extends Grid2D to three dimensions, supporting vertical levels
    for full 3D atmospheric modeling.
    
    Attributes:
        nx: Number of grid points in x-direction
        ny: Number of grid points in y-direction
        nz: Number of vertical levels
        dx: Grid spacing in x-direction (meters)
        dy: Grid spacing in y-direction (meters)
        dz: Grid spacing in z-direction (meters)
        z_origin: Z-coordinate of lowest level (meters)
        vertical_coord: Type of vertical coordinate ('height', 'pressure', 'sigma')
    """
    
    nx: int
    ny: int
    nz: int
    dx: float = 1000.0
    dy: float = 1000.0
    dz: float = 500.0
    x_origin: float = 0.0
    y_origin: float = 0.0
    z_origin: float = 0.0
    bc_x: BoundaryCondition = BoundaryCondition.PERIODIC
    bc_y: BoundaryCondition = BoundaryCondition.PERIODIC
    bc_z: BoundaryCondition = BoundaryCondition.NEUMANN
    vertical_coord: str = 'height'
    dtype: np.dtype = field(default_factory=lambda: np.float64)
    memory_layout: Literal['C', 'F'] = 'C'
    
    # Cached coordinate arrays
    _x: Optional[np.ndarray] = field(default=None, repr=False)
    _y: Optional[np.ndarray] = field(default=None, repr=False)
    _z: Optional[np.ndarray] = field(default=None, repr=False)
    
    def __post_init__(self):
        """Validate grid parameters."""
        if self.nx < 3 or self.ny < 3:
            raise ValueError("Horizontal dimensions must be at least 3")
        if self.nz < 1:
            raise ValueError("nz must be at least 1")
        if self.dx <= 0 or self.dy <= 0 or self.dz <= 0:
            raise ValueError("Grid spacings must be positive")
        
        if isinstance(self.dtype, str):
            object.__setattr__(self, 'dtype', np.dtype(self.dtype))
    
    @property
    def shape(self) -> Tuple[int, int, int]:
        """Return grid shape as (nz, ny, nx)."""
        return (self.nz, self.ny, self.nx)
    
    @property
    def shape_2d(self) -> Tuple[int, int]:
        """Return horizontal grid shape."""
        return (self.ny, self.nx)
    
    @property
    def size(self) -> int:
        """Return total number of grid points."""
        return self.nx * self.ny * self.nz
    
    @property
    def Lx(self) -> float:
        """Domain length in x-direction."""
        return self.nx * self.dx
    
    @property
    def Ly(self) -> float:
        """Domain length in y-direction."""
        return self.ny * self.dy
    
    @property
    def Lz(self) -> float:
        """Domain height in z-direction."""
        return self.nz * self.dz
    
    @property
    def x(self) -> np.ndarray:
        """1D array of x-coordinates."""
        if self._x is None:
            object.__setattr__(
                self, '_x',
                np.linspace(
                    self.x_origin,
                    self.x_origin + self.Lx - self.dx,
                    self.nx,
                    dtype=self.dtype
                )
            )
        return self._x
    
    @property
    def y(self) -> np.ndarray:
        """1D array of y-coordinates."""
        if self._y is None:
            object.__setattr__(
                self, '_y',
                np.linspace(
                    self.y_origin,
                    self.y_origin + self.Ly - self.dy,
                    self.ny,
                    dtype=self.dtype
                )
            )
        return self._y
    
    @property
    def z(self) -> np.ndarray:
        """1D array of z-coordinates (vertical levels)."""
        if self._z is None:
            object.__setattr__(
                self, '_z',
                np.linspace(
                    self.z_origin,
                    self.z_origin + self.Lz - self.dz,
                    self.nz,
                    dtype=self.dtype
                )
            )
        return self._z
    
    def zeros(self) -> np.ndarray:
        """Create a zero-filled 3D array."""
        return np.zeros(self.shape, dtype=self.dtype, order=self.memory_layout)
    
    def ones(self) -> np.ndarray:
        """Create a one-filled 3D array."""
        return np.ones(self.shape, dtype=self.dtype, order=self.memory_layout)
    
    def empty(self) -> np.ndarray:
        """Create an empty 3D array."""
        return np.empty(self.shape, dtype=self.dtype, order=self.memory_layout)
    
    def to_2d(self) -> Grid2D:
        """Convert to 2D grid (taking lowest level)."""
        return Grid2D(
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            x_origin=self.x_origin,
            y_origin=self.y_origin,
            bc_x=self.bc_x,
            bc_y=self.bc_y,
            dtype=self.dtype,
            memory_layout=self.memory_layout
        )
    
    def memory_usage_mb(self) -> float:
        """Estimate memory usage for one field array in MB."""
        return self.size * np.dtype(self.dtype).itemsize / (1024 * 1024)
    
    def info(self) -> str:
        """Return formatted string with grid information."""
        return (
            f"Grid3D:\n"
            f"  Dimensions: {self.nx} x {self.ny} x {self.nz}\n"
            f"  Grid spacing: dx={self.dx}m, dy={self.dy}m, dz={self.dz}m\n"
            f"  Domain size: {self.Lx/1000:.1f}km x {self.Ly/1000:.1f}km x {self.Lz/1000:.1f}km\n"
            f"  Total points: {self.size:,}\n"
            f"  Memory per field: {self.memory_usage_mb():.2f} MB\n"
            f"  Vertical coordinate: {self.vertical_coord}\n"
            f"  Data type: {self.dtype}"
        )


def create_grid_from_config(config: dict) -> Grid2D:
    """
    Create a grid from configuration dictionary.
    
    Args:
        config: Dictionary containing grid configuration
        
    Returns:
        Grid2D or Grid3D based on configuration
    """
    grid_config = config.get('grid', {})
    
    nx = grid_config.get('nx', 256)
    ny = grid_config.get('ny', 256)
    nz = grid_config.get('nz', 1)
    dx = grid_config.get('dx', 1000.0)
    dy = grid_config.get('dy', 1000.0)
    dz = grid_config.get('dz', 500.0)
    
    # Get boundary conditions
    bc_config = config.get('solver', {}).get('boundary_conditions', {})
    bc_x = BoundaryCondition(bc_config.get('x', 'periodic'))
    bc_y = BoundaryCondition(bc_config.get('y', 'periodic'))
    
    # Get precision
    perf_config = config.get('performance', {})
    dtype = np.dtype(perf_config.get('precision', 'float64'))
    memory_layout = perf_config.get('memory_layout', 'C')
    
    if nz > 1:
        return Grid3D(
            nx=nx, ny=ny, nz=nz,
            dx=dx, dy=dy, dz=dz,
            bc_x=bc_x, bc_y=bc_y,
            dtype=dtype,
            memory_layout=memory_layout
        )
    else:
        return Grid2D(
            nx=nx, ny=ny,
            dx=dx, dy=dy,
            bc_x=bc_x, bc_y=bc_y,
            dtype=dtype,
            memory_layout=memory_layout
        )
