"""
Atmospheric state variables for weather simulations.

This module provides classes for managing atmospheric state variables
including height, velocity, pressure, temperature, and derived quantities.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple
import numpy as np

from .grid import Grid2D, Grid3D
from .constants import PhysicalConstants, EARTH_CONSTANTS


@dataclass
class AtmosphericState:
    """
    Container for atmospheric state variables.
    
    This class manages the primary atmospheric variables and provides
    methods for initialization, diagnostics, and state manipulation.
    
    For shallow water equations:
        - h: fluid height (m)
        - u: velocity in x-direction (m/s)
        - v: velocity in y-direction (m/s)
    
    For full atmospheric model:
        - Additional variables like temperature, pressure, humidity
    
    Attributes:
        grid: The computational grid
        h: Height/depth field (m)
        u: Velocity component in x-direction (m/s)
        v: Velocity component in y-direction (m/s)
        constants: Physical constants
        time: Current simulation time (s)
    """
    
    grid: Grid2D
    h: np.ndarray = field(default=None, repr=False)
    u: np.ndarray = field(default=None, repr=False)
    v: np.ndarray = field(default=None, repr=False)
    scalar: np.ndarray = field(default=None, repr=False)  # For advection-diffusion
    temperature: np.ndarray = field(default=None, repr=False)  # For heat transport
    constants: PhysicalConstants = field(default_factory=lambda: EARTH_CONSTANTS)
    time: float = 0.0
    
    # Optional additional fields
    _extra_fields: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    
    def __post_init__(self):
        """Initialize state arrays if not provided."""
        if self.h is None:
            self.h = self.grid.full(self.constants.reference_density)
        if self.u is None:
            self.u = self.grid.zeros()
        if self.v is None:
            self.v = self.grid.zeros()
        if self.scalar is None:
            self.scalar = self.grid.zeros()
        if self.temperature is None:
            self.temperature = self.grid.full(300.0)  # Default 300 K
    
    @property
    def shape(self) -> Tuple[int, int]:
        """Return the shape of state arrays."""
        return self.grid.shape
    
    @property
    def dtype(self) -> np.dtype:
        """Return the data type of state arrays."""
        return self.grid.dtype
    
    def initialize_at_rest(self, mean_height: float = 1000.0) -> None:
        """
        Initialize state with fluid at rest.
        
        Args:
            mean_height: Mean fluid height (m)
        """
        self.h.fill(mean_height)
        self.u.fill(0.0)
        self.v.fill(0.0)
        self.time = 0.0
    
    def initialize_gaussian_perturbation(
        self,
        mean_height: float = 1000.0,
        amplitude: float = 10.0,
        center_x: float = 0.5,
        center_y: float = 0.5,
        width: float = 0.1
    ) -> None:
        """
        Initialize with a Gaussian height perturbation.
        
        Args:
            mean_height: Background height (m)
            amplitude: Perturbation amplitude (m)
            center_x: Normalized x-position of center (0-1)
            center_y: Normalized y-position of center (0-1)
            width: Normalized width of perturbation (0-1)
        """
        X = self.grid.X
        Y = self.grid.Y
        
        # Convert normalized positions to grid coordinates
        x_center = self.grid.x_origin + center_x * self.grid.Lx
        y_center = self.grid.y_origin + center_y * self.grid.Ly
        sigma_x = width * self.grid.Lx
        sigma_y = width * self.grid.Ly
        
        # Gaussian perturbation
        perturbation = amplitude * np.exp(
            -((X - x_center)**2 / (2 * sigma_x**2) +
              (Y - y_center)**2 / (2 * sigma_y**2))
        )
        
        self.h = mean_height + perturbation.astype(self.dtype)
        self.u = self.grid.zeros()
        self.v = self.grid.zeros()
        self.time = 0.0
    
    def initialize_random_perturbation(
        self,
        mean_height: float = 1000.0,
        amplitude: float = 1.0,
        seed: Optional[int] = None
    ) -> None:
        """
        Initialize with random height perturbations.
        
        Args:
            mean_height: Background height (m)
            amplitude: Perturbation amplitude (m)
            seed: Random seed for reproducibility
        """
        rng = np.random.default_rng(seed)
        perturbation = amplitude * (2 * rng.random(self.shape) - 1)
        
        self.h = (mean_height + perturbation).astype(self.dtype)
        self.u = self.grid.zeros()
        self.v = self.grid.zeros()
        self.time = 0.0
    
    def initialize_geostrophic_balance(
        self,
        mean_height: float = 1000.0,
        jet_amplitude: float = 10.0,
        jet_width: float = 0.1
    ) -> None:
        """
        Initialize with a geostrophically balanced jet.
        
        The velocity field is set to be in geostrophic balance
        with the height gradient.
        
        Args:
            mean_height: Background height (m)
            jet_amplitude: Jet velocity amplitude (m/s)
            jet_width: Normalized width of jet (0-1)
        """
        Y = self.grid.Y
        y_center = self.grid.y_origin + 0.5 * self.grid.Ly
        sigma = jet_width * self.grid.Ly
        
        # Zonal jet profile
        self.u = jet_amplitude * np.exp(
            -((Y - y_center)**2) / (2 * sigma**2)
        ).astype(self.dtype)
        self.v = self.grid.zeros()
        
        # Height field in geostrophic balance
        f = self.constants.coriolis_parameter
        g = self.constants.gravity
        
        # Integrate to get height (simplified)
        h_perturbation = -(f / g) * np.cumsum(self.u, axis=0) * self.grid.dy
        h_perturbation -= np.mean(h_perturbation)
        
        self.h = (mean_height + h_perturbation).astype(self.dtype)
        self.time = 0.0
    
    def initialize_vortex(
        self,
        mean_height: float = 1000.0,
        center_x: float = 0.5,
        center_y: float = 0.5,
        max_velocity: float = 20.0,
        radius: float = 0.1
    ) -> None:
        """
        Initialize with a balanced vortex.
        
        Args:
            mean_height: Background height (m)
            center_x: Normalized x-position (0-1)
            center_y: Normalized y-position (0-1)
            max_velocity: Maximum tangential velocity (m/s)
            radius: Normalized radius of maximum wind (0-1)
        """
        X = self.grid.X
        Y = self.grid.Y
        
        x_center = self.grid.x_origin + center_x * self.grid.Lx
        y_center = self.grid.y_origin + center_y * self.grid.Ly
        r_max = radius * min(self.grid.Lx, self.grid.Ly)
        
        # Distance from center
        dx = X - x_center
        dy = Y - y_center
        r = np.sqrt(dx**2 + dy**2)
        r = np.maximum(r, self.grid.dx)  # Avoid division by zero
        
        # Rankine vortex velocity profile
        v_theta = np.where(
            r < r_max,
            max_velocity * r / r_max,
            max_velocity * r_max / r
        )
        
        # Convert to Cartesian components
        self.u = (-v_theta * dy / r).astype(self.dtype)
        self.v = (v_theta * dx / r).astype(self.dtype)
        
        # Height field (cyclostrophic/gradient wind balance)
        g = self.constants.gravity
        h_deficit = np.where(
            r < r_max,
            max_velocity**2 * r**2 / (2 * g * r_max**2),
            max_velocity**2 / (2 * g) * (1 + 2 * np.log(r_max / r))
        )
        
        self.h = (mean_height - h_deficit).astype(self.dtype)
        self.time = 0.0
    
    def add_field(self, name: str, data: Optional[np.ndarray] = None) -> None:
        """
        Add an additional field to the state.
        
        Args:
            name: Field name
            data: Field data (initialized to zeros if None)
        """
        if data is None:
            data = self.grid.zeros()
        self._extra_fields[name] = data.astype(self.dtype)
    
    def get_field(self, name: str) -> Optional[np.ndarray]:
        """Get an additional field by name."""
        return self._extra_fields.get(name)
    
    def copy(self) -> 'AtmosphericState':
        """Create a deep copy of the state."""
        new_state = AtmosphericState(
            grid=self.grid,
            h=self.h.copy(),
            u=self.u.copy(),
            v=self.v.copy(),
            constants=self.constants,
            time=self.time
        )
        for name, data in self._extra_fields.items():
            new_state.add_field(name, data.copy())
        return new_state
    
    # ==================== Diagnostic Properties ====================
    
    @property
    def hu(self) -> np.ndarray:
        """Momentum in x-direction (h*u)."""
        return self.h * self.u
    
    @property
    def hv(self) -> np.ndarray:
        """Momentum in y-direction (h*v)."""
        return self.h * self.v
    
    @property
    def speed(self) -> np.ndarray:
        """Flow speed magnitude."""
        return np.sqrt(self.u**2 + self.v**2)
    
    @property
    def kinetic_energy(self) -> np.ndarray:
        """Kinetic energy per unit area (J/m^2)."""
        return 0.5 * self.h * (self.u**2 + self.v**2)
    
    @property
    def potential_energy(self) -> np.ndarray:
        """Potential energy per unit area (J/m^2)."""
        g = self.constants.gravity
        return 0.5 * g * self.h**2
    
    @property
    def total_energy(self) -> np.ndarray:
        """Total energy per unit area (J/m^2)."""
        return self.kinetic_energy + self.potential_energy
    
    @property
    def vorticity(self) -> np.ndarray:
        """
        Relative vorticity (1/s).
        
        Computed as: ζ = ∂v/∂x - ∂u/∂y
        """
        dx = self.grid.dx
        dy = self.grid.dy
        
        # Central differences with periodic BC
        dvdx = (np.roll(self.v, -1, axis=1) - np.roll(self.v, 1, axis=1)) / (2 * dx)
        dudy = (np.roll(self.u, -1, axis=0) - np.roll(self.u, 1, axis=0)) / (2 * dy)
        
        return dvdx - dudy
    
    @property
    def potential_vorticity(self) -> np.ndarray:
        """
        Potential vorticity (1/m/s).
        
        Computed as: PV = (ζ + f) / h
        """
        f = self.constants.coriolis_parameter
        return (self.vorticity + f) / self.h
    
    @property
    def divergence(self) -> np.ndarray:
        """
        Velocity divergence (1/s).
        
        Computed as: ∇·v = ∂u/∂x + ∂v/∂y
        """
        dx = self.grid.dx
        dy = self.grid.dy
        
        dudx = (np.roll(self.u, -1, axis=1) - np.roll(self.u, 1, axis=1)) / (2 * dx)
        dvdy = (np.roll(self.v, -1, axis=0) - np.roll(self.v, 1, axis=0)) / (2 * dy)
        
        return dudx + dvdy
    
    @property
    def enstrophy(self) -> np.ndarray:
        """Enstrophy (vorticity squared)."""
        return self.vorticity**2
    
    # ==================== Integrated Quantities ====================
    
    def total_mass(self) -> float:
        """Total fluid mass in domain (kg)."""
        return float(np.sum(self.h) * self.grid.cell_area())
    
    def total_kinetic_energy(self) -> float:
        """Total kinetic energy in domain (J)."""
        return float(np.sum(self.kinetic_energy) * self.grid.cell_area())
    
    def total_potential_energy(self) -> float:
        """Total potential energy in domain (J)."""
        return float(np.sum(self.potential_energy) * self.grid.cell_area())
    
    def total_energy_integral(self) -> float:
        """Total energy in domain (J)."""
        return self.total_kinetic_energy() + self.total_potential_energy()
    
    def total_enstrophy(self) -> float:
        """Total enstrophy in domain."""
        return float(np.sum(self.enstrophy) * self.grid.cell_area())
    
    def max_speed(self) -> float:
        """Maximum flow speed in domain (m/s)."""
        return float(np.max(self.speed))
    
    def mean_height(self) -> float:
        """Mean fluid height (m)."""
        return float(np.mean(self.h))
    
    # ==================== CFL and Stability ====================
    
    def compute_cfl(self, dt: float) -> float:
        """
        Compute CFL number for the current state.
        
        Args:
            dt: Time step (s)
            
        Returns:
            Maximum CFL number
        """
        g = self.constants.gravity
        c = np.sqrt(g * self.h)  # Gravity wave speed
        
        # Maximum signal speed
        max_speed_x = np.max(np.abs(self.u) + c)
        max_speed_y = np.max(np.abs(self.v) + c)
        
        cfl_x = max_speed_x * dt / self.grid.dx
        cfl_y = max_speed_y * dt / self.grid.dy
        
        return max(float(cfl_x), float(cfl_y))
    
    def compute_stable_dt(self, cfl_target: float = 0.5) -> float:
        """
        Compute a stable time step for the current state.
        
        Args:
            cfl_target: Target CFL number
            
        Returns:
            Recommended time step (s)
        """
        g = self.constants.gravity
        c = np.sqrt(g * np.max(self.h))
        
        max_speed = self.max_speed()
        max_signal = max_speed + c
        
        dx_min = min(self.grid.dx, self.grid.dy)
        dt = cfl_target * dx_min / max_signal
        
        return float(dt)
    
    # ==================== State I/O ====================
    
    def to_dict(self) -> Dict:
        """Convert state to dictionary for serialization."""
        data = {
            'h': self.h,
            'u': self.u,
            'v': self.v,
            'time': self.time,
        }
        data.update(self._extra_fields)
        return data
    
    @classmethod
    def from_dict(
        cls,
        data: Dict,
        grid: Grid2D,
        constants: Optional[PhysicalConstants] = None
    ) -> 'AtmosphericState':
        """Create state from dictionary."""
        state = cls(
            grid=grid,
            h=data['h'],
            u=data['u'],
            v=data['v'],
            constants=constants or EARTH_CONSTANTS,
            time=data.get('time', 0.0)
        )
        # Add any extra fields
        for key, value in data.items():
            if key not in ['h', 'u', 'v', 'time'] and isinstance(value, np.ndarray):
                state.add_field(key, value)
        return state
    
    def info(self) -> str:
        """Return formatted string with state information."""
        return (
            f"AtmosphericState at t={self.time:.2f}s:\n"
            f"  Height: min={np.min(self.h):.2f}m, "
            f"mean={np.mean(self.h):.2f}m, max={np.max(self.h):.2f}m\n"
            f"  Speed: max={self.max_speed():.2f}m/s\n"
            f"  Total mass: {self.total_mass():.2e}kg\n"
            f"  Total energy: {self.total_energy_integral():.2e}J\n"
            f"  Vorticity: min={np.min(self.vorticity):.2e}/s, "
            f"max={np.max(self.vorticity):.2e}/s"
        )


@dataclass
class AtmosphericState3D(AtmosphericState):
    """
    3D atmospheric state for full atmospheric modeling.
    
    Extends AtmosphericState with vertical structure and additional
    thermodynamic variables.
    
    Attributes:
        w: Vertical velocity (m/s)
        theta: Potential temperature (K)
        p: Pressure (Pa)
    """
    
    grid: Grid3D
    w: np.ndarray = field(default=None, repr=False)
    theta: np.ndarray = field(default=None, repr=False)
    p: np.ndarray = field(default=None, repr=False)
    
    def __post_init__(self):
        """Initialize 3D state arrays."""
        super().__post_init__()
        
        if self.w is None:
            self.w = self.grid.zeros()
        if self.theta is None:
            self.theta = self.grid.full(self.constants.reference_temperature)
        if self.p is None:
            self.p = self.grid.full(self.constants.reference_pressure)
