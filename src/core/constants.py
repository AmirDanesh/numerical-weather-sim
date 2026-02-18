"""
Physical constants for atmospheric simulations.

This module provides physical constants and parameters used
throughout the weather simulation system.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PhysicalConstants:
    """
    Physical constants for atmospheric simulations.
    
    This dataclass holds fundamental physical constants and
    can be customized for different planetary atmospheres.
    
    Attributes:
        gravity: Gravitational acceleration (m/s^2)
        coriolis_parameter: Coriolis parameter f (1/s)
        earth_radius: Earth's mean radius (m)
        earth_rotation: Earth's angular rotation rate (rad/s)
        gas_constant_dry: Specific gas constant for dry air (J/kg/K)
        cp_dry: Specific heat at constant pressure for dry air (J/kg/K)
        cv_dry: Specific heat at constant volume for dry air (J/kg/K)
        reference_pressure: Reference surface pressure (Pa)
        reference_temperature: Reference temperature (K)
        reference_density: Reference air density (kg/m^3)
        latent_heat_vaporization: Latent heat of water vaporization (J/kg)
        stefan_boltzmann: Stefan-Boltzmann constant (W/m^2/K^4)
    """
    
    # Gravitational constants
    gravity: float = 9.80665
    
    # Earth parameters
    earth_radius: float = 6.371e6
    earth_rotation: float = 7.2921e-5
    
    # Coriolis parameter (default: mid-latitude value)
    coriolis_parameter: float = 1.0e-4
    
    # Thermodynamic constants for dry air
    gas_constant_dry: float = 287.058
    cp_dry: float = 1004.0
    cv_dry: float = 717.0
    
    # Reference state
    reference_pressure: float = 101325.0
    reference_temperature: float = 288.15
    reference_density: float = 1.225
    
    # Water properties
    latent_heat_vaporization: float = 2.501e6
    
    # Radiation constant
    stefan_boltzmann: float = 5.670374e-8
    
    @property
    def gamma(self) -> float:
        """Ratio of specific heats (cp/cv)."""
        return self.cp_dry / self.cv_dry
    
    @property
    def kappa(self) -> float:
        """Poisson constant (R/cp)."""
        return self.gas_constant_dry / self.cp_dry
    
    @classmethod
    def from_latitude(cls, latitude_deg: float) -> 'PhysicalConstants':
        """
        Create constants with Coriolis parameter calculated from latitude.
        
        Args:
            latitude_deg: Latitude in degrees
            
        Returns:
            PhysicalConstants with appropriate Coriolis parameter
        """
        import math
        omega = 7.2921e-5  # Earth's angular velocity
        f = 2 * omega * math.sin(math.radians(latitude_deg))
        return cls(coriolis_parameter=f)
    
    @classmethod
    def for_shallow_water(
        cls,
        gravity: float = 9.81,
        mean_depth: float = 1000.0,
        coriolis: float = 1.0e-4
    ) -> 'PhysicalConstants':
        """
        Create constants suitable for shallow water simulations.
        
        Args:
            gravity: Gravitational acceleration
            mean_depth: Mean fluid depth (for wave speed calculations)
            coriolis: Coriolis parameter
            
        Returns:
            PhysicalConstants configured for shallow water
        """
        return cls(
            gravity=gravity,
            coriolis_parameter=coriolis,
            reference_density=1000.0,  # Water density
        )


# Default Earth atmosphere constants
EARTH_CONSTANTS = PhysicalConstants()

# Shallow water default constants
SHALLOW_WATER_CONSTANTS = PhysicalConstants.for_shallow_water()


@dataclass
class SimulationParameters:
    """
    Parameters for controlling the simulation.
    
    Attributes:
        dt: Time step (seconds)
        total_time: Total simulation time (seconds)
        output_interval: Output frequency (seconds)
        max_cfl: Maximum CFL number for stability
        diffusion_coefficient: Numerical/physical diffusion (m^2/s)
        numerical_diffusion: Artificial viscosity coefficient
    """
    
    dt: float = 1.0
    total_time: float = 3600.0
    output_interval: float = 60.0
    max_cfl: float = 0.8
    diffusion_coefficient: float = 100.0
    numerical_diffusion: float = 0.0
    
    def validate(self) -> bool:
        """Validate parameter values."""
        if self.dt <= 0:
            raise ValueError("Time step must be positive")
        if self.total_time < self.dt:
            raise ValueError("Total time must be greater than time step")
        if self.max_cfl <= 0 or self.max_cfl > 1:
            raise ValueError("CFL number must be in (0, 1]")
        return True
    
    @property
    def num_steps(self) -> int:
        """Calculate total number of time steps."""
        return int(self.total_time / self.dt)
    
    @property
    def output_steps(self) -> int:
        """Calculate output interval in steps."""
        return max(1, int(self.output_interval / self.dt))


@dataclass
class NumericalParameters:
    """
    Numerical scheme parameters.
    
    Attributes:
        spatial_order: Order of spatial discretization (2, 4, or 6)
        time_scheme: Time integration scheme name
        use_flux_limiter: Whether to use flux limiting
        limiter_type: Type of flux limiter (minmod, superbee, etc.)
    """
    
    spatial_order: int = 2
    time_scheme: str = "rk4"
    use_flux_limiter: bool = False
    limiter_type: str = "minmod"
    
    def validate(self) -> bool:
        """Validate numerical parameters."""
        valid_orders = [2, 4, 6]
        valid_schemes = ["euler", "rk2", "rk4", "leapfrog", "adams_bashforth"]
        valid_limiters = ["minmod", "superbee", "vanleer", "mc"]
        
        if self.spatial_order not in valid_orders:
            raise ValueError(f"Spatial order must be one of {valid_orders}")
        if self.time_scheme not in valid_schemes:
            raise ValueError(f"Time scheme must be one of {valid_schemes}")
        if self.use_flux_limiter and self.limiter_type not in valid_limiters:
            raise ValueError(f"Limiter type must be one of {valid_limiters}")
        return True
