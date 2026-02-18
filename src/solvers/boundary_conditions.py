"""
Boundary conditions for weather simulation.

This module provides various boundary condition implementations
for the simulation domain.
"""

import numpy as np
from typing import Tuple, Optional, Callable
from enum import Enum


class BoundaryType(Enum):
    """Enumeration of boundary condition types."""
    PERIODIC = "periodic"
    DIRICHLET = "dirichlet"
    NEUMANN = "neumann"
    REFLECTIVE = "reflective"
    OPEN = "open"


class BoundaryCondition:
    """
    Base class for boundary conditions.
    
    Provides methods for applying boundary conditions
    to field arrays.
    """
    
    def __init__(self, bc_type: BoundaryType = BoundaryType.PERIODIC):
        """
        Initialize boundary condition.
        
        Args:
            bc_type: Type of boundary condition
        """
        self.bc_type = bc_type
    
    def apply(self, field: np.ndarray) -> np.ndarray:
        """
        Apply boundary condition to field.
        
        Args:
            field: 2D array to apply BCs to
            
        Returns:
            Field with boundary conditions applied
        """
        if self.bc_type == BoundaryType.PERIODIC:
            return self._apply_periodic(field)
        elif self.bc_type == BoundaryType.DIRICHLET:
            return self._apply_dirichlet(field)
        elif self.bc_type == BoundaryType.NEUMANN:
            return self._apply_neumann(field)
        elif self.bc_type == BoundaryType.REFLECTIVE:
            return self._apply_reflective(field)
        elif self.bc_type == BoundaryType.OPEN:
            return self._apply_open(field)
        else:
            return field
    
    def _apply_periodic(self, field: np.ndarray) -> np.ndarray:
        """Apply periodic boundary conditions."""
        # Copy boundary values from opposite side
        field[0, :] = field[-2, :]
        field[-1, :] = field[1, :]
        field[:, 0] = field[:, -2]
        field[:, -1] = field[:, 1]
        return field
    
    def _apply_dirichlet(self, field: np.ndarray, value: float = 0.0) -> np.ndarray:
        """Apply Dirichlet (fixed value) boundary conditions."""
        field[0, :] = value
        field[-1, :] = value
        field[:, 0] = value
        field[:, -1] = value
        return field
    
    def _apply_neumann(self, field: np.ndarray) -> np.ndarray:
        """Apply Neumann (zero gradient) boundary conditions."""
        # Zero gradient: copy adjacent values
        field[0, :] = field[1, :]
        field[-1, :] = field[-2, :]
        field[:, 0] = field[:, 1]
        field[:, -1] = field[:, -2]
        return field
    
    def _apply_reflective(self, field: np.ndarray) -> np.ndarray:
        """Apply reflective boundary conditions."""
        # Mirror values
        field[0, :] = field[1, :]
        field[-1, :] = field[-2, :]
        field[:, 0] = field[:, 1]
        field[:, -1] = field[:, -2]
        return field
    
    def _apply_open(self, field: np.ndarray) -> np.ndarray:
        """Apply open (radiation) boundary conditions."""
        # Simple extrapolation
        field[0, :] = 2 * field[1, :] - field[2, :]
        field[-1, :] = 2 * field[-2, :] - field[-3, :]
        field[:, 0] = 2 * field[:, 1] - field[:, 2]
        field[:, -1] = 2 * field[:, -2] - field[:, -3]
        return field


class MixedBoundaryCondition:
    """
    Mixed boundary conditions with different types on each side.
    
    Allows specifying different boundary conditions for
    north, south, east, and west boundaries.
    """
    
    def __init__(
        self,
        north: BoundaryType = BoundaryType.PERIODIC,
        south: BoundaryType = BoundaryType.PERIODIC,
        east: BoundaryType = BoundaryType.PERIODIC,
        west: BoundaryType = BoundaryType.PERIODIC,
        values: Optional[dict] = None
    ):
        """
        Initialize mixed boundary conditions.
        
        Args:
            north: North boundary type (top, j=ny)
            south: South boundary type (bottom, j=0)
            east: East boundary type (right, i=nx)
            west: West boundary type (left, i=0)
            values: Dictionary of Dirichlet values for each boundary
        """
        self.north = north
        self.south = south
        self.east = east
        self.west = west
        self.values = values or {}
    
    def apply(self, field: np.ndarray) -> np.ndarray:
        """
        Apply mixed boundary conditions.
        
        Args:
            field: 2D array
            
        Returns:
            Field with BCs applied
        """
        # South (j=0)
        if self.south == BoundaryType.DIRICHLET:
            field[0, :] = self.values.get('south', 0.0)
        elif self.south == BoundaryType.NEUMANN:
            field[0, :] = field[1, :]
        elif self.south == BoundaryType.PERIODIC:
            field[0, :] = field[-2, :]
        
        # North (j=ny-1)
        if self.north == BoundaryType.DIRICHLET:
            field[-1, :] = self.values.get('north', 0.0)
        elif self.north == BoundaryType.NEUMANN:
            field[-1, :] = field[-2, :]
        elif self.north == BoundaryType.PERIODIC:
            field[-1, :] = field[1, :]
        
        # West (i=0)
        if self.west == BoundaryType.DIRICHLET:
            field[:, 0] = self.values.get('west', 0.0)
        elif self.west == BoundaryType.NEUMANN:
            field[:, 0] = field[:, 1]
        elif self.west == BoundaryType.PERIODIC:
            field[:, 0] = field[:, -2]
        
        # East (i=nx-1)
        if self.east == BoundaryType.DIRICHLET:
            field[:, -1] = self.values.get('east', 0.0)
        elif self.east == BoundaryType.NEUMANN:
            field[:, -1] = field[:, -2]
        elif self.east == BoundaryType.PERIODIC:
            field[:, -1] = field[:, 1]
        
        return field


class VelocityBoundaryCondition:
    """
    Specialized boundary conditions for velocity fields.
    
    Handles no-slip, free-slip, and inflow/outflow conditions.
    """
    
    def __init__(
        self,
        u_bc: BoundaryType = BoundaryType.PERIODIC,
        v_bc: BoundaryType = BoundaryType.PERIODIC,
        no_slip: bool = False
    ):
        """
        Initialize velocity boundary conditions.
        
        Args:
            u_bc: Boundary type for u velocity
            v_bc: Boundary type for v velocity
            no_slip: Apply no-slip condition (zero velocity at walls)
        """
        self.u_bc = BoundaryCondition(u_bc)
        self.v_bc = BoundaryCondition(v_bc)
        self.no_slip = no_slip
    
    def apply(self, u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply boundary conditions to velocity fields.
        
        Args:
            u: X-velocity array
            v: Y-velocity array
            
        Returns:
            Tuple of (u, v) with BCs applied
        """
        u = self.u_bc.apply(u)
        v = self.v_bc.apply(v)
        
        if self.no_slip:
            # Zero velocity at all boundaries
            u[0, :] = 0.0
            u[-1, :] = 0.0
            u[:, 0] = 0.0
            u[:, -1] = 0.0
            
            v[0, :] = 0.0
            v[-1, :] = 0.0
            v[:, 0] = 0.0
            v[:, -1] = 0.0
        
        return u, v


def apply_periodic_bc(field: np.ndarray) -> np.ndarray:
    """
    Convenience function for periodic boundary conditions.
    
    Args:
        field: 2D array
        
    Returns:
        Field with periodic BCs
    """
    bc = BoundaryCondition(BoundaryType.PERIODIC)
    return bc.apply(field)


def apply_neumann_bc(field: np.ndarray) -> np.ndarray:
    """
    Convenience function for Neumann boundary conditions.
    
    Args:
        field: 2D array
        
    Returns:
        Field with Neumann BCs
    """
    bc = BoundaryCondition(BoundaryType.NEUMANN)
    return bc.apply(field)


def apply_dirichlet_bc(field: np.ndarray, value: float = 0.0) -> np.ndarray:
    """
    Convenience function for Dirichlet boundary conditions.
    
    Args:
        field: 2D array
        value: Boundary value
        
    Returns:
        Field with Dirichlet BCs
    """
    field[0, :] = value
    field[-1, :] = value
    field[:, 0] = value
    field[:, -1] = value
    return field


# Aliases for compatibility
BoundaryConditionType = BoundaryType


class BoundaryConditionConfig:
    """Configuration for boundary conditions."""
    
    def __init__(
        self,
        bc_type_x: BoundaryType = BoundaryType.PERIODIC,
        bc_type_y: BoundaryType = BoundaryType.PERIODIC,
        dirichlet_value: float = 0.0
    ):
        """
        Initialize boundary condition configuration.
        
        Args:
            bc_type_x: BC type for x boundaries
            bc_type_y: BC type for y boundaries
            dirichlet_value: Value for Dirichlet BCs
        """
        self.bc_type_x = bc_type_x
        self.bc_type_y = bc_type_y
        self.dirichlet_value = dirichlet_value


class BoundaryConditionManager:
    """Manager for applying boundary conditions to fields."""
    
    def __init__(self, config: BoundaryConditionConfig):
        """
        Initialize boundary condition manager.
        
        Args:
            config: BC configuration
        """
        self.config = config
        self.bc_x = BoundaryCondition(config.bc_type_x)
        self.bc_y = BoundaryCondition(config.bc_type_y)
    
    def apply_x(self, field: np.ndarray) -> np.ndarray:
        """Apply BC in x direction."""
        field[:, 0] = field[:, -2] if self.config.bc_type_x == BoundaryType.PERIODIC else self.config.dirichlet_value
        field[:, -1] = field[:, 1] if self.config.bc_type_x == BoundaryType.PERIODIC else self.config.dirichlet_value
        return field
    
    def apply_y(self, field: np.ndarray) -> np.ndarray:
        """Apply BC in y direction."""
        field[0, :] = field[-2, :] if self.config.bc_type_y == BoundaryType.PERIODIC else self.config.dirichlet_value
        field[-1, :] = field[1, :] if self.config.bc_type_y == BoundaryType.PERIODIC else self.config.dirichlet_value
        return field
    
    def apply_all(self, h: np.ndarray, u: np.ndarray, v: np.ndarray) -> None:
        """
        Apply boundary conditions to all fields.
        
        Args:
            h: Height field
            u: x-velocity field
            v: y-velocity field
        """
        self.apply_x(h)
        self.apply_y(h)
        self.apply_x(u)
        self.apply_y(u)
        self.apply_x(v)
        self.apply_y(v)
