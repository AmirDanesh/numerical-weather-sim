"""
Source package initialization.

This is the main package for the weather simulation system.
"""

from .core import PhysicalConstants, Grid2D, Grid3D, AtmosphericState
from .solvers import ShallowWaterSolver, AdvectionDiffusionSolver
from .io import DataLoader, DataWriter

__version__ = "1.0.0"
__author__ = "Weather Simulation Team"

__all__ = [
    'PhysicalConstants',
    'Grid2D',
    'Grid3D',
    'AtmosphericState',
    'ShallowWaterSolver',
    'AdvectionDiffusionSolver',
    'DataLoader',
    'DataWriter'
]
