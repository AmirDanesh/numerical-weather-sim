"""
Core module for weather simulation system.

This module provides the fundamental data structures and constants
for atmospheric numerical simulations.
"""

from .grid import Grid2D, Grid3D
from .state import AtmosphericState
from .constants import PhysicalConstants

__all__ = [
    'Grid2D',
    'Grid3D',
    'AtmosphericState',
    'PhysicalConstants',
]
