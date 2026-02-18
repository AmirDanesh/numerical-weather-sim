"""
Visualization module for weather simulation.

This module provides plotting and animation capabilities
for atmospheric simulation data.
"""

from .plotter import (
    plot_field,
    plot_state,
    plot_vector_field,
    plot_diagnostics,
    SimulationPlotter
)
from .animation import (
    create_animation,
    AnimationRecorder
)

__all__ = [
    'plot_field',
    'plot_state',
    'plot_vector_field',
    'plot_diagnostics',
    'SimulationPlotter',
    'create_animation',
    'AnimationRecorder',
]
