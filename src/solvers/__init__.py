"""
Solvers module for atmospheric numerical simulations.

This module provides various numerical solvers for atmospheric
equations including shallow water, advection-diffusion, and more.
"""

from .base_solver import BaseSolver
from .shallow_water import ShallowWaterSolver
from .advection_diffusion import AdvectionDiffusionSolver
from .time_integration import TimeIntegrator, EulerIntegrator, RK2Integrator, RK4Integrator
from .heat_transport import HeatTransportSolver
from .boundary_conditions import (
    BoundaryCondition, BoundaryType, MixedBoundaryCondition,
    apply_periodic_bc, apply_neumann_bc, apply_dirichlet_bc
)
from .adaptive_dt import AdaptiveTimeController, AdaptiveTimeStepConfig

__all__ = [
    'BaseSolver',
    'ShallowWaterSolver',
    'AdvectionDiffusionSolver',
    'HeatTransportSolver',
    'TimeIntegrator',
    'EulerIntegrator',
    'RK2Integrator',
    'RK4Integrator',
    'BoundaryCondition',
    'BoundaryType',
    'MixedBoundaryCondition',
    'AdaptiveTimeController',
    'AdaptiveTimeStepConfig',
]
