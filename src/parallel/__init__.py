"""
Parallel computing module for weather simulation.

This module provides CPU and GPU parallelization utilities
for high-performance numerical computations.
"""

from .cpu_parallel import (
    parallel_gradient_x,
    parallel_gradient_y,
    parallel_laplacian,
    parallel_shallow_water_tendency,
    NumbaStencils
)
from .gpu_kernels import GPUStencils, create_shallow_water_kernels
from .utils import get_optimal_thread_count, memory_info

__all__ = [
    'parallel_gradient_x',
    'parallel_gradient_y',
    'parallel_laplacian',
    'parallel_shallow_water_tendency',
    'NumbaStencils',
    'GPUStencils',
    'create_shallow_water_kernels',
    'get_optimal_thread_count',
    'memory_info',
]
