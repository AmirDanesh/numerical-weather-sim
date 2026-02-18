"""
Benchmarking module for weather simulation.

This module provides tools for performance measurement
and scalability analysis.
"""

from .performance import (
    benchmark_solver,
    benchmark_stencils,
    PerformanceProfiler,
    BenchmarkResult
)
from .scalability import (
    strong_scaling_test,
    weak_scaling_test,
    gpu_vs_cpu_comparison,
    ScalabilityReport
)

__all__ = [
    'benchmark_solver',
    'benchmark_stencils',
    'PerformanceProfiler',
    'BenchmarkResult',
    'strong_scaling_test',
    'weak_scaling_test',
    'gpu_vs_cpu_comparison',
    'ScalabilityReport',
]
