"""
Performance measurement utilities for weather simulation.

This module provides tools for benchmarking and profiling
numerical solvers and parallel operations.
"""

import numpy as np
import time
from typing import Dict, List, Optional, Callable, Any, Tuple
from dataclasses import dataclass, field
import json
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class BenchmarkResult:
    """
    Container for benchmark results.
    
    Attributes:
        name: Benchmark name
        grid_size: Grid dimensions (nx, ny)
        num_iterations: Number of iterations run
        total_time: Total execution time (s)
        mean_time: Mean time per iteration (s)
        std_time: Standard deviation of iteration times (s)
        min_time: Minimum iteration time (s)
        max_time: Maximum iteration time (s)
        throughput: Computational throughput (grid points/s)
        memory_mb: Memory usage (MB)
        backend: Computation backend ('cpu' or 'gpu')
        extra_info: Additional information
    """
    
    name: str
    grid_size: Tuple[int, int]
    num_iterations: int
    total_time: float
    mean_time: float
    std_time: float
    min_time: float
    max_time: float
    throughput: float
    memory_mb: float = 0.0
    backend: str = "cpu"
    extra_info: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def iterations_per_second(self) -> float:
        """Iterations per second."""
        return 1.0 / self.mean_time if self.mean_time > 0 else 0.0
    
    @property
    def grid_points(self) -> int:
        """Total grid points."""
        return self.grid_size[0] * self.grid_size[1]
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'name': self.name,
            'grid_size': list(self.grid_size),
            'num_iterations': self.num_iterations,
            'total_time': self.total_time,
            'mean_time': self.mean_time,
            'std_time': self.std_time,
            'min_time': self.min_time,
            'max_time': self.max_time,
            'throughput': self.throughput,
            'memory_mb': self.memory_mb,
            'backend': self.backend,
            'extra_info': self.extra_info
        }
    
    def __str__(self) -> str:
        return (
            f"Benchmark: {self.name}\n"
            f"  Grid: {self.grid_size[0]} x {self.grid_size[1]}\n"
            f"  Backend: {self.backend}\n"
            f"  Iterations: {self.num_iterations}\n"
            f"  Mean time: {self.mean_time*1000:.3f} ms\n"
            f"  Std time: {self.std_time*1000:.3f} ms\n"
            f"  Min time: {self.min_time*1000:.3f} ms\n"
            f"  Max time: {self.max_time*1000:.3f} ms\n"
            f"  Throughput: {self.throughput:.2e} points/s\n"
            f"  Rate: {self.iterations_per_second:.1f} iter/s"
        )


def benchmark_solver(
    solver,
    state,
    dt: float,
    num_warmup: int = 10,
    num_iterations: int = 100,
    verbose: bool = True
) -> BenchmarkResult:
    """
    Benchmark a solver's performance.
    
    Args:
        solver: Solver object with step() method
        state: Initial atmospheric state
        dt: Time step
        num_warmup: Number of warmup iterations
        num_iterations: Number of benchmark iterations
        verbose: Print progress
        
    Returns:
        BenchmarkResult object
    """
    if verbose:
        print(f"Benchmarking solver: {solver.__class__.__name__}")
        print(f"  Grid: {solver.grid.nx} x {solver.grid.ny}")
        print(f"  Warmup: {num_warmup} iterations")
        print(f"  Benchmark: {num_iterations} iterations")
    
    # Warmup
    current_state = state.copy()
    for _ in range(num_warmup):
        current_state = solver.step(current_state, dt)
    
    # Benchmark
    times = []
    for i in range(num_iterations):
        start = time.perf_counter()
        current_state = solver.step(current_state, dt)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        
        if verbose and (i + 1) % (num_iterations // 10) == 0:
            print(f"  Progress: {i+1}/{num_iterations}")
    
    times = np.array(times)
    
    # Calculate statistics
    total_time = np.sum(times)
    mean_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    grid_points = solver.grid.nx * solver.grid.ny
    throughput = grid_points / mean_time
    
    # Estimate memory
    memory_mb = solver.grid.memory_usage_mb() * 6  # Approximate for all arrays
    
    backend = "gpu" if solver.use_gpu else "cpu"
    
    result = BenchmarkResult(
        name=solver.__class__.__name__,
        grid_size=(solver.grid.nx, solver.grid.ny),
        num_iterations=num_iterations,
        total_time=total_time,
        mean_time=mean_time,
        std_time=std_time,
        min_time=min_time,
        max_time=max_time,
        throughput=throughput,
        memory_mb=memory_mb,
        backend=backend
    )
    
    if verbose:
        print(result)
    
    return result


def benchmark_stencils(
    nx: int = 256,
    ny: int = 256,
    num_warmup: int = 10,
    num_iterations: int = 100,
    test_gpu: bool = True
) -> Dict[str, BenchmarkResult]:
    """
    Benchmark individual stencil operations.
    
    Args:
        nx, ny: Grid dimensions
        num_warmup: Warmup iterations
        num_iterations: Benchmark iterations
        test_gpu: Test GPU if available
        
    Returns:
        Dictionary of benchmark results
    """
    from core.grid import Grid2D
    from parallel.cpu_parallel import NumbaStencils
    
    results = {}
    
    # Create test data
    grid = Grid2D(nx=nx, ny=ny)
    field = np.random.randn(ny, nx).astype(np.float64)
    
    # CPU benchmarks
    stencils = NumbaStencils()
    
    # Gradient X
    print("Benchmarking CPU gradient_x...")
    for _ in range(num_warmup):
        _ = stencils.gradient_x(field, grid.dx)
    
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = stencils.gradient_x(field, grid.dx)
        times.append(time.perf_counter() - start)
    
    times = np.array(times)
    results['cpu_gradient_x'] = BenchmarkResult(
        name='gradient_x',
        grid_size=(nx, ny),
        num_iterations=num_iterations,
        total_time=np.sum(times),
        mean_time=np.mean(times),
        std_time=np.std(times),
        min_time=np.min(times),
        max_time=np.max(times),
        throughput=nx * ny / np.mean(times),
        backend='cpu'
    )
    
    # Laplacian
    print("Benchmarking CPU laplacian...")
    for _ in range(num_warmup):
        _ = stencils.laplacian(field, grid.dx, grid.dy)
    
    times = []
    for _ in range(num_iterations):
        start = time.perf_counter()
        _ = stencils.laplacian(field, grid.dx, grid.dy)
        times.append(time.perf_counter() - start)
    
    times = np.array(times)
    results['cpu_laplacian'] = BenchmarkResult(
        name='laplacian',
        grid_size=(nx, ny),
        num_iterations=num_iterations,
        total_time=np.sum(times),
        mean_time=np.mean(times),
        std_time=np.std(times),
        min_time=np.min(times),
        max_time=np.max(times),
        throughput=nx * ny / np.mean(times),
        backend='cpu'
    )
    
    # GPU benchmarks
    if test_gpu:
        try:
            import cupy as cp
            from parallel.gpu_kernels import CuPyStencils
            
            print("Benchmarking GPU gradient_x...")
            gpu_stencils = CuPyStencils()
            field_gpu = cp.asarray(field)
            
            for _ in range(num_warmup):
                _ = gpu_stencils.gradient_x(field_gpu, grid.dx)
                cp.cuda.Stream.null.synchronize()
            
            times = []
            for _ in range(num_iterations):
                start = time.perf_counter()
                _ = gpu_stencils.gradient_x(field_gpu, grid.dx)
                cp.cuda.Stream.null.synchronize()
                times.append(time.perf_counter() - start)
            
            times = np.array(times)
            results['gpu_gradient_x'] = BenchmarkResult(
                name='gradient_x',
                grid_size=(nx, ny),
                num_iterations=num_iterations,
                total_time=np.sum(times),
                mean_time=np.mean(times),
                std_time=np.std(times),
                min_time=np.min(times),
                max_time=np.max(times),
                throughput=nx * ny / np.mean(times),
                backend='gpu'
            )
            
            # GPU Laplacian
            print("Benchmarking GPU laplacian...")
            for _ in range(num_warmup):
                _ = gpu_stencils.laplacian(field_gpu, grid.dx, grid.dy)
                cp.cuda.Stream.null.synchronize()
            
            times = []
            for _ in range(num_iterations):
                start = time.perf_counter()
                _ = gpu_stencils.laplacian(field_gpu, grid.dx, grid.dy)
                cp.cuda.Stream.null.synchronize()
                times.append(time.perf_counter() - start)
            
            times = np.array(times)
            results['gpu_laplacian'] = BenchmarkResult(
                name='laplacian',
                grid_size=(nx, ny),
                num_iterations=num_iterations,
                total_time=np.sum(times),
                mean_time=np.mean(times),
                std_time=np.std(times),
                min_time=np.min(times),
                max_time=np.max(times),
                throughput=nx * ny / np.mean(times),
                backend='gpu'
            )
            
        except ImportError:
            print("CuPy not available, skipping GPU benchmarks")
    
    # Print summary
    print("\n" + "=" * 50)
    print("Benchmark Results Summary")
    print("=" * 50)
    for name, result in results.items():
        print(f"\n{name}:")
        print(f"  Mean time: {result.mean_time*1000:.4f} ms")
        print(f"  Throughput: {result.throughput:.2e} points/s")
    
    return results


class PerformanceProfiler:
    """
    Performance profiling utility for simulation runs.
    
    Tracks timing of different phases of the simulation
    to identify bottlenecks.
    """
    
    def __init__(self):
        """Initialize the profiler."""
        self._timings: Dict[str, List[float]] = {}
        self._active_timers: Dict[str, float] = {}
        self._call_counts: Dict[str, int] = {}
    
    def start(self, name: str) -> None:
        """Start timing a section."""
        self._active_timers[name] = time.perf_counter()
    
    def stop(self, name: str) -> float:
        """
        Stop timing a section.
        
        Returns:
            Elapsed time in seconds
        """
        if name not in self._active_timers:
            return 0.0
        
        elapsed = time.perf_counter() - self._active_timers[name]
        del self._active_timers[name]
        
        if name not in self._timings:
            self._timings[name] = []
            self._call_counts[name] = 0
        
        self._timings[name].append(elapsed)
        self._call_counts[name] += 1
        
        return elapsed
    
    def time_section(self, name: str) -> 'ProfilerContext':
        """Context manager for timing a section."""
        return ProfilerContext(self, name)
    
    def get_statistics(self) -> Dict[str, Dict[str, float]]:
        """
        Get timing statistics.
        
        Returns:
            Dictionary with statistics for each timed section
        """
        stats = {}
        for name, times in self._timings.items():
            times = np.array(times)
            stats[name] = {
                'total': np.sum(times),
                'mean': np.mean(times),
                'std': np.std(times),
                'min': np.min(times),
                'max': np.max(times),
                'count': self._call_counts[name]
            }
        return stats
    
    def report(self) -> str:
        """
        Generate a formatted report.
        
        Returns:
            Formatted report string
        """
        stats = self.get_statistics()
        
        lines = ["Performance Profile Report", "=" * 50]
        
        # Sort by total time
        sorted_stats = sorted(
            stats.items(),
            key=lambda x: x[1]['total'],
            reverse=True
        )
        
        total_time = sum(s['total'] for _, s in sorted_stats)
        
        for name, s in sorted_stats:
            pct = 100 * s['total'] / total_time if total_time > 0 else 0
            lines.append(f"\n{name}:")
            lines.append(f"  Total: {s['total']*1000:.2f} ms ({pct:.1f}%)")
            lines.append(f"  Mean: {s['mean']*1000:.4f} ms")
            lines.append(f"  Std: {s['std']*1000:.4f} ms")
            lines.append(f"  Count: {s['count']}")
        
        return "\n".join(lines)
    
    def reset(self) -> None:
        """Reset all timings."""
        self._timings.clear()
        self._active_timers.clear()
        self._call_counts.clear()
    
    def save_json(self, filepath: str) -> None:
        """Save statistics to JSON file."""
        stats = self.get_statistics()
        with open(filepath, 'w') as f:
            json.dump(stats, f, indent=2)


class ProfilerContext:
    """Context manager for timing code sections."""
    
    def __init__(self, profiler: PerformanceProfiler, name: str):
        self.profiler = profiler
        self.name = name
    
    def __enter__(self):
        self.profiler.start(self.name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.profiler.stop(self.name)
        return False


def run_comprehensive_benchmark(
    grid_sizes: List[Tuple[int, int]] = None,
    output_file: str = "benchmark_results.json"
) -> Dict:
    """
    Run comprehensive benchmarks across multiple configurations.
    
    Args:
        grid_sizes: List of (nx, ny) tuples to benchmark
        output_file: Path to save results
        
    Returns:
        Dictionary with all benchmark results
    """
    from core.grid import Grid2D
    from core.state import AtmosphericState
    from solvers.shallow_water import ShallowWaterSolver
    
    if grid_sizes is None:
        grid_sizes = [(128, 128), (256, 256), (512, 512), (1024, 1024)]
    
    all_results = {
        'metadata': {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'grid_sizes': [list(gs) for gs in grid_sizes]
        },
        'cpu_results': [],
        'gpu_results': []
    }
    
    for nx, ny in grid_sizes:
        print(f"\n{'='*50}")
        print(f"Grid size: {nx} x {ny}")
        print('=' * 50)
        
        grid = Grid2D(nx=nx, ny=ny, dx=1000.0, dy=1000.0)
        state = AtmosphericState(grid)
        state.initialize_gaussian_perturbation()
        
        # CPU benchmark
        solver_cpu = ShallowWaterSolver(grid, use_gpu=False)
        result_cpu = benchmark_solver(
            solver_cpu, state, dt=1.0,
            num_warmup=5, num_iterations=50
        )
        all_results['cpu_results'].append(result_cpu.to_dict())
        
        # GPU benchmark
        try:
            import cupy as cp
            solver_gpu = ShallowWaterSolver(grid, use_gpu=True)
            result_gpu = benchmark_solver(
                solver_gpu, state, dt=1.0,
                num_warmup=5, num_iterations=50
            )
            all_results['gpu_results'].append(result_gpu.to_dict())
        except ImportError:
            print("GPU not available")
    
    # Save results
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    return all_results
