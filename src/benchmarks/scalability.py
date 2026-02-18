"""
Scalability testing for weather simulation.

This module provides tools for analyzing strong and weak
scaling of the simulation across different hardware configurations.
"""

import numpy as np
import time
from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass, field
import json
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class ScalabilityReport:
    """
    Container for scalability test results.
    
    Attributes:
        test_type: 'strong' or 'weak' scaling
        configurations: List of test configurations
        times: Execution times for each configuration
        speedups: Speedup relative to baseline
        efficiencies: Parallel efficiency values
        baseline_time: Reference time for speedup calculation
    """
    
    test_type: str
    configurations: List[Dict]
    times: List[float]
    speedups: List[float]
    efficiencies: List[float]
    baseline_time: float
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'test_type': self.test_type,
            'configurations': self.configurations,
            'times': self.times,
            'speedups': self.speedups,
            'efficiencies': self.efficiencies,
            'baseline_time': self.baseline_time,
            'metadata': self.metadata
        }
    
    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            f"Scalability Report: {self.test_type.title()} Scaling",
            "=" * 50
        ]
        
        for i, (config, t, s, e) in enumerate(zip(
            self.configurations, self.times, self.speedups, self.efficiencies
        )):
            lines.append(f"\nConfiguration {i+1}:")
            for k, v in config.items():
                lines.append(f"  {k}: {v}")
            lines.append(f"  Time: {t*1000:.2f} ms")
            lines.append(f"  Speedup: {s:.2f}x")
            lines.append(f"  Efficiency: {e*100:.1f}%")
        
        return "\n".join(lines)


def strong_scaling_test(
    solver_class,
    grid_size: Tuple[int, int] = (512, 512),
    thread_counts: List[int] = None,
    num_iterations: int = 50,
    num_warmup: int = 10
) -> ScalabilityReport:
    """
    Perform strong scaling test.
    
    Strong scaling: fixed problem size, varying number of processors.
    Ideal speedup = N (linear speedup with N processors).
    
    Args:
        solver_class: Solver class to test
        grid_size: Fixed grid size
        thread_counts: List of thread counts to test
        num_iterations: Iterations per test
        num_warmup: Warmup iterations
        
    Returns:
        ScalabilityReport object
    """
    from core.grid import Grid2D
    from core.state import AtmosphericState
    
    if thread_counts is None:
        import multiprocessing
        max_threads = multiprocessing.cpu_count()
        thread_counts = [1, 2, 4, min(8, max_threads), max_threads]
        thread_counts = sorted(set(thread_counts))
    
    print("Strong Scaling Test")
    print(f"Grid size: {grid_size[0]} x {grid_size[1]}")
    print(f"Thread counts: {thread_counts}")
    print("=" * 50)
    
    nx, ny = grid_size
    grid = Grid2D(nx=nx, ny=ny)
    state = AtmosphericState(grid)
    state.initialize_gaussian_perturbation()
    
    configurations = []
    times = []
    
    # Test each thread count
    for num_threads in thread_counts:
        print(f"\nTesting with {num_threads} threads...")
        
        # Set thread count
        try:
            import numba
            numba.set_num_threads(num_threads)
        except ImportError:
            pass
        
        # Create solver
        solver = solver_class(grid, num_threads=num_threads)
        
        # Warmup
        current_state = state.copy()
        for _ in range(num_warmup):
            current_state = solver.step(current_state, 1.0)
        
        # Benchmark
        current_state = state.copy()
        start = time.perf_counter()
        for _ in range(num_iterations):
            current_state = solver.step(current_state, 1.0)
        elapsed = time.perf_counter() - start
        
        mean_time = elapsed / num_iterations
        configurations.append({'threads': num_threads})
        times.append(mean_time)
        
        print(f"  Mean time: {mean_time*1000:.3f} ms")
    
    # Calculate speedups and efficiencies
    baseline_time = times[0]  # Single thread baseline
    speedups = [baseline_time / t for t in times]
    
    # Efficiency = speedup / expected_speedup
    # For strong scaling, expected = num_threads
    efficiencies = []
    for i, (config, speedup) in enumerate(zip(configurations, speedups)):
        expected = config['threads']
        eff = speedup / expected
        efficiencies.append(eff)
    
    report = ScalabilityReport(
        test_type='strong',
        configurations=configurations,
        times=times,
        speedups=speedups,
        efficiencies=efficiencies,
        baseline_time=baseline_time,
        metadata={
            'grid_size': list(grid_size),
            'num_iterations': num_iterations
        }
    )
    
    print("\n" + report.summary())
    
    return report


def weak_scaling_test(
    solver_class,
    base_grid_size: Tuple[int, int] = (128, 128),
    scale_factors: List[int] = None,
    num_iterations: int = 50,
    num_warmup: int = 10
) -> ScalabilityReport:
    """
    Perform weak scaling test.
    
    Weak scaling: problem size scales with number of processors.
    Ideal: constant time as both problem and resources grow.
    
    Args:
        solver_class: Solver class to test
        base_grid_size: Base grid size
        scale_factors: Scale factors to test
        num_iterations: Iterations per test
        num_warmup: Warmup iterations
        
    Returns:
        ScalabilityReport object
    """
    from core.grid import Grid2D
    from core.state import AtmosphericState
    
    if scale_factors is None:
        scale_factors = [1, 2, 4, 8]
    
    print("Weak Scaling Test")
    print(f"Base grid size: {base_grid_size[0]} x {base_grid_size[1]}")
    print(f"Scale factors: {scale_factors}")
    print("=" * 50)
    
    configurations = []
    times = []
    
    for scale in scale_factors:
        nx = base_grid_size[0] * scale
        ny = base_grid_size[1] * scale
        
        # Increase threads proportionally
        num_threads = scale
        
        print(f"\nScale {scale}x: Grid {nx}x{ny}, {num_threads} threads")
        
        try:
            import numba
            numba.set_num_threads(num_threads)
        except ImportError:
            pass
        
        grid = Grid2D(nx=nx, ny=ny)
        state = AtmosphericState(grid)
        state.initialize_gaussian_perturbation()
        
        solver = solver_class(grid, num_threads=num_threads)
        
        # Warmup
        current_state = state.copy()
        for _ in range(num_warmup):
            current_state = solver.step(current_state, 1.0)
        
        # Benchmark
        current_state = state.copy()
        start = time.perf_counter()
        for _ in range(num_iterations):
            current_state = solver.step(current_state, 1.0)
        elapsed = time.perf_counter() - start
        
        mean_time = elapsed / num_iterations
        configurations.append({
            'scale': scale,
            'grid_size': [nx, ny],
            'threads': num_threads
        })
        times.append(mean_time)
        
        print(f"  Mean time: {mean_time*1000:.3f} ms")
    
    # Calculate efficiencies (ideal = constant time)
    baseline_time = times[0]
    speedups = [1.0 for _ in times]  # Not applicable for weak scaling
    efficiencies = [baseline_time / t for t in times]
    
    report = ScalabilityReport(
        test_type='weak',
        configurations=configurations,
        times=times,
        speedups=speedups,
        efficiencies=efficiencies,
        baseline_time=baseline_time,
        metadata={
            'base_grid_size': list(base_grid_size),
            'num_iterations': num_iterations
        }
    )
    
    print("\n" + report.summary())
    
    return report


def gpu_vs_cpu_comparison(
    grid_sizes: List[Tuple[int, int]] = None,
    num_iterations: int = 50,
    num_warmup: int = 10
) -> Dict:
    """
    Compare GPU and CPU performance across grid sizes.
    
    Args:
        grid_sizes: List of grid sizes to test
        num_iterations: Iterations per test
        num_warmup: Warmup iterations
        
    Returns:
        Dictionary with comparison results
    """
    from core.grid import Grid2D
    from core.state import AtmosphericState
    from solvers.shallow_water import ShallowWaterSolver
    
    if grid_sizes is None:
        grid_sizes = [(128, 128), (256, 256), (512, 512), (1024, 1024)]
    
    print("GPU vs CPU Comparison")
    print("=" * 50)
    
    results = {
        'grid_sizes': [],
        'cpu_times': [],
        'gpu_times': [],
        'speedups': []
    }
    
    # Check GPU availability
    try:
        import cupy as cp
        gpu_available = True
        print("GPU: Available")
    except ImportError:
        gpu_available = False
        print("GPU: Not available")
    
    for nx, ny in grid_sizes:
        print(f"\nGrid: {nx} x {ny}")
        
        grid = Grid2D(nx=nx, ny=ny)
        state = AtmosphericState(grid)
        state.initialize_gaussian_perturbation()
        
        # CPU test
        solver_cpu = ShallowWaterSolver(grid, use_gpu=False)
        
        current_state = state.copy()
        for _ in range(num_warmup):
            current_state = solver_cpu.step(current_state, 1.0)
        
        current_state = state.copy()
        start = time.perf_counter()
        for _ in range(num_iterations):
            current_state = solver_cpu.step(current_state, 1.0)
        cpu_time = (time.perf_counter() - start) / num_iterations
        
        print(f"  CPU: {cpu_time*1000:.3f} ms")
        
        # GPU test
        if gpu_available:
            solver_gpu = ShallowWaterSolver(grid, use_gpu=True)
            
            current_state = state.copy()
            for _ in range(num_warmup):
                current_state = solver_gpu.step(current_state, 1.0)
            cp.cuda.Stream.null.synchronize()
            
            current_state = state.copy()
            start = time.perf_counter()
            for _ in range(num_iterations):
                current_state = solver_gpu.step(current_state, 1.0)
            cp.cuda.Stream.null.synchronize()
            gpu_time = (time.perf_counter() - start) / num_iterations
            
            speedup = cpu_time / gpu_time
            print(f"  GPU: {gpu_time*1000:.3f} ms")
            print(f"  Speedup: {speedup:.2f}x")
        else:
            gpu_time = float('nan')
            speedup = float('nan')
        
        results['grid_sizes'].append([nx, ny])
        results['cpu_times'].append(cpu_time)
        results['gpu_times'].append(gpu_time)
        results['speedups'].append(speedup)
    
    # Summary
    print("\n" + "=" * 50)
    print("Summary")
    print("=" * 50)
    print(f"{'Grid Size':<15} {'CPU (ms)':<12} {'GPU (ms)':<12} {'Speedup':<10}")
    print("-" * 50)
    
    for i, (gs, ct, gt, sp) in enumerate(zip(
        results['grid_sizes'],
        results['cpu_times'],
        results['gpu_times'],
        results['speedups']
    )):
        grid_str = f"{gs[0]}x{gs[1]}"
        cpu_str = f"{ct*1000:.2f}"
        gpu_str = f"{gt*1000:.2f}" if not np.isnan(gt) else "N/A"
        sp_str = f"{sp:.2f}x" if not np.isnan(sp) else "N/A"
        print(f"{grid_str:<15} {cpu_str:<12} {gpu_str:<12} {sp_str:<10}")
    
    return results


def plot_scaling_results(
    strong_report: Optional[ScalabilityReport] = None,
    weak_report: Optional[ScalabilityReport] = None,
    gpu_comparison: Optional[Dict] = None,
    output_path: str = "scaling_results.png"
) -> None:
    """
    Plot scaling results.
    
    Args:
        strong_report: Strong scaling results
        weak_report: Weak scaling results
        gpu_comparison: GPU comparison results
        output_path: Output file path
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib required for plotting")
        return
    
    num_plots = sum([
        strong_report is not None,
        weak_report is not None,
        gpu_comparison is not None
    ])
    
    if num_plots == 0:
        return
    
    fig, axes = plt.subplots(1, num_plots, figsize=(6*num_plots, 5))
    if num_plots == 1:
        axes = [axes]
    
    plot_idx = 0
    
    # Strong scaling
    if strong_report is not None:
        ax = axes[plot_idx]
        threads = [c['threads'] for c in strong_report.configurations]
        
        ax.plot(threads, strong_report.speedups, 'bo-', label='Measured', linewidth=2)
        ax.plot(threads, threads, 'k--', label='Ideal (linear)', alpha=0.5)
        
        ax.set_xlabel('Number of Threads')
        ax.set_ylabel('Speedup')
        ax.set_title('Strong Scaling')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plot_idx += 1
    
    # Weak scaling
    if weak_report is not None:
        ax = axes[plot_idx]
        scales = [c['scale'] for c in weak_report.configurations]
        
        # Normalize times to baseline
        times_normalized = [t / weak_report.baseline_time for t in weak_report.times]
        
        ax.plot(scales, times_normalized, 'ro-', label='Measured', linewidth=2)
        ax.axhline(y=1.0, color='k', linestyle='--', label='Ideal', alpha=0.5)
        
        ax.set_xlabel('Scale Factor')
        ax.set_ylabel('Normalized Time')
        ax.set_title('Weak Scaling')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plot_idx += 1
    
    # GPU comparison
    if gpu_comparison is not None:
        ax = axes[plot_idx]
        
        grid_labels = [f"{gs[0]}x{gs[1]}" for gs in gpu_comparison['grid_sizes']]
        x = np.arange(len(grid_labels))
        width = 0.35
        
        cpu_times_ms = [t * 1000 for t in gpu_comparison['cpu_times']]
        gpu_times_ms = [t * 1000 if not np.isnan(t) else 0 for t in gpu_comparison['gpu_times']]
        
        ax.bar(x - width/2, cpu_times_ms, width, label='CPU', color='blue', alpha=0.7)
        ax.bar(x + width/2, gpu_times_ms, width, label='GPU', color='green', alpha=0.7)
        
        ax.set_xlabel('Grid Size')
        ax.set_ylabel('Time (ms)')
        ax.set_title('CPU vs GPU Performance')
        ax.set_xticks(x)
        ax.set_xticklabels(grid_labels)
        ax.legend()
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Scaling plot saved to {output_path}")


def run_all_scalability_tests(
    output_dir: str = "data/output/benchmarks"
) -> Dict:
    """
    Run all scalability tests and save results.
    
    Args:
        output_dir: Directory for output files
        
    Returns:
        Dictionary with all results
    """
    from solvers.shallow_water import ShallowWaterSolver
    
    os.makedirs(output_dir, exist_ok=True)
    
    all_results = {}
    
    print("\n" + "=" * 60)
    print("RUNNING SCALABILITY TESTS")
    print("=" * 60)
    
    # Strong scaling
    print("\n[1/3] Strong Scaling Test")
    strong = strong_scaling_test(ShallowWaterSolver)
    all_results['strong_scaling'] = strong.to_dict()
    
    # Weak scaling
    print("\n[2/3] Weak Scaling Test")
    weak = weak_scaling_test(ShallowWaterSolver)
    all_results['weak_scaling'] = weak.to_dict()
    
    # GPU comparison
    print("\n[3/3] GPU vs CPU Comparison")
    gpu_comp = gpu_vs_cpu_comparison()
    all_results['gpu_comparison'] = gpu_comp
    
    # Save results
    results_path = os.path.join(output_dir, "scalability_results.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    
    # Plot results
    try:
        plot_path = os.path.join(output_dir, "scaling_plots.png")
        plot_scaling_results(strong, weak, gpu_comp, plot_path)
    except Exception as e:
        print(f"Could not generate plots: {e}")
    
    return all_results
