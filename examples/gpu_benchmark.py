#!/usr/bin/env python3
"""
Example: GPU acceleration benchmark.

This example compares performance between CPU and GPU
implementations of the weather simulation.
"""

import sys
import os
import time
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver
from src.io.data_loader import create_gaussian_perturbation
from src.parallel.utils import is_gpu_available, print_system_info


def benchmark_solver(solver, state, n_steps: int, warmup: int = 10) -> dict:
    """
    Benchmark a solver.
    
    Args:
        solver: Solver instance
        state: Initial state
        n_steps: Number of steps to benchmark
        warmup: Number of warmup steps
        
    Returns:
        Benchmark results dictionary
    """
    # Warmup
    test_state = state.copy()
    for _ in range(warmup):
        test_state = solver.step(test_state)
    
    # Benchmark
    test_state = state.copy()
    start = time.perf_counter()
    
    for _ in range(n_steps):
        test_state = solver.step(test_state)
    
    elapsed = time.perf_counter() - start
    
    return {
        'n_steps': n_steps,
        'total_time': elapsed,
        'time_per_step_ms': elapsed / n_steps * 1000,
        'throughput_mpts': n_steps * state.grid.nx * state.grid.ny / elapsed / 1e6
    }


def run_benchmark(grid_sizes: list, n_steps: int = 100):
    """
    Run benchmark across different grid sizes.
    
    Args:
        grid_sizes: List of (nx, ny) tuples
        n_steps: Number of steps per benchmark
    """
    print("\n" + "=" * 70)
    print("GPU ACCELERATION BENCHMARK")
    print("=" * 70)
    
    # Print system info
    print_system_info()
    
    gpu_available = is_gpu_available()
    print(f"\nGPU Available: {gpu_available}")
    
    if gpu_available:
        try:
            import cupy as cp
            print(f"CuPy version: {cp.__version__}")
            
            # Get GPU info
            device = cp.cuda.Device(0)
            print(f"GPU: {device.attributes['DeviceName']}")
            print(f"Compute Capability: {device.compute_capability}")
        except Exception as e:
            print(f"Could not get GPU info: {e}")
    
    constants = PhysicalConstants()
    
    # Results storage
    results = {
        'grid_sizes': [],
        'cpu_times': [],
        'gpu_times': [],
        'speedups': []
    }
    
    print("\n" + "-" * 70)
    print(f"{'Grid Size':<15} {'CPU (ms/step)':<15} {'GPU (ms/step)':<15} {'Speedup':<10}")
    print("-" * 70)
    
    for nx, ny in grid_sizes:
        # Create grid and state
        grid = Grid2D(nx=nx, ny=ny, dx=1000.0, dy=1000.0)
        state = AtmosphericState(grid)
        state.h[:] = 1000.0
        state.h += create_gaussian_perturbation(
            grid, amplitude=10.0, width=nx//10
        )
        
        # CPU benchmark
        cpu_solver = ShallowWaterSolver(
            grid=grid,
            constants=constants,
            dt=0.1,
            use_gpu=False
        )
        cpu_results = benchmark_solver(cpu_solver, state, n_steps)
        
        # GPU benchmark
        if gpu_available:
            try:
                gpu_solver = ShallowWaterSolver(
                    grid=grid,
                    constants=constants,
                    dt=0.1,
                    use_gpu=True
                )
                gpu_results = benchmark_solver(gpu_solver, state, n_steps)
                gpu_time = gpu_results['time_per_step_ms']
                speedup = cpu_results['time_per_step_ms'] / gpu_time
            except Exception as e:
                print(f"GPU error for {nx}x{ny}: {e}")
                gpu_time = float('nan')
                speedup = float('nan')
        else:
            gpu_time = float('nan')
            speedup = float('nan')
        
        # Store results
        results['grid_sizes'].append(f"{nx}x{ny}")
        results['cpu_times'].append(cpu_results['time_per_step_ms'])
        results['gpu_times'].append(gpu_time)
        results['speedups'].append(speedup)
        
        # Print row
        gpu_str = f"{gpu_time:.3f}" if not np.isnan(gpu_time) else "N/A"
        speedup_str = f"{speedup:.2f}x" if not np.isnan(speedup) else "N/A"
        
        print(f"{nx}x{ny:<10} {cpu_results['time_per_step_ms']:<15.3f} "
              f"{gpu_str:<15} {speedup_str:<10}")
    
    print("-" * 70)
    
    # Summary
    if gpu_available and not np.isnan(results['speedups'][-1]):
        max_speedup = max(s for s in results['speedups'] if not np.isnan(s))
        print(f"\nMaximum GPU speedup: {max_speedup:.2f}x")
    
    return results


def main():
    """Run GPU benchmark example."""
    # Define grid sizes to test
    grid_sizes = [
        (64, 64),
        (128, 128),
        (256, 256),
        (512, 512),
    ]
    
    # Check if we can test larger sizes
    try:
        import psutil
        available_memory = psutil.virtual_memory().available
        if available_memory > 8e9:  # > 8 GB
            grid_sizes.append((1024, 1024))
    except ImportError:
        pass
    
    results = run_benchmark(grid_sizes, n_steps=100)
    
    # Create performance plot
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Execution time comparison
        ax1 = axes[0]
        x = np.arange(len(results['grid_sizes']))
        width = 0.35
        
        ax1.bar(x - width/2, results['cpu_times'], width, label='CPU', color='blue')
        
        gpu_times_plot = [t if not np.isnan(t) else 0 for t in results['gpu_times']]
        ax1.bar(x + width/2, gpu_times_plot, width, label='GPU', color='green')
        
        ax1.set_xlabel('Grid Size')
        ax1.set_ylabel('Time per Step (ms)')
        ax1.set_title('Execution Time Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(results['grid_sizes'])
        ax1.legend()
        ax1.set_yscale('log')
        ax1.grid(True, alpha=0.3)
        
        # Speedup
        ax2 = axes[1]
        speedups_plot = [s if not np.isnan(s) else 0 for s in results['speedups']]
        
        ax2.bar(x, speedups_plot, color='orange')
        ax2.axhline(y=1.0, color='red', linestyle='--', label='Break-even')
        ax2.set_xlabel('Grid Size')
        ax2.set_ylabel('Speedup (GPU/CPU)')
        ax2.set_title('GPU Speedup')
        ax2.set_xticks(x)
        ax2.set_xticklabels(results['grid_sizes'])
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('examples/output/gpu_benchmark.png', dpi=150)
        print("\nBenchmark plot saved: examples/output/gpu_benchmark.png")
        
    except ImportError:
        print("\nMatplotlib not available for plotting")
    
    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    # Create output directory
    os.makedirs("examples/output", exist_ok=True)
    main()
