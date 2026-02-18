#!/usr/bin/env python3
"""
Example: Strong scaling analysis.

This example demonstrates strong scaling (fixed problem size,
increasing processors) performance analysis.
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
from src.benchmarks.scalability import strong_scaling_test, weak_scaling_test
from src.parallel.utils import get_optimal_threads


def create_test_case(nx: int, ny: int):
    """Create a test case with given grid size."""
    grid = Grid2D(nx=nx, ny=ny, dx=1000.0, dy=1000.0)
    constants = PhysicalConstants()
    
    state = AtmosphericState(grid)
    state.h[:] = 1000.0
    state.h += create_gaussian_perturbation(
        grid, amplitude=10.0, width=nx//10
    )
    
    solver = ShallowWaterSolver(
        grid=grid,
        constants=constants,
        dt=0.1,
        use_gpu=False
    )
    
    return solver, state


def main():
    """Run scaling analysis example."""
    print("=" * 60)
    print("SCALABILITY ANALYSIS")
    print("=" * 60)
    
    # Get system info
    max_threads = get_optimal_threads()
    print(f"\nSystem has {max_threads} available threads")
    
    # Thread counts to test
    thread_counts = [1, 2, 4]
    if max_threads >= 8:
        thread_counts.append(8)
    if max_threads >= 16:
        thread_counts.append(16)
    
    print(f"Testing with thread counts: {thread_counts}")
    
    # Strong Scaling Test
    print("\n" + "-" * 60)
    print("STRONG SCALING TEST")
    print("Fixed problem size: 512x512 grid")
    print("-" * 60)
    
    solver, state = create_test_case(512, 512)
    
    strong_results = strong_scaling_test(
        solver, state,
        thread_counts=thread_counts,
        n_steps=50
    )
    
    print(f"\n{'Threads':<10} {'Time (s)':<12} {'Speedup':<10} {'Efficiency':<12}")
    print("-" * 44)
    
    for i, n_threads in enumerate(thread_counts):
        time_s = strong_results['times'][i]
        speedup = strong_results['speedups'][i]
        efficiency = strong_results['efficiencies'][i]
        print(f"{n_threads:<10} {time_s:<12.3f} {speedup:<10.2f} {efficiency:<12.1%}")
    
    # Weak Scaling Test
    print("\n" + "-" * 60)
    print("WEAK SCALING TEST")
    print("Constant work per thread: 64x64 points per thread")
    print("-" * 60)
    
    weak_results = weak_scaling_test(
        solver.__class__,
        PhysicalConstants(),
        base_size=64,
        thread_counts=thread_counts,
        n_steps=50
    )
    
    print(f"\n{'Threads':<10} {'Grid Size':<15} {'Time (s)':<12} {'Efficiency':<12}")
    print("-" * 49)
    
    for i, n_threads in enumerate(thread_counts):
        grid_size = weak_results['grid_sizes'][i]
        time_s = weak_results['times'][i]
        efficiency = weak_results['efficiencies'][i]
        print(f"{n_threads:<10} {grid_size:<15} {time_s:<12.3f} {efficiency:<12.1%}")
    
    # Create scaling plots
    print("\nCreating scaling plots...")
    
    try:
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Strong scaling - speedup
        ax1 = axes[0]
        ax1.plot(thread_counts, strong_results['speedups'], 'o-', 
                label='Actual', linewidth=2, markersize=8)
        ax1.plot(thread_counts, thread_counts, '--', 
                label='Ideal', color='gray')
        ax1.set_xlabel('Number of Threads')
        ax1.set_ylabel('Speedup')
        ax1.set_title('Strong Scaling: Speedup')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, max(thread_counts) + 1])
        
        # Strong scaling - efficiency
        ax2 = axes[1]
        ax2.bar(thread_counts, [e * 100 for e in strong_results['efficiencies']],
               color='steelblue')
        ax2.axhline(y=100, color='gray', linestyle='--', label='Ideal')
        ax2.set_xlabel('Number of Threads')
        ax2.set_ylabel('Efficiency (%)')
        ax2.set_title('Strong Scaling: Parallel Efficiency')
        ax2.set_ylim([0, 120])
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Weak scaling - efficiency
        ax3 = axes[2]
        ax3.bar(thread_counts, [e * 100 for e in weak_results['efficiencies']],
               color='coral')
        ax3.axhline(y=100, color='gray', linestyle='--', label='Ideal')
        ax3.set_xlabel('Number of Threads')
        ax3.set_ylabel('Efficiency (%)')
        ax3.set_title('Weak Scaling: Parallel Efficiency')
        ax3.set_ylim([0, 120])
        ax3.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        output_dir = "examples/output"
        os.makedirs(output_dir, exist_ok=True)
        plt.savefig(f"{output_dir}/scaling_analysis.png", dpi=150)
        print(f"Saved: {output_dir}/scaling_analysis.png")
        
    except ImportError:
        print("Matplotlib not available for plotting")
    
    # Summary
    print("\n" + "=" * 60)
    print("SCALING ANALYSIS SUMMARY")
    print("=" * 60)
    
    max_speedup = max(strong_results['speedups'])
    max_threads_tested = max(thread_counts)
    max_efficiency = max(strong_results['efficiencies'])
    
    print(f"\nStrong Scaling:")
    print(f"  Maximum speedup: {max_speedup:.2f}x with {max_threads_tested} threads")
    print(f"  Peak efficiency: {max_efficiency:.1%}")
    
    if len(thread_counts) > 1:
        parallel_fraction = (max_speedup - 1) / (max_threads_tested - 1) * max_threads_tested / max_speedup
        print(f"  Estimated parallel fraction: {parallel_fraction:.1%}")
    
    print(f"\nWeak Scaling:")
    avg_weak_efficiency = np.mean(weak_results['efficiencies'])
    print(f"  Average efficiency: {avg_weak_efficiency:.1%}")
    
    print("\n" + "=" * 60)


if __name__ == '__main__':
    main()
