#!/usr/bin/env python3
"""
Example: Adaptive time stepping demonstration.

This example shows how adaptive time stepping improves
efficiency while maintaining stability.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver
from src.solvers.adaptive_dt import AdaptiveTimeController, AdaptiveTimeStepConfig
from src.io.data_loader import create_gaussian_perturbation


def run_with_fixed_dt(solver, state, total_time, dt):
    """Run simulation with fixed time step."""
    current_time = 0.0
    step = 0
    
    while current_time < total_time:
        state = solver.step(state, dt)
        current_time += dt
        step += 1
    
    return state, step


def run_with_adaptive_dt(solver, state, total_time, initial_dt, grid):
    """Run simulation with adaptive time stepping."""
    controller = AdaptiveTimeController(
        AdaptiveTimeStepConfig(
            dt_min=0.01,
            dt_max=10.0,
            cfl_target=0.5,
            cfl_max=0.9
        )
    )
    
    current_time = 0.0
    dt = initial_dt
    step = 0
    dt_history = []
    
    while current_time < total_time:
        # Adjust dt
        dt, cfl, reject = controller.adjust_dt(dt, state, grid.dx, grid.dy)
        
        # Ensure we don't overshoot
        if current_time + dt > total_time:
            dt = total_time - current_time
        
        # Take step
        state = solver.step(state, dt)
        current_time += dt
        step += 1
        dt_history.append(dt)
    
    return state, step, dt_history, controller.get_statistics()


def main():
    """Run adaptive time stepping example."""
    print("=" * 60)
    print("ADAPTIVE TIME STEPPING DEMONSTRATION")
    print("=" * 60)
    
    # Setup
    grid = Grid2D(nx=128, ny=128, dx=1000.0, dy=1000.0)
    constants = PhysicalConstants()
    
    # Create initial state with strong perturbation
    state_template = AtmosphericState(grid)
    state_template.h[:] = 1000.0
    state_template.h += create_gaussian_perturbation(
        grid, amplitude=50.0, width=15.0
    )
    
    solver = ShallowWaterSolver(
        grid=grid,
        constants=constants,
        use_gpu=False
    )
    
    total_time = 300.0  # 5 minutes
    
    # Run with fixed dt (conservative)
    print("\n1. Running with FIXED time step (conservative)...")
    state_fixed = state_template.copy()
    import time
    
    start = time.perf_counter()
    final_fixed, steps_fixed = run_with_fixed_dt(
        solver, state_fixed, total_time, dt=0.1
    )
    time_fixed = time.perf_counter() - start
    
    print(f"   Steps: {steps_fixed}")
    print(f"   Time: {time_fixed:.2f} s")
    print(f"   Time per step: {time_fixed/steps_fixed*1000:.3f} ms")
    
    # Run with adaptive dt
    print("\n2. Running with ADAPTIVE time stepping...")
    state_adaptive = state_template.copy()
    
    start = time.perf_counter()
    final_adaptive, steps_adaptive, dt_history, stats = run_with_adaptive_dt(
        solver, state_adaptive, total_time, initial_dt=0.5, grid=grid
    )
    time_adaptive = time.perf_counter() - start
    
    print(f"   Steps: {steps_adaptive}")
    print(f"   Time: {time_adaptive:.2f} s")
    print(f"   Time per step: {time_adaptive/steps_adaptive*1000:.3f} ms")
    print(f"   dt range: [{stats['dt_min']:.4f}, {stats['dt_max']:.4f}]")
    print(f"   Mean CFL: {stats['cfl_mean']:.3f}")
    
    # Comparison
    print("\n" + "-" * 60)
    print("COMPARISON")
    print("-" * 60)
    
    speedup = time_fixed / time_adaptive
    step_reduction = (1 - steps_adaptive / steps_fixed) * 100
    
    print(f"   Fixed dt steps: {steps_fixed}")
    print(f"   Adaptive steps: {steps_adaptive}")
    print(f"   Step reduction: {step_reduction:.1f}%")
    print(f"   Speedup: {speedup:.2f}x")
    
    # Verify results are similar
    diff = np.max(np.abs(final_fixed.h - final_adaptive.h))
    print(f"   Max h difference: {diff:.6f} m")
    
    # Visualization
    print("\n3. Creating visualization...")
    
    try:
        import matplotlib.pyplot as plt
        
        output_dir = "examples/output/adaptive_dt"
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Time step history
        ax1 = axes[0, 0]
        ax1.plot(dt_history, 'b-', linewidth=0.5)
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Time Step (s)')
        ax1.set_title('Adaptive Time Step History')
        ax1.grid(True, alpha=0.3)
        
        # Time step histogram
        ax2 = axes[0, 1]
        ax2.hist(dt_history, bins=50, color='steelblue', edgecolor='black')
        ax2.set_xlabel('Time Step (s)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Time Step Distribution')
        ax2.grid(True, alpha=0.3)
        
        # Final height comparison
        ax3 = axes[1, 0]
        im = ax3.imshow(final_adaptive.h, cmap='Blues', aspect='equal')
        ax3.set_title('Final Height Field (Adaptive)')
        plt.colorbar(im, ax=ax3, label='Height (m)')
        
        # Difference
        ax4 = axes[1, 1]
        diff_field = final_fixed.h - final_adaptive.h
        im2 = ax4.imshow(diff_field, cmap='RdBu', aspect='equal',
                        vmin=-np.max(np.abs(diff_field)),
                        vmax=np.max(np.abs(diff_field)))
        ax4.set_title('Difference (Fixed - Adaptive)')
        plt.colorbar(im2, ax=ax4, label='Height diff (m)')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/adaptive_dt_analysis.png", dpi=150)
        print(f"   Saved: adaptive_dt_analysis.png")
        plt.close()
        
    except ImportError as e:
        print(f"   Could not create plots: {e}")
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
