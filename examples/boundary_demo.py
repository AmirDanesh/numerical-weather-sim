#!/usr/bin/env python3
"""
Example: Complete boundary conditions demonstration.

This example demonstrates different boundary condition types
and their effects on wave propagation.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver
from src.solvers.boundary_conditions import (
    BoundaryConditionType, BoundaryConditionManager, BoundaryConditionConfig
)
from src.io.data_loader import create_gaussian_perturbation


def run_simulation(grid, solver, state, bc_manager, total_time, dt, 
                   save_frames=False):
    """Run simulation with specific boundary conditions."""
    current_time = 0.0
    frames = []
    
    while current_time < total_time:
        # Apply boundary conditions
        bc_manager.apply_all(state.h, state.u, state.v)
        
        # Take step
        state = solver.step(state, dt)
        current_time += dt
        
        if save_frames and len(frames) < 50:
            if int(current_time / dt) % 10 == 0:
                frames.append(state.h.copy())
    
    return state, frames


def main():
    """Run boundary conditions demonstration."""
    print("=" * 60)
    print("BOUNDARY CONDITIONS DEMONSTRATION")
    print("=" * 60)
    
    # Setup
    nx, ny = 100, 100
    grid = Grid2D(nx=nx, ny=ny, dx=1000.0, dy=1000.0)
    constants = PhysicalConstants()
    
    solver = ShallowWaterSolver(
        grid=grid,
        constants=constants,
        use_gpu=False
    )
    
    dt = 0.5
    total_time = 500.0
    
    # Create perturbation near boundary to see BC effects
    def create_edge_perturbation(grid):
        """Create perturbation near east boundary."""
        h = np.zeros((grid.ny, grid.nx))
        center_x = grid.nx - 20
        center_y = grid.ny // 2
        
        for j in range(grid.ny):
            for i in range(grid.nx):
                r = np.sqrt((i - center_x)**2 + (j - center_y)**2)
                if r < 15:
                    h[j, i] = 30.0 * np.exp(-(r/8)**2)
        return h
    
    # Test different boundary conditions
    bc_types = {
        'Periodic': BoundaryConditionType.PERIODIC,
        'Dirichlet (zero)': BoundaryConditionType.DIRICHLET,
        'Neumann (zero gradient)': BoundaryConditionType.NEUMANN,
        'Radiation (open)': BoundaryConditionType.RADIATION
    }
    
    results = {}
    
    for name, bc_type in bc_types.items():
        print(f"\n{name}:")
        
        # Create fresh state
        state = AtmosphericState(grid)
        state.h[:] = 1000.0
        state.h += create_edge_perturbation(grid)
        
        # Create BC manager
        config = BoundaryConditionConfig(
            bc_type_x=bc_type,
            bc_type_y=bc_type
        )
        bc_manager = BoundaryConditionManager(config)
        
        # Run simulation
        import time
        start = time.perf_counter()
        final_state, frames = run_simulation(
            grid, solver, state, bc_manager, total_time, dt
        )
        elapsed = time.perf_counter() - start
        
        results[name] = {
            'state': final_state,
            'h_max': np.max(final_state.h),
            'h_min': np.min(final_state.h),
            'h_mean': np.mean(final_state.h),
            'time': elapsed
        }
        
        print(f"   h range: [{results[name]['h_min']:.2f}, {results[name]['h_max']:.2f}] m")
        print(f"   h mean: {results[name]['h_mean']:.2f} m")
        print(f"   Time: {elapsed:.2f} s")
    
    # Summary comparison
    print("\n" + "-" * 60)
    print("BOUNDARY CONDITION EFFECTS SUMMARY")
    print("-" * 60)
    print(f"{'BC Type':<25} {'h_min':>10} {'h_max':>10} {'h_mean':>10}")
    print("-" * 60)
    for name, data in results.items():
        print(f"{name:<25} {data['h_min']:>10.2f} {data['h_max']:>10.2f} {data['h_mean']:>10.2f}")
    
    # Visualization
    print("\nCreating visualization...")
    
    try:
        import matplotlib.pyplot as plt
        
        output_dir = "examples/output/boundary_conditions"
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.ravel()
        
        for idx, (name, data) in enumerate(results.items()):
            ax = axes[idx]
            h_field = data['state'].h - 1000.0  # Show deviation from mean
            
            vmax = max(abs(np.min(h_field)), abs(np.max(h_field)))
            vmax = max(vmax, 1.0)  # Ensure some range
            
            im = ax.imshow(h_field, cmap='RdBu_r', aspect='equal',
                          vmin=-vmax, vmax=vmax)
            ax.set_title(f'{name}\nh: [{data["h_min"]:.1f}, {data["h_max"]:.1f}] m')
            plt.colorbar(im, ax=ax, label='Height deviation (m)')
            ax.set_xlabel('x')
            ax.set_ylabel('y')
        
        plt.suptitle('Effect of Boundary Conditions on Wave Propagation', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/boundary_comparison.png", dpi=150)
        print(f"Saved: boundary_comparison.png")
        plt.close()
        
    except ImportError as e:
        print(f"Could not create plots: {e}")
    
    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
