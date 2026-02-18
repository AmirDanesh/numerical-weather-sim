#!/usr/bin/env python3
"""
Example: Heat transport simulation.

This example demonstrates the heat transport solver
with diffusion and advection.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.heat_transport import HeatTransportSolver, create_gaussian_heat_source


def main():
    """Run heat transport example."""
    print("=" * 60)
    print("HEAT TRANSPORT SIMULATION")
    print("=" * 60)
    
    # Create grid
    print("\n1. Setting up grid...")
    grid = Grid2D(
        nx=128,
        ny=128,
        dx=100.0,  # 100 m spacing
        dy=100.0
    )
    print(f"   Grid: {grid.nx} x {grid.ny}")
    print(f"   Domain: {grid.Lx/1000:.1f} km x {grid.Ly/1000:.1f} km")
    
    # Create initial state (temperature field in h)
    print("\n2. Setting up initial conditions...")
    state = AtmosphericState(grid)
    
    # Background temperature: 300 K
    state.h[:] = 300.0
    
    # Add initial temperature perturbation
    X, Y = grid.meshgrid()
    cx, cy = grid.Lx / 2, grid.Ly / 2
    initial_perturbation = 20.0 * np.exp(-((X - cx)**2 + (Y - cy)**2) / (5000**2))
    state.h += initial_perturbation
    
    # Set up advection velocity (circular motion)
    r = np.sqrt((X - cx)**2 + (Y - cy)**2) + 1e-10
    state.u = -0.1 * (Y - cy) / r  # Circular velocity field
    state.v = 0.1 * (X - cx) / r
    
    print(f"   Background temperature: 300 K")
    print(f"   Initial perturbation: +20 K Gaussian at center")
    
    # Create solver
    print("\n3. Setting up solver...")
    constants = PhysicalConstants()
    solver = HeatTransportSolver(
        grid=grid,
        constants=constants,
        thermal_diffusivity=10.0,  # m²/s
        use_gpu=False
    )
    
    # Add heat source
    source = create_gaussian_heat_source(
        center_x=grid.Lx * 0.3,
        center_y=grid.Ly * 0.3,
        amplitude=0.1,  # K/s
        width=2000.0
    )
    solver.set_heat_source(source)
    
    print(f"   Thermal diffusivity: 10 m²/s")
    print(f"   Heat source: Gaussian at (30%, 30%)")
    
    # Run simulation
    print("\n4. Running simulation...")
    
    total_time = 600.0  # 10 minutes
    dt = 0.5
    output_interval = 60.0
    
    current_time = 0.0
    step = 0
    snapshots = [(current_time, state.copy())]
    
    while current_time < total_time:
        state = solver.step(state, dt)
        current_time += dt
        step += 1
        
        if current_time % output_interval < dt:
            snapshots.append((current_time, state.copy()))
            stats = solver.compute_statistics(state)
            print(f"   t = {current_time:5.1f} s | "
                  f"T: [{stats['T_min']:.1f}, {stats['T_max']:.1f}] K | "
                  f"mean: {stats['T_mean']:.2f} K")
    
    print(f"\n   Completed {step} time steps")
    
    # Create visualization
    print("\n5. Creating visualizations...")
    
    try:
        import matplotlib.pyplot as plt
        
        output_dir = "examples/output/heat_transport"
        os.makedirs(output_dir, exist_ok=True)
        
        # Initial vs final
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        im1 = axes[0].imshow(
            snapshots[0][1].h, cmap='hot',
            extent=[0, grid.Lx/1000, 0, grid.Ly/1000],
            vmin=298, vmax=325
        )
        axes[0].set_title('Initial Temperature')
        axes[0].set_xlabel('x (km)')
        axes[0].set_ylabel('y (km)')
        plt.colorbar(im1, ax=axes[0], label='T (K)')
        
        im2 = axes[1].imshow(
            snapshots[-1][1].h, cmap='hot',
            extent=[0, grid.Lx/1000, 0, grid.Ly/1000],
            vmin=298, vmax=325
        )
        axes[1].set_title(f'Final Temperature (t={total_time}s)')
        axes[1].set_xlabel('x (km)')
        axes[1].set_ylabel('y (km)')
        plt.colorbar(im2, ax=axes[1], label='T (K)')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/heat_transport_results.png", dpi=150)
        print(f"   Saved: heat_transport_results.png")
        plt.close()
        
    except ImportError as e:
        print(f"   Could not create plots: {e}")
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
