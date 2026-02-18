#!/usr/bin/env python3
"""
Example: Basic simulation with shallow water equations.

This example demonstrates running a simple weather simulation
using the shallow water solver.
"""

import sys
import os
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver
from src.io.data_loader import create_gaussian_perturbation
from src.visualization.plotter import WeatherPlotter


def main():
    """Run basic simulation example."""
    print("=" * 60)
    print("BASIC SIMULATION EXAMPLE")
    print("Shallow Water Equations")
    print("=" * 60)
    
    # Create grid
    print("\n1. Setting up grid...")
    grid = Grid2D(
        nx=128,
        ny=128,
        dx=1000.0,  # 1 km spacing
        dy=1000.0
    )
    print(f"   Grid: {grid.nx} x {grid.ny} points")
    print(f"   Domain: {grid.Lx/1000:.0f} km x {grid.Ly/1000:.0f} km")
    
    # Create initial state
    print("\n2. Setting up initial conditions...")
    state = AtmosphericState(grid)
    state.h[:] = 1000.0  # Background height: 1000 m
    
    # Add Gaussian perturbation
    perturbation = create_gaussian_perturbation(
        grid,
        amplitude=10.0,  # 10 m perturbation
        width=15.0,      # Width in grid points
        center_x=grid.nx // 2,
        center_y=grid.ny // 2
    )
    state.h += perturbation
    
    print(f"   Background height: 1000 m")
    print(f"   Perturbation: 10 m Gaussian at center")
    
    # Create solver
    print("\n3. Setting up solver...")
    constants = PhysicalConstants()
    solver = ShallowWaterSolver(
        grid=grid,
        constants=constants,
        dt=0.5,  # 0.5 second time step
        use_gpu=False
    )
    print(f"   Time step: {solver.dt} s")
    print(f"   GPU enabled: {solver.use_gpu}")
    
    # Run simulation
    print("\n4. Running simulation...")
    total_time = 600.0  # 10 minutes
    output_interval = 60.0
    
    current_time = 0.0
    step = 0
    snapshots = [(current_time, state.copy())]
    
    while current_time < total_time:
        state = solver.step(state)
        current_time += solver.dt
        step += 1
        
        if current_time % output_interval < solver.dt:
            snapshots.append((current_time, state.copy()))
            print(f"   t = {current_time:6.1f} s | "
                  f"h range: [{state.h.min():.2f}, {state.h.max():.2f}] m")
    
    print(f"\n   Completed {step} time steps")
    
    # Create visualizations
    print("\n5. Creating visualizations...")
    
    try:
        plotter = WeatherPlotter(figsize=(10, 8))
        
        # Plot initial state
        fig1 = plotter.plot_height_field(snapshots[0][1], title="Initial State")
        fig1.savefig("examples/output/initial_state.png", dpi=150)
        print("   Saved: initial_state.png")
        
        # Plot final state
        fig2 = plotter.plot_height_field(snapshots[-1][1], title="Final State")
        fig2.savefig("examples/output/final_state.png", dpi=150)
        print("   Saved: final_state.png")
        
        # Plot velocity field
        fig3 = plotter.plot_velocity_field(snapshots[-1][1], title="Velocity Field")
        fig3.savefig("examples/output/velocity_field.png", dpi=150)
        print("   Saved: velocity_field.png")
        
    except Exception as e:
        print(f"   Could not create plots: {e}")
    
    print("\n" + "=" * 60)
    print("EXAMPLE COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    # Create output directory
    os.makedirs("examples/output", exist_ok=True)
    main()
