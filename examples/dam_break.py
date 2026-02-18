#!/usr/bin/env python3
"""
Example: Dam break simulation.

This example simulates a classic dam break scenario
to demonstrate wave propagation and shock formation.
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
from src.io.data_loader import create_dam_break_ic
from src.io.data_writer import DataWriter, save_diagnostics


def main():
    """Run dam break simulation."""
    print("=" * 60)
    print("DAM BREAK SIMULATION")
    print("=" * 60)
    
    # Setup
    print("\n1. Setting up simulation...")
    
    # Create grid
    grid = Grid2D(
        nx=200,
        ny=50,
        dx=50.0,  # 50 m spacing
        dy=50.0
    )
    print(f"   Grid: {grid.nx} x {grid.ny}")
    print(f"   Domain: {grid.Lx/1000:.1f} km x {grid.Ly/1000:.1f} km")
    
    # Create dam break initial condition
    state = create_dam_break_ic(
        grid,
        h_left=10.0,     # 10 m water depth on left
        h_right=1.0,     # 1 m water depth on right
        dam_position=0.3 # Dam at 30% from left
    )
    
    print(f"   Initial condition: Dam break")
    print(f"   Left depth: 10 m, Right depth: 1 m")
    print(f"   Dam position: 30% from left edge")
    
    # Create solver
    constants = PhysicalConstants()
    solver = ShallowWaterSolver(
        grid=grid,
        constants=constants,
        dt=0.1,  # Small time step for stability
        use_gpu=False
    )
    
    cfl = solver.compute_cfl(state)
    print(f"   Initial CFL: {cfl:.3f}")
    
    # Output setup
    output_dir = "examples/output/dam_break"
    os.makedirs(output_dir, exist_ok=True)
    writer = DataWriter(output_dir, format='numpy')
    
    # Run simulation
    print("\n2. Running simulation...")
    
    total_time = 30.0  # 30 seconds
    output_interval = 1.0
    
    current_time = 0.0
    step = 0
    snapshots = []
    diagnostics = []
    
    # Save initial state
    snapshots.append((current_time, state.copy()))
    
    while current_time < total_time:
        state = solver.step(state)
        current_time += solver.dt
        step += 1
        
        # Collect diagnostics
        if step % 10 == 0:
            diag = {
                'time': current_time,
                'h_min': float(np.min(state.h)),
                'h_max': float(np.max(state.h)),
                'u_max': float(np.max(np.abs(state.u))),
                'mass': float(np.sum(state.h)),
                'kinetic_energy': float(0.5 * np.sum(state.h * (state.u**2 + state.v**2))),
                'potential_energy': float(0.5 * constants.g * np.sum(state.h**2))
            }
            diagnostics.append(diag)
        
        # Save snapshots
        if current_time % output_interval < solver.dt:
            snapshots.append((current_time, state.copy()))
            print(f"   t = {current_time:5.1f} s | "
                  f"h: [{state.h.min():.2f}, {state.h.max():.2f}] m | "
                  f"u_max: {np.max(np.abs(state.u)):.2f} m/s")
    
    print(f"\n   Completed {step} time steps")
    
    # Save results
    print("\n3. Saving results...")
    
    # Save final state
    writer.save_state(state, filename="final_state")
    print(f"   Saved final state")
    
    # Save diagnostics
    save_diagnostics(diagnostics, output_dir, filename="diagnostics")
    print(f"   Saved diagnostics")
    
    # Create visualizations
    print("\n4. Creating visualizations...")
    
    try:
        import matplotlib.pyplot as plt
        
        # Extract center-line profiles
        center_y = grid.ny // 2
        times_to_plot = [0, 5, 10, 15, 20, 25, 30]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Height profiles at different times
        ax1 = axes[0, 0]
        x_km = grid.x / 1000
        
        for t, s in snapshots:
            if int(t) in times_to_plot:
                ax1.plot(x_km, s.h[center_y, :], label=f't = {t:.0f} s')
        
        ax1.set_xlabel('x (km)')
        ax1.set_ylabel('Height (m)')
        ax1.set_title('Water Surface Profile')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Velocity profiles at different times
        ax2 = axes[0, 1]
        
        for t, s in snapshots:
            if int(t) in times_to_plot:
                ax2.plot(x_km, s.u[center_y, :], label=f't = {t:.0f} s')
        
        ax2.set_xlabel('x (km)')
        ax2.set_ylabel('Velocity (m/s)')
        ax2.set_title('Velocity Profile')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Energy conservation
        ax3 = axes[1, 0]
        times = [d['time'] for d in diagnostics]
        ke = [d['kinetic_energy'] for d in diagnostics]
        pe = [d['potential_energy'] for d in diagnostics]
        total_e = [k + p for k, p in zip(ke, pe)]
        
        ax3.plot(times, ke, label='Kinetic Energy', color='blue')
        ax3.plot(times, pe, label='Potential Energy', color='green')
        ax3.plot(times, total_e, label='Total Energy', color='red', linestyle='--')
        ax3.set_xlabel('Time (s)')
        ax3.set_ylabel('Energy (J/m)')
        ax3.set_title('Energy Evolution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Mass conservation
        ax4 = axes[1, 1]
        mass = [d['mass'] for d in diagnostics]
        mass_deviation = [(m - mass[0]) / mass[0] * 100 for m in mass]
        
        ax4.plot(times, mass_deviation, color='purple')
        ax4.set_xlabel('Time (s)')
        ax4.set_ylabel('Mass Deviation (%)')
        ax4.set_title('Mass Conservation')
        ax4.grid(True, alpha=0.3)
        ax4.axhline(y=0, color='red', linestyle='--')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/dam_break_analysis.png", dpi=150)
        print(f"   Saved: dam_break_analysis.png")
        
        # Create 2D contour plots
        fig2, axes2 = plt.subplots(2, 3, figsize=(15, 8))
        
        plot_times = [0, 10, 20, 30]
        plot_indices = [0, 10, 20, 30]
        
        for idx, (t_idx, ax) in enumerate(zip([0, 5, 10, 15, 20, -1], axes2.flat)):
            if t_idx < len(snapshots):
                t, s = snapshots[t_idx]
                
                im = ax.imshow(
                    s.h, extent=[0, grid.Lx/1000, 0, grid.Ly/1000],
                    cmap='Blues', vmin=0, vmax=12, aspect='auto'
                )
                ax.set_title(f't = {t:.1f} s')
                ax.set_xlabel('x (km)')
                ax.set_ylabel('y (km)')
                plt.colorbar(im, ax=ax, label='Height (m)')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/dam_break_evolution.png", dpi=150)
        print(f"   Saved: dam_break_evolution.png")
        
    except ImportError as e:
        print(f"   Could not create plots: {e}")
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print(f"Results saved to: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    main()
