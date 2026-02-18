#!/usr/bin/env python3
"""
Main simulation script for High-Performance Weather Simulation.

This script provides a command-line interface for running
weather simulations with various configurations.
"""

import argparse
import os
import sys
import time
import yaml
import numpy as np
from datetime import datetime

# Add source directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver
from src.solvers.advection_diffusion import AdvectionDiffusionSolver
from src.io.data_loader import DataLoader, create_gaussian_perturbation
from src.io.data_writer import DataWriter, save_diagnostics
from src.parallel.utils import get_optimal_threads, print_system_info


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_simulation(config: dict) -> tuple:
    """
    Set up simulation components from configuration.
    
    Returns:
        Tuple of (grid, state, solver, integrator)
    """
    # Grid setup
    grid_config = config.get('grid', {})
    grid = Grid2D(
        nx=grid_config.get('nx', 256),
        ny=grid_config.get('ny', 256),
        dx=grid_config.get('dx', 1000.0),
        dy=grid_config.get('dy', 1000.0)
    )
    
    # Physical constants
    constants = PhysicalConstants()
    
    # Initial state
    init_config = config.get('initial_conditions', {})
    state = AtmosphericState(grid)
    
    # Set background values
    state.h[:] = init_config.get('h_mean', 1000.0)
    state.u[:] = init_config.get('u_mean', 0.0)
    state.v[:] = init_config.get('v_mean', 0.0)
    
    # Add perturbation if specified
    if init_config.get('add_perturbation', True):
        perturbation = create_gaussian_perturbation(
            grid,
            amplitude=init_config.get('perturbation_amplitude', 10.0),
            width=init_config.get('perturbation_width', 20.0),
            center_x=grid.nx // 2,
            center_y=grid.ny // 2
        )
        state.h += perturbation
    
    # Solver setup
    solver_config = config.get('solver', {})
    solver_type = solver_config.get('type', 'shallow_water')
    use_gpu = solver_config.get('use_gpu', False)
    
    if solver_type == 'shallow_water':
        solver = ShallowWaterSolver(
            grid=grid,
            constants=constants,
            dt=solver_config.get('dt', 1.0),
            use_gpu=use_gpu
        )
    elif solver_type == 'advection_diffusion':
        solver = AdvectionDiffusionSolver(
            grid=grid,
            constants=constants,
            dt=solver_config.get('dt', 1.0),
            diffusivity=solver_config.get('diffusivity', 100.0),
            use_gpu=use_gpu
        )
    else:
        raise ValueError(f"Unknown solver type: {solver_type}")
    
    return grid, state, solver


def run_simulation(
    state: AtmosphericState,
    solver,
    config: dict,
    output_dir: str = "data/output",
    verbose: bool = True
) -> dict:
    """
    Run the simulation.
    
    Args:
        state: Initial atmospheric state
        solver: Configured solver
        config: Simulation configuration
        output_dir: Output directory
        verbose: Print progress
        
    Returns:
        Dictionary with simulation results and diagnostics
    """
    # Simulation parameters
    sim_config = config.get('simulation', {})
    solver_config = config.get('solver', {})
    total_time = sim_config.get('total_time', 3600.0)
    dt = solver_config.get('dt', 1.0)
    output_interval = sim_config.get('output_interval', 60.0)
    checkpoint_interval = sim_config.get('checkpoint_interval', 600.0)
    
    # Output setup
    output_config = config.get('output', {})
    output_format = output_config.get('format', 'netcdf')
    writer = DataWriter(output_dir, format=output_format)
    
    # Diagnostics
    diagnostics = []
    saved_states = []
    
    # Timing
    start_time = time.time()
    n_steps = int(total_time / dt)
    
    if verbose:
        print("\n" + "=" * 60)
        print("WEATHER SIMULATION")
        print("=" * 60)
        print(f"Grid: {state.grid.nx} x {state.grid.ny}")
        print(f"Time step: {dt} s")
        print(f"Total time: {total_time} s ({n_steps} steps)")
        print(f"Output interval: {output_interval} s")
        print(f"GPU enabled: {solver.use_gpu}")
        print("=" * 60 + "\n")
    
    # Main simulation loop
    current_time = 0.0
    next_output = output_interval
    next_checkpoint = checkpoint_interval
    step = 0
    
    while current_time < total_time:
        # Time step
        state = solver.step(state, dt)
        current_time += dt
        step += 1
        
        # Compute diagnostics
        diag = {
            'step': step,
            'time': current_time,
            'h_min': float(np.min(state.h)),
            'h_max': float(np.max(state.h)),
            'h_mean': float(np.mean(state.h)),
            'u_max': float(np.max(np.abs(state.u))),
            'v_max': float(np.max(np.abs(state.v))),
            'kinetic_energy': float(0.5 * np.sum(state.h * (state.u**2 + state.v**2))),
            'potential_energy': float(0.5 * solver.constants.gravity * np.sum(state.h**2))
        }
        diagnostics.append(diag)
        
        # Output state
        if current_time >= next_output:
            saved_states.append((current_time, state.copy()))
            
            if verbose:
                elapsed = time.time() - start_time
                progress = current_time / total_time * 100
                print(f"[{progress:5.1f}%] t={current_time:8.1f}s | "
                      f"h: [{diag['h_min']:.2f}, {diag['h_max']:.2f}] | "
                      f"u_max: {diag['u_max']:.3f} | "
                      f"elapsed: {elapsed:.1f}s")
            
            next_output += output_interval
        
        # Save checkpoint
        if current_time >= next_checkpoint:
            solver_info = {
                'type': solver.__class__.__name__,
                'dt': dt,
                'use_gpu': solver.use_gpu
            }
            writer.save_checkpoint(state, solver_info, step)
            next_checkpoint += checkpoint_interval
    
    # Final timing
    end_time = time.time()
    total_elapsed = end_time - start_time
    
    # Performance metrics
    performance = {
        'total_steps': n_steps,
        'total_time': total_elapsed,
        'time_per_step': total_elapsed / n_steps,
        'grid_points': state.grid.nx * state.grid.ny,
        'throughput': n_steps * state.grid.nx * state.grid.ny / total_elapsed
    }
    
    if verbose:
        print("\n" + "=" * 60)
        print("SIMULATION COMPLETE")
        print("=" * 60)
        print(f"Total time: {total_elapsed:.2f} s")
        print(f"Time per step: {performance['time_per_step']*1000:.3f} ms")
        print(f"Throughput: {performance['throughput']/1e6:.2f} M points/s")
        print("=" * 60)
    
    return {
        'final_state': state,
        'diagnostics': diagnostics,
        'saved_states': saved_states,
        'performance': performance
    }


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="High-Performance Weather Simulation"
    )
    parser.add_argument(
        '-c', '--config',
        default='config/default.yaml',
        help='Configuration file path'
    )
    parser.add_argument(
        '-o', '--output',
        default='data/output',
        help='Output directory'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        default=True,
        help='Verbose output'
    )
    parser.add_argument(
        '--gpu',
        action='store_true',
        help='Enable GPU acceleration'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help='Run in benchmark mode'
    )
    parser.add_argument(
        '--system-info',
        action='store_true',
        help='Print system information and exit'
    )
    
    args = parser.parse_args()
    
    # System info mode
    if args.system_info:
        print_system_info()
        return 0
    
    # Load configuration
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        print(f"Warning: Config file not found: {args.config}")
        print("Using default configuration")
        config = {}
    
    # Override GPU setting
    if args.gpu:
        if 'solver' not in config:
            config['solver'] = {}
        config['solver']['use_gpu'] = True
    
    # Setup
    print("Setting up simulation...")
    grid, state, solver = setup_simulation(config)
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Run simulation
    results = run_simulation(
        state, solver, config,
        output_dir=args.output,
        verbose=args.verbose
    )
    
    # Save final state
    writer = DataWriter(args.output)
    final_path = writer.save_state(results['final_state'], filename='final_state')
    print(f"\nFinal state saved to: {final_path}")
    
    # Save diagnostics
    diag_paths = save_diagnostics(
        results['diagnostics'],
        output_dir=args.output
    )
    print(f"Diagnostics saved to: {diag_paths[0]}")
    
    # Save time series if states were saved
    if results['saved_states']:
        ts_path = writer.save_timeseries(
            results['saved_states'],
            filename='timeseries'
        )
        print(f"Time series saved to: {ts_path}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    try:
        from src.visualization.plotter import WeatherPlotter
        import matplotlib.pyplot as plt
        
        plotter = WeatherPlotter(figsize=(12, 10))
        
        # Plot final state - height field
        fig1 = plotter.plot_height_field(
            results['final_state'], 
            title="Final Height Field (t=3600s)"
        )
        fig1.savefig(os.path.join(args.output, 'final_height.png'), dpi=150)
        print(f"  Saved: final_height.png")
        
        # Plot velocity field
        fig2 = plotter.plot_velocity_field(
            results['final_state'],
            title="Final Velocity Field"
        )
        fig2.savefig(os.path.join(args.output, 'final_velocity.png'), dpi=150)
        print(f"  Saved: final_velocity.png")
        
        # Plot initial vs final comparison
        if results['saved_states']:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 12))
            
            # Initial state
            initial_state = results['saved_states'][0][1]
            im1 = axes[0, 0].imshow(initial_state.h, cmap='Blues', aspect='equal')
            axes[0, 0].set_title('Initial Height (t=0s)')
            plt.colorbar(im1, ax=axes[0, 0], label='Height (m)')
            
            # Final state
            final_state = results['final_state']
            im2 = axes[0, 1].imshow(final_state.h, cmap='Blues', aspect='equal')
            axes[0, 1].set_title('Final Height (t=3600s)')
            plt.colorbar(im2, ax=axes[0, 1], label='Height (m)')
            
            # Velocity magnitude initial
            speed_init = np.sqrt(initial_state.u**2 + initial_state.v**2)
            im3 = axes[1, 0].imshow(speed_init, cmap='hot', aspect='equal')
            axes[1, 0].set_title('Initial Velocity Magnitude')
            plt.colorbar(im3, ax=axes[1, 0], label='Speed (m/s)')
            
            # Velocity magnitude final
            speed_final = np.sqrt(final_state.u**2 + final_state.v**2)
            im4 = axes[1, 1].imshow(speed_final, cmap='hot', aspect='equal')
            axes[1, 1].set_title('Final Velocity Magnitude')
            plt.colorbar(im4, ax=axes[1, 1], label='Speed (m/s)')
            
            plt.tight_layout()
            fig.savefig(os.path.join(args.output, 'comparison.png'), dpi=150)
            print(f"  Saved: comparison.png")
            plt.close(fig)
            
            # Energy evolution plot
            fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
            
            times = [d['time'] for d in results['diagnostics']]
            ke = [d['kinetic_energy'] for d in results['diagnostics']]
            pe = [d['potential_energy'] for d in results['diagnostics']]
            
            axes3[0].plot(times, ke, 'b-', label='Kinetic Energy')
            axes3[0].plot(times, pe, 'r-', label='Potential Energy')
            axes3[0].plot(times, [k+p for k,p in zip(ke,pe)], 'g--', label='Total Energy')
            axes3[0].set_xlabel('Time (s)')
            axes3[0].set_ylabel('Energy')
            axes3[0].set_title('Energy Evolution')
            axes3[0].legend()
            axes3[0].grid(True, alpha=0.3)
            
            h_max = [d['h_max'] for d in results['diagnostics']]
            h_min = [d['h_min'] for d in results['diagnostics']]
            axes3[1].fill_between(times, h_min, h_max, alpha=0.3, color='blue')
            axes3[1].plot(times, h_max, 'b-', label='Max Height')
            axes3[1].plot(times, h_min, 'b--', label='Min Height')
            axes3[1].set_xlabel('Time (s)')
            axes3[1].set_ylabel('Height (m)')
            axes3[1].set_title('Height Evolution')
            axes3[1].legend()
            axes3[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            fig3.savefig(os.path.join(args.output, 'diagnostics_plot.png'), dpi=150)
            print(f"  Saved: diagnostics_plot.png")
            plt.close(fig3)
        
        plt.close('all')
        print("Visualizations complete!")
        
    except ImportError as e:
        print(f"  Could not generate plots: {e}")
    except Exception as e:
        print(f"  Error generating plots: {e}")
    
    # Benchmark mode
    if args.benchmark:
        from src.benchmarks.performance import benchmark_solver
        
        print("\nRunning benchmark...")
        benchmark_results = benchmark_solver(solver, state, n_steps=100)
        
        print("\nBenchmark Results:")
        for key, value in benchmark_results.items():
            print(f"  {key}: {value}")
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
