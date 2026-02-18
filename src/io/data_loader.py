"""
Data loading utilities for weather simulation.

This module provides functions for loading initial conditions
and observational data from various file formats.
"""

import numpy as np
from typing import Dict, Optional, Tuple, Any
import os

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DataLoader:
    """
    Class for loading simulation data from files.
    
    Supports multiple file formats including NumPy, NetCDF,
    and HDF5.
    """
    
    def __init__(self, data_dir: str = "data/input"):
        """
        Initialize the data loader.
        
        Args:
            data_dir: Default directory for input data
        """
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def load_numpy(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load data from NumPy .npz file.
        
        Args:
            filepath: Path to .npz file
            
        Returns:
            Dictionary of arrays
        """
        if not os.path.isabs(filepath):
            filepath = os.path.join(self.data_dir, filepath)
        
        data = np.load(filepath)
        return dict(data)
    
    def load_netcdf(self, filepath: str) -> Dict[str, Any]:
        """
        Load data from NetCDF file.
        
        Args:
            filepath: Path to NetCDF file
            
        Returns:
            Dictionary with variables and attributes
        """
        if not os.path.isabs(filepath):
            filepath = os.path.join(self.data_dir, filepath)
        
        try:
            import netCDF4 as nc
            
            dataset = nc.Dataset(filepath, 'r')
            
            result = {
                'variables': {},
                'attributes': dict(dataset.__dict__),
                'dimensions': {}
            }
            
            # Load dimensions
            for dim_name, dim in dataset.dimensions.items():
                result['dimensions'][dim_name] = len(dim)
            
            # Load variables
            for var_name, var in dataset.variables.items():
                result['variables'][var_name] = var[:]
            
            dataset.close()
            return result
            
        except ImportError:
            raise RuntimeError("netCDF4 package required for NetCDF support")
    
    def load_hdf5(self, filepath: str) -> Dict[str, np.ndarray]:
        """
        Load data from HDF5 file.
        
        Args:
            filepath: Path to HDF5 file
            
        Returns:
            Dictionary of arrays
        """
        if not os.path.isabs(filepath):
            filepath = os.path.join(self.data_dir, filepath)
        
        try:
            import h5py
            
            result = {}
            with h5py.File(filepath, 'r') as f:
                def visit_items(name, obj):
                    if isinstance(obj, h5py.Dataset):
                        result[name] = obj[:]
                
                f.visititems(visit_items)
            
            return result
            
        except ImportError:
            raise RuntimeError("h5py package required for HDF5 support")
    
    def load_checkpoint(self, filepath: str) -> Dict[str, Any]:
        """
        Load simulation checkpoint.
        
        Args:
            filepath: Path to checkpoint file
            
        Returns:
            Dictionary with state and metadata
        """
        if not os.path.isabs(filepath):
            filepath = os.path.join(self.data_dir, filepath)
        
        data = np.load(filepath, allow_pickle=True)
        
        result = {}
        for key in data.files:
            value = data[key]
            if value.ndim == 0:
                result[key] = value.item()
            else:
                result[key] = value
        
        return result
    
    def load_auto(self, filepath: str) -> Dict[str, Any]:
        """
        Auto-detect format and load data.
        
        Args:
            filepath: Path to data file
            
        Returns:
            Loaded data dictionary
        """
        if not os.path.isabs(filepath):
            filepath = os.path.join(self.data_dir, filepath)
        
        ext = os.path.splitext(filepath)[1].lower()
        
        if ext in ['.npz', '.npy']:
            return self.load_numpy(filepath)
        elif ext in ['.nc', '.nc4', '.netcdf']:
            return self.load_netcdf(filepath)
        elif ext in ['.h5', '.hdf5']:
            return self.load_hdf5(filepath)
        else:
            raise ValueError(f"Unknown file format: {ext}")


def load_initial_conditions(
    config: Dict,
    grid
) -> 'AtmosphericState':
    """
    Load initial conditions based on configuration.
    
    Args:
        config: Configuration dictionary
        grid: Computational grid
        
    Returns:
        Initialized AtmosphericState
    """
    from core.state import AtmosphericState
    
    ic_config = config.get('initial_conditions', {})
    ic_type = ic_config.get('type', 'gaussian')
    
    state = AtmosphericState(grid)
    
    if ic_type == 'gaussian':
        state.initialize_gaussian_perturbation(
            mean_height=config.get('physics', {}).get('mean_height', 1000.0),
            amplitude=ic_config.get('amplitude', 10.0),
            center_x=ic_config.get('center_x', 0.5),
            center_y=ic_config.get('center_y', 0.5),
            width=ic_config.get('width', 0.1)
        )
    
    elif ic_type == 'random':
        state.initialize_random_perturbation(
            mean_height=config.get('physics', {}).get('mean_height', 1000.0),
            amplitude=ic_config.get('amplitude', 1.0),
            seed=ic_config.get('random_seed', 42)
        )
    
    elif ic_type == 'geostrophic':
        state.initialize_geostrophic_balance(
            mean_height=config.get('physics', {}).get('mean_height', 1000.0),
            jet_amplitude=ic_config.get('jet_amplitude', 10.0),
            jet_width=ic_config.get('jet_width', 0.1)
        )
    
    elif ic_type == 'vortex':
        state.initialize_vortex(
            mean_height=config.get('physics', {}).get('mean_height', 1000.0),
            center_x=ic_config.get('center_x', 0.5),
            center_y=ic_config.get('center_y', 0.5),
            max_velocity=ic_config.get('max_velocity', 20.0),
            radius=ic_config.get('radius', 0.1)
        )
    
    elif ic_type == 'uniform':
        state.initialize_at_rest(
            mean_height=config.get('physics', {}).get('mean_height', 1000.0)
        )
    
    elif ic_type == 'from_file':
        input_file = ic_config.get('input_file')
        if input_file:
            loader = DataLoader()
            data = loader.load_auto(input_file)
            
            if 'h' in data:
                state.h = data['h'].astype(grid.dtype)
            elif 'variables' in data and 'h' in data['variables']:
                state.h = data['variables']['h'].astype(grid.dtype)
            
            if 'u' in data:
                state.u = data['u'].astype(grid.dtype)
            elif 'variables' in data and 'u' in data['variables']:
                state.u = data['variables']['u'].astype(grid.dtype)
            
            if 'v' in data:
                state.v = data['v'].astype(grid.dtype)
            elif 'variables' in data and 'v' in data['variables']:
                state.v = data['variables']['v'].astype(grid.dtype)
    
    else:
        # Default to Gaussian
        state.initialize_gaussian_perturbation()
    
    return state


def create_gaussian_perturbation(
    grid,
    amplitude: float = 10.0,
    width: float = 20.0,
    center_x: Optional[int] = None,
    center_y: Optional[int] = None
) -> np.ndarray:
    """
    Create a Gaussian perturbation field.
    
    Args:
        grid: Grid object with nx, ny, dx, dy
        amplitude: Peak amplitude of perturbation
        width: Width of Gaussian in grid points
        center_x: Center x index (default: grid center)
        center_y: Center y index (default: grid center)
        
    Returns:
        2D array with Gaussian perturbation
    """
    if center_x is None:
        center_x = grid.nx // 2
    if center_y is None:
        center_y = grid.ny // 2
    
    # Create coordinate arrays
    x = np.arange(grid.nx)
    y = np.arange(grid.ny)
    X, Y = np.meshgrid(x, y)
    
    # Compute Gaussian
    r2 = (X - center_x)**2 + (Y - center_y)**2
    perturbation = amplitude * np.exp(-r2 / (2 * width**2))
    
    return perturbation


def create_dam_break_ic(
    grid,
    h_left: float = 10.0,
    h_right: float = 1.0,
    dam_position: float = 0.5
):
    """
    Create dam break initial condition.
    
    Args:
        grid: Grid object
        h_left: Water depth on left side
        h_right: Water depth on right side
        dam_position: Position of dam (0-1, fraction of domain)
        
    Returns:
        AtmosphericState with dam break initial condition
    """
    from src.core.state import AtmosphericState
    
    state = AtmosphericState(grid)
    
    dam_x = int(dam_position * grid.nx)
    
    state.h[:, :dam_x] = h_left
    state.h[:, dam_x:] = h_right
    state.u[:] = 0.0
    state.v[:] = 0.0
    
    return state


def generate_synthetic_data(
    grid,
    num_samples: int = 100,
    output_dir: str = "data/input/synthetic"
) -> str:
    """
    Generate synthetic observational data for testing.
    
    Args:
        grid: Computational grid
        num_samples: Number of samples to generate
        output_dir: Output directory
        
    Returns:
        Path to generated data
    """
    from core.state import AtmosphericState
    from solvers.shallow_water import ShallowWaterSolver
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate data by running simulation
    state = AtmosphericState(grid)
    state.initialize_gaussian_perturbation(amplitude=20.0)
    
    solver = ShallowWaterSolver(grid)
    
    # Run simulation and save samples
    states = []
    for i in range(num_samples):
        for _ in range(10):  # 10 steps between samples
            state = solver.step(state, 1.0)
        states.append({
            'time': state.time,
            'h': state.h.copy(),
            'u': state.u.copy(),
            'v': state.v.copy()
        })
    
    # Save to file
    output_path = os.path.join(output_dir, "synthetic_data.npz")
    
    times = np.array([s['time'] for s in states])
    heights = np.stack([s['h'] for s in states])
    u_velocities = np.stack([s['u'] for s in states])
    v_velocities = np.stack([s['v'] for s in states])
    
    np.savez(
        output_path,
        times=times,
        h=heights,
        u=u_velocities,
        v=v_velocities,
        grid_nx=grid.nx,
        grid_ny=grid.ny,
        grid_dx=grid.dx,
        grid_dy=grid.dy
    )
    
    print(f"Generated synthetic data: {output_path}")
    return output_path
