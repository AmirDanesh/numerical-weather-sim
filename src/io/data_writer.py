"""
Data writing utilities for weather simulation.

This module provides functions for saving simulation results,
checkpoints, and diagnostics to various file formats.
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import os
import json
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class DataWriter:
    """
    Class for writing simulation data to files.
    
    Supports multiple file formats including NumPy, NetCDF,
    and HDF5 for maximum compatibility.
    """
    
    def __init__(
        self,
        output_dir: str = "data/output",
        format: str = "netcdf",
        compression: int = 4
    ):
        """
        Initialize the data writer.
        
        Args:
            output_dir: Default output directory
            format: Default output format ('netcdf', 'hdf5', 'numpy')
            compression: Compression level (0-9)
        """
        self.output_dir = output_dir
        self.format = format.lower()
        self.compression = compression
        
        os.makedirs(output_dir, exist_ok=True)
    
    def save_state(
        self,
        state,
        filename: Optional[str] = None,
        format: Optional[str] = None
    ) -> str:
        """
        Save atmospheric state to file.
        
        Args:
            state: AtmosphericState object
            filename: Output filename (auto-generated if None)
            format: File format (uses default if None)
            
        Returns:
            Path to saved file
        """
        format = format or self.format
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"state_t{state.time:.1f}_{timestamp}"
        
        if format == 'netcdf':
            return self._save_netcdf(state, filename)
        elif format == 'hdf5':
            return self._save_hdf5(state, filename)
        else:
            return self._save_numpy(state, filename)
    
    def _save_numpy(self, state, filename: str) -> str:
        """Save state to NumPy format."""
        if not filename.endswith('.npz'):
            filename += '.npz'
        
        filepath = os.path.join(self.output_dir, filename)
        
        np.savez_compressed(
            filepath,
            h=state.h,
            u=state.u,
            v=state.v,
            time=state.time,
            grid_nx=state.grid.nx,
            grid_ny=state.grid.ny,
            grid_dx=state.grid.dx,
            grid_dy=state.grid.dy
        )
        
        return filepath
    
    def _save_netcdf(self, state, filename: str) -> str:
        """Save state to NetCDF format."""
        try:
            import netCDF4 as nc
        except ImportError:
            print("NetCDF4 not available, falling back to NumPy format")
            return self._save_numpy(state, filename)
        
        if not filename.endswith('.nc'):
            filename += '.nc'
        
        filepath = os.path.join(self.output_dir, filename)
        
        dataset = nc.Dataset(filepath, 'w', format='NETCDF4')
        
        # Add global attributes
        dataset.title = "Weather Simulation Output"
        dataset.history = f"Created {datetime.now().isoformat()}"
        dataset.simulation_time = state.time
        
        # Create dimensions
        dataset.createDimension('x', state.grid.nx)
        dataset.createDimension('y', state.grid.ny)
        dataset.createDimension('time', None)  # Unlimited
        
        # Create coordinate variables
        x = dataset.createVariable('x', 'f8', ('x',))
        x.units = 'meters'
        x.long_name = 'X coordinate'
        x[:] = state.grid.x
        
        y = dataset.createVariable('y', 'f8', ('y',))
        y.units = 'meters'
        y.long_name = 'Y coordinate'
        y[:] = state.grid.y
        
        t = dataset.createVariable('time', 'f8', ('time',))
        t.units = 'seconds'
        t.long_name = 'Simulation time'
        t[0] = state.time
        
        # Create data variables
        comp = {'zlib': True, 'complevel': self.compression}
        
        h = dataset.createVariable('h', 'f8', ('time', 'y', 'x'), **comp)
        h.units = 'meters'
        h.long_name = 'Fluid height'
        h[0, :, :] = state.h
        
        u = dataset.createVariable('u', 'f8', ('time', 'y', 'x'), **comp)
        u.units = 'm/s'
        u.long_name = 'X velocity'
        u[0, :, :] = state.u
        
        v = dataset.createVariable('v', 'f8', ('time', 'y', 'x'), **comp)
        v.units = 'm/s'
        v.long_name = 'Y velocity'
        v[0, :, :] = state.v
        
        dataset.close()
        return filepath
    
    def _save_hdf5(self, state, filename: str) -> str:
        """Save state to HDF5 format."""
        try:
            import h5py
        except ImportError:
            print("h5py not available, falling back to NumPy format")
            return self._save_numpy(state, filename)
        
        if not filename.endswith('.h5'):
            filename += '.h5'
        
        filepath = os.path.join(self.output_dir, filename)
        
        with h5py.File(filepath, 'w') as f:
            # Metadata
            f.attrs['simulation_time'] = state.time
            f.attrs['grid_nx'] = state.grid.nx
            f.attrs['grid_ny'] = state.grid.ny
            f.attrs['grid_dx'] = state.grid.dx
            f.attrs['grid_dy'] = state.grid.dy
            f.attrs['created'] = datetime.now().isoformat()
            
            # State variables
            comp = {'compression': 'gzip', 'compression_opts': self.compression}
            
            f.create_dataset('h', data=state.h, **comp)
            f.create_dataset('u', data=state.u, **comp)
            f.create_dataset('v', data=state.v, **comp)
            
            # Coordinates
            f.create_dataset('x', data=state.grid.x)
            f.create_dataset('y', data=state.grid.y)
        
        return filepath
    
    def save_checkpoint(
        self,
        state,
        solver_info: Dict,
        step: int,
        filename: Optional[str] = None
    ) -> str:
        """
        Save simulation checkpoint for restart.
        
        Args:
            state: Current atmospheric state
            solver_info: Solver configuration
            step: Current time step number
            filename: Checkpoint filename
            
        Returns:
            Path to checkpoint file
        """
        if filename is None:
            filename = f"checkpoint_step{step:08d}.npz"
        
        filepath = os.path.join(self.output_dir, "checkpoints", filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        np.savez_compressed(
            filepath,
            # State
            h=state.h,
            u=state.u,
            v=state.v,
            time=state.time,
            # Grid info
            grid_nx=state.grid.nx,
            grid_ny=state.grid.ny,
            grid_dx=state.grid.dx,
            grid_dy=state.grid.dy,
            # Solver info
            solver_info=solver_info,
            step=step
        )
        
        return filepath
    
    def save_timeseries(
        self,
        states: List,
        filename: str = "timeseries"
    ) -> str:
        """
        Save multiple states as time series.
        
        Args:
            states: List of (time, state) tuples
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        times = np.array([t for t, _ in states])
        
        # Stack all fields
        h_all = np.stack([s.h for _, s in states])
        u_all = np.stack([s.u for _, s in states])
        v_all = np.stack([s.v for _, s in states])
        
        if self.format == 'netcdf':
            return self._save_timeseries_netcdf(
                times, h_all, u_all, v_all,
                states[0][1].grid, filename
            )
        else:
            filepath = os.path.join(self.output_dir, f"{filename}.npz")
            np.savez_compressed(
                filepath,
                times=times,
                h=h_all,
                u=u_all,
                v=v_all,
                grid_nx=states[0][1].grid.nx,
                grid_ny=states[0][1].grid.ny
            )
            return filepath
    
    def _save_timeseries_netcdf(
        self,
        times: np.ndarray,
        h: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
        grid,
        filename: str
    ) -> str:
        """Save time series to NetCDF."""
        try:
            import netCDF4 as nc
        except ImportError:
            filepath = os.path.join(self.output_dir, f"{filename}.npz")
            np.savez_compressed(filepath, times=times, h=h, u=u, v=v)
            return filepath
        
        filepath = os.path.join(self.output_dir, f"{filename}.nc")
        
        dataset = nc.Dataset(filepath, 'w', format='NETCDF4')
        dataset.title = "Weather Simulation Time Series"
        
        # Dimensions
        dataset.createDimension('time', len(times))
        dataset.createDimension('y', grid.ny)
        dataset.createDimension('x', grid.nx)
        
        # Coordinates
        t = dataset.createVariable('time', 'f8', ('time',))
        t.units = 'seconds'
        t[:] = times
        
        x = dataset.createVariable('x', 'f8', ('x',))
        x[:] = grid.x
        
        y = dataset.createVariable('y', 'f8', ('y',))
        y[:] = grid.y
        
        # Variables
        comp = {'zlib': True, 'complevel': self.compression}
        
        h_var = dataset.createVariable('h', 'f8', ('time', 'y', 'x'), **comp)
        h_var[:] = h
        
        u_var = dataset.createVariable('u', 'f8', ('time', 'y', 'x'), **comp)
        u_var[:] = u
        
        v_var = dataset.createVariable('v', 'f8', ('time', 'y', 'x'), **comp)
        v_var[:] = v
        
        dataset.close()
        return filepath


def save_state(
    state,
    output_dir: str = "data/output",
    filename: Optional[str] = None,
    format: str = "netcdf"
) -> str:
    """
    Convenience function to save a state.
    
    Args:
        state: AtmosphericState object
        output_dir: Output directory
        filename: Output filename
        format: Output format
        
    Returns:
        Path to saved file
    """
    writer = DataWriter(output_dir, format)
    return writer.save_state(state, filename)


def save_diagnostics(
    diagnostics: List[Dict],
    output_dir: str = "data/output",
    filename: str = "diagnostics"
) -> Tuple[str, str]:
    """
    Save diagnostics to CSV and JSON files.
    
    Args:
        diagnostics: List of diagnostic dictionaries
        output_dir: Output directory
        filename: Base filename
        
    Returns:
        Tuple of (csv_path, json_path)
    """
    import csv
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save as CSV
    csv_path = os.path.join(output_dir, f"{filename}.csv")
    if diagnostics:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=diagnostics[0].keys())
            writer.writeheader()
            writer.writerows(diagnostics)
    
    # Save as JSON
    json_path = os.path.join(output_dir, f"{filename}.json")
    with open(json_path, 'w') as f:
        json.dump(diagnostics, f, indent=2)
    
    return csv_path, json_path
