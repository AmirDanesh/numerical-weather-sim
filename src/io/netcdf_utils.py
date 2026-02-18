"""
NetCDF utilities for weather simulation.

This module provides advanced NetCDF handling capabilities
including CF-compliant output and multi-file management.
"""

import numpy as np
from typing import Dict, List, Optional, Union, Tuple
import os
from datetime import datetime

# Try to import NetCDF4
try:
    import netCDF4 as nc
    HAS_NETCDF = True
except ImportError:
    HAS_NETCDF = False

# Try to import xarray
try:
    import xarray as xr
    HAS_XARRAY = True
except ImportError:
    HAS_XARRAY = False


class NetCDFHandler:
    """
    Advanced NetCDF file handler with CF-compliance support.
    
    Provides methods for creating, reading, and managing
    CF-compliant NetCDF files for atmospheric data.
    """
    
    # CF standard names
    CF_STANDARD_NAMES = {
        'h': 'geopotential_height',
        'u': 'eastward_wind',
        'v': 'northward_wind',
        'p': 'air_pressure',
        'T': 'air_temperature',
        'q': 'specific_humidity',
        'rho': 'air_density',
        'w': 'upward_air_velocity'
    }
    
    CF_UNITS = {
        'h': 'm',
        'u': 'm s-1',
        'v': 'm s-1',
        'p': 'Pa',
        'T': 'K',
        'q': 'kg kg-1',
        'rho': 'kg m-3',
        'w': 'm s-1'
    }
    
    def __init__(self, compression_level: int = 4):
        """
        Initialize the NetCDF handler.
        
        Args:
            compression_level: Compression level (0-9)
        """
        if not HAS_NETCDF:
            raise ImportError("NetCDF4 is required for NetCDFHandler")
        
        self.compression_level = compression_level
    
    def create_cf_file(
        self,
        filepath: str,
        grid,
        variables: List[str],
        title: str = "Weather Simulation Output",
        institution: str = "",
        source: str = "Weather Simulation Model"
    ):
        """
        Create a new CF-compliant NetCDF file.
        
        Args:
            filepath: Output file path
            grid: Grid object with dimensions
            variables: List of variable names to create
            title: File title
            institution: Institution name
            source: Source model name
            
        Returns:
            Opened NetCDF dataset
        """
        dataset = nc.Dataset(filepath, 'w', format='NETCDF4')
        
        # Global attributes (CF-compliant)
        dataset.Conventions = 'CF-1.8'
        dataset.title = title
        dataset.institution = institution
        dataset.source = source
        dataset.history = f"Created {datetime.now().isoformat()}"
        dataset.references = "High Performance Weather Simulation"
        
        # Create dimensions
        dataset.createDimension('time', None)  # Unlimited
        dataset.createDimension('y', grid.ny)
        dataset.createDimension('x', grid.nx)
        
        # Coordinate variables
        t = dataset.createVariable('time', 'f8', ('time',))
        t.units = 'seconds since simulation start'
        t.calendar = 'standard'
        t.standard_name = 'time'
        t.long_name = 'Simulation time'
        t.axis = 'T'
        
        x = dataset.createVariable('x', 'f8', ('x',))
        x.units = 'm'
        x.standard_name = 'projection_x_coordinate'
        x.long_name = 'X coordinate'
        x.axis = 'X'
        x[:] = grid.x
        
        y = dataset.createVariable('y', 'f8', ('y',))
        y.units = 'm'
        y.standard_name = 'projection_y_coordinate'
        y.long_name = 'Y coordinate'
        y.axis = 'Y'
        y[:] = grid.y
        
        # Create data variables
        compression = {'zlib': True, 'complevel': self.compression_level}
        
        for var_name in variables:
            standard_name = self.CF_STANDARD_NAMES.get(var_name, var_name)
            units = self.CF_UNITS.get(var_name, '1')
            
            var = dataset.createVariable(
                var_name, 'f4', ('time', 'y', 'x'),
                fill_value=-999.0,
                **compression
            )
            var.standard_name = standard_name
            var.long_name = standard_name.replace('_', ' ').title()
            var.units = units
            var.coordinates = 'time y x'
        
        return dataset
    
    def append_state(
        self,
        dataset,
        state,
        time_index: Optional[int] = None
    ):
        """
        Append a state to an existing NetCDF file.
        
        Args:
            dataset: Open NetCDF dataset
            state: AtmosphericState object
            time_index: Time index (appended if None)
        """
        if time_index is None:
            time_index = len(dataset.dimensions['time'])
        
        # Write time
        dataset.variables['time'][time_index] = state.time
        
        # Write state variables
        if 'h' in dataset.variables:
            dataset.variables['h'][time_index, :, :] = state.h
        if 'u' in dataset.variables:
            dataset.variables['u'][time_index, :, :] = state.u
        if 'v' in dataset.variables:
            dataset.variables['v'][time_index, :, :] = state.v
        
        dataset.sync()
    
    def read_file(
        self,
        filepath: str,
        variables: Optional[List[str]] = None,
        time_slice: Optional[Union[int, slice]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Read data from a NetCDF file.
        
        Args:
            filepath: Path to NetCDF file
            variables: List of variable names to read (all if None)
            time_slice: Time index or slice to read
            
        Returns:
            Dictionary of variable names to arrays
        """
        dataset = nc.Dataset(filepath, 'r')
        
        if variables is None:
            variables = [v for v in dataset.variables 
                        if v not in ('time', 'x', 'y')]
        
        result = {}
        
        # Always read coordinates
        result['time'] = dataset.variables['time'][:]
        result['x'] = dataset.variables['x'][:]
        result['y'] = dataset.variables['y'][:]
        
        # Read requested variables
        for var_name in variables:
            if var_name in dataset.variables:
                if time_slice is not None:
                    result[var_name] = dataset.variables[var_name][time_slice, :, :]
                else:
                    result[var_name] = dataset.variables[var_name][:]
        
        dataset.close()
        return result
    
    def to_xarray(self, filepath: str) -> 'xr.Dataset':
        """
        Load NetCDF file as xarray Dataset.
        
        Args:
            filepath: Path to NetCDF file
            
        Returns:
            xarray Dataset
        """
        if not HAS_XARRAY:
            raise ImportError("xarray is required for to_xarray()")
        
        return xr.open_dataset(filepath)
    
    def merge_files(
        self,
        input_files: List[str],
        output_file: str,
        along_dim: str = 'time'
    ) -> str:
        """
        Merge multiple NetCDF files along a dimension.
        
        Args:
            input_files: List of input file paths
            output_file: Output file path
            along_dim: Dimension to concatenate along
            
        Returns:
            Path to merged file
        """
        if HAS_XARRAY:
            ds = xr.open_mfdataset(input_files, combine='nested', concat_dim=along_dim)
            ds.to_netcdf(output_file)
            ds.close()
        else:
            # Manual merge with NetCDF4
            self._merge_netcdf_manual(input_files, output_file, along_dim)
        
        return output_file
    
    def _merge_netcdf_manual(
        self,
        input_files: List[str],
        output_file: str,
        along_dim: str
    ):
        """Manual NetCDF merge without xarray."""
        # Open first file for structure
        first = nc.Dataset(input_files[0], 'r')
        
        # Create output file
        output = nc.Dataset(output_file, 'w', format='NETCDF4')
        
        # Copy global attributes
        output.setncatts(first.__dict__)
        
        # Create dimensions (unlimited for merge dim)
        for name, dim in first.dimensions.items():
            if name == along_dim:
                output.createDimension(name, None)
            else:
                output.createDimension(name, len(dim))
        
        # Copy variables and concatenate
        for var_name, var in first.variables.items():
            # Create variable
            comp = {'zlib': True, 'complevel': 4} if var_name not in ['time', 'x', 'y'] else {}
            new_var = output.createVariable(
                var_name, var.dtype, var.dimensions, **comp
            )
            new_var.setncatts(var.__dict__)
            
            # Concatenate data
            if along_dim in var.dimensions:
                offset = 0
                for fpath in input_files:
                    with nc.Dataset(fpath, 'r') as f:
                        data = f.variables[var_name][:]
                        new_var[offset:offset+len(data)] = data
                        offset += len(data)
            else:
                new_var[:] = var[:]
        
        first.close()
        output.close()
    
    def compute_statistics(
        self,
        filepath: str,
        variable: str
    ) -> Dict[str, float]:
        """
        Compute statistics for a variable in a NetCDF file.
        
        Args:
            filepath: Path to NetCDF file
            variable: Variable name
            
        Returns:
            Dictionary of statistics
        """
        with nc.Dataset(filepath, 'r') as ds:
            data = ds.variables[variable][:]
            
            return {
                'min': float(np.min(data)),
                'max': float(np.max(data)),
                'mean': float(np.mean(data)),
                'std': float(np.std(data)),
                'median': float(np.median(data))
            }
    
    def extract_timeseries(
        self,
        filepath: str,
        variable: str,
        location: Tuple[int, int]
    ) -> Dict[str, np.ndarray]:
        """
        Extract time series at a specific location.
        
        Args:
            filepath: Path to NetCDF file
            variable: Variable name
            location: (y, x) indices
            
        Returns:
            Dictionary with time and values
        """
        y_idx, x_idx = location
        
        with nc.Dataset(filepath, 'r') as ds:
            return {
                'time': ds.variables['time'][:],
                'values': ds.variables[variable][:, y_idx, x_idx],
                'x': float(ds.variables['x'][x_idx]),
                'y': float(ds.variables['y'][y_idx])
            }


def create_cf_output(
    filepath: str,
    grid,
    variables: List[str] = ['h', 'u', 'v'],
    **kwargs
):
    """
    Convenience function to create CF-compliant NetCDF file.
    
    Args:
        filepath: Output file path
        grid: Grid object
        variables: Variables to include
        **kwargs: Additional arguments for NetCDFHandler.create_cf_file
        
    Returns:
        Open NetCDF dataset
    """
    handler = NetCDFHandler()
    return handler.create_cf_file(filepath, grid, variables, **kwargs)
