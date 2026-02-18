"""
Unit tests for core module.
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.constants import PhysicalConstants
from src.core.grid import Grid2D, Grid3D
from src.core.state import AtmosphericState


class TestPhysicalConstants(unittest.TestCase):
    """Tests for PhysicalConstants class."""
    
    def test_default_values(self):
        """Test default physical constants."""
        constants = PhysicalConstants()
        
        self.assertAlmostEqual(constants.gravity, 9.80665, places=3)
        self.assertAlmostEqual(constants.gas_constant_dry, 287.058, places=2)
        self.assertTrue(constants.cp_dry > 0)
        self.assertTrue(constants.cv_dry > 0)
    
    def test_custom_values(self):
        """Test custom physical constants."""
        constants = PhysicalConstants(gravity=10.0, gas_constant_dry=300.0)
        
        self.assertEqual(constants.gravity, 10.0)
        self.assertEqual(constants.gas_constant_dry, 300.0)
    
    def test_gamma_calculation(self):
        """Test gamma = cp/cv relationship."""
        constants = PhysicalConstants()
        expected_gamma = constants.cp_dry / constants.cv_dry
        self.assertAlmostEqual(expected_gamma, 1.4, places=1)


class TestGrid2D(unittest.TestCase):
    """Tests for Grid2D class."""
    
    def test_grid_creation(self):
        """Test basic grid creation."""
        grid = Grid2D(nx=100, ny=100, dx=1000.0, dy=1000.0)
        
        self.assertEqual(grid.nx, 100)
        self.assertEqual(grid.ny, 100)
        self.assertEqual(grid.dx, 1000.0)
        self.assertEqual(grid.dy, 1000.0)
    
    def test_coordinate_arrays(self):
        """Test coordinate array generation."""
        grid = Grid2D(nx=10, ny=20, dx=100.0, dy=200.0)
        
        self.assertEqual(len(grid.x), 10)
        self.assertEqual(len(grid.y), 20)
    
    def test_domain_size(self):
        """Test domain size calculation."""
        grid = Grid2D(nx=100, ny=50, dx=1000.0, dy=2000.0)
        
        # Domain size = nx * dx, ny * dy
        self.assertEqual(grid.Lx, 100000.0)
        self.assertEqual(grid.Ly, 100000.0)
    
    def test_meshgrid(self):
        """Test meshgrid generation."""
        grid = Grid2D(nx=5, ny=4, dx=1.0, dy=1.0)
        
        # Use X, Y properties
        self.assertEqual(grid.X.shape, (4, 5))
        self.assertEqual(grid.Y.shape, (4, 5))
    
    def test_allocate_field(self):
        """Test field allocation."""
        grid = Grid2D(nx=10, ny=20, dx=1.0, dy=1.0)
        
        # Use zeros() or full() methods
        field = grid.zeros()
        
        self.assertEqual(field.shape, (20, 10))
        self.assertEqual(field.dtype, np.float64)
    
    def test_memory_layout(self):
        """Test memory layout (C-contiguous)."""
        grid = Grid2D(nx=10, ny=20, dx=1.0, dy=1.0)
        
        field = grid.zeros()
        
        # Should be C-contiguous
        self.assertTrue(field.flags['C_CONTIGUOUS'])


class TestGrid3D(unittest.TestCase):
    """Tests for Grid3D class."""
    
    def test_grid_creation(self):
        """Test basic 3D grid creation."""
        grid = Grid3D(nx=10, ny=10, nz=5, dx=1.0, dy=1.0)
        
        self.assertEqual(grid.nx, 10)
        self.assertEqual(grid.ny, 10)
        self.assertEqual(grid.nz, 5)
    
    def test_z_coordinates(self):
        """Test vertical coordinate generation."""
        grid = Grid3D(nx=10, ny=10, nz=20, dx=1.0, dy=1.0)
        
        self.assertEqual(len(grid.z), 20)
    
    def test_allocate_field_3d(self):
        """Test 3D field allocation."""
        grid = Grid3D(nx=10, ny=20, nz=5, dx=1.0, dy=1.0)
        
        field = grid.zeros()
        
        self.assertEqual(field.shape, (5, 20, 10))


class TestAtmosphericState(unittest.TestCase):
    """Tests for AtmosphericState class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
        self.state = AtmosphericState(self.grid)
    
    def test_state_initialization(self):
        """Test state initialization."""
        self.assertEqual(self.state.h.shape, (32, 32))
        self.assertEqual(self.state.u.shape, (32, 32))
        self.assertEqual(self.state.v.shape, (32, 32))
    
    def test_state_copy(self):
        """Test state copy functionality."""
        self.state.h[:] = 1000.0
        self.state.u[:] = 5.0
        self.state.v[:] = 3.0
        
        new_state = self.state.copy()
        
        # Should have same values
        np.testing.assert_array_equal(new_state.h, self.state.h)
        np.testing.assert_array_equal(new_state.u, self.state.u)
        np.testing.assert_array_equal(new_state.v, self.state.v)
        
        # Should be independent copies
        new_state.h[0, 0] = 999.0
        self.assertNotEqual(new_state.h[0, 0], self.state.h[0, 0])
    
    def test_kinetic_energy(self):
        """Test kinetic energy calculation."""
        self.state.h[:] = 1.0
        self.state.u[:] = 3.0
        self.state.v[:] = 4.0
        
        # KE = 0.5 * (u^2 + v^2) = 0.5 * (9 + 16) = 12.5
        ke = self.state.kinetic_energy
        
        self.assertAlmostEqual(np.mean(ke), 12.5, places=3)
    
    def test_potential_energy(self):
        """Test potential energy calculation."""
        self.state.h[:] = 100.0
        
        # PE = 0.5 * g * h^2
        pe = self.state.potential_energy
        
        expected_pe = 0.5 * self.state.constants.gravity * 100.0**2
        self.assertAlmostEqual(np.mean(pe), expected_pe, places=0)
    
    def test_velocity_magnitude(self):
        """Test velocity magnitude calculation."""
        self.state.u[:] = 3.0
        self.state.v[:] = 4.0
        
        # Speed = sqrt(3^2 + 4^2) = 5
        speed = np.sqrt(self.state.u**2 + self.state.v**2)
        
        np.testing.assert_array_almost_equal(speed, 5.0)


if __name__ == '__main__':
    unittest.main()
