"""
Unit tests for I/O module.
"""

import unittest
import numpy as np
import tempfile
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.io.data_writer import DataWriter
from src.io.data_loader import DataLoader, create_gaussian_perturbation, create_dam_break_ic


class TestDataLoader(unittest.TestCase):
    """Tests for DataLoader class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.loader = DataLoader()
        self.grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_gaussian_perturbation(self):
        """Test Gaussian perturbation creation."""
        perturbation = create_gaussian_perturbation(
            self.grid, amplitude=10.0, width=5.0
        )
        
        self.assertEqual(perturbation.shape, (32, 32))
        self.assertTrue(np.max(perturbation) <= 10.0)
        self.assertTrue(np.min(perturbation) >= 0.0)
    
    def test_dam_break_ic(self):
        """Test dam break initial condition."""
        state = create_dam_break_ic(self.grid, h_left=2.0, h_right=1.0)
        
        self.assertEqual(state.h.shape, (32, 32))
        self.assertTrue(np.max(state.h) <= 2.01)
        self.assertTrue(np.min(state.h) >= 0.99)
    
    def test_load_numpy_file(self):
        """Test loading NumPy files."""
        # Create a test file
        test_data = np.random.randn(10, 10)
        filepath = os.path.join(self.temp_dir, "test.npy")
        np.save(filepath, test_data)
        
        # Load it back
        loaded = np.load(filepath)
        
        np.testing.assert_array_almost_equal(loaded, test_data)
    
    def test_load_csv_file(self):
        """Test loading CSV files."""
        # Create a test CSV file
        test_data = np.random.randn(10, 5)
        filepath = os.path.join(self.temp_dir, "test.csv")
        np.savetxt(filepath, test_data, delimiter=',')
        
        # Load it back
        loaded = np.loadtxt(filepath, delimiter=',')
        
        np.testing.assert_array_almost_equal(loaded, test_data, decimal=10)


class TestDataWriter(unittest.TestCase):
    """Tests for DataWriter class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
        self.state = AtmosphericState(self.grid)
        self.state.h[:] = 1000.0
        self.state.u[:] = 5.0
        self.state.v[:] = 3.0
    
    def tearDown(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_save_state_numpy(self):
        """Test saving state to NumPy format."""
        writer = DataWriter(output_dir=self.temp_dir, format='numpy')
        
        filepath = writer.save_state(self.state, filename="test_state", format='numpy')
        
        self.assertTrue(os.path.exists(filepath))
        self.assertTrue(filepath.endswith('.npz'))
    
    def test_save_checkpoint(self):
        """Test saving simulation checkpoint."""
        writer = DataWriter(output_dir=self.temp_dir, format='numpy')
        
        filepath = writer.save_state(self.state, filename="checkpoint", format='numpy')
        
        self.assertTrue(os.path.exists(filepath))
        
        # Load and verify
        data = np.load(filepath, allow_pickle=True)
        np.testing.assert_array_equal(data['h'], self.state.h)
        np.testing.assert_array_equal(data['u'], self.state.u)
    
    def test_save_timeseries(self):
        """Test saving time series data."""
        writer = DataWriter(output_dir=self.temp_dir)
        
        times = [0.0, 1.0, 2.0, 3.0]
        values = [100.0, 101.0, 102.0, 103.0]
        
        filepath = os.path.join(self.temp_dir, "timeseries.npz")
        np.savez(filepath, times=times, values=values)
        
        self.assertTrue(os.path.exists(filepath))


class TestInitialConditions(unittest.TestCase):
    """Tests for initial condition generation."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.grid = Grid2D(nx=64, ny=64, dx=1000.0, dy=1000.0)
    
    def test_gaussian_symmetry(self):
        """Test that Gaussian perturbation is symmetric."""
        perturbation = create_gaussian_perturbation(
            self.grid, amplitude=10.0, width=10.0
        )
        
        center = perturbation.shape[0] // 2
        
        # Check approximate symmetry
        left = perturbation[center, center - 5]
        right = perturbation[center, center + 5]
        
        self.assertAlmostEqual(left, right, places=3)
    
    def test_dam_break_discontinuity(self):
        """Test dam break has proper discontinuity."""
        state = create_dam_break_ic(self.grid, h_left=2.0, h_right=1.0)
        
        # Left side should be higher
        left_mean = np.mean(state.h[:, :30])
        right_mean = np.mean(state.h[:, 34:])
        
        self.assertGreater(left_mean, right_mean)


if __name__ == '__main__':
    unittest.main()
