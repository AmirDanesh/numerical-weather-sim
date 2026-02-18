#!/usr/bin/env python3
"""
Integration tests for the complete simulation system.

Tests end-to-end functionality of all components working together.
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete system."""
    
    def setUp(self):
        """Set up test fixtures."""
        from src.core.grid import Grid2D
        from src.core.constants import PhysicalConstants
        
        self.grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
        self.constants = PhysicalConstants()
    
    def test_shallow_water_simulation(self):
        """Test complete shallow water simulation."""
        from src.core.state import AtmosphericState
        from src.solvers.shallow_water import ShallowWaterSolver
        from src.io.data_loader import create_gaussian_perturbation
        
        # Setup
        state = AtmosphericState(self.grid)
        state.h[:] = 1000.0
        state.h += create_gaussian_perturbation(self.grid, amplitude=10.0)
        
        solver = ShallowWaterSolver(
            grid=self.grid,
            constants=self.constants,
            use_gpu=False
        )
        
        # Run
        dt = 0.5
        for _ in range(10):
            state = solver.step(state, dt)
        
        # Verify state is valid
        self.assertFalse(np.isnan(state.h).any())
        self.assertFalse(np.isinf(state.h).any())
        self.assertTrue(np.all(state.h > 0))
    
    def test_advection_diffusion_simulation(self):
        """Test advection-diffusion simulation."""
        from src.core.state import AtmosphericState
        from src.solvers.advection_diffusion import AdvectionDiffusionSolver
        
        state = AtmosphericState(self.grid)
        state.scalar[:] = np.exp(
            -((self.grid.X - self.grid.X.mean())**2 + 
              (self.grid.Y - self.grid.Y.mean())**2) / 5000**2
        )
        state.u[:] = 5.0
        state.v[:] = 2.0
        
        solver = AdvectionDiffusionSolver(
            grid=self.grid,
            diffusion_coeff=100.0,
            use_gpu=False
        )
        
        dt = 0.5
        for _ in range(10):
            state = solver.step(state, dt)
        
        self.assertFalse(np.isnan(state.scalar).any())
    
    def test_heat_transport_simulation(self):
        """Test heat transport simulation."""
        from src.core.state import AtmosphericState
        from src.solvers.heat_transport import HeatTransportSolver
        
        state = AtmosphericState(self.grid)
        state.temperature = 300.0 + 10.0 * np.exp(
            -((self.grid.X - self.grid.X.mean())**2 + 
              (self.grid.Y - self.grid.Y.mean())**2) / 5000**2
        )
        
        solver = HeatTransportSolver(
            grid=self.grid,
            thermal_diffusivity=1e-4,
            use_gpu=False
        )
        
        dt = 0.5
        for _ in range(10):
            state = solver.step(state, dt)
        
        self.assertFalse(np.isnan(state.temperature).any())
    
    def test_boundary_conditions(self):
        """Test boundary condition application."""
        from src.solvers.boundary_conditions import (
            BoundaryConditionManager, BoundaryConditionConfig,
            BoundaryConditionType
        )
        
        # Test periodic
        config = BoundaryConditionConfig(
            bc_type_x=BoundaryConditionType.PERIODIC,
            bc_type_y=BoundaryConditionType.PERIODIC
        )
        bc_manager = BoundaryConditionManager(config)
        
        field = np.random.randn(32, 32)
        u = np.random.randn(32, 32)
        v = np.random.randn(32, 32)
        
        bc_manager.apply_all(field, u, v)
        
        # After periodic BC, boundary values should be copied
        # This verifies BC was applied (edges match interior values)
        np.testing.assert_array_almost_equal(field[:, 0], field[:, -2])
        np.testing.assert_array_almost_equal(field[:, -1], field[:, 1])
        np.testing.assert_array_almost_equal(field[0, :], field[-2, :])
        np.testing.assert_array_almost_equal(field[-1, :], field[1, :])
    
    def test_adaptive_time_stepping(self):
        """Test adaptive time step controller."""
        from src.core.state import AtmosphericState
        from src.solvers.adaptive_dt import (
            AdaptiveTimeController, AdaptiveTimeStepConfig
        )
        
        config = AdaptiveTimeStepConfig(
            dt_min=0.01,
            dt_max=10.0,
            cfl_target=0.5
        )
        controller = AdaptiveTimeController(config)
        
        state = AtmosphericState(self.grid)
        state.h[:] = 1000.0
        state.u[:] = 10.0
        state.v[:] = 5.0
        
        dt_new, cfl, reject = controller.adjust_dt(
            1.0, state, self.grid.dx, self.grid.dy
        )
        
        self.assertGreater(dt_new, 0)
        self.assertLessEqual(dt_new, config.dt_max)
        self.assertGreaterEqual(dt_new, config.dt_min)
    
    def test_data_io(self):
        """Test data input/output."""
        import tempfile
        from src.core.state import AtmosphericState
        from src.io.data_writer import DataWriter
        from src.io.data_loader import DataLoader
        
        state = AtmosphericState(self.grid)
        state.h[:] = 1000.0
        state.u[:] = 5.0
        state.v[:] = 3.0
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Write
            writer = DataWriter(output_dir=tmpdir)
            writer.save_state(state, filename="test_state")
            
            # Verify file exists
            files = os.listdir(tmpdir)
            self.assertTrue(any('test_state' in f for f in files))
    
    def test_time_integration_schemes(self):
        """Test different time integration schemes."""
        from src.solvers.time_integration import (
            SimpleTimeIntegrator, IntegrationScheme
        )
        
        # Test all schemes
        schemes = [
            IntegrationScheme.EULER,
            IntegrationScheme.RK2,
            IntegrationScheme.RK4
        ]
        
        def simple_rhs(y, t):
            return -y  # Simple decay
        
        for scheme in schemes:
            integrator = SimpleTimeIntegrator(scheme)
            y0 = np.array([1.0])
            y1 = integrator.step(simple_rhs, y0, 0.0, 0.1)
            
            # Should decay
            self.assertLess(y1[0], y0[0])
            self.assertGreater(y1[0], 0)
    
    def test_parallel_utilities(self):
        """Test parallel computing utilities."""
        from src.parallel.utils import get_optimal_threads
        
        threads = get_optimal_threads()
        self.assertGreater(threads, 0)
    
    def test_full_pipeline(self):
        """Test full simulation pipeline."""
        from src.core.state import AtmosphericState
        from src.solvers.shallow_water import ShallowWaterSolver
        from src.io.data_loader import create_gaussian_perturbation
        from src.io.data_writer import DataWriter
        import tempfile
        
        # Setup
        state = AtmosphericState(self.grid)
        state.h[:] = 1000.0
        state.h += create_gaussian_perturbation(self.grid, amplitude=10.0)
        initial_mass = np.sum(state.h)
        
        solver = ShallowWaterSolver(
            grid=self.grid,
            constants=self.constants,
            use_gpu=False
        )
        
        with tempfile.TemporaryDirectory() as tmpdir:
            writer = DataWriter(output_dir=tmpdir)
            
            # Run simulation
            dt = 0.5
            for step in range(20):
                state = solver.step(state, dt)
                
                if step % 10 == 0:
                    writer.save_state(state, filename=f"step_{step:04d}")
            
            # Verify conservation
            final_mass = np.sum(state.h)
            mass_change = abs(final_mass - initial_mass) / initial_mass
            
            # Should conserve mass reasonably well
            self.assertLess(mass_change, 0.01)  # 1% tolerance


class TestPerformance(unittest.TestCase):
    """Performance and benchmark tests."""
    
    def test_scaling_with_grid_size(self):
        """Test that computation time scales reasonably."""
        from src.core.grid import Grid2D
        from src.core.constants import PhysicalConstants
        from src.core.state import AtmosphericState
        from src.solvers.shallow_water import ShallowWaterSolver
        import time
        
        times = []
        sizes = [16, 32]  # Small sizes for unit test
        
        for n in sizes:
            grid = Grid2D(nx=n, ny=n, dx=1000.0, dy=1000.0)
            constants = PhysicalConstants()
            state = AtmosphericState(grid)
            state.h[:] = 1000.0
            
            solver = ShallowWaterSolver(
                grid=grid,
                constants=constants,
                use_gpu=False
            )
            
            start = time.perf_counter()
            for _ in range(10):
                state = solver.step(state, 0.5)
            elapsed = time.perf_counter() - start
            
            times.append(elapsed)
        
        # Larger grid should take more time (but not excessively)
        # 32x32 has 4x more points than 16x16
        ratio = times[1] / times[0]
        self.assertLess(ratio, 10)  # Should scale less than 10x


if __name__ == '__main__':
    unittest.main()
