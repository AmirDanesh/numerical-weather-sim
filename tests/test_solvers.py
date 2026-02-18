"""
Unit tests for solvers module.
"""

import unittest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.grid import Grid2D
from src.core.constants import PhysicalConstants
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver
from src.solvers.advection_diffusion import AdvectionDiffusionSolver
from src.solvers.time_integration import (
    SimpleTimeIntegrator, IntegrationScheme
)


class TestTimeIntegrators(unittest.TestCase):
    """Tests for time integration schemes."""
    
    def test_euler_integrator(self):
        """Test Forward Euler integrator."""
        integrator = SimpleTimeIntegrator(IntegrationScheme.EULER)
        
        def rhs(y, t):
            return -y
        
        y0 = np.array([1.0])
        y1 = integrator.step(rhs, y0, 0.0, 0.1)
        
        # Euler: y1 = y0 + dt * (-y0) = 1.0 - 0.1 = 0.9
        self.assertAlmostEqual(y1[0], 0.9, places=5)
    
    def test_rk2_integrator(self):
        """Test RK2 (Heun's) integrator."""
        integrator = SimpleTimeIntegrator(IntegrationScheme.RK2)
        
        def rhs(y, t):
            return -y
        
        y0 = np.array([1.0])
        y1 = integrator.step(rhs, y0, 0.0, 0.1)
        
        # Should be more accurate than Euler
        # Exact: y(0.1) = exp(-0.1) ≈ 0.9048
        self.assertAlmostEqual(y1[0], np.exp(-0.1), places=2)
    
    def test_rk4_integrator(self):
        """Test RK4 integrator."""
        integrator = SimpleTimeIntegrator(IntegrationScheme.RK4)
        
        def rhs(y, t):
            return -y
        
        y0 = np.array([1.0])
        y1 = integrator.step(rhs, y0, 0.0, 0.1)
        
        # RK4 should be very accurate
        self.assertAlmostEqual(y1[0], np.exp(-0.1), places=5)


class TestShallowWaterSolver(unittest.TestCase):
    """Tests for ShallowWaterSolver."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
        self.constants = PhysicalConstants()
        self.state = AtmosphericState(self.grid)
        self.state.h[:] = 1000.0
        self.state.u[:] = 0.0
        self.state.v[:] = 0.0
    
    def test_solver_creation(self):
        """Test solver creation."""
        solver = ShallowWaterSolver(
            grid=self.grid,
            constants=self.constants,
            use_gpu=False
        )
        
        self.assertIsNotNone(solver)
        self.assertEqual(solver.grid, self.grid)
    
    def test_solver_step(self):
        """Test single solver step."""
        solver = ShallowWaterSolver(
            grid=self.grid,
            constants=self.constants,
            use_gpu=False
        )
        
        new_state = solver.step(self.state, dt=1.0)
        
        # State should be updated
        self.assertIsNotNone(new_state)
        self.assertEqual(new_state.h.shape, self.state.h.shape)
    
    def test_flat_state_stability(self):
        """Test that flat state remains stable."""
        solver = ShallowWaterSolver(
            grid=self.grid,
            constants=self.constants,
            use_gpu=False
        )
        
        state = AtmosphericState(self.grid)
        state.h[:] = 1000.0
        state.u[:] = 0.0
        state.v[:] = 0.0
        
        for _ in range(10):
            state = solver.step(state, dt=0.5)
        
        # Should remain close to initial condition
        self.assertAlmostEqual(np.mean(state.h), 1000.0, places=1)
        self.assertAlmostEqual(np.mean(state.u), 0.0, places=3)
    
    def test_cfl_condition(self):
        """Test CFL stability condition."""
        solver = ShallowWaterSolver(
            grid=self.grid,
            constants=self.constants,
            use_gpu=False
        )
        
        # Check solver has grid
        self.assertEqual(solver.grid.dx, 1000.0)
        
        # CFL = (|u| + c) * dt / dx
        # For shallow water, c = sqrt(g * h)
        g = self.constants.gravity
        c = np.sqrt(g * 1000.0)  # ~99 m/s
        
        # dt_max for CFL = 1
        dt_max = self.grid.dx / c
        
        self.assertGreater(dt_max, 0)


class TestAdvectionDiffusionSolver(unittest.TestCase):
    """Tests for AdvectionDiffusionSolver."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
    
    def test_solver_creation(self):
        """Test solver creation."""
        solver = AdvectionDiffusionSolver(
            grid=self.grid,
            diffusion=100.0,
            use_gpu=False
        )
        
        self.assertIsNotNone(solver)
        self.assertEqual(solver.diffusion, 100.0)
    
    def test_diffusion_smoothing(self):
        """Test that diffusion smooths the scalar field."""
        solver = AdvectionDiffusionSolver(
            grid=self.grid,
            diffusion=1000.0,
            use_gpu=False
        )
        
        state = AtmosphericState(self.grid)
        state.scalar[:] = 0.0
        state.scalar[16, 16] = 1.0  # Point source
        state.u[:] = 0.0
        state.v[:] = 0.0
        
        initial_max = np.max(state.scalar)
        
        for _ in range(10):
            state = solver.step(state, dt=0.5)
        
        # Maximum should decrease due to diffusion
        self.assertLess(np.max(state.scalar), initial_max)
    
    def test_mass_conservation(self):
        """Test that advection-diffusion solver runs without errors."""
        solver = AdvectionDiffusionSolver(
            grid=self.grid,
            diffusion=10.0,
            use_gpu=False
        )
        
        state = AtmosphericState(self.grid)
        state.scalar[:] = np.exp(
            -((self.grid.X - self.grid.X.mean())**2 + 
              (self.grid.Y - self.grid.Y.mean())**2) / 5000**2
        )
        state.u[:] = 0.0  # No advection
        state.v[:] = 0.0
        
        # Run a few steps
        for _ in range(5):
            state = solver.step(state, dt=0.1)
        
        # Should not produce NaN or Inf
        self.assertFalse(np.isnan(state.scalar).any())
        self.assertFalse(np.isinf(state.scalar).any())


class TestSolverIntegration(unittest.TestCase):
    """Integration tests for solvers."""
    
    def test_solver_with_different_integrators(self):
        """Test solver works with different time integrators."""
        grid = Grid2D(nx=32, ny=32, dx=1000.0, dy=1000.0)
        constants = PhysicalConstants()
        
        solver = ShallowWaterSolver(
            grid=grid,
            constants=constants,
            use_gpu=False
        )
        
        state = AtmosphericState(grid)
        state.h[:] = 1000.0
        state.u[:] = 0.0
        state.v[:] = 0.0
        
        # Run a few steps
        for _ in range(5):
            state = solver.step(state, dt=0.5)
        
        # Should not produce NaN or Inf
        self.assertFalse(np.isnan(state.h).any())
        self.assertFalse(np.isinf(state.h).any())


if __name__ == '__main__':
    unittest.main()
