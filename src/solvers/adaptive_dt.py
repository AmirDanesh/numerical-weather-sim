"""
Adaptive time stepping for weather simulation.

This module provides adaptive time step controllers
based on CFL condition and error estimation.
"""

import numpy as np
from typing import Tuple, Optional, Callable
from dataclasses import dataclass


@dataclass
class AdaptiveTimeStepConfig:
    """Configuration for adaptive time stepping."""
    
    dt_min: float = 0.001       # Minimum time step
    dt_max: float = 100.0       # Maximum time step
    cfl_target: float = 0.5     # Target CFL number
    cfl_max: float = 0.9        # Maximum CFL number
    safety_factor: float = 0.9  # Safety factor for dt adjustment
    growth_factor: float = 1.2  # Maximum dt growth per step
    shrink_factor: float = 0.5  # Minimum dt shrink per step


class AdaptiveTimeController:
    """
    Adaptive time step controller based on CFL condition.
    
    Automatically adjusts the time step to maintain numerical
    stability while maximizing efficiency.
    """
    
    def __init__(
        self,
        config: Optional[AdaptiveTimeStepConfig] = None,
        compute_wave_speed: Optional[Callable] = None
    ):
        """
        Initialize adaptive time controller.
        
        Args:
            config: Adaptive time step configuration
            compute_wave_speed: Function to compute wave speed from state
        """
        self.config = config or AdaptiveTimeStepConfig()
        self.compute_wave_speed = compute_wave_speed
        
        # Statistics
        self._step_count = 0
        self._dt_history = []
        self._cfl_history = []
        self._rejected_steps = 0
    
    def compute_cfl(
        self,
        state,
        dt: float,
        dx: float,
        dy: float,
        gravity: float = 9.81
    ) -> float:
        """
        Compute CFL number for shallow water equations.
        
        CFL = (c + |u| + |v|) * dt / dx
        
        Args:
            state: Atmospheric state
            dt: Current time step
            dx: Grid spacing x
            dy: Grid spacing y
            gravity: Gravitational acceleration
            
        Returns:
            CFL number
        """
        # Wave speed for shallow water
        c = np.sqrt(gravity * np.abs(state.h))
        
        # Maximum velocity
        u_max = np.max(np.abs(state.u))
        v_max = np.max(np.abs(state.v))
        c_max = np.max(c)
        
        # CFL in each direction
        cfl_x = (c_max + u_max) * dt / dx
        cfl_y = (c_max + v_max) * dt / dy
        
        return max(cfl_x, cfl_y)
    
    def compute_optimal_dt(
        self,
        state,
        dx: float,
        dy: float,
        gravity: float = 9.81
    ) -> float:
        """
        Compute optimal time step based on CFL condition.
        
        Args:
            state: Current atmospheric state
            dx: Grid spacing x
            dy: Grid spacing y
            gravity: Gravitational acceleration
            
        Returns:
            Optimal time step
        """
        # Wave speed
        c = np.sqrt(gravity * np.max(np.abs(state.h)))
        u_max = np.max(np.abs(state.u))
        v_max = np.max(np.abs(state.v))
        
        # Maximum wave speed in each direction
        speed_x = c + u_max
        speed_y = c + v_max
        
        # Optimal dt for target CFL
        dt_x = self.config.cfl_target * dx / speed_x if speed_x > 0 else self.config.dt_max
        dt_y = self.config.cfl_target * dy / speed_y if speed_y > 0 else self.config.dt_max
        
        dt_opt = min(dt_x, dt_y) * self.config.safety_factor
        
        # Apply limits
        dt_opt = max(self.config.dt_min, min(self.config.dt_max, dt_opt))
        
        return dt_opt
    
    def adjust_dt(
        self,
        current_dt: float,
        state,
        dx: float,
        dy: float,
        gravity: float = 9.81
    ) -> Tuple[float, float, bool]:
        """
        Adjust time step based on current state.
        
        Args:
            current_dt: Current time step
            state: Atmospheric state
            dx: Grid spacing x
            dy: Grid spacing y
            gravity: Gravitational acceleration
            
        Returns:
            Tuple of (new_dt, cfl, should_reject_step)
        """
        # Compute CFL
        cfl = self.compute_cfl(state, current_dt, dx, dy, gravity)
        
        # Check if step should be rejected
        reject_step = cfl > self.config.cfl_max
        
        # Compute optimal dt
        dt_optimal = self.compute_optimal_dt(state, dx, dy, gravity)
        
        # Limit growth/shrink rate
        new_dt = current_dt
        if dt_optimal > current_dt:
            new_dt = min(dt_optimal, current_dt * self.config.growth_factor)
        else:
            new_dt = max(dt_optimal, current_dt * self.config.shrink_factor)
        
        # Apply limits
        new_dt = max(self.config.dt_min, min(self.config.dt_max, new_dt))
        
        # Update statistics
        self._step_count += 1
        self._dt_history.append(new_dt)
        self._cfl_history.append(cfl)
        if reject_step:
            self._rejected_steps += 1
        
        return new_dt, cfl, reject_step
    
    def get_statistics(self) -> dict:
        """
        Get time stepping statistics.
        
        Returns:
            Dictionary of statistics
        """
        if not self._dt_history:
            return {}
        
        return {
            'total_steps': self._step_count,
            'rejected_steps': self._rejected_steps,
            'acceptance_rate': 1 - self._rejected_steps / max(1, self._step_count),
            'dt_min': min(self._dt_history),
            'dt_max': max(self._dt_history),
            'dt_mean': np.mean(self._dt_history),
            'cfl_mean': np.mean(self._cfl_history),
            'cfl_max': max(self._cfl_history)
        }
    
    def reset_statistics(self):
        """Reset statistics."""
        self._step_count = 0
        self._dt_history = []
        self._cfl_history = []
        self._rejected_steps = 0


class ErrorBasedController:
    """
    Adaptive time stepping based on local error estimation.
    
    Uses embedded Runge-Kutta methods to estimate local
    truncation error and adjust time step accordingly.
    """
    
    def __init__(
        self,
        rtol: float = 1e-4,
        atol: float = 1e-8,
        dt_min: float = 1e-6,
        dt_max: float = 100.0,
        safety_factor: float = 0.9
    ):
        """
        Initialize error-based controller.
        
        Args:
            rtol: Relative tolerance
            atol: Absolute tolerance
            dt_min: Minimum time step
            dt_max: Maximum time step
            safety_factor: Safety factor
        """
        self.rtol = rtol
        self.atol = atol
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.safety_factor = safety_factor
    
    def estimate_error(
        self,
        y_high: np.ndarray,
        y_low: np.ndarray
    ) -> float:
        """
        Estimate local error from two solutions.
        
        Args:
            y_high: Higher-order solution
            y_low: Lower-order solution
            
        Returns:
            Normalized error estimate
        """
        # Compute tolerance
        scale = self.atol + self.rtol * np.maximum(np.abs(y_high), np.abs(y_low))
        
        # Normalized error
        error = np.sqrt(np.mean(((y_high - y_low) / scale) ** 2))
        
        return error
    
    def compute_new_dt(
        self,
        current_dt: float,
        error: float,
        order: int = 4
    ) -> Tuple[float, bool]:
        """
        Compute new time step based on error estimate.
        
        Args:
            current_dt: Current time step
            error: Normalized error estimate
            order: Order of the method
            
        Returns:
            Tuple of (new_dt, accept_step)
        """
        if error == 0:
            return min(current_dt * 2, self.dt_max), True
        
        # Optimal step size factor
        factor = self.safety_factor * (1 / error) ** (1 / (order + 1))
        
        # Limit factor
        factor = max(0.1, min(5.0, factor))
        
        new_dt = current_dt * factor
        new_dt = max(self.dt_min, min(self.dt_max, new_dt))
        
        accept = error <= 1.0
        
        return new_dt, accept


def run_with_adaptive_dt(
    solver,
    state,
    total_time: float,
    initial_dt: float,
    grid,
    callback: Optional[Callable] = None
) -> Tuple[object, list]:
    """
    Run simulation with adaptive time stepping.
    
    Args:
        solver: Numerical solver
        state: Initial state
        total_time: Total simulation time
        initial_dt: Initial time step
        grid: Computational grid
        callback: Optional callback function(state, t, dt)
        
    Returns:
        Tuple of (final_state, time_history)
    """
    controller = AdaptiveTimeController()
    
    current_time = 0.0
    dt = initial_dt
    history = []
    
    while current_time < total_time:
        # Adjust dt
        dt, cfl, reject = controller.adjust_dt(
            dt, state, grid.dx, grid.dy
        )
        
        # Make sure we don't overshoot
        if current_time + dt > total_time:
            dt = total_time - current_time
        
        # Take step
        state = solver.step(state, dt)
        current_time += dt
        
        # Record history
        history.append({
            'time': current_time,
            'dt': dt,
            'cfl': cfl
        })
        
        # Callback
        if callback is not None:
            callback(state, current_time, dt)
    
    return state, history
