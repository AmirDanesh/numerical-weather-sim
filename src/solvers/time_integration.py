"""
Time integration schemes for atmospheric simulations.

This module provides various time integration methods including
explicit Runge-Kutta schemes for solving the atmospheric equations.
"""

from abc import ABC, abstractmethod
from typing import Tuple, Callable, Union
from enum import Enum
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.state import AtmosphericState


class IntegrationScheme(Enum):
    """Enumeration of time integration schemes."""
    EULER = "euler"
    RK2 = "rk2"
    RK4 = "rk4"
    LEAPFROG = "leapfrog"
    AB2 = "ab2"
    AB3 = "ab3"


# Type alias for tendency function
TendencyFunc = Callable[[AtmosphericState], Tuple[np.ndarray, np.ndarray, np.ndarray]]


class TimeIntegrator(ABC):
    """
    Abstract base class for time integration schemes.
    
    Time integrators advance the atmospheric state forward in time
    using the provided tendency function.
    """
    
    def __init__(self, tendency_func: TendencyFunc):
        """
        Initialize the time integrator.
        
        Args:
            tendency_func: Function that computes tendencies (dh/dt, du/dt, dv/dt)
        """
        self.tendency_func = tendency_func
        self._num_evaluations = 0
    
    @abstractmethod
    def step(self, state: AtmosphericState, dt: float) -> AtmosphericState:
        """
        Advance state by one time step.
        
        Args:
            state: Current atmospheric state
            dt: Time step (seconds)
            
        Returns:
            New state after time integration
        """
        pass
    
    @property
    def num_evaluations(self) -> int:
        """Number of tendency evaluations performed."""
        return self._num_evaluations
    
    def reset_statistics(self) -> None:
        """Reset integrator statistics."""
        self._num_evaluations = 0
    
    @property
    @abstractmethod
    def order(self) -> int:
        """Order of accuracy of the integration scheme."""
        pass
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the integration scheme."""
        pass


class EulerIntegrator(TimeIntegrator):
    """
    Forward Euler (1st-order) time integration.
    
    Simple but only first-order accurate. Requires small time steps
    for stability.
    
    Update formula:
        y(n+1) = y(n) + dt * f(y(n))
    """
    
    @property
    def order(self) -> int:
        return 1
    
    @property
    def name(self) -> str:
        return "Forward Euler"
    
    def step(self, state: AtmosphericState, dt: float) -> AtmosphericState:
        """Advance state using forward Euler."""
        dh_dt, du_dt, dv_dt = self.tendency_func(state)
        self._num_evaluations += 1
        
        new_state = state.copy()
        new_state.h = state.h + dt * dh_dt
        new_state.u = state.u + dt * du_dt
        new_state.v = state.v + dt * dv_dt
        new_state.time = state.time + dt
        
        return new_state


class RK2Integrator(TimeIntegrator):
    """
    2nd-order Runge-Kutta (Heun's method) time integration.
    
    Also known as the improved Euler or Heun method. Second-order
    accurate with good stability properties.
    
    Update formula:
        k1 = f(y(n))
        k2 = f(y(n) + dt * k1)
        y(n+1) = y(n) + dt/2 * (k1 + k2)
    """
    
    @property
    def order(self) -> int:
        return 2
    
    @property
    def name(self) -> str:
        return "RK2 (Heun)"
    
    def step(self, state: AtmosphericState, dt: float) -> AtmosphericState:
        """Advance state using RK2."""
        # Stage 1
        k1_h, k1_u, k1_v = self.tendency_func(state)
        self._num_evaluations += 1
        
        # Intermediate state
        state1 = state.copy()
        state1.h = state.h + dt * k1_h
        state1.u = state.u + dt * k1_u
        state1.v = state.v + dt * k1_v
        state1.time = state.time + dt
        
        # Stage 2
        k2_h, k2_u, k2_v = self.tendency_func(state1)
        self._num_evaluations += 1
        
        # Final update
        new_state = state.copy()
        new_state.h = state.h + 0.5 * dt * (k1_h + k2_h)
        new_state.u = state.u + 0.5 * dt * (k1_u + k2_u)
        new_state.v = state.v + 0.5 * dt * (k1_v + k2_v)
        new_state.time = state.time + dt
        
        return new_state


class RK4Integrator(TimeIntegrator):
    """
    4th-order Runge-Kutta time integration.
    
    The classic RK4 scheme, offering fourth-order accuracy with
    excellent stability properties for a wide range of problems.
    
    Update formula:
        k1 = f(y(n))
        k2 = f(y(n) + dt/2 * k1)
        k3 = f(y(n) + dt/2 * k2)
        k4 = f(y(n) + dt * k3)
        y(n+1) = y(n) + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    """
    
    @property
    def order(self) -> int:
        return 4
    
    @property
    def name(self) -> str:
        return "RK4 (Classical)"
    
    def step(self, state: AtmosphericState, dt: float) -> AtmosphericState:
        """Advance state using RK4."""
        # Stage 1
        k1_h, k1_u, k1_v = self.tendency_func(state)
        self._num_evaluations += 1
        
        # Stage 2
        state1 = state.copy()
        state1.h = state.h + 0.5 * dt * k1_h
        state1.u = state.u + 0.5 * dt * k1_u
        state1.v = state.v + 0.5 * dt * k1_v
        state1.time = state.time + 0.5 * dt
        
        k2_h, k2_u, k2_v = self.tendency_func(state1)
        self._num_evaluations += 1
        
        # Stage 3
        state2 = state.copy()
        state2.h = state.h + 0.5 * dt * k2_h
        state2.u = state.u + 0.5 * dt * k2_u
        state2.v = state.v + 0.5 * dt * k2_v
        state2.time = state.time + 0.5 * dt
        
        k3_h, k3_u, k3_v = self.tendency_func(state2)
        self._num_evaluations += 1
        
        # Stage 4
        state3 = state.copy()
        state3.h = state.h + dt * k3_h
        state3.u = state.u + dt * k3_u
        state3.v = state.v + dt * k3_v
        state3.time = state.time + dt
        
        k4_h, k4_u, k4_v = self.tendency_func(state3)
        self._num_evaluations += 1
        
        # Final update
        new_state = state.copy()
        new_state.h = state.h + (dt / 6.0) * (k1_h + 2*k2_h + 2*k3_h + k4_h)
        new_state.u = state.u + (dt / 6.0) * (k1_u + 2*k2_u + 2*k3_u + k4_u)
        new_state.v = state.v + (dt / 6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v)
        new_state.time = state.time + dt
        
        return new_state


class LeapfrogIntegrator(TimeIntegrator):
    """
    Leapfrog (2nd-order centered) time integration.
    
    A popular scheme in atmospheric modeling due to its good
    energy conservation properties. Requires special handling
    for the first step and periodic time filtering.
    
    Update formula:
        y(n+1) = y(n-1) + 2*dt * f(y(n))
    """
    
    def __init__(self, tendency_func: TendencyFunc, robert_filter: float = 0.1):
        """
        Initialize leapfrog integrator.
        
        Args:
            tendency_func: Function computing tendencies
            robert_filter: Robert-Asselin filter coefficient (0 to disable)
        """
        super().__init__(tendency_func)
        self.robert_filter = robert_filter
        self._prev_state = None
        self._is_first_step = True
    
    @property
    def order(self) -> int:
        return 2
    
    @property
    def name(self) -> str:
        return "Leapfrog"
    
    def step(self, state: AtmosphericState, dt: float) -> AtmosphericState:
        """Advance state using leapfrog scheme."""
        if self._is_first_step or self._prev_state is None:
            # Use Euler for first step
            dh_dt, du_dt, dv_dt = self.tendency_func(state)
            self._num_evaluations += 1
            
            new_state = state.copy()
            new_state.h = state.h + dt * dh_dt
            new_state.u = state.u + dt * du_dt
            new_state.v = state.v + dt * dv_dt
            new_state.time = state.time + dt
            
            self._prev_state = state.copy()
            self._is_first_step = False
            return new_state
        
        # Leapfrog step
        dh_dt, du_dt, dv_dt = self.tendency_func(state)
        self._num_evaluations += 1
        
        new_state = state.copy()
        new_state.h = self._prev_state.h + 2 * dt * dh_dt
        new_state.u = self._prev_state.u + 2 * dt * du_dt
        new_state.v = self._prev_state.v + 2 * dt * dv_dt
        new_state.time = state.time + dt
        
        # Apply Robert-Asselin filter to prevent time splitting
        if self.robert_filter > 0:
            nu = self.robert_filter
            state.h = state.h + nu * (self._prev_state.h - 2*state.h + new_state.h)
            state.u = state.u + nu * (self._prev_state.u - 2*state.u + new_state.u)
            state.v = state.v + nu * (self._prev_state.v - 2*state.v + new_state.v)
        
        self._prev_state = state.copy()
        return new_state
    
    def reset(self) -> None:
        """Reset leapfrog state (for restarts)."""
        self._prev_state = None
        self._is_first_step = True


class AdamsBashforthIntegrator(TimeIntegrator):
    """
    Adams-Bashforth multi-step time integration.
    
    Uses previous time levels to achieve higher-order accuracy
    with only one tendency evaluation per step.
    
    AB2 formula:
        y(n+1) = y(n) + dt * (3/2 * f(n) - 1/2 * f(n-1))
    
    AB3 formula:
        y(n+1) = y(n) + dt * (23/12 * f(n) - 16/12 * f(n-1) + 5/12 * f(n-2))
    """
    
    def __init__(self, tendency_func: TendencyFunc, order: int = 2):
        """
        Initialize Adams-Bashforth integrator.
        
        Args:
            tendency_func: Function computing tendencies
            order: Order of the AB scheme (2 or 3)
        """
        super().__init__(tendency_func)
        self._ab_order = min(max(order, 2), 3)
        self._tendency_history = []
    
    @property
    def order(self) -> int:
        return self._ab_order
    
    @property
    def name(self) -> str:
        return f"Adams-Bashforth (AB{self._ab_order})"
    
    def step(self, state: AtmosphericState, dt: float) -> AtmosphericState:
        """Advance state using Adams-Bashforth scheme."""
        # Compute current tendency
        dh_dt, du_dt, dv_dt = self.tendency_func(state)
        self._num_evaluations += 1
        
        current_tendency = (dh_dt, du_dt, dv_dt)
        
        # Store tendency history
        self._tendency_history.append(current_tendency)
        if len(self._tendency_history) > self._ab_order:
            self._tendency_history.pop(0)
        
        new_state = state.copy()
        
        if len(self._tendency_history) == 1:
            # Forward Euler for first step
            new_state.h = state.h + dt * dh_dt
            new_state.u = state.u + dt * du_dt
            new_state.v = state.v + dt * dv_dt
        elif len(self._tendency_history) == 2:
            # AB2
            t0_h, t0_u, t0_v = self._tendency_history[1]
            t1_h, t1_u, t1_v = self._tendency_history[0]
            new_state.h = state.h + dt * (1.5 * t0_h - 0.5 * t1_h)
            new_state.u = state.u + dt * (1.5 * t0_u - 0.5 * t1_u)
            new_state.v = state.v + dt * (1.5 * t0_v - 0.5 * t1_v)
        else:
            # AB3
            t0_h, t0_u, t0_v = self._tendency_history[2]
            t1_h, t1_u, t1_v = self._tendency_history[1]
            t2_h, t2_u, t2_v = self._tendency_history[0]
            c0, c1, c2 = 23/12, -16/12, 5/12
            new_state.h = state.h + dt * (c0 * t0_h + c1 * t1_h + c2 * t2_h)
            new_state.u = state.u + dt * (c0 * t0_u + c1 * t1_u + c2 * t2_u)
            new_state.v = state.v + dt * (c0 * t0_v + c1 * t1_v + c2 * t2_v)
        
        new_state.time = state.time + dt
        return new_state
    
    def reset(self) -> None:
        """Reset integrator history."""
        self._tendency_history = []


def create_integrator(
    scheme: str,
    tendency_func: TendencyFunc,
    **kwargs
) -> TimeIntegrator:
    """
    Factory function to create time integrators.
    
    Args:
        scheme: Name of integration scheme ('euler', 'rk2', 'rk4', 'leapfrog', 'ab2', 'ab3')
        tendency_func: Function computing tendencies
        **kwargs: Additional arguments for specific integrators
        
    Returns:
        TimeIntegrator instance
    """
    scheme_lower = scheme.lower()
    
    if scheme_lower == 'euler':
        return EulerIntegrator(tendency_func)
    elif scheme_lower == 'rk2':
        return RK2Integrator(tendency_func)
    elif scheme_lower == 'rk4':
        return RK4Integrator(tendency_func)
    elif scheme_lower == 'leapfrog':
        robert_filter = kwargs.get('robert_filter', 0.1)
        return LeapfrogIntegrator(tendency_func, robert_filter)
    elif scheme_lower in ['ab2', 'adams_bashforth2']:
        return AdamsBashforthIntegrator(tendency_func, order=2)
    elif scheme_lower in ['ab3', 'adams_bashforth3']:
        return AdamsBashforthIntegrator(tendency_func, order=3)
    else:
        raise ValueError(f"Unknown time integration scheme: {scheme}")


class SimpleTimeIntegrator:
    """
    Simple time integrator for generic ODE integration.
    
    This class provides a simple interface for integrating
    arrays (not AtmosphericState objects).
    """
    
    def __init__(self, scheme: IntegrationScheme = IntegrationScheme.RK4):
        """
        Initialize simple time integrator.
        
        Args:
            scheme: Integration scheme to use
        """
        self.scheme = scheme
    
    def step(self, rhs_func: Callable, y: np.ndarray, t: float, dt: float) -> np.ndarray:
        """
        Advance state by one time step.
        
        Args:
            rhs_func: Right-hand side function f(y, t)
            y: Current state
            t: Current time
            dt: Time step
            
        Returns:
            New state after time integration
        """
        if self.scheme == IntegrationScheme.EULER:
            return self._euler_step(rhs_func, y, t, dt)
        elif self.scheme == IntegrationScheme.RK2:
            return self._rk2_step(rhs_func, y, t, dt)
        elif self.scheme == IntegrationScheme.RK4:
            return self._rk4_step(rhs_func, y, t, dt)
        else:
            return self._rk4_step(rhs_func, y, t, dt)
    
    def _euler_step(self, f, y, t, dt):
        """Forward Euler step."""
        return y + dt * f(y, t)
    
    def _rk2_step(self, f, y, t, dt):
        """Heun's method (RK2) step."""
        k1 = f(y, t)
        k2 = f(y + dt * k1, t + dt)
        return y + 0.5 * dt * (k1 + k2)
    
    def _rk4_step(self, f, y, t, dt):
        """Classic RK4 step."""
        k1 = f(y, t)
        k2 = f(y + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(y + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = f(y + dt * k3, t + dt)
        return y + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)


# Re-export TimeIntegrator as compatible name
TimeIntegrator_Simple = SimpleTimeIntegrator
