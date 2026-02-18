"""
Plotting utilities for weather simulation visualization.

This module provides functions and classes for creating
publication-quality plots of atmospheric simulation data.
"""

import numpy as np
from typing import Optional, Tuple, List, Dict, Any
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
import matplotlib.cm as cm

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_field(
    field: np.ndarray,
    title: str = "",
    xlabel: str = "x (km)",
    ylabel: str = "y (km)",
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colorbar_label: str = "",
    figsize: Tuple[int, int] = (10, 8),
    extent: Optional[Tuple[float, float, float, float]] = None,
    save_path: Optional[str] = None,
    dpi: int = 150
) -> Tuple[Figure, Axes]:
    """
    Plot a 2D field with colorbar.
    
    Args:
        field: 2D numpy array to plot
        title: Plot title
        xlabel, ylabel: Axis labels
        cmap: Colormap name
        vmin, vmax: Color scale limits
        colorbar_label: Label for colorbar
        figsize: Figure size in inches
        extent: (xmin, xmax, ymin, ymax) for axis scaling
        save_path: Path to save figure (optional)
        dpi: Resolution for saved figure
        
    Returns:
        Tuple of (figure, axes)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if extent is not None:
        # Convert to km for display
        extent_km = (
            extent[0] / 1000, extent[1] / 1000,
            extent[2] / 1000, extent[3] / 1000
        )
        im = ax.imshow(
            field, origin='lower', cmap=cmap,
            vmin=vmin, vmax=vmax, extent=extent_km,
            aspect='equal'
        )
    else:
        im = ax.imshow(
            field, origin='lower', cmap=cmap,
            vmin=vmin, vmax=vmax, aspect='equal'
        )
    
    ax.set_title(title, fontsize=14)
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    if colorbar_label:
        cbar.set_label(colorbar_label, fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    
    return fig, ax


def plot_state(
    state,
    figsize: Tuple[int, int] = (16, 12),
    save_path: Optional[str] = None,
    dpi: int = 150
) -> Figure:
    """
    Plot all state variables in a multi-panel figure.
    
    Args:
        state: AtmosphericState object
        figsize: Figure size
        save_path: Path to save figure
        dpi: Resolution
        
    Returns:
        Figure object
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    extent = (
        state.grid.x_origin, state.grid.x_origin + state.grid.Lx,
        state.grid.y_origin, state.grid.y_origin + state.grid.Ly
    )
    extent_km = tuple(e / 1000 for e in extent)
    
    # Height field
    im0 = axes[0, 0].imshow(
        state.h, origin='lower', cmap='Blues',
        extent=extent_km, aspect='equal'
    )
    axes[0, 0].set_title(f'Height (m)\nt = {state.time:.1f}s')
    plt.colorbar(im0, ax=axes[0, 0], shrink=0.7)
    
    # U velocity
    vmax_u = max(abs(np.min(state.u)), abs(np.max(state.u)))
    im1 = axes[0, 1].imshow(
        state.u, origin='lower', cmap='RdBu_r',
        vmin=-vmax_u, vmax=vmax_u,
        extent=extent_km, aspect='equal'
    )
    axes[0, 1].set_title('U velocity (m/s)')
    plt.colorbar(im1, ax=axes[0, 1], shrink=0.7)
    
    # V velocity
    vmax_v = max(abs(np.min(state.v)), abs(np.max(state.v)))
    im2 = axes[0, 2].imshow(
        state.v, origin='lower', cmap='RdBu_r',
        vmin=-vmax_v, vmax=vmax_v,
        extent=extent_km, aspect='equal'
    )
    axes[0, 2].set_title('V velocity (m/s)')
    plt.colorbar(im2, ax=axes[0, 2], shrink=0.7)
    
    # Speed
    im3 = axes[1, 0].imshow(
        state.speed, origin='lower', cmap='hot',
        extent=extent_km, aspect='equal'
    )
    axes[1, 0].set_title('Speed (m/s)')
    plt.colorbar(im3, ax=axes[1, 0], shrink=0.7)
    
    # Vorticity
    vorticity = state.vorticity
    vmax_vort = max(abs(np.min(vorticity)), abs(np.max(vorticity)))
    im4 = axes[1, 1].imshow(
        vorticity, origin='lower', cmap='RdBu_r',
        vmin=-vmax_vort, vmax=vmax_vort,
        extent=extent_km, aspect='equal'
    )
    axes[1, 1].set_title('Vorticity (1/s)')
    plt.colorbar(im4, ax=axes[1, 1], shrink=0.7)
    
    # Total energy
    im5 = axes[1, 2].imshow(
        state.total_energy, origin='lower', cmap='plasma',
        extent=extent_km, aspect='equal'
    )
    axes[1, 2].set_title('Total energy (J/m²)')
    plt.colorbar(im5, ax=axes[1, 2], shrink=0.7)
    
    for ax in axes.flat:
        ax.set_xlabel('x (km)')
        ax.set_ylabel('y (km)')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    
    return fig


def plot_vector_field(
    u: np.ndarray,
    v: np.ndarray,
    background: Optional[np.ndarray] = None,
    skip: int = 10,
    scale: float = 1.0,
    title: str = "",
    cmap: str = "viridis",
    figsize: Tuple[int, int] = (10, 8),
    extent: Optional[Tuple[float, float, float, float]] = None,
    save_path: Optional[str] = None,
    dpi: int = 150
) -> Tuple[Figure, Axes]:
    """
    Plot vector field with optional background scalar.
    
    Args:
        u, v: Velocity components
        background: Background scalar field (optional)
        skip: Skip every N points for arrows
        scale: Arrow scale factor
        title: Plot title
        cmap: Colormap for background
        figsize: Figure size
        extent: Domain extent
        save_path: Path to save figure
        dpi: Resolution
        
    Returns:
        Tuple of (figure, axes)
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ny, nx = u.shape
    
    if extent is not None:
        extent_km = (
            extent[0] / 1000, extent[1] / 1000,
            extent[2] / 1000, extent[3] / 1000
        )
        x = np.linspace(extent_km[0], extent_km[1], nx)
        y = np.linspace(extent_km[2], extent_km[3], ny)
    else:
        x = np.arange(nx)
        y = np.arange(ny)
        extent_km = (0, nx, 0, ny)
    
    # Background
    if background is not None:
        im = ax.imshow(
            background, origin='lower', cmap=cmap,
            extent=extent_km, aspect='equal', alpha=0.8
        )
        plt.colorbar(im, ax=ax, shrink=0.7)
    
    # Vector field (subsampled)
    X, Y = np.meshgrid(x[::skip], y[::skip])
    U = u[::skip, ::skip]
    V = v[::skip, ::skip]
    
    speed = np.sqrt(U**2 + V**2)
    ax.quiver(
        X, Y, U, V, speed,
        cmap='coolwarm', scale=scale, alpha=0.8
    )
    
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('x (km)', fontsize=12)
    ax.set_ylabel('y (km)', fontsize=12)
    ax.set_xlim(extent_km[0], extent_km[1])
    ax.set_ylim(extent_km[2], extent_km[3])
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    
    return fig, ax


def plot_diagnostics(
    diagnostics: List[Dict],
    figsize: Tuple[int, int] = (14, 10),
    save_path: Optional[str] = None,
    dpi: int = 150
) -> Figure:
    """
    Plot time series of diagnostic quantities.
    
    Args:
        diagnostics: List of diagnostic dictionaries
        figsize: Figure size
        save_path: Path to save figure
        dpi: Resolution
        
    Returns:
        Figure object
    """
    fig, axes = plt.subplots(2, 3, figsize=figsize)
    
    times = [d['time'] for d in diagnostics]
    
    # Total mass
    mass = [d['total_mass'] for d in diagnostics]
    axes[0, 0].plot(times, mass, 'b-', linewidth=2)
    axes[0, 0].set_title('Total Mass')
    axes[0, 0].set_xlabel('Time (s)')
    axes[0, 0].set_ylabel('Mass (kg)')
    axes[0, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    
    # Total energy
    energy = [d['total_energy'] for d in diagnostics]
    axes[0, 1].plot(times, energy, 'r-', linewidth=2)
    axes[0, 1].set_title('Total Energy')
    axes[0, 1].set_xlabel('Time (s)')
    axes[0, 1].set_ylabel('Energy (J)')
    axes[0, 1].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    
    # Energy change (normalized)
    energy_change = [(e - energy[0]) / energy[0] * 100 for e in energy]
    axes[0, 2].plot(times, energy_change, 'g-', linewidth=2)
    axes[0, 2].set_title('Energy Change')
    axes[0, 2].set_xlabel('Time (s)')
    axes[0, 2].set_ylabel('Change (%)')
    axes[0, 2].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Enstrophy
    enstrophy = [d['total_enstrophy'] for d in diagnostics]
    axes[1, 0].plot(times, enstrophy, 'm-', linewidth=2)
    axes[1, 0].set_title('Total Enstrophy')
    axes[1, 0].set_xlabel('Time (s)')
    axes[1, 0].set_ylabel('Enstrophy')
    axes[1, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0, 0))
    
    # Max speed
    max_speed = [d['max_speed'] for d in diagnostics]
    axes[1, 1].plot(times, max_speed, 'c-', linewidth=2)
    axes[1, 1].set_title('Maximum Speed')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Speed (m/s)')
    
    # Max vorticity
    max_vort = [d['max_vorticity'] for d in diagnostics]
    axes[1, 2].plot(times, max_vort, 'orange', linewidth=2)
    axes[1, 2].set_title('Maximum |Vorticity|')
    axes[1, 2].set_xlabel('Time (s)')
    axes[1, 2].set_ylabel('Vorticity (1/s)')
    
    for ax in axes.flat:
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
    
    return fig


class SimulationPlotter:
    """
    Class for managing simulation visualization.
    
    Provides methods for real-time plotting and saving
    figures during simulation runs.
    """
    
    def __init__(
        self,
        output_dir: str = "data/output/figures",
        figsize: Tuple[int, int] = (12, 10),
        dpi: int = 150,
        cmap: str = "viridis"
    ):
        """
        Initialize the plotter.
        
        Args:
            output_dir: Directory for saving figures
            figsize: Default figure size
            dpi: Resolution for saved figures
            cmap: Default colormap
        """
        self.output_dir = output_dir
        self.figsize = figsize
        self.dpi = dpi
        self.cmap = cmap
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Diagnostics storage
        self.diagnostics_history: List[Dict] = []
    
    def plot_state(
        self,
        state,
        filename: Optional[str] = None
    ) -> None:
        """
        Plot and save the current state.
        
        Args:
            state: AtmosphericState object
            filename: Output filename (auto-generated if None)
        """
        if filename is None:
            filename = f"state_t{state.time:08.1f}.png"
        
        save_path = os.path.join(self.output_dir, filename)
        plot_state(state, figsize=self.figsize, save_path=save_path, dpi=self.dpi)
    
    def plot_field(
        self,
        field: np.ndarray,
        name: str,
        time: float,
        **kwargs
    ) -> None:
        """
        Plot and save a single field.
        
        Args:
            field: Field array
            name: Field name
            time: Current simulation time
            **kwargs: Additional plotting arguments
        """
        filename = f"{name}_t{time:08.1f}.png"
        save_path = os.path.join(self.output_dir, filename)
        
        plot_field(
            field,
            title=f"{name} at t={time:.1f}s",
            save_path=save_path,
            figsize=self.figsize,
            dpi=self.dpi,
            cmap=self.cmap,
            **kwargs
        )
    
    def add_diagnostics(self, diag: Dict) -> None:
        """Add diagnostic data point to history."""
        self.diagnostics_history.append(diag.copy())
    
    def plot_diagnostics_history(self) -> None:
        """Plot accumulated diagnostics."""
        if len(self.diagnostics_history) < 2:
            return
        
        save_path = os.path.join(self.output_dir, "diagnostics.png")
        plot_diagnostics(
            self.diagnostics_history,
            save_path=save_path,
            dpi=self.dpi
        )
    
    def save_diagnostics_csv(self) -> None:
        """Save diagnostics to CSV file."""
        if len(self.diagnostics_history) == 0:
            return
        
        import csv
        save_path = os.path.join(self.output_dir, "diagnostics.csv")
        
        with open(save_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.diagnostics_history[0].keys())
            writer.writeheader()
            writer.writerows(self.diagnostics_history)
    
    def clear_history(self) -> None:
        """Clear diagnostics history."""
        self.diagnostics_history = []


class WeatherPlotter:
    """
    Simple plotter class for weather visualization.
    
    Provides easy-to-use methods for plotting atmospheric
    state variables.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (10, 8)):
        """
        Initialize the weather plotter.
        
        Args:
            figsize: Default figure size
        """
        self.figsize = figsize
    
    def plot_height_field(
        self,
        state,
        title: str = "Height Field",
        cmap: str = "Blues"
    ) -> Figure:
        """
        Plot the height field from a state.
        
        Args:
            state: AtmosphericState object
            title: Plot title
            cmap: Colormap
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        im = ax.imshow(state.h, cmap=cmap, aspect='equal', origin='lower')
        ax.set_title(title)
        ax.set_xlabel('X (grid points)')
        ax.set_ylabel('Y (grid points)')
        plt.colorbar(im, ax=ax, label='Height (m)')
        
        return fig
    
    def plot_velocity_field(
        self,
        state,
        title: str = "Velocity Field",
        skip: int = 8
    ) -> Figure:
        """
        Plot the velocity field with arrows.
        
        Args:
            state: AtmosphericState object
            title: Plot title
            skip: Skip factor for arrow spacing
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Velocity magnitude as background
        speed = np.sqrt(state.u**2 + state.v**2)
        im = ax.imshow(speed, cmap='hot', aspect='equal', origin='lower')
        plt.colorbar(im, ax=ax, label='Speed (m/s)')
        
        # Quiver arrows
        ny, nx = state.u.shape
        x = np.arange(0, nx, skip)
        y = np.arange(0, ny, skip)
        X, Y = np.meshgrid(x, y)
        
        ax.quiver(
            X, Y,
            state.u[::skip, ::skip],
            state.v[::skip, ::skip],
            color='white', alpha=0.8
        )
        
        ax.set_title(title)
        ax.set_xlabel('X (grid points)')
        ax.set_ylabel('Y (grid points)')
        
        return fig
