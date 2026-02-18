"""
Animation utilities for weather simulation.

This module provides functions for creating animations
of atmospheric simulation results.
"""

import numpy as np
from typing import Optional, Tuple, List, Callable
import os

# Try to import matplotlib with animation support
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def create_animation(
    states: List,
    field_name: str = 'h',
    output_path: str = "animation.gif",
    fps: int = 10,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    title_template: str = "{field} at t={time:.1f}s",
    dpi: int = 100
) -> str:
    """
    Create animation from list of states.
    
    Args:
        states: List of (time, AtmosphericState) tuples
        field_name: Field to animate ('h', 'u', 'v', 'speed', 'vorticity')
        output_path: Output file path (.gif or .mp4)
        fps: Frames per second
        figsize: Figure size
        cmap: Colormap
        vmin, vmax: Color scale limits (auto if None)
        title_template: Title format string
        dpi: Resolution
        
    Returns:
        Path to output file
    """
    if not MATPLOTLIB_AVAILABLE:
        raise RuntimeError("Matplotlib is required for animations")
    
    # Extract field data from states
    times = [t for t, _ in states]
    
    def get_field(state, name):
        if name == 'h':
            return state.h
        elif name == 'u':
            return state.u
        elif name == 'v':
            return state.v
        elif name == 'speed':
            return state.speed
        elif name == 'vorticity':
            return state.vorticity
        elif name == 'energy':
            return state.total_energy
        else:
            return state.h
    
    fields = [get_field(s, field_name) for _, s in states]
    
    # Determine color limits
    if vmin is None:
        vmin = min(np.min(f) for f in fields)
    if vmax is None:
        vmax = max(np.max(f) for f in fields)
    
    # Handle symmetric colormaps
    if field_name in ['u', 'v', 'vorticity']:
        vabs = max(abs(vmin), abs(vmax))
        vmin, vmax = -vabs, vabs
        cmap = 'RdBu_r'
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Get extent from first state
    _, first_state = states[0]
    extent_km = (
        first_state.grid.x_origin / 1000,
        (first_state.grid.x_origin + first_state.grid.Lx) / 1000,
        first_state.grid.y_origin / 1000,
        (first_state.grid.y_origin + first_state.grid.Ly) / 1000
    )
    
    # Initial plot
    im = ax.imshow(
        fields[0], origin='lower', cmap=cmap,
        vmin=vmin, vmax=vmax, extent=extent_km,
        aspect='equal'
    )
    ax.set_xlabel('x (km)')
    ax.set_ylabel('y (km)')
    title = ax.set_title(title_template.format(field=field_name, time=times[0]))
    plt.colorbar(im, ax=ax, shrink=0.8)
    
    def update(frame):
        im.set_array(fields[frame])
        title.set_text(title_template.format(field=field_name, time=times[frame]))
        return [im, title]
    
    # Create animation
    anim = FuncAnimation(
        fig, update, frames=len(fields),
        interval=1000 // fps, blit=True
    )
    
    # Save animation
    if output_path.endswith('.mp4'):
        try:
            writer = FFMpegWriter(fps=fps)
            anim.save(output_path, writer=writer, dpi=dpi)
        except Exception as e:
            print(f"FFmpeg not available, saving as GIF: {e}")
            output_path = output_path.replace('.mp4', '.gif')
            writer = PillowWriter(fps=fps)
            anim.save(output_path, writer=writer, dpi=dpi)
    else:
        writer = PillowWriter(fps=fps)
        anim.save(output_path, writer=writer, dpi=dpi)
    
    plt.close(fig)
    
    return output_path


class AnimationRecorder:
    """
    Class for recording simulation frames during runtime.
    
    Records frames incrementally during simulation for later
    assembly into an animation.
    """
    
    def __init__(
        self,
        output_dir: str = "data/output/frames",
        field_name: str = "h",
        cmap: str = "viridis",
        figsize: Tuple[int, int] = (10, 8),
        dpi: int = 100
    ):
        """
        Initialize the animation recorder.
        
        Args:
            output_dir: Directory for frame files
            field_name: Field to record
            cmap: Colormap
            figsize: Figure size
            dpi: Resolution
        """
        self.output_dir = output_dir
        self.field_name = field_name
        self.cmap = cmap
        self.figsize = figsize
        self.dpi = dpi
        
        os.makedirs(output_dir, exist_ok=True)
        
        self.frame_count = 0
        self.frame_paths: List[str] = []
        self._vmin = None
        self._vmax = None
    
    def record_frame(
        self,
        state,
        auto_range: bool = True
    ) -> str:
        """
        Record a frame from the current state.
        
        Args:
            state: AtmosphericState object
            auto_range: Auto-adjust color range
            
        Returns:
            Path to saved frame
        """
        if not MATPLOTLIB_AVAILABLE:
            return ""
        
        # Get field
        if self.field_name == 'h':
            field = state.h
        elif self.field_name == 'u':
            field = state.u
        elif self.field_name == 'v':
            field = state.v
        elif self.field_name == 'speed':
            field = state.speed
        elif self.field_name == 'vorticity':
            field = state.vorticity
        else:
            field = state.h
        
        # Update range
        if auto_range:
            fmin, fmax = np.min(field), np.max(field)
            if self._vmin is None:
                self._vmin, self._vmax = fmin, fmax
            else:
                self._vmin = min(self._vmin, fmin)
                self._vmax = max(self._vmax, fmax)
        
        # Create figure
        fig, ax = plt.subplots(figsize=self.figsize)
        
        extent_km = (
            state.grid.x_origin / 1000,
            (state.grid.x_origin + state.grid.Lx) / 1000,
            state.grid.y_origin / 1000,
            (state.grid.y_origin + state.grid.Ly) / 1000
        )
        
        cmap = self.cmap
        vmin, vmax = self._vmin, self._vmax
        
        # Symmetric scale for velocity/vorticity
        if self.field_name in ['u', 'v', 'vorticity']:
            vabs = max(abs(vmin), abs(vmax))
            vmin, vmax = -vabs, vabs
            cmap = 'RdBu_r'
        
        im = ax.imshow(
            field, origin='lower', cmap=cmap,
            vmin=vmin, vmax=vmax, extent=extent_km,
            aspect='equal'
        )
        ax.set_xlabel('x (km)')
        ax.set_ylabel('y (km)')
        ax.set_title(f'{self.field_name} at t={state.time:.1f}s')
        plt.colorbar(im, ax=ax, shrink=0.8)
        
        # Save frame
        frame_path = os.path.join(
            self.output_dir,
            f"frame_{self.frame_count:06d}.png"
        )
        fig.savefig(frame_path, dpi=self.dpi, bbox_inches='tight')
        plt.close(fig)
        
        self.frame_paths.append(frame_path)
        self.frame_count += 1
        
        return frame_path
    
    def compile_animation(
        self,
        output_path: str = "animation.gif",
        fps: int = 10
    ) -> str:
        """
        Compile recorded frames into animation.
        
        Args:
            output_path: Output file path
            fps: Frames per second
            
        Returns:
            Path to output file
        """
        if not MATPLOTLIB_AVAILABLE or len(self.frame_paths) == 0:
            return ""
        
        try:
            from PIL import Image
            
            # Load frames
            images = [Image.open(fp) for fp in self.frame_paths]
            
            # Save as GIF
            if output_path.endswith('.gif'):
                images[0].save(
                    output_path,
                    save_all=True,
                    append_images=images[1:],
                    duration=1000 // fps,
                    loop=0
                )
            else:
                # Try to save as MP4 using imageio
                try:
                    import imageio
                    writer = imageio.get_writer(output_path, fps=fps)
                    for img in images:
                        writer.append_data(np.array(img))
                    writer.close()
                except ImportError:
                    # Fall back to GIF
                    output_path = output_path.rsplit('.', 1)[0] + '.gif'
                    images[0].save(
                        output_path,
                        save_all=True,
                        append_images=images[1:],
                        duration=1000 // fps,
                        loop=0
                    )
            
            return output_path
            
        except ImportError:
            print("PIL/Pillow required for animation compilation")
            return ""
    
    def cleanup_frames(self) -> None:
        """Delete temporary frame files."""
        for fp in self.frame_paths:
            try:
                os.remove(fp)
            except OSError:
                pass
        self.frame_paths = []
        self.frame_count = 0
