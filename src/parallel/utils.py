"""
Utility functions for parallel computing.

This module provides utility functions for managing parallel
execution on CPU and GPU.
"""

import os
import sys
from typing import Dict, Tuple, Optional


def get_optimal_thread_count(scale_factor: float = 1.0) -> int:
    """
    Get optimal number of threads for parallel execution.
    
    Args:
        scale_factor: Factor to scale the thread count (0-1)
        
    Returns:
        Recommended number of threads
    """
    # Try to get CPU count
    try:
        import multiprocessing
        cpu_count = multiprocessing.cpu_count()
    except Exception:
        cpu_count = 4  # Default fallback
    
    # Scale down slightly to leave room for other processes
    optimal = max(1, int(cpu_count * scale_factor * 0.75))
    
    return optimal


def set_numba_threads(num_threads: int) -> None:
    """
    Set the number of threads for Numba parallel execution.
    
    Args:
        num_threads: Number of threads to use
    """
    try:
        import numba
        numba.set_num_threads(num_threads)
    except ImportError:
        pass


def get_numba_threads() -> int:
    """Get current Numba thread count."""
    try:
        import numba
        return numba.get_num_threads()
    except ImportError:
        return 1


def memory_info() -> Dict:
    """
    Get system memory information.
    
    Returns:
        Dictionary with memory statistics
    """
    result = {
        'cpu_available': True,
        'gpu_available': False,
        'gpu_memory_gb': 0.0,
        'system_memory_gb': 0.0
    }
    
    # System memory
    try:
        import psutil
        mem = psutil.virtual_memory()
        result['system_memory_gb'] = mem.total / (1024**3)
        result['system_memory_available_gb'] = mem.available / (1024**3)
    except ImportError:
        pass
    
    # GPU memory
    try:
        import cupy as cp
        mempool = cp.get_default_memory_pool()
        device = cp.cuda.Device()
        free_mem, total_mem = device.mem_info
        
        result['gpu_available'] = True
        result['gpu_memory_gb'] = total_mem / (1024**3)
        result['gpu_memory_free_gb'] = free_mem / (1024**3)
        result['gpu_memory_used_bytes'] = mempool.used_bytes()
    except ImportError:
        pass
    except Exception:
        pass
    
    return result


def estimate_memory_requirement(
    nx: int,
    ny: int,
    num_fields: int = 6,
    dtype: str = 'float64'
) -> float:
    """
    Estimate memory requirement for simulation.
    
    Args:
        nx, ny: Grid dimensions
        num_fields: Number of field arrays
        dtype: Data type string
        
    Returns:
        Estimated memory in MB
    """
    import numpy as np
    bytes_per_element = np.dtype(dtype).itemsize
    array_size_bytes = nx * ny * bytes_per_element
    total_bytes = array_size_bytes * num_fields
    return total_bytes / (1024 * 1024)


def check_gpu_available() -> Tuple[bool, str]:
    """
    Check if GPU acceleration is available.
    
    Returns:
        Tuple of (is_available, message)
    """
    try:
        import cupy as cp
        # Try to allocate a small array
        test = cp.zeros(10)
        del test
        
        device = cp.cuda.Device()
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        name = props['name'].decode() if isinstance(props['name'], bytes) else props['name']
        
        return True, f"GPU available: {name}"
    except ImportError:
        return False, "CuPy not installed. Install with: pip install cupy-cuda12x"
    except Exception as e:
        return False, f"GPU not available: {str(e)}"


# Alias for compatibility
def get_optimal_threads() -> int:
    """Alias for get_optimal_thread_count."""
    return get_optimal_thread_count()


def is_gpu_available() -> bool:
    """Check if GPU is available for computation."""
    avail, _ = check_gpu_available()
    return avail


def print_system_info() -> None:
    """Print system information for parallel computing."""
    print(get_parallel_info())


def check_numba_available() -> Tuple[bool, str]:
    """
    Check if Numba JIT compilation is available.
    
    Returns:
        Tuple of (is_available, message)
    """
    try:
        import numba
        return True, f"Numba {numba.__version__} available with {numba.get_num_threads()} threads"
    except ImportError:
        return False, "Numba not installed. Install with: pip install numba"


def get_parallel_info() -> str:
    """
    Get comprehensive information about parallel capabilities.
    
    Returns:
        Formatted string with parallel computing information
    """
    lines = ["Parallel Computing Information", "=" * 40]
    
    # CPU info
    thread_count = get_optimal_thread_count(1.0) * 4 // 3  # Undo the 0.75 factor
    lines.append(f"CPU cores: {thread_count}")
    
    # Numba
    numba_avail, numba_msg = check_numba_available()
    lines.append(f"Numba: {numba_msg}")
    
    # GPU
    gpu_avail, gpu_msg = check_gpu_available()
    lines.append(f"GPU: {gpu_msg}")
    
    # Memory
    mem = memory_info()
    if 'system_memory_gb' in mem:
        lines.append(f"System memory: {mem['system_memory_gb']:.1f} GB")
    if mem['gpu_available']:
        lines.append(f"GPU memory: {mem['gpu_memory_gb']:.1f} GB")
    
    return "\n".join(lines)


class ParallelConfig:
    """
    Configuration class for parallel execution.
    
    Manages settings for CPU and GPU parallelization.
    """
    
    def __init__(
        self,
        use_gpu: bool = False,
        num_threads: int = 0,
        gpu_device: int = 0,
        gpu_block_size: Tuple[int, int] = (16, 16)
    ):
        """
        Initialize parallel configuration.
        
        Args:
            use_gpu: Whether to use GPU acceleration
            num_threads: Number of CPU threads (0 = auto)
            gpu_device: GPU device ID
            gpu_block_size: CUDA block size
        """
        self.use_gpu = use_gpu
        self.gpu_device = gpu_device
        self.gpu_block_size = gpu_block_size
        
        # Set thread count
        if num_threads <= 0:
            self.num_threads = get_optimal_thread_count()
        else:
            self.num_threads = num_threads
        
        # Validate GPU availability
        if self.use_gpu:
            gpu_avail, _ = check_gpu_available()
            if not gpu_avail:
                print("Warning: GPU requested but not available, falling back to CPU")
                self.use_gpu = False
        
        # Configure Numba
        set_numba_threads(self.num_threads)
    
    @classmethod
    def from_config(cls, config: dict) -> 'ParallelConfig':
        """Create from configuration dictionary."""
        perf = config.get('performance', {})
        return cls(
            use_gpu=perf.get('use_gpu', False),
            num_threads=perf.get('num_threads', 0),
            gpu_device=perf.get('gpu_device', 0),
            gpu_block_size=tuple(perf.get('gpu_block_size', [16, 16]))
        )
    
    def info(self) -> str:
        """Return configuration info string."""
        backend = "GPU" if self.use_gpu else "CPU"
        return (
            f"ParallelConfig:\n"
            f"  Backend: {backend}\n"
            f"  CPU threads: {self.num_threads}\n"
            f"  GPU device: {self.gpu_device}\n"
            f"  GPU block size: {self.gpu_block_size}"
        )
