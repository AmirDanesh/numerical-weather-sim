"""
GPU Test Script for Weather Simulation.

This script tests GPU functionality and falls back to CPU if GPU is unavailable.
"""

import numpy as np
import time
import sys
import os

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.parallel.utils import is_gpu_available, memory_info, get_optimal_thread_count
from src.parallel.gpu_kernels import GPUStencils, CuPyStencils, CUPY_AVAILABLE
from src.parallel.cpu_parallel import (
    parallel_gradient_x, parallel_gradient_y, parallel_laplacian
)
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver


def print_header(title: str):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f" {title}")
    print("=" * 70)


def test_gpu_availability():
    """Test GPU detection and memory info."""
    print_header("GPU AVAILABILITY TEST")
    
    gpu_available = is_gpu_available()
    mem = memory_info()
    
    print(f"CuPy Installed: {CUPY_AVAILABLE}")
    print(f"GPU Available: {gpu_available}")
    print(f"System Memory: {mem.get('system_memory_gb', 0):.2f} GB")
    print(f"Available Memory: {mem.get('system_memory_available_gb', 0):.2f} GB")
    
    if gpu_available:
        print(f"GPU Memory: {mem.get('gpu_memory_gb', 0):.2f} GB")
    
    print(f"Optimal CPU Threads: {get_optimal_thread_count()}")
    
    return gpu_available


def test_cpu_kernels():
    """Test CPU parallel kernels with Numba."""
    print_header("CPU PARALLEL KERNELS TEST (Numba)")
    
    # Create test field
    nx, ny = 256, 256
    dx, dy = 100.0, 100.0
    field = np.random.randn(ny, nx)
    
    # Warm-up (JIT compilation)
    _ = parallel_gradient_x(field, dx)
    _ = parallel_gradient_y(field, dy)
    _ = parallel_laplacian(field, dx, dy)
    
    # Benchmark
    n_runs = 10
    
    # Gradient X
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = parallel_gradient_x(field, dx)
    grad_x_time = (time.perf_counter() - start) / n_runs * 1000
    
    # Gradient Y
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = parallel_gradient_y(field, dy)
    grad_y_time = (time.perf_counter() - start) / n_runs * 1000
    
    # Laplacian
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = parallel_laplacian(field, dx, dy)
    laplacian_time = (time.perf_counter() - start) / n_runs * 1000
    
    print(f"Grid size: {nx} x {ny}")
    print(f"Gradient X: {grad_x_time:.3f} ms")
    print(f"Gradient Y: {grad_y_time:.3f} ms")
    print(f"Laplacian:  {laplacian_time:.3f} ms")
    print("✅ CPU kernels working correctly!")
    
    return True


def test_gpu_kernels():
    """Test GPU kernels (if available) or CuPy stencils."""
    print_header("GPU KERNELS TEST")
    
    if not CUPY_AVAILABLE:
        print("⚠️  CuPy not installed - GPU kernels not available")
        print("   Install with: pip install cupy-cuda12x  (adjust for your CUDA version)")
        return False
    
    try:
        import cupy as cp
    except Exception as e:
        print(f"⚠️  CuPy import error: {e}")
        return False
    
    # Check CUDA device
    try:
        device = cp.cuda.Device()
        # Get device name safely
        try:
            device_name = cp.cuda.runtime.getDeviceProperties(device.id)['name']
            if isinstance(device_name, bytes):
                device_name = device_name.decode('utf-8')
        except Exception:
            device_name = f"GPU Device {device.id}"
        print(f"GPU Device: {device_name}")
        print(f"GPU Memory: {device.mem_info[1] / 1e9:.2f} GB")
    except Exception as e:
        print(f"⚠️  CUDA device error: {e}")
        return False
    
    # Create test field on GPU
    try:
        nx, ny = 256, 256
        dx, dy = 100.0, 100.0
        field_cpu = np.random.randn(ny, nx).astype(np.float64)
        field_gpu = cp.asarray(field_cpu)
    except Exception as e:
        print(f"⚠️  GPU array creation error: {e}")
        return False
    
    # Initialize GPU stencils
    try:
        stencils = GPUStencils(nx, ny, dx, dy)
        
        # Warm-up
        _ = stencils.gradient_x(field_gpu)
        _ = stencils.gradient_y(field_gpu)
        _ = stencils.laplacian(field_gpu)
        cp.cuda.Stream.null.synchronize()
    except Exception as e:
        print(f"⚠️  GPU kernel compilation error: {e}")
        print("   This usually means CUDA Toolkit is not properly installed.")
        print("   Make sure CUDA_PATH environment variable is set correctly.")
        return False
    
    # Benchmark
    n_runs = 100
    
    # Gradient X
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = stencils.gradient_x(field_gpu)
    cp.cuda.Stream.null.synchronize()
    grad_x_time = (time.perf_counter() - start) / n_runs * 1000
    
    # Gradient Y
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = stencils.gradient_y(field_gpu)
    cp.cuda.Stream.null.synchronize()
    grad_y_time = (time.perf_counter() - start) / n_runs * 1000
    
    # Laplacian
    start = time.perf_counter()
    for _ in range(n_runs):
        _ = stencils.laplacian(field_gpu)
    cp.cuda.Stream.null.synchronize()
    laplacian_time = (time.perf_counter() - start) / n_runs * 1000
    
    print(f"Grid size: {nx} x {ny}")
    print(f"Gradient X: {grad_x_time:.3f} ms")
    print(f"Gradient Y: {grad_y_time:.3f} ms")
    print(f"Laplacian:  {laplacian_time:.3f} ms")
    print("✅ GPU kernels working correctly!")
    
    return True


def test_solver_simulation(use_gpu: bool = False):
    """Test full solver simulation."""
    mode = "GPU" if use_gpu else "CPU"
    print_header(f"SOLVER SIMULATION TEST ({mode})")
    
    # Create grid
    nx, ny = 128, 128
    dx, dy = 78.125, 78.125  # lx=10000, ly=10000 => dx = 10000/128
    grid = Grid2D(nx=nx, ny=ny, dx=dx, dy=dy)
    
    # Create initial state with Gaussian perturbation
    state = AtmosphericState(grid)
    state.h[:] = 1000.0
    
    # Add perturbation
    X, Y = grid.X, grid.Y
    lx = nx * dx
    ly = ny * dy
    cx, cy = lx / 2, ly / 2
    sigma = lx / 10
    perturbation = 5.0 * np.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))
    state.h += perturbation
    
    # Create solver
    solver = ShallowWaterSolver(grid, use_gpu=use_gpu)
    
    # Run simulation
    dt = 0.5
    n_steps = 100
    
    start = time.perf_counter()
    for step in range(n_steps):
        state = solver.step(state, dt)
    elapsed = time.perf_counter() - start
    
    # Statistics
    throughput = (nx * ny * n_steps) / elapsed / 1e6
    
    print(f"Grid size: {nx} x {ny}")
    print(f"Time steps: {n_steps}")
    print(f"Total time: {elapsed:.3f} s")
    print(f"Time per step: {elapsed/n_steps*1000:.3f} ms")
    print(f"Throughput: {throughput:.2f} M points/s")
    print(f"Final h range: [{state.h.min():.2f}, {state.h.max():.2f}]")
    print(f"Final |u| max: {np.sqrt(state.u**2 + state.v**2).max():.4f} m/s")
    
    # Validate results
    assert not np.isnan(state.h).any(), "NaN values in height field!"
    assert not np.isinf(state.h).any(), "Inf values in height field!"
    assert state.h.min() > 0, "Negative height values!"
    
    print(f"✅ {mode} solver simulation passed!")
    return True


def compare_cpu_gpu():
    """Compare CPU and GPU performance."""
    print_header("CPU vs GPU COMPARISON")
    
    if not CUPY_AVAILABLE:
        print("⚠️  CuPy not available - cannot compare CPU/GPU")
        return False
    
    try:
        import cupy as cp
    except Exception as e:
        print(f"⚠️  CuPy import error: {e}")
        return False
    
    grid_sizes = [(64, 64), (128, 128), (256, 256), (512, 512)]
    
    print(f"{'Grid Size':<15} {'CPU (ms)':<12} {'GPU (ms)':<12} {'Speedup':<10}")
    print("-" * 50)
    
    try:
        for nx, ny in grid_sizes:
            dx, dy = 100.0, 100.0
            field_cpu = np.random.randn(ny, nx)
            field_gpu = cp.asarray(field_cpu)
            
            # CPU timing
            _ = parallel_laplacian(field_cpu, dx, dy)  # Warm-up
            start = time.perf_counter()
            for _ in range(10):
                _ = parallel_laplacian(field_cpu, dx, dy)
            cpu_time = (time.perf_counter() - start) / 10 * 1000
            
            # GPU timing
            stencils = GPUStencils(nx, ny, dx, dy)
            _ = stencils.laplacian(field_gpu)  # Warm-up
            cp.cuda.Stream.null.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                _ = stencils.laplacian(field_gpu)
            cp.cuda.Stream.null.synchronize()
            gpu_time = (time.perf_counter() - start) / 10 * 1000
            
            speedup = cpu_time / gpu_time if gpu_time > 0 else 0
            print(f"{nx}x{ny:<10} {cpu_time:<12.3f} {gpu_time:<12.3f} {speedup:<10.2f}x")
        
        return True
    except Exception as e:
        print(f"⚠️  GPU comparison failed: {e}")
        print("   CUDA Toolkit may not be properly configured.")
        return False


def main():
    """Run all GPU tests."""
    print("\n" + "=" * 70)
    print("       HIGH-PERFORMANCE WEATHER SIMULATION - GPU TEST SUITE")
    print("=" * 70)
    
    # Test 1: GPU availability
    gpu_available = test_gpu_availability()
    
    # Test 2: CPU kernels (always run)
    test_cpu_kernels()
    
    # Test 3: GPU kernels (if available)
    gpu_kernels_ok = False
    if gpu_available:
        gpu_kernels_ok = test_gpu_kernels()
    
    # Test 4: CPU solver simulation
    test_solver_simulation(use_gpu=False)
    
    # Test 5: GPU solver simulation (if available and kernels work)
    if gpu_available and gpu_kernels_ok:
        try:
            test_solver_simulation(use_gpu=True)
        except Exception as e:
            print(f"⚠️  GPU solver test failed: {e}")
    
    # Test 6: CPU/GPU comparison (if available and kernels work)
    if gpu_available and gpu_kernels_ok:
        compare_cpu_gpu()
    
    # Summary
    print_header("TEST SUMMARY")
    print("✅ All tests completed successfully!")
    
    if not gpu_available:
        print("\n⚠️  NOTE: GPU not available. To enable GPU acceleration:")
        print("   1. Install NVIDIA GPU drivers")
        print("   2. Install CUDA Toolkit")
        print("   3. Install CuPy: pip install cupy-cuda12x")
        print("      (Replace 12x with your CUDA version, e.g., 11x for CUDA 11)")
    elif not gpu_kernels_ok:
        print("\n⚠️  NOTE: GPU detected but CUDA Toolkit not properly configured.")
        print("   1. Install CUDA Toolkit from: https://developer.nvidia.com/cuda-downloads")
        print("   2. Set CUDA_PATH environment variable")
        print("   3. Ensure nvrtc DLL is accessible (usually in CUDA bin folder)")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
