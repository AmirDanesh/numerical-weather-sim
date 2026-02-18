# High-Performance Numerical Weather Simulation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![NumPy](https://img.shields.io/badge/NumPy-Optimized-green.svg)
![Numba](https://img.shields.io/badge/Numba-JIT-orange.svg)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Ready-brightgreen.svg)
![Tests](https://img.shields.io/badge/Tests-47%20Passed-success.svg)

**A high-performance numerical simulation system for weather forecasting and climate modeling**

[English](#overview) | [فارسی](README_FA.md)

</div>

---

## Overview

This project implements a **high-performance numerical atmospheric simulation system** that solves the primitive equations of atmospheric dynamics using finite difference methods. The system is specifically designed to efficiently utilize modern HPC architectures including multi-core CPUs and GPUs.

### Key Features

- 🚀 **High Performance**: Optimized for multi-core CPUs and GPU acceleration
- 🌊 **Multiple Solvers**: Shallow water, advection-diffusion, heat transport
- 📊 **Real-time Visualization**: Live monitoring and post-processing
- 💾 **NetCDF Support**: Industry-standard atmospheric data format
- ⚡ **Adaptive Time Stepping**: CFL-based stability control
- 🧪 **Fully Tested**: 47 unit and integration tests

---

## Table of Contents

1. [Overview](#overview)
2. [Problem Statement](#problem-statement)
3. [Architecture](#architecture)
4. [Installation](#installation)
5. [Quick Start](#quick-start)
6. [Project Structure](#project-structure)
7. [Modules](#modules)
8. [Examples](#examples)
9. [Performance](#performance)
10. [Testing](#testing)
11. [License](#license)

---

## Problem Statement

Numerical simulation of the atmosphere is among the most computationally demanding scientific workloads. Both **short-term weather forecasting** and **longer-term climate modeling** rely on solving nonlinear partial differential equations (PDEs) that describe:

- **Atmospheric transport** (advection)
- **Diffusion** processes
- **Pressure dynamics**

These equations are discretized over large spatial grids and integrated forward in time, leading to workloads dominated by:

- Stencil-based computations
- Frequent memory access
- Strict numerical stability constraints

### Key Challenges Addressed

| Challenge | Solution |
|-----------|----------|
| Efficient parallelization of grid-based computations | Numba JIT with `@prange` for multi-threading |
| GPU acceleration for stencil workloads | CuPy CUDA kernels for GPU execution |
| Performance bottleneck identification | Built-in profiling and benchmarking |
| Scalability evaluation | Weak and strong scaling analysis tools |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      Main Application                            │
│                         (main.py)                                │
└────────────────────────────┬────────────────────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│     Core      │   │    Solvers    │   │   Parallel    │
│  Grid, State  │   │  SW, AD, HT   │   │  CPU, GPU     │
└───────────────┘   └───────────────┘   └───────────────┘
        │                    │                    │
        └────────────────────┼────────────────────┘
                             │
        ┌────────────────────┼────────────────────┐
        ▼                    ▼                    ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────┐
│      I/O      │   │ Visualization │   │  Benchmarks   │
│ NetCDF, NumPy │   │ Plots, Anim   │   │  Perf, Scale  │
└───────────────┘   └───────────────┘   └───────────────┘
```

### Physical Models

1. **Shallow Water Equations (SWE)**
   ```
   ∂h/∂t + ∂(hu)/∂x + ∂(hv)/∂y = 0
   ∂u/∂t + u·∂u/∂x + v·∂u/∂y = -g·∂h/∂x + f·v
   ∂v/∂t + u·∂v/∂x + v·∂v/∂y = -g·∂h/∂y - f·u
   ```

2. **Advection-Diffusion Equation**
   ```
   ∂φ/∂t + u·∂φ/∂x + v·∂φ/∂y = κ·∇²φ
   ```

3. **Heat Transport Equation**
   ```
   ∂T/∂t + u·∂T/∂x + v·∂T/∂y = α·∇²T + Q
   ```

---

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

```bash
# Clone or navigate to project directory
cd weather

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Dependencies

| Package | Purpose |
|---------|---------|
| `numpy` | Array operations |
| `scipy` | Scientific computing |
| `numba` | JIT compilation & CPU parallelization |
| `cupy` | GPU acceleration (optional) |
| `matplotlib` | Visualization |
| `pyyaml` | Configuration |
| `netCDF4` | Data I/O (optional) |
| `pytest` | Testing |

---

## Quick Start

### Run the Main Simulation

```bash
python main.py
```

This will:
1. Create a 256×256 grid
2. Initialize with a Gaussian height perturbation
3. Run 3600 time steps (1 hour simulation)
4. Save results to `data/output/`
5. Generate visualization plots

### Expected Output

```
============================================================
WEATHER SIMULATION
============================================================
Grid: 256 x 256
Time step: 1.0 s
Total time: 3600.0 s (3600 steps)
============================================================

[  1.7%] t=    60.0s | h: [1000.00, 1009.14] | u_max: 0.171
...
[100.0%] t=  3600.0s | h: [998.43, 1002.84] | u_max: 0.182

============================================================
SIMULATION COMPLETE
============================================================
Total time: 47.39 s
Throughput: 4.98 M points/s
============================================================
```

### Run Tests

```bash
pytest tests/ -v
```

---

## GPU Acceleration

### Prerequisites for GPU

1. **NVIDIA GPU** with CUDA support
2. **CUDA Toolkit** installed ([Download](https://developer.nvidia.com/cuda-downloads))
3. **CuPy** package installed:
   ```bash
   # For CUDA 11.x
   pip install cupy-cuda11x
   
   # For CUDA 12.x
   pip install cupy-cuda12x
   ```

### Running on GPU

#### Method 1: Using GPU Config File

```bash
python main.py --config config/gpu_config.yaml
```

#### Method 2: GPU Benchmark

```bash
python examples/gpu_benchmark.py
```

#### Method 3: In Your Code

```python
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver

grid = Grid2D(nx=512, ny=512, dx=100.0, dy=100.0)
state = AtmosphericState(grid)
state.h[:] = 1000.0

# Enable GPU acceleration
solver = ShallowWaterSolver(grid, use_gpu=True)

for _ in range(100):
    state = solver.step(state, dt=1.0)
```

### Test GPU Setup

```bash
python test_gpu.py
```

Expected output (with working GPU):
```
GPU Available: True
GPU Device: GeForce RTX 3080
GPU Memory: 10.00 GB
✅ GPU kernels working correctly!
```

### CPU Fallback

If GPU is not available or CUDA is not configured, the code automatically falls back to CPU execution using Numba JIT compilation.

---

## Project Structure

```
weather/
├── main.py                    # Main entry point
├── requirements.txt           # Python dependencies
├── README.md                  # This file (English)
├── README_FA.md              # Persian documentation
│
├── config/                    # Configuration files
│   ├── default.yaml          # Default settings
│   └── gpu_config.yaml       # GPU-specific settings
│
├── src/                       # Source code
│   ├── core/                  # Core data structures
│   │   ├── grid.py           # Grid2D, Grid3D classes
│   │   ├── state.py          # AtmosphericState class
│   │   └── constants.py      # Physical constants
│   │
│   ├── solvers/               # Numerical solvers
│   │   ├── base_solver.py    # Abstract base solver
│   │   ├── shallow_water.py  # Shallow water equations
│   │   ├── advection_diffusion.py  # Advection-diffusion
│   │   ├── heat_transport.py # Heat equation
│   │   ├── time_integration.py  # RK2, RK4 schemes
│   │   ├── boundary_conditions.py  # BC handling
│   │   └── adaptive_dt.py    # Adaptive time stepping
│   │
│   ├── parallel/              # Parallelization
│   │   ├── cpu_parallel.py   # Numba CPU kernels
│   │   ├── gpu_kernels.py    # CuPy GPU kernels
│   │   └── utils.py          # Parallel utilities
│   │
│   ├── io/                    # Input/Output
│   │   ├── data_loader.py    # Data loading
│   │   ├── data_writer.py    # Data saving
│   │   └── netcdf_utils.py   # NetCDF operations
│   │
│   ├── visualization/         # Plotting
│   │   ├── plotter.py        # Static plots
│   │   └── animation.py      # Animations
│   │
│   └── benchmarks/            # Performance testing
│       ├── performance.py    # Timing utilities
│       └── scalability.py    # Scaling tests
│
├── examples/                  # Example scripts
│   ├── basic_simulation.py   # Simple example
│   ├── dam_break.py          # Dam break scenario
│   ├── heat_transport.py     # Heat transport demo
│   ├── adaptive_timestep.py  # Adaptive dt demo
│   ├── boundary_demo.py      # Boundary conditions
│   ├── gpu_benchmark.py      # GPU vs CPU comparison
│   └── scaling_analysis.py   # Scalability analysis
│
├── tests/                     # Unit tests
│   ├── test_core.py          # Core module tests
│   ├── test_solvers.py       # Solver tests
│   ├── test_io.py            # I/O tests
│   └── test_integration.py   # Integration tests
│
├── docs/                      # Documentation
│   └── technical_report.md   # Technical details
│
└── data/                      # Data directory
    ├── input/                # Input data
    └── output/               # Simulation results
```

---

## Modules

### Core (`src/core/`)

| Module | Description |
|--------|-------------|
| `grid.py` | 2D/3D computational grid with coordinate arrays |
| `state.py` | Atmospheric state variables (h, u, v, T, scalar) |
| `constants.py` | Physical constants (gravity, Coriolis, etc.) |

### Solvers (`src/solvers/`)

| Solver | Equation | Use Case |
|--------|----------|----------|
| `shallow_water.py` | Shallow water equations | Ocean/atmosphere dynamics |
| `advection_diffusion.py` | Advection-diffusion | Pollutant transport |
| `heat_transport.py` | Heat equation | Temperature evolution |
| `time_integration.py` | Euler, RK2, RK4 | Time stepping |
| `adaptive_dt.py` | CFL-based control | Stability management |
| `boundary_conditions.py` | Periodic, Dirichlet, Neumann | Domain boundaries |

### Parallel (`src/parallel/`)

| Module | Technology | Speedup |
|--------|------------|---------|
| `cpu_parallel.py` | Numba @njit, @prange | 4-8× on multi-core |
| `gpu_kernels.py` | CuPy CUDA | 10-50× on GPU |
| `utils.py` | Thread management | Automatic tuning |

### I/O (`src/io/`)

| Module | Formats |
|--------|---------|
| `data_loader.py` | NumPy, CSV, initial conditions |
| `data_writer.py` | NumPy, checkpoints, diagnostics |
| `netcdf_utils.py` | NetCDF4, CF-compliant output |

### Visualization (`src/visualization/`)

| Module | Output |
|--------|--------|
| `plotter.py` | Static PNG plots |
| `animation.py` | MP4/GIF animations |

---

## Examples

### 1. Basic Simulation

```python
from src.core.grid import Grid2D
from src.core.state import AtmosphericState
from src.solvers.shallow_water import ShallowWaterSolver

# Create grid
grid = Grid2D(nx=128, ny=128, dx=1000.0, dy=1000.0)

# Initialize state
state = AtmosphericState(grid)
state.h[:] = 1000.0  # Mean height

# Create solver
solver = ShallowWaterSolver(grid=grid, use_gpu=False)

# Run simulation
for step in range(100):
    state = solver.step(state, dt=1.0)
```

### 2. GPU Acceleration

```python
solver = ShallowWaterSolver(grid=grid, use_gpu=True)
```

### 3. Adaptive Time Stepping

```python
from src.solvers.adaptive_dt import AdaptiveTimeController

controller = AdaptiveTimeController(cfl_target=0.5)
dt, cfl, reject = controller.adjust_dt(dt, state, grid.dx, grid.dy)
```

---

## Performance

### Benchmark Results (256×256 grid, 3600 steps)

| Metric | Value |
|--------|-------|
| Total Time | 47.4 seconds |
| Time per Step | 13.2 ms |
| Throughput | 4.98 M points/s |
| Memory Usage | ~50 MB |

### Scaling

| Threads | Speedup |
|---------|---------|
| 1 | 1.0× |
| 2 | 1.8× |
| 4 | 3.2× |
| 8 | 5.5× |

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=src

# Run specific test
pytest tests/test_solvers.py -v
```

### Test Summary

- **47 tests** total
- **100%** pass rate
- Covers: core, solvers, I/O, integration

---

## Output Files

After running `main.py`, the following files are generated:

| File | Description |
|------|-------------|
| `final_height.png` | Height field visualization |
| `final_velocity.png` | Velocity field visualization |
| `comparison.png` | Initial vs final comparison |
| `diagnostics_plot.png` | Time series diagnostics |
| `final_state.npz` | Numerical state data |
| `diagnostics.csv` | Time series CSV |
| `checkpoints/` | Restart files |

---

## Configuration

Edit `config/default.yaml`:

```yaml
simulation:
  nx: 256
  ny: 256
  dx: 1000.0
  dy: 1000.0
  dt: 1.0
  total_time: 3600.0

solver:
  scheme: rk4
  use_gpu: false

output:
  interval: 60.0
  format: numpy
```

---

## License

This project is for educational and research purposes.

---

## Authors

High-Performance Computing Course Project

---

<div align="center">

**[Back to Top](#high-performance-numerical-weather-simulation-system)**

</div>
