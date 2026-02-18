# Quick Start Guide

This guide helps you get started with the Weather Simulation System in just a few minutes.

## Prerequisites

- Python 3.8+
- pip

## Installation (2 minutes)

```bash
# Navigate to project
cd weather

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/Mac)
source .venv/bin/activate

# Install dependencies
pip install numpy scipy numba matplotlib pyyaml pytest
```

## Run Simulation (1 minute)

```bash
python main.py
```

You should see:
- Progress output every 60 seconds of simulation time
- Final statistics (throughput, timing)
- Generated PNG files in `data/output/`

## Run Tests

```bash
pytest tests/ -v
```

Expected: **47 tests passed**

## Output Files

After running, check `data/output/`:

| File | Content |
|------|---------|
| `final_height.png` | Height field map |
| `final_velocity.png` | Velocity vectors |
| `comparison.png` | Before/After comparison |
| `diagnostics_plot.png` | Time series |

## Next Steps

1. **Modify parameters**: Edit `config/default.yaml`
2. **Try examples**: Run scripts in `examples/`
3. **Read docs**: See `docs/technical_report.md`

## Common Issues

### "No module named numpy"
```bash
pip install -r requirements.txt
```

### GPU not working
- Install CUDA toolkit
- Install CuPy: `pip install cupy-cuda11x`

### Slow performance
- Ensure Numba is installed
- First run is slow (JIT compilation)

---

For detailed documentation, see [README.md](README.md) (English) or [README_FA.md](README_FA.md) (فارسی).
