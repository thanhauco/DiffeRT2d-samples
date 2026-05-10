# DiffeRT2d Radio Propagation Samples

Demonstration project built on [DiffeRT2d](https://github.com/jeertmans/DiffeRT2d) —
a **JAX-based differentiable 2D ray tracer** for radio propagation modeling.

## What is DiffeRT2d?

DiffeRT2d uses smooth approximations of min/max operators so that ray-tracing
becomes fully differentiable. This enables:

- **Gradient-based optimization** of transmitter placement, RIS angles, etc.
- **Power map computation** over arbitrary receiver grids
- **Smooth path-loss profiles** that converge to the exact geometric solution

## Samples

| # | Script | Description |
|---|--------|-------------|
| 1 | `01_basic_scene.py` | Create scenes, trace ray paths, visualize geometry |
| 2 | `02_power_map.py` | Compute & plot received-power heat maps |
| 3 | `03_power_profiles.py` | Compare exact vs approximate power with varying α |
| 4 | `04_tx_optimization.py` | Gradient-based transmitter placement optimization |
| 5 | `05_ris_power_map.py` | Reconfigurable Intelligent Surface (RIS) demo |
| 6 | `06_interactive_demo.py` | Combined interactive demo with all features |

## Quick Start

```bash
pip install -r requirements.txt
python 01_basic_scene.py
python 02_power_map.py
python 04_tx_optimization.py
```

## Dependencies

- **JAX** — automatic differentiation & JIT compilation
- **DiffeRT2d** — differentiable 2D ray tracing
- **optax** — gradient-based optimizers
- **matplotlib** — visualization

## References

- Eertmans, J. et al. "Fully Differentiable Ray Tracing via Discontinuity Smoothing for Radio Network Optimization", 2024
- GitHub: [jeertmans/DiffeRT2d](https://github.com/jeertmans/DiffeRT2d)
