"""
03 — Power Profiles: Exact vs Approximate
==========================================
Demonstrate the smooth approximation that makes ray tracing
differentiable. Compare exact (non-differentiable) vs smooth
(differentiable) power computation along a receiver line.
"""

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from differt2d.scene import Scene
from differt2d.geometry import Point
from differt2d.utils import received_power, P0
from differt2d.logic import enable_approx


def compute_power_along_line(scene, n_points=100, y_val=0.5,
                              min_order=0, max_order=2, approx=False):
    """Compute received power along a horizontal line at y=y_val."""
    x_coords = jnp.linspace(0.05, 0.95, n_points)
    powers = []

    for x in x_coords:
        s = scene.update_receivers(rx=Point(xy=jnp.array([float(x), y_val])))
        if approx:
            with enable_approx():
                p = s.accumulate_over_paths(
                    fun=received_power, reduce_all=True,
                    min_order=min_order, max_order=max_order,
                )
        else:
            p = s.accumulate_over_paths(
                fun=received_power, reduce_all=True,
                min_order=min_order, max_order=max_order,
            )
        powers.append(float(p))

    return x_coords, jnp.array(powers)


def demo_exact_vs_approx_profile():
    """Compare exact and approximate power profiles."""
    scene = Scene.square_scene_with_wall()

    fig, ax = plt.subplots(figsize=(12, 6))

    print("Computing exact profile...")
    x, power_exact = compute_power_along_line(scene, n_points=80, approx=False, max_order=2)
    power_exact_db = 10.0 * jnp.log10(power_exact / P0 + 1e-20)
    ax.plot(x, power_exact_db, "k-", linewidth=2.5, label="Exact (non-differentiable)")

    print("Computing approximate profile...")
    _, power_approx = compute_power_along_line(scene, n_points=80, approx=True, max_order=2)
    power_approx_db = 10.0 * jnp.log10(power_approx / P0 + 1e-20)
    ax.plot(x, power_approx_db, "r--", linewidth=2, label="Smooth approximation (differentiable)")

    ax.set_xlabel("Receiver X position", fontsize=12)
    ax.set_ylabel("Received Power (dB)", fontsize=12)
    ax.set_title("Power Profile: Exact vs Smooth Approximation", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("03_power_profiles.png", dpi=150)
    print("Saved 03_power_profiles.png")


def demo_reflection_order_profiles():
    """Show how reflection order affects the power profile."""
    scene = Scene.square_scene_with_wall()

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#e74c3c", "#3498db", "#2ecc71"]

    for max_order, color, label in zip([0, 1, 2], colors,
                                        ["LOS only", "Up to 1 reflection", "Up to 2 reflections"]):
        print(f"Computing {label}...")
        x, power = compute_power_along_line(scene, n_points=80,
                                             max_order=max_order, approx=False)
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        ax.plot(x, power_db, color=color, linewidth=2, label=label)

    ax.set_xlabel("Receiver X position", fontsize=12)
    ax.set_ylabel("Received Power (dB)", fontsize=12)
    ax.set_title("Power Profile by Reflection Order", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("03_reflection_profiles.png", dpi=150)
    print("Saved 03_reflection_profiles.png")


if __name__ == "__main__":
    print("=" * 50)
    print("DiffeRT2d — Power Profile Demos")
    print("=" * 50)

    print("\n1. Exact vs Approximate...")
    demo_exact_vs_approx_profile()

    print("\n2. Reflection order profiles...")
    demo_reflection_order_profiles()

    print("\nDone!")
