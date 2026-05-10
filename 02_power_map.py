"""
02 — Received-Power Heat Map
=============================
Compute received power across a 2D grid of receiver positions
using DiffeRT2d's differentiable ray tracer.

Demonstrates:
- Grid-based power map computation with accumulate_on_receivers_grid_over_paths
- Exact vs smooth-approximate ray tracing (enable_approx context manager)
- Impact of reflection order on coverage
"""

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from differt2d.scene import Scene
from differt2d.utils import received_power, P0
from differt2d.logic import enable_approx


def compute_power_map(scene, grid_size=80, min_order=0, max_order=1, approx=False):
    """Compute received power over a 2D grid."""
    X, Y = scene.grid(grid_size)
    if approx:
        with enable_approx():
            power = scene.accumulate_on_receivers_grid_over_paths(
                X, Y, fun=received_power, reduce_all=True,
                min_order=min_order, max_order=max_order,
            )
    else:
        power = scene.accumulate_on_receivers_grid_over_paths(
            X, Y, fun=received_power, reduce_all=True,
            min_order=min_order, max_order=max_order,
        )
    return X, Y, power


def plot_power_map(X, Y, power, scene, title="Received Power Map", filename=None):
    """Plot a power map with dB scale."""
    power_db = 10.0 * jnp.log10(power / P0 + 1e-20)

    fig, ax = plt.subplots(figsize=(10, 8))
    vmin = max(float(jnp.nanmin(power_db)), -80)
    vmax = float(jnp.nanmax(power_db))

    im = ax.pcolormesh(X, Y, power_db, shading="auto",
                       cmap="inferno", vmin=vmin, vmax=vmax)
    fig.colorbar(im, ax=ax, label="Received Power (dB)")

    # Draw scene (walls + TX/RX)
    scene.plot(ax)

    ax.set_title(title, fontsize=14)
    ax.set_aspect("equal")
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150)
        print(f"Saved {filename}")


def demo_exact_vs_approx():
    """Compare exact and approximate power maps."""
    scene = Scene.square_scene_with_wall()

    print("Computing exact power map...")
    X1, Y1, power_exact = compute_power_map(scene, grid_size=60, max_order=2, approx=False)

    print("Computing approximate power map...")
    X2, Y2, power_approx = compute_power_map(scene, grid_size=60, max_order=2, approx=True)

    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    labels = ["Exact Ray Tracing", "Smooth Approximation"]

    for ax, power, label in zip(axes, [power_exact, power_approx], labels):
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        vmin = max(float(jnp.nanmin(power_db)), -80)
        vmax = float(jnp.nanmax(power_db))
        im = ax.pcolormesh(X1, Y1, power_db, shading="auto",
                           cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, label="Power (dB)")
        scene.plot(ax)
        ax.set_title(label, fontsize=13)
        ax.set_aspect("equal")

    plt.suptitle("Exact vs Smooth-Approximate Ray Tracing", fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig("02_exact_vs_approx.png", dpi=150, bbox_inches="tight")
    print("Saved 02_exact_vs_approx.png")


def demo_reflection_orders():
    """Show how adding more reflection orders affects coverage."""
    scene = Scene.square_scene_with_wall()

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    orders = [(0, 0), (0, 1), (0, 2)]
    titles = ["LOS Only (order 0)", "Up to 1 Reflection", "Up to 2 Reflections"]

    for ax, (mn, mx), title in zip(axes, orders, titles):
        print(f"Computing {title}...")
        X, Y, power = compute_power_map(scene, grid_size=60, min_order=mn, max_order=mx)
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        vmin = max(float(jnp.nanmin(power_db)), -80)
        vmax = float(jnp.nanmax(power_db))
        im = ax.pcolormesh(X, Y, power_db, shading="auto",
                           cmap="inferno", vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, label="Power (dB)")
        scene.plot(ax)
        ax.set_title(title, fontsize=13)
        ax.set_aspect("equal")

    plt.suptitle("Impact of Reflection Order on Coverage", fontsize=15)
    plt.tight_layout()
    plt.savefig("02_reflection_orders.png", dpi=150, bbox_inches="tight")
    print("Saved 02_reflection_orders.png")


if __name__ == "__main__":
    print("=" * 50)
    print("DiffeRT2d — Power Map Demos")
    print("=" * 50)

    print("\n1. Single power map...")
    scene = Scene.square_scene_with_wall()
    X, Y, power = compute_power_map(scene, grid_size=80, max_order=2)
    plot_power_map(X, Y, power, scene,
                   title="Received Power — Square Scene with Wall",
                   filename="02_power_map.png")

    print("\n2. Exact vs Approximate...")
    demo_exact_vs_approx()

    print("\n3. Reflection orders...")
    demo_reflection_orders()

    print("\nDone!")
