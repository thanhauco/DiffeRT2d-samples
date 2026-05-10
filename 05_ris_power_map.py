"""
05 — Coverage Analysis: Reflections & Obstacles
================================================
Demonstrate how multi-order reflections improve coverage
in scenes with walls and obstacles. Shows the value of
non-line-of-sight (NLOS) paths for radio propagation.
"""

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from differt2d.scene import Scene
from differt2d.utils import received_power, P0
from differt2d.logic import enable_approx


def compute_power_map(scene, grid_size=60, min_order=0, max_order=1, approx=False):
    """Compute power map over a 2D grid."""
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


def demo_wall_scene_coverage():
    """Show how reflections help coverage in a scene with a wall."""
    scene = Scene.square_scene_with_wall()

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    orders = [(0, 0), (0, 1), (0, 2)]
    titles = ["LOS Only", "Up to 1 Reflection", "Up to 2 Reflections"]

    for ax, (mn, mx), title in zip(axes, orders, titles):
        print(f"  Computing {title}...")
        X, Y, power = compute_power_map(scene, grid_size=60,
                                         min_order=mn, max_order=mx)
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        vmin = max(float(jnp.nanmin(power_db)), -80)
        vmax = float(jnp.nanmax(power_db))
        im = ax.pcolormesh(X, Y, power_db, shading="auto", cmap="inferno",
                           vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, label="Power (dB)")
        scene.plot(ax)
        ax.set_title(title, fontsize=13)
        ax.set_aspect("equal")

    plt.suptitle("Wall Scene — Reflections Improve Coverage", fontsize=15)
    plt.tight_layout()
    plt.savefig("05_wall_coverage.png", dpi=150, bbox_inches="tight")
    print("Saved 05_wall_coverage.png")


def demo_obstacle_coverage():
    """Show how reflections help coverage behind obstacles."""
    scene = Scene.square_scene_with_obstacle()

    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    orders = [(0, 0), (0, 1), (0, 2)]
    titles = ["LOS Only", "1 Reflection", "2 Reflections"]

    for ax, (mn, mx), title in zip(axes, orders, titles):
        print(f"  Computing {title}...")
        X, Y, power = compute_power_map(scene, grid_size=60,
                                         min_order=mn, max_order=mx)
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        vmin = max(float(jnp.nanmin(power_db)), -80)
        vmax = float(jnp.nanmax(power_db))
        im = ax.pcolormesh(X, Y, power_db, shading="auto", cmap="inferno",
                           vmin=vmin, vmax=vmax)
        fig.colorbar(im, ax=ax, label="Power (dB)")
        scene.plot(ax)
        ax.set_title(title, fontsize=13)
        ax.set_aspect("equal")

    plt.suptitle("Obstacle Scene — Reflections Fill Shadow Regions", fontsize=15)
    plt.tight_layout()
    plt.savefig("05_obstacle_coverage.png", dpi=150, bbox_inches="tight")
    print("Saved 05_obstacle_coverage.png")


def demo_approx_vs_exact():
    """Compare exact vs approximate on the obstacle scene."""
    scene = Scene.square_scene_with_obstacle()

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    print("  Computing exact...")
    X1, Y1, power_exact = compute_power_map(scene, grid_size=60, max_order=2, approx=False)
    print("  Computing approximate...")
    X2, Y2, power_approx = compute_power_map(scene, grid_size=60, max_order=2, approx=True)

    for ax, power, label in zip(axes, [power_exact, power_approx],
                                 ["Exact", "Smooth Approximation"]):
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        vmin = max(float(jnp.nanmin(power_db)), -80)
        im = ax.pcolormesh(X1, Y1, power_db, shading="auto", cmap="inferno", vmin=vmin)
        fig.colorbar(im, ax=ax, label="Power (dB)")
        scene.plot(ax)
        ax.set_title(label, fontsize=13)
        ax.set_aspect("equal")

    plt.suptitle("Obstacle Scene — Exact vs Differentiable", fontsize=15)
    plt.tight_layout()
    plt.savefig("05_approx_comparison.png", dpi=150, bbox_inches="tight")
    print("Saved 05_approx_comparison.png")


if __name__ == "__main__":
    print("=" * 50)
    print("DiffeRT2d — Coverage Analysis Demos")
    print("=" * 50)

    print("\n1. Wall scene coverage...")
    demo_wall_scene_coverage()

    print("\n2. Obstacle coverage...")
    demo_obstacle_coverage()

    print("\n3. Exact vs Approximate...")
    demo_approx_vs_exact()

    print("\nDone!")
