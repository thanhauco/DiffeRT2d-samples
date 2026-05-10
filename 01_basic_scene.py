"""
01 — Basic Scene & Ray Path Visualization
==========================================
Create preset 2D scenes, trace ray paths through walls,
and visualize the geometry with matplotlib.

DiffeRT2d API notes:
- scene.objects is a tuple of Wall objects
- scene.transmitters / .receivers are PyTreeDicts of Point objects
- scene.all_paths() yields (tx_name, rx_name, mask, path, indices)
- scene.all_valid_paths() yields (tx_name, rx_name, path, indices)
- path.xys gives the (N, 2) array of path vertices
- scene.plot(ax) draws walls + TX/RX with annotations
"""

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from differt2d.scene import Scene


def demo_square_scene():
    """Simple square room — show all paths colored by validity."""
    scene = Scene.square_scene()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title("Square Scene — All Ray Paths (order 0–2)")

    # Draw all paths: green=valid, red=invalid
    for tx_name, rx_name, mask, path, indices in scene.all_paths(min_order=0, max_order=2):
        xys = path.xys
        color = "green" if bool(mask) else "red"
        a = 0.8 if bool(mask) else 0.15
        ax.plot(xys[:, 0], xys[:, 1], color=color, alpha=a, linewidth=1)

    # Use scene.plot for walls + TX/RX markers
    scene.plot(ax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("01_basic_scene.png", dpi=150)
    print("Saved 01_basic_scene.png")


def demo_scene_with_wall():
    """Square room with an internal wall — valid paths only."""
    scene = Scene.square_scene_with_wall()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title("Square Scene with Wall — Valid Paths Only")

    valid_count = 0
    total_count = 0
    for tx_name, rx_name, mask, path, indices in scene.all_paths(min_order=0, max_order=2):
        total_count += 1
        if not bool(mask):
            continue
        valid_count += 1
        xys = path.xys
        ax.plot(xys[:, 0], xys[:, 1], color="green", alpha=0.7, linewidth=1.5)

    scene.plot(ax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel(f"Valid paths: {valid_count} / {total_count}")
    plt.tight_layout()
    plt.savefig("01_scene_with_wall.png", dpi=150)
    print(f"Found {valid_count}/{total_count} valid paths")
    print("Saved 01_scene_with_wall.png")


def demo_scene_with_obstacle():
    """Square room with a rectangular obstacle."""
    scene = Scene.square_scene_with_obstacle()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_title("Square Scene with Obstacle")

    for tx_name, rx_name, mask, path, indices in scene.all_paths(min_order=0, max_order=1):
        xys = path.xys
        color = "green" if bool(mask) else "red"
        a = 0.7 if bool(mask) else 0.1
        ax.plot(xys[:, 0], xys[:, 1], color=color, alpha=a, linewidth=1)

    scene.plot(ax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("01_scene_with_obstacle.png", dpi=150)
    print("Saved 01_scene_with_obstacle.png")


if __name__ == "__main__":
    print("=" * 50)
    print("DiffeRT2d — Basic Scene Demos")
    print("=" * 50)

    print("\n1. Square scene...")
    demo_square_scene()

    print("\n2. Scene with wall...")
    demo_scene_with_wall()

    print("\n3. Scene with obstacle...")
    demo_scene_with_obstacle()

    print("\nDone!")
