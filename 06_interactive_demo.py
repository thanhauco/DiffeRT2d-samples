"""
06 — Combined Demo: Scene + Power Map + Optimization
=====================================================
A single script that demonstrates all major DiffeRT2d features
in a comprehensive multi-panel figure.
"""

import jax
import jax.numpy as jnp
import optax
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from differt2d.scene import Scene
from differt2d.geometry import Point
from differt2d.utils import received_power, P0
from differt2d.logic import enable_approx


def run_combined_demo():
    """Generate a comprehensive 4-panel demo figure."""
    scene = Scene.square_scene_with_wall()

    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle("DiffeRT2d — Differentiable 2D Ray Tracing for Radio Propagation",
                 fontsize=16, fontweight="bold")

    # ─── Panel 1: Scene with ray paths ───
    ax = axes[0, 0]
    ax.set_title("(a) Scene & Ray Paths", fontsize=13)

    valid_count = 0
    total_count = 0
    for tx_name, rx_name, mask, path, indices in scene.all_paths(min_order=0, max_order=2):
        total_count += 1
        xys = path.xys
        if bool(mask):
            valid_count += 1
            ax.plot(xys[:, 0], xys[:, 1], "g-", alpha=0.6, linewidth=1)
        else:
            ax.plot(xys[:, 0], xys[:, 1], "r-", alpha=0.05, linewidth=0.5)

    scene.plot(ax)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)
    ax.text(0.02, 0.02, f"{valid_count}/{total_count} valid paths",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    # ─── Panel 2: Power map ───
    ax = axes[0, 1]
    ax.set_title("(b) Received Power Map", fontsize=13)

    print("Computing power map...")
    X, Y = scene.grid(80)
    power = scene.accumulate_on_receivers_grid_over_paths(
        X, Y, fun=received_power, reduce_all=True,
        min_order=0, max_order=2
    )
    power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
    vmin = max(float(jnp.nanmin(power_db)), -80)
    im = ax.pcolormesh(X, Y, power_db, shading="auto", cmap="inferno", vmin=vmin)
    fig.colorbar(im, ax=ax, label="Power (dB)", shrink=0.8)
    scene.plot(ax)
    ax.set_aspect("equal")

    # ─── Panel 3: TX optimization trajectory ───
    ax = axes[1, 0]
    ax.set_title("(c) TX Optimization Trajectory", fontsize=13)

    rx_grid = jnp.array([
        [0.2, 0.2], [0.8, 0.2],
        [0.2, 0.5], [0.8, 0.5],
        [0.2, 0.8], [0.8, 0.8],
    ])

    def loss(tx_xy):
        s = scene.update_transmitters(tx=Point(xy=tx_xy))
        powers = []
        with enable_approx():
            for i in range(len(rx_grid)):
                rs = s.update_receivers(rx=Point(xy=rx_grid[i]))
                p = rs.accumulate_over_paths(
                    fun=received_power, reduce_all=True,
                    min_order=0, max_order=1
                )
                powers.append(p)
        return -jnp.sum(jnp.array(powers))

    grad_fn = jax.value_and_grad(loss)
    tx_pos = jnp.array([0.15, 0.85])
    optimizer = optax.adam(0.005)
    opt_state = optimizer.init(tx_pos)

    traj_x, traj_y, losses = [float(tx_pos[0])], [float(tx_pos[1])], []

    print("Running optimization (40 steps)...")
    for step in range(40):
        l, g = grad_fn(tx_pos)
        updates, opt_state = optimizer.update(g, opt_state)
        tx_pos = optax.apply_updates(tx_pos, updates)
        tx_pos = jnp.clip(tx_pos, 0.05, 0.95)
        traj_x.append(float(tx_pos[0]))
        traj_y.append(float(tx_pos[1]))
        losses.append(float(l))
        if step % 10 == 0:
            print(f"  Step {step}: loss={float(l):.2f}")

    scene.plot(ax)
    ax.plot(traj_x, traj_y, "r-o", markersize=3, alpha=0.5, linewidth=1)
    ax.plot(traj_x[0], traj_y[0], "go", markersize=12, label="Start", zorder=5)
    ax.plot(traj_x[-1], traj_y[-1], "r*", markersize=18,
            markeredgecolor="black", label="Optimized", zorder=5)
    ax.scatter(rx_grid[:, 0], rx_grid[:, 1], c="blue", s=60, marker="s",
               label="Receivers", zorder=5)
    ax.legend(fontsize=9)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.2)

    # ─── Panel 4: Loss convergence ───
    ax = axes[1, 1]
    ax.set_title("(d) Optimization Convergence", fontsize=13)
    ax.plot(losses, "b-", linewidth=2)
    ax.set_xlabel("Step", fontsize=11)
    ax.set_ylabel("Loss (-min power)", fontsize=11)
    ax.grid(True, alpha=0.3)
    info = f"Start: {losses[0]:.1f}\nEnd: {losses[-1]:.1f}"
    ax.text(0.95, 0.95, info,
            transform=ax.transAxes, fontsize=10, va="top", ha="right",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    plt.savefig("06_combined_demo.png", dpi=150, bbox_inches="tight")
    print("\nSaved 06_combined_demo.png")


if __name__ == "__main__":
    print("=" * 60)
    print("  DiffeRT2d — Combined Interactive Demo")
    print("=" * 60)
    run_combined_demo()
    print("\nAll done!")
