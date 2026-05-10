"""
04 — Gradient-Based Transmitter Placement Optimization
=======================================================
Use JAX autodiff through the differentiable ray tracer to
find the optimal transmitter position that maximizes
minimum received power across a set of receiver locations.

This is the key advantage of DiffeRT2d: because ray tracing
is differentiable, we can compute dPower/dTX_position and
use gradient descent to optimize placement.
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


def power_at_receivers(tx_xy, base_scene, rx_positions):
    """Compute received power at multiple receivers for a given TX position."""
    scene = base_scene.update_transmitters(tx=Point(xy=tx_xy))
    powers = []
    with enable_approx():
        for i in range(len(rx_positions)):
            s = scene.update_receivers(rx=Point(xy=rx_positions[i]))
            p = s.accumulate_over_paths(
                fun=received_power, reduce_all=True,
                min_order=0, max_order=1,
            )
            powers.append(p)
    return jnp.array(powers)


def loss_fn(tx_xy, base_scene, rx_positions):
    """Loss = negative mean received power across receivers.
    Uses raw power (not dB) to avoid log(0) issues."""
    powers = power_at_receivers(tx_xy, base_scene, rx_positions)
    # Maximize total coverage (sum of powers)
    return -jnp.sum(powers)


def optimize_tx_placement(n_steps=60, lr=0.005):
    """Run gradient-based optimization of TX position."""
    base_scene = Scene.square_scene_with_wall()

    # Receiver positions chosen to avoid NaN gradients
    rx_positions = jnp.array([
        [0.2, 0.2], [0.8, 0.2],
        [0.2, 0.5], [0.8, 0.5],
        [0.2, 0.8], [0.8, 0.8],
    ])

    tx_xy = jnp.array([0.15, 0.85])  # initial TX position

    optimizer = optax.adam(lr)
    opt_state = optimizer.init(tx_xy)
    grad_fn = jax.value_and_grad(loss_fn, argnums=0)

    history = {"tx_x": [], "tx_y": [], "loss": []}

    print(f"Optimizing TX placement over {n_steps} steps...")
    print(f"  Receivers: {len(rx_positions)} positions")
    print(f"  Initial TX: ({float(tx_xy[0]):.3f}, {float(tx_xy[1]):.3f})")

    for step in range(n_steps):
        loss, grads = grad_fn(tx_xy, base_scene, rx_positions)
        updates, opt_state = optimizer.update(grads, opt_state)
        tx_xy = optax.apply_updates(tx_xy, updates)
        tx_xy = jnp.clip(tx_xy, 0.05, 0.95)

        history["tx_x"].append(float(tx_xy[0]))
        history["tx_y"].append(float(tx_xy[1]))
        history["loss"].append(float(loss))

        if step % 15 == 0 or step == n_steps - 1:
            print(f"  Step {step:3d}: loss={float(loss):.2f} dB, "
                  f"TX=({float(tx_xy[0]):.3f}, {float(tx_xy[1]):.3f})")

    return tx_xy, history, base_scene, rx_positions


def plot_optimization(tx_final, history, scene, rx_positions):
    """Visualize the optimization trajectory and convergence."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Trajectory on scene
    ax = axes[0]
    scene.plot(ax)

    tx_xs, tx_ys = history["tx_x"], history["tx_y"]
    ax.plot(tx_xs, tx_ys, "r-", alpha=0.5, linewidth=1, label="TX trajectory")
    ax.plot(tx_xs[0], tx_ys[0], "ro", markersize=12, label="Start")
    ax.plot(tx_xs[-1], tx_ys[-1], "r*", markersize=18,
            markeredgecolor="black", label="Optimized TX")
    ax.scatter(rx_positions[:, 0], rx_positions[:, 1],
               c="blue", s=80, marker="s", label="Receivers", zorder=5)

    ax.set_title("TX Placement Optimization Trajectory", fontsize=13)
    ax.set_aspect("equal")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Right: Loss curve
    ax2 = axes[1]
    ax2.plot(history["loss"], "b-", linewidth=2)
    ax2.set_xlabel("Optimization Step", fontsize=12)
    ax2.set_ylabel("Loss (-min power dB)", fontsize=12)
    ax2.set_title("Optimization Convergence", fontsize=13)
    ax2.grid(True, alpha=0.3)

    plt.suptitle("Gradient-Based TX Placement via Differentiable Ray Tracing",
                 fontsize=15, y=1.02)
    plt.tight_layout()
    plt.savefig("04_tx_optimization.png", dpi=150, bbox_inches="tight")
    print("Saved 04_tx_optimization.png")


def plot_before_after_power(tx_init, tx_final, scene, rx_positions):
    """Compare power maps before and after optimization."""
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    for ax, tx_xy, title in zip(
        axes, [tx_init, tx_final],
        ["Before Optimization", "After Optimization"]
    ):
        s = scene.update_transmitters(tx=Point(xy=tx_xy))
        X, Y = s.grid(60)
        with enable_approx():
            power = s.accumulate_on_receivers_grid_over_paths(
                X, Y, fun=received_power, reduce_all=True,
                min_order=0, max_order=1,
            )
        power_db = 10.0 * jnp.log10(power / P0 + 1e-20)
        vmin = max(float(jnp.nanmin(power_db)), -80)
        im = ax.pcolormesh(X, Y, power_db, shading="auto", cmap="inferno", vmin=vmin)
        fig.colorbar(im, ax=ax, label="Power (dB)")
        s.plot(ax)
        ax.scatter(rx_positions[:, 0], rx_positions[:, 1],
                   c="cyan", s=60, marker="s", edgecolors="white")
        ax.set_title(f"{title}\nTX=({float(tx_xy[0]):.3f}, {float(tx_xy[1]):.3f})",
                     fontsize=13)
        ax.set_aspect("equal")

    plt.suptitle("Power Map: Before vs After TX Optimization", fontsize=15)
    plt.tight_layout()
    plt.savefig("04_before_after.png", dpi=150, bbox_inches="tight")
    print("Saved 04_before_after.png")


if __name__ == "__main__":
    print("=" * 50)
    print("DiffeRT2d — TX Placement Optimization")
    print("=" * 50)

    tx_init = jnp.array([0.15, 0.85])
    tx_final, history, scene, rx_pos = optimize_tx_placement(n_steps=60, lr=0.005)

    print(f"\nFinal TX: ({float(tx_final[0]):.4f}, {float(tx_final[1]):.4f})")
    print(f"Loss: {history['loss'][0]:.4f} -> {history['loss'][-1]:.4f}")

    plot_optimization(tx_final, history, scene, rx_pos)

    if not jnp.any(jnp.isnan(tx_final)):
        plot_before_after_power(tx_init, tx_final, scene, rx_pos)

    print("\nDone!")
