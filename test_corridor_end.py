#!/usr/bin/env python
"""
Test Corridor End Effect
=========================

Visualize extinction learning when ball reaches corridor end.
"""

import numpy as np
import matplotlib.pyplot as plt
from ballpushing_simulation import Simulation


def test_corridor_end_extinction():
    """Run a single fly to show extinction at corridor end."""

    sim = Simulation(corridor_length=50.0)
    fly = sim.add_fly(is_naive=True, genotype="Control")
    ball = sim.add_ball(position=(25.0, 0.0))

    # Track detailed metrics
    ball_positions = []
    approach_probs = []
    push_events = []
    failed_push_events = []
    consecutive_failures = []

    for step in range(400):
        sim.step()

        ball_positions.append(ball.position[0])

        # Get approach probability
        near_ball_probs = fly.behavior_manager.behavior_probabilities.get(
            "near_ball", {}
        )
        approach_probs.append(near_ball_probs.get("approach_ball", 0))

        # Track events
        if fly.history:
            last_event = fly.history[-1]["outcome"].effects
            if last_event.get("push_direction") == "forward":
                push_events.append((step, ball.position[0]))
            elif last_event.get("push_failed"):
                failed_push_events.append((step, ball.position[0]))

        consecutive_failures.append(fly.behavior_manager.consecutive_failed_pushes)

    # Create visualization
    fig, axes = plt.subplots(3, 1, figsize=(14, 12))

    # Panel 1: Ball position over time
    ax = axes[0]
    ax.plot(ball_positions, "b-", linewidth=2, label="Ball position")
    ax.axhline(y=50, color="red", linestyle="--", linewidth=2, label="Corridor end")
    ax.axhline(y=25, color="gray", linestyle=":", alpha=0.5, label="Initial position")

    # Mark successful pushes
    if push_events:
        push_steps, push_pos = zip(*push_events)
        ax.scatter(
            push_steps,
            push_pos,
            color="green",
            s=30,
            alpha=0.6,
            marker="^",
            label=f"Successful pushes (n={len(push_events)})",
        )

    # Mark failed pushes
    if failed_push_events:
        fail_steps, fail_pos = zip(*failed_push_events)
        ax.scatter(
            fail_steps,
            fail_pos,
            color="red",
            s=50,
            alpha=0.8,
            marker="x",
            label=f"Failed pushes (n={len(failed_push_events)})",
        )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Ball Position (x)", fontsize=12)
    ax.set_title(
        "Ball Position with Corridor End (Extinction)", fontsize=14, fontweight="bold"
    )
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    # Panel 2: Approach probability over time
    ax = axes[1]
    ax.plot(approach_probs, "purple", linewidth=2)
    ax.axhline(
        y=0.15, color="gray", linestyle="--", alpha=0.5, label="Initial probability"
    )
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Approach Probability", fontsize=12)
    ax.set_title(
        "Approach Probability Evolution (Extinction Learning)",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Panel 3: Consecutive failed pushes
    ax = axes[2]
    ax.plot(consecutive_failures, "orange", linewidth=2)
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Consecutive Failed Pushes", fontsize=12)
    ax.set_title(
        "Extinction Counter (Consecutive Failures)", fontsize=14, fontweight="bold"
    )
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("corridor_end_extinction.png", dpi=150, bbox_inches="tight")
    print("Plot saved: corridor_end_extinction.png")
    plt.show()

    # Print summary
    print("\n" + "=" * 60)
    print("CORRIDOR END EXTINCTION TEST")
    print("=" * 60)
    print(f"Final ball position: {ball.position[0]:.2f} units")
    print(f"Corridor end: 50.00 units")
    print(f'Ball reached end: {"YES" if ball.position[0] >= 49.5 else "NO"}')
    print(f"Total successful pushes: {len(push_events)}")
    print(f"Total failed pushes (at end): {len(failed_push_events)}")
    print(f"Max consecutive failures: {max(consecutive_failures)}")
    print(f"Final approach probability: {approach_probs[-1]:.3f}")
    print(f"Initial approach probability: 0.150")
    print(f"Change: {approach_probs[-1] - 0.15:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    test_corridor_end_extinction()
