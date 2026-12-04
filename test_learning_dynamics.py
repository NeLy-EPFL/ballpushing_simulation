#!/usr/bin/env python
"""
Test Learning Dynamics
======================

Compare flies with different early experiences to show:
1. Effect of early backward pulls (inhibition)
2. Logistic learning curve with successful pushes
"""

import numpy as np
import matplotlib.pyplot as plt
from ballpushing_simulation import Simulation


def detailed_trajectory_analysis(n_simulations=10):
    """Track detailed learning trajectories showing push/pull events."""

    print(f"Running {n_simulations} detailed simulations...")

    results = []

    for i in range(n_simulations):
        sim = Simulation()
        fly = sim.add_fly(is_naive=True)
        ball = sim.add_ball(position=(25.0, 0.0))

        # Track events over time
        ball_positions = []
        approach_probs = []
        push_events = []
        pull_events = []

        for step in range(400):
            sim.step()

            # Record ball position
            ball_positions.append(ball.position[0])

            # Record approach probability
            near_ball_probs = fly.behavior_manager.behavior_probabilities.get(
                "near_ball", {}
            )
            approach_probs.append(near_ball_probs.get("approach_ball", 0))

            # Check for push/pull events
            if fly.history:
                last_event = fly.history[-1]["outcome"].effects
                if last_event.get("push_direction") == "forward":
                    push_events.append((step, ball.position[0]))
                elif last_event.get("push_direction") == "backward":
                    pull_events.append((step, ball.position[0]))

        # Categorize by early experience
        early_pulls = sum(1 for step, _ in pull_events if step < 100)
        early_pushes = sum(1 for step, _ in push_events if step < 100)

        results.append(
            {
                "id": i,
                "ball_positions": ball_positions,
                "approach_probs": approach_probs,
                "push_events": push_events,
                "pull_events": pull_events,
                "early_pulls": early_pulls,
                "early_pushes": early_pushes,
                "total_pushes": len(push_events),
                "total_pulls": len(pull_events),
                "final_displacement": ball.position[0] - 25.0,
            }
        )

        print(
            f"  Fly {i+1}: Early pulls={early_pulls}, Early pushes={early_pushes}, "
            + f"Total pushes={len(push_events)}, Final displacement={ball.position[0]-25.0:.1f}"
        )

    return results


def plot_learning_dynamics(results):
    """Plot learning dynamics showing S-curve and pull inhibition."""

    # Separate by early experience
    early_pull_flies = [
        r for r in results if r["early_pulls"] > 0 and r["early_pushes"] == 0
    ]
    early_push_flies = [
        r for r in results if r["early_pushes"] > 0 and r["early_pulls"] == 0
    ]
    mixed_flies = [r for r in results if r["early_pushes"] > 0 and r["early_pulls"] > 0]
    no_contact_flies = [
        r for r in results if r["early_pushes"] == 0 and r["early_pulls"] == 0
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --- Panel 1: Ball trajectories by early experience ---
    ax = axes[0, 0]

    for r in early_pull_flies:
        ax.plot(r["ball_positions"], color="red", alpha=0.3, linewidth=1)
    for r in early_push_flies:
        ax.plot(r["ball_positions"], color="green", alpha=0.3, linewidth=1)
    for r in mixed_flies:
        ax.plot(r["ball_positions"], color="orange", alpha=0.3, linewidth=1)

    # Plot means
    if early_pull_flies:
        mean_pull = np.mean([r["ball_positions"] for r in early_pull_flies], axis=0)
        ax.plot(
            mean_pull,
            color="darkred",
            linewidth=3,
            label=f"Early pulls (n={len(early_pull_flies)})",
        )
    if early_push_flies:
        mean_push = np.mean([r["ball_positions"] for r in early_push_flies], axis=0)
        ax.plot(
            mean_push,
            color="darkgreen",
            linewidth=3,
            label=f"Early pushes (n={len(early_push_flies)})",
        )
    if mixed_flies:
        mean_mixed = np.mean([r["ball_positions"] for r in mixed_flies], axis=0)
        ax.plot(
            mean_mixed,
            color="darkorange",
            linewidth=3,
            label=f"Mixed (n={len(mixed_flies)})",
        )

    ax.axhline(y=25, color="black", linestyle="--", alpha=0.5, label="Initial position")
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Ball Position", fontsize=12)
    ax.set_title(
        "Ball Trajectories by Early Experience", fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Approach probability evolution ---
    ax = axes[0, 1]

    for r in early_pull_flies:
        ax.plot(r["approach_probs"], color="red", alpha=0.3, linewidth=1)
    for r in early_push_flies:
        ax.plot(r["approach_probs"], color="green", alpha=0.3, linewidth=1)

    if early_pull_flies:
        mean_prob_pull = np.mean(
            [r["approach_probs"] for r in early_pull_flies], axis=0
        )
        ax.plot(mean_prob_pull, color="darkred", linewidth=3, label=f"Early pulls")
    if early_push_flies:
        mean_prob_push = np.mean(
            [r["approach_probs"] for r in early_push_flies], axis=0
        )
        ax.plot(mean_prob_push, color="darkgreen", linewidth=3, label=f"Early pushes")

    ax.axhline(
        y=0.15, color="black", linestyle="--", alpha=0.5, label="Initial probability"
    )
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Approach Probability", fontsize=12)
    ax.set_title(
        "Approach Probability Evolution (S-curve)", fontsize=14, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: Push/Pull events over time ---
    ax = axes[1, 0]

    # Sample one successful fly to show events
    if early_push_flies:
        sample = early_push_flies[0]
        ax.plot(
            sample["ball_positions"], color="blue", linewidth=2, label="Ball position"
        )

        # Mark push events
        if sample["push_events"]:
            push_steps, push_pos = zip(*sample["push_events"])
            ax.scatter(
                push_steps,
                push_pos,
                color="green",
                s=100,
                marker="^",
                label=f"Forward pushes (n={len(push_steps)})",
                zorder=5,
            )

        # Mark pull events
        if sample["pull_events"]:
            pull_steps, pull_pos = zip(*sample["pull_events"])
            ax.scatter(
                pull_steps,
                pull_pos,
                color="red",
                s=100,
                marker="v",
                label=f"Backward pulls (n={len(pull_steps)})",
                zorder=5,
            )

        ax.axhline(y=25, color="black", linestyle="--", alpha=0.5)
        ax.set_xlabel("Time Step", fontsize=12)
        ax.set_ylabel("Ball Position", fontsize=12)
        ax.set_title(
            "Example: Push/Pull Events (Successful Fly)", fontsize=14, fontweight="bold"
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    # --- Panel 4: Summary statistics ---
    ax = axes[1, 1]
    ax.axis("off")

    summary = f"""
    LEARNING DYNAMICS ANALYSIS
    
    Total flies: {len(results)}
    
    Early Experience (first 100 steps):
      • Early pulls only: {len(early_pull_flies)} flies
      • Early pushes only: {len(early_push_flies)} flies
      • Mixed experience: {len(mixed_flies)} flies
      • No contact: {len(no_contact_flies)} flies
    
    Effect of Early Pulls (inhibition):
      • Flies with early pulls:
        - Mean displacement: {np.mean([r['final_displacement'] for r in early_pull_flies]) if early_pull_flies else 0:.1f} units
        - Success rate: {sum(1 for r in early_pull_flies if r['final_displacement'] > 10)/len(early_pull_flies)*100 if early_pull_flies else 0:.0f}%
    
    Effect of Early Pushes (reinforcement):
      • Flies with early pushes:
        - Mean displacement: {np.mean([r['final_displacement'] for r in early_push_flies]) if early_push_flies else 0:.1f} units
        - Success rate: {sum(1 for r in early_push_flies if r['final_displacement'] > 10)/len(early_push_flies)*100 if early_push_flies else 0:.0f}%
    
    Push/Pull Statistics:
      • Mean total pushes: {np.mean([r['total_pushes'] for r in results]):.1f}
      • Mean total pulls: {np.mean([r['total_pulls'] for r in results]):.1f}
      • Push/Pull ratio: {np.mean([r['total_pushes'] for r in results])/np.mean([r['total_pulls'] for r in results]) if np.mean([r['total_pulls'] for r in results]) > 0 else float('inf'):.1f}
    """

    ax.text(
        0.1,
        0.9,
        summary,
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment="top",
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.3),
    )

    plt.tight_layout()
    plt.savefig("learning_dynamics_analysis.png", dpi=150, bbox_inches="tight")
    print("\nPlot saved: learning_dynamics_analysis.png")
    plt.show()


if __name__ == "__main__":
    results = detailed_trajectory_analysis(n_simulations=10)
    plot_learning_dynamics(results)
