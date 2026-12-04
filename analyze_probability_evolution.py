#!/usr/bin/env python
"""
Probability Evolution Analysis
===============================

Detailed tracking of probability evolution over time for all behaviors.
"""

import numpy as np
import matplotlib.pyplot as plt
from ballpushing_simulation import Simulation


def analyze_probability_evolution(n_steps=400, genotype="Control"):
    """
    Run a single fly and track all probability evolution.

    Args:
        n_steps: Number of simulation steps
        genotype: Fly genotype

    Returns:
        Dictionary with tracked probabilities
    """
    sim = Simulation(corridor_length=50.0)
    fly = sim.add_fly(is_naive=True, genotype=genotype)
    ball = sim.add_ball(position=(25.0, 0.0))

    # Track probabilities over time
    ball_positions = []

    # Near ball state probabilities
    approach_probs = []
    backoff_probs = []

    # At ball state probabilities
    flailing_probs = []
    leg_pushing_probs = []
    head_pushing_probs = []
    hindlegs_bracing_probs = []
    stop_interaction_probs = []

    # Track state
    states = []

    # Track events
    push_forward_events = []
    pull_backward_events = []
    failed_push_events = []

    for step in range(n_steps):
        sim.step()

        ball_positions.append(ball.position[0])
        states.append(fly.state)

        # Get probabilities from behavior_manager
        near_ball_probs = fly.behavior_manager.behavior_probabilities.get(
            "near_ball", {}
        )
        approach_probs.append(near_ball_probs.get("approach_ball", 0))
        backoff_probs.append(near_ball_probs.get("back_off", 0))

        at_ball_probs = fly.behavior_manager.behavior_probabilities.get("at_ball", {})
        flailing_probs.append(at_ball_probs.get("flailing", 0))
        leg_pushing_probs.append(at_ball_probs.get("leg_pushing", 0))
        head_pushing_probs.append(at_ball_probs.get("head_pushing", 0))
        hindlegs_bracing_probs.append(at_ball_probs.get("hindlegs_bracing", 0))
        stop_interaction_probs.append(at_ball_probs.get("stop_interaction", 0))

        # Track events
        if fly.history:
            last_event = fly.history[-1]["outcome"].effects
            if last_event.get("push_direction") == "forward":
                push_forward_events.append(step)
            elif last_event.get("push_direction") == "backward":
                pull_backward_events.append(step)
            elif last_event.get("push_failed"):
                failed_push_events.append(step)

    return {
        "ball_positions": ball_positions,
        "states": states,
        "approach_probs": approach_probs,
        "backoff_probs": backoff_probs,
        "flailing_probs": flailing_probs,
        "leg_pushing_probs": leg_pushing_probs,
        "head_pushing_probs": head_pushing_probs,
        "hindlegs_bracing_probs": hindlegs_bracing_probs,
        "stop_interaction_probs": stop_interaction_probs,
        "push_forward_events": push_forward_events,
        "pull_backward_events": pull_backward_events,
        "failed_push_events": failed_push_events,
    }


def plot_probability_evolution(
    data, genotype="Control", save_path="probability_evolution.png"
):
    """
    Create comprehensive probability evolution plots.

    Args:
        data: Dictionary from analyze_probability_evolution
        genotype: Fly genotype for title
        save_path: Path to save figure
    """
    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(4, 2, hspace=0.35, wspace=0.3)

    time_steps = np.arange(len(data["ball_positions"]))

    # --- Panel 1: Ball position with events ---
    ax = fig.add_subplot(gs[0, :])
    ax.plot(
        time_steps, data["ball_positions"], "b-", linewidth=2, label="Ball position"
    )
    ax.axhline(y=50, color="red", linestyle="--", linewidth=2, label="Corridor end")
    ax.axhline(y=25, color="gray", linestyle=":", alpha=0.5, label="Initial position")

    # Mark events
    if data["push_forward_events"]:
        ax.scatter(
            data["push_forward_events"],
            [data["ball_positions"][i] for i in data["push_forward_events"]],
            color="green",
            s=20,
            alpha=0.5,
            marker="^",
            label=f'Forward push (n={len(data["push_forward_events"])})',
        )
    if data["pull_backward_events"]:
        ax.scatter(
            data["pull_backward_events"],
            [data["ball_positions"][i] for i in data["pull_backward_events"]],
            color="orange",
            s=20,
            alpha=0.5,
            marker="v",
            label=f'Backward pull (n={len(data["pull_backward_events"])})',
        )
    if data["failed_push_events"]:
        ax.scatter(
            data["failed_push_events"],
            [data["ball_positions"][i] for i in data["failed_push_events"]],
            color="red",
            s=30,
            alpha=0.7,
            marker="x",
            label=f'Failed push (n={len(data["failed_push_events"])})',
        )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Ball Position (x)", fontsize=12)
    ax.set_title(
        f"{genotype}: Ball Position & Push/Pull Events", fontsize=14, fontweight="bold"
    )
    ax.legend(loc="upper left", fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Engagement probabilities (near_ball state) ---
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(
        time_steps,
        data["approach_probs"],
        "green",
        linewidth=2.5,
        label="Approach ball",
    )
    ax.plot(time_steps, data["backoff_probs"], "red", linewidth=2.5, label="Back off")
    ax.axhline(y=0.15, color="green", linestyle=":", alpha=0.5)
    ax.axhline(y=0.85, color="red", linestyle=":", alpha=0.5)
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title("Engagement Probabilities (Near Ball)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])

    # --- Panel 3: Pushing behavior probabilities (at_ball state) ---
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(
        time_steps,
        data["flailing_probs"],
        color="#FF6B6B",
        linewidth=2,
        label="Flailing",
    )
    ax.plot(
        time_steps,
        data["leg_pushing_probs"],
        color="#4ECDC4",
        linewidth=2,
        label="Leg pushing",
    )
    ax.plot(
        time_steps,
        data["head_pushing_probs"],
        color="#45B7D1",
        linewidth=2,
        label="Head pushing",
    )
    ax.plot(
        time_steps,
        data["hindlegs_bracing_probs"],
        color="#96CEB4",
        linewidth=2,
        label="Hindlegs bracing",
    )
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title(
        "Pushing Behavior Probabilities (At Ball)", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.6])

    # --- Panel 4: Stop interaction probability ---
    ax = fig.add_subplot(gs[2, 0])
    ax.plot(time_steps, data["stop_interaction_probs"], color="purple", linewidth=2.5)
    ax.axhline(y=0.3, color="purple", linestyle=":", alpha=0.5, label="Initial")
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title(
        "Stop Interaction Probability (Disengagement)", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.8])

    # --- Panel 5: State distribution over time ---
    ax = fig.add_subplot(gs[2, 1])
    state_colors = {
        "in_chamber": "#CCCCCC",
        "in_corridor": "#FFE66D",
        "near_ball": "#FF6B6B",
        "at_ball": "#4ECDC4",
    }

    # Create state timeline
    state_numeric = []
    state_labels = ["in_chamber", "in_corridor", "near_ball", "at_ball"]
    for state in data["states"]:
        if state in state_labels:
            state_numeric.append(state_labels.index(state))
        else:
            state_numeric.append(-1)

    for i, state_name in enumerate(state_labels):
        mask = np.array(state_numeric) == i
        if np.any(mask):
            ax.fill_between(
                time_steps,
                0,
                1,
                where=mask,
                color=state_colors[state_name],
                alpha=0.7,
                label=state_name,
            )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("State", fontsize=12)
    ax.set_title("Behavioral State Over Time", fontsize=13, fontweight="bold")
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["", ""])
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim([0, 1])

    # --- Panel 6: Summary statistics ---
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")

    # Count time in each state
    state_counts = {s: data["states"].count(s) for s in state_labels}
    total_steps = len(data["states"])

    summary_text = f"""
    PROBABILITY EVOLUTION SUMMARY - {genotype}
    
    Ball Displacement:
      Final position: {data['ball_positions'][-1]:.1f} units (initial: 25.0)
      Displacement: {data['ball_positions'][-1] - 25.0:.1f} units
      Reached corridor end: {"YES" if data['ball_positions'][-1] >= 49.5 else "NO"}
    
    Push/Pull Events:
      Forward pushes: {len(data['push_forward_events'])}
      Backward pulls: {len(data['pull_backward_events'])}
      Failed pushes (extinction): {len(data['failed_push_events'])}
      Push/Pull ratio: {len(data['push_forward_events'])/(len(data['pull_backward_events'])+1):.2f}
    
    Probability Evolution (Initial → Final):
      Approach ball: 0.150 → {data['approach_probs'][-1]:.3f} (Δ{data['approach_probs'][-1]-0.15:+.3f})
      Back off: 0.850 → {data['backoff_probs'][-1]:.3f} (Δ{data['backoff_probs'][-1]-0.85:+.3f})
      Head pushing: 0.100 → {data['head_pushing_probs'][-1]:.3f} (Δ{data['head_pushing_probs'][-1]-0.10:+.3f})
      Stop interaction: 0.300 → {data['stop_interaction_probs'][-1]:.3f} (Δ{data['stop_interaction_probs'][-1]-0.30:+.3f})
    
    Time in Each State:
      In chamber: {state_counts.get('in_chamber', 0)} steps ({state_counts.get('in_chamber', 0)/total_steps*100:.1f}%)
      In corridor: {state_counts.get('in_corridor', 0)} steps ({state_counts.get('in_corridor', 0)/total_steps*100:.1f}%)
      Near ball: {state_counts.get('near_ball', 0)} steps ({state_counts.get('near_ball', 0)/total_steps*100:.1f}%)
      At ball: {state_counts.get('at_ball', 0)} steps ({state_counts.get('at_ball', 0)/total_steps*100:.1f}%)
    """

    ax.text(
        0.5,
        0.5,
        summary_text,
        transform=ax.transAxes,
        fontsize=11,
        ha="center",
        va="center",
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3, pad=1.5),
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved: {save_path}")
    plt.show()


if __name__ == "__main__":
    print("Analyzing probability evolution for Control genotype...")
    data = analyze_probability_evolution(n_steps=400, genotype="Control")
    plot_probability_evolution(data, genotype="Control")
