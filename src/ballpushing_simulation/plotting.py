"""
Visualization and Analysis Module
===================================

Functions for plotting simulation results, including ball position
and behavioral probability evolution over time.
"""

from typing import List, Dict, Any, Optional
import matplotlib.pyplot as plt
import numpy as np


def plot_ball_trajectory(
    history: List[Dict[str, Any]],
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot ball position over time.

    Args:
        history: Simulation history from Simulation.history
        save_path: Optional path to save the figure
        show: Whether to display the figure

    Returns:
        matplotlib Figure object
    """
    # Extract ball positions over time
    time_steps = []
    ball_x_positions = []
    ball_y_positions = []

    for step_data in history:
        time_steps.append(step_data["time_step"])
        if step_data["ball_states"]:
            ball_x_positions.append(step_data["ball_states"][0]["position"][0])
            ball_y_positions.append(step_data["ball_states"][0]["position"][1])

    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # Plot X position (corridor position)
    ax1.plot(time_steps, ball_x_positions, "b-", linewidth=2, label="Ball X position")
    ax1.axhline(
        y=ball_x_positions[0],
        color="r",
        linestyle="--",
        alpha=0.5,
        label="Initial position",
    )
    ax1.set_xlabel("Time Step", fontsize=12)
    ax1.set_ylabel("X Position (corridor)", fontsize=12)
    ax1.set_title("Ball Position Over Time", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Calculate net displacement
    displacement = ball_x_positions[-1] - ball_x_positions[0]
    ax1.text(
        0.02,
        0.98,
        f"Net displacement: {displacement:.2f}",
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # Plot Y position (should be mostly constant in corridor)
    ax2.plot(time_steps, ball_y_positions, "g-", linewidth=2)
    ax2.set_xlabel("Time Step", fontsize=12)
    ax2.set_ylabel("Y Position", fontsize=12)
    ax2.set_title("Ball Y Position (should be stable in corridor)", fontsize=12)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_probability_evolution(
    fly,
    behaviors_to_plot: Optional[List[str]] = None,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot evolution of behavioral probabilities over time.

    Args:
        fly: Fly object with behavior_manager.probability_history
        behaviors_to_plot: List of specific behaviors to plot, or None for key behaviors
        save_path: Optional path to save the figure
        show: Whether to display the figure

    Returns:
        matplotlib Figure object
    """
    history = fly.behavior_manager.probability_history

    if not history:
        print("No probability history available")
        return None

    # Default behaviors to plot if not specified
    if behaviors_to_plot is None:
        behaviors_to_plot = {
            "near_ball": ["approach_ball", "back_off"],
            "at_ball": ["leg_pushing", "head_pushing", "flailing", "stop_interaction"],
        }

    # Create figure with subplots for each state
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Extract steps
    steps = [entry["step"] for entry in history]

    # Plot near_ball probabilities
    ax = axes[0]
    for behavior in behaviors_to_plot.get("near_ball", []):
        probs = [
            entry["probabilities"].get("near_ball", {}).get(behavior, 0)
            for entry in history
        ]
        ax.plot(
            steps,
            probs,
            linewidth=2,
            marker="o",
            markersize=3,
            label=behavior,
            alpha=0.8,
        )

    ax.set_xlabel("Behavior Count", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title(
        'Behavioral Probabilities in "near_ball" State', fontsize=14, fontweight="bold"
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # Plot at_ball probabilities
    ax = axes[1]
    for behavior in behaviors_to_plot.get("at_ball", []):
        probs = [
            entry["probabilities"].get("at_ball", {}).get(behavior, 0)
            for entry in history
        ]
        ax.plot(
            steps,
            probs,
            linewidth=2,
            marker="o",
            markersize=3,
            label=behavior,
            alpha=0.8,
        )

    ax.set_xlabel("Behavior Count", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title(
        'Behavioral Probabilities in "at_ball" State', fontsize=14, fontweight="bold"
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def plot_combined_analysis(
    simulation,
    fly_index: int = 0,
    save_path: Optional[str] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Create a combined figure showing ball trajectory and probability evolution.

    Args:
        simulation: Simulation object with history and flies
        fly_index: Index of the fly to analyze
        save_path: Optional path to save the figure
        show: Whether to display the figure

    Returns:
        matplotlib Figure object
    """
    if not simulation.history or not simulation.flies:
        print("No simulation data available")
        return None

    fly = simulation.flies[fly_index]
    history = simulation.history
    prob_history = fly.behavior_manager.probability_history

    # Create figure
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

    # 1. Ball trajectory (top, spans both columns)
    ax1 = fig.add_subplot(gs[0, :])
    time_steps = [s["time_step"] for s in history]
    ball_x = [s["ball_states"][0]["position"][0] for s in history if s["ball_states"]]

    ax1.plot(
        time_steps[: len(ball_x)], ball_x, "b-", linewidth=2, label="Ball position"
    )
    ax1.axhline(
        y=ball_x[0], color="r", linestyle="--", alpha=0.5, label="Initial position"
    )
    ax1.set_xlabel("Time Step", fontsize=12)
    ax1.set_ylabel("Ball X Position", fontsize=12)
    ax1.set_title("Ball Position Over Time", fontsize=14, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    displacement = ball_x[-1] - ball_x[0]
    ax1.text(
        0.02,
        0.98,
        f"Net displacement: {displacement:.2f}",
        transform=ax1.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # 2. near_ball probabilities (middle left)
    ax2 = fig.add_subplot(gs[1, 0])
    steps = [e["step"] for e in prob_history]

    for behavior in ["approach_ball", "back_off"]:
        probs = [
            e["probabilities"].get("near_ball", {}).get(behavior, 0)
            for e in prob_history
        ]
        ax2.plot(
            steps,
            probs,
            linewidth=2,
            marker="o",
            markersize=2,
            label=behavior,
            alpha=0.8,
        )

    ax2.set_xlabel("Behavior Count", fontsize=11)
    ax2.set_ylabel("Probability", fontsize=11)
    ax2.set_title("Near Ball State Probabilities", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1)

    # 3. at_ball probabilities (middle right)
    ax3 = fig.add_subplot(gs[1, 1])

    for behavior in ["leg_pushing", "head_pushing", "flailing", "stop_interaction"]:
        probs = [
            e["probabilities"].get("at_ball", {}).get(behavior, 0) for e in prob_history
        ]
        ax3.plot(
            steps,
            probs,
            linewidth=2,
            marker="o",
            markersize=2,
            label=behavior,
            alpha=0.8,
        )

    ax3.set_xlabel("Behavior Count", fontsize=11)
    ax3.set_ylabel("Probability", fontsize=11)
    ax3.set_title("At Ball State Probabilities", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, 1)

    # 4. Behavior counts (bottom left)
    ax4 = fig.add_subplot(gs[2, 0])
    stats = simulation.get_summary_statistics()
    behaviors = list(stats["behavior_counts"].keys())
    counts = list(stats["behavior_counts"].values())

    # Sort by count
    sorted_pairs = sorted(zip(behaviors, counts), key=lambda x: x[1], reverse=True)
    behaviors, counts = zip(*sorted_pairs) if sorted_pairs else ([], [])

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(behaviors)))
    ax4.barh(behaviors, counts, color=colors)
    ax4.set_xlabel("Count", fontsize=11)
    ax4.set_title("Behavior Frequency", fontsize=12, fontweight="bold")
    ax4.grid(True, axis="x", alpha=0.3)

    # 5. Push/pull statistics (bottom right)
    ax5 = fig.add_subplot(gs[2, 1])

    # Count push/pull events from fly history
    push_forward = sum(
        1
        for h in fly.history
        if h["outcome"].effects.get("push_direction") == "forward"
    )
    pull_backward = sum(
        1
        for h in fly.history
        if h["outcome"].effects.get("push_direction") == "backward"
    )
    no_effect = sum(
        1
        for h in fly.history
        if h["outcome"].effects.get("ball_moved") == False
        and h["behavior"]
        in ["flailing", "leg_pushing", "head_pushing", "hindlegs_bracing"]
    )

    outcomes = ["Push\nForward", "Pull\nBackward", "No\nEffect"]
    outcome_counts = [push_forward, pull_backward, no_effect]
    colors = ["green", "red", "gray"]

    ax5.bar(outcomes, outcome_counts, color=colors, alpha=0.7)
    ax5.set_ylabel("Count", fontsize=11)
    ax5.set_title("Ball Interaction Outcomes", fontsize=12, fontweight="bold")
    ax5.grid(True, axis="y", alpha=0.3)

    # Add main title
    naive_status = "Naive" if fly.is_naive else "Experienced"
    fig.suptitle(
        f"Ball Pushing Simulation Analysis - {naive_status} Fly",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    if show:
        plt.show()

    return fig


def analyze_learning_trajectory(fly) -> Dict[str, Any]:
    """
    Analyze the learning trajectory of a fly.

    Args:
        fly: Fly object with probability history

    Returns:
        Dictionary with learning metrics
    """
    history = fly.behavior_manager.probability_history

    if len(history) < 2:
        return {"error": "Insufficient history for analysis"}

    # Extract key probabilities over time
    approach_probs = [
        h["probabilities"].get("near_ball", {}).get("approach_ball", 0) for h in history
    ]
    backoff_probs = [
        h["probabilities"].get("near_ball", {}).get("back_off", 0) for h in history
    ]

    # Calculate changes
    approach_change = approach_probs[-1] - approach_probs[0]
    backoff_change = backoff_probs[-1] - backoff_probs[0]

    # Count push/pull events
    push_forward = sum(
        1
        for h in fly.history
        if h["outcome"].effects.get("push_direction") == "forward"
    )
    pull_backward = sum(
        1
        for h in fly.history
        if h["outcome"].effects.get("push_direction") == "backward"
    )

    return {
        "initial_approach_prob": approach_probs[0],
        "final_approach_prob": approach_probs[-1],
        "approach_change": approach_change,
        "initial_backoff_prob": backoff_probs[0],
        "final_backoff_prob": backoff_probs[-1],
        "backoff_change": backoff_change,
        "total_behaviors": len(fly.history),
        "push_forward_count": push_forward,
        "pull_backward_count": pull_backward,
        "net_pushes": push_forward - pull_backward,
    }
