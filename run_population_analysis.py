#!/usr/bin/env python
"""
Population Analysis Script
==========================

Run multiple flies and visualize individual and average ball trajectories.
"""

import numpy as np
import matplotlib.pyplot as plt
from ballpushing_simulation import Simulation


def run_population_simulation(n_flies=50, n_steps=300):
    """
    Run simulation with multiple flies and collect trajectories.

    Args:
        n_flies: Number of flies to simulate
        n_steps: Number of steps per simulation

    Returns:
        Dictionary with individual trajectories and statistics
    """
    print(f"Running population analysis with {n_flies} flies...")
    print()

    trajectories = []
    stats = []

    for i in range(n_flies):
        # Run individual simulation
        sim = Simulation()
        fly = sim.add_fly(is_naive=True)
        ball = sim.add_ball(position=(25.0, 0.0))

        sim.run(n_steps=n_steps, verbose=False)

        # Extract ball position over time
        ball_positions = []
        for step_data in sim.history:
            if step_data["ball_states"]:
                ball_positions.append(step_data["ball_states"][0]["position"][0])

        trajectories.append(ball_positions)

        # Collect statistics
        reached_ball = any(h["state"] == "at_ball" for h in fly.history)
        final_displacement = ball.position[0] - 25.0
        final_exposure = fly.behavior_manager.ball_exposure_time

        stats.append(
            {
                "fly_id": i + 1,
                "reached_ball": reached_ball,
                "displacement": final_displacement,
                "exposure": final_exposure,
            }
        )

        if (i + 1) % 10 == 0:
            print(f"  Completed {i + 1}/{n_flies} flies...")

    return {"trajectories": trajectories, "stats": stats, "n_steps": n_steps}


def plot_population_trajectories(results, save_path="population_analysis.png"):
    """
    Plot individual trajectories (faint) and population average (solid).

    Args:
        results: Dictionary from run_population_simulation
        save_path: Path to save figure
    """
    trajectories = results["trajectories"]
    stats = results["stats"]
    n_steps = results["n_steps"]

    # Pad trajectories to same length (some may be shorter)
    max_len = max(len(t) for t in trajectories)
    padded_trajectories = []
    for traj in trajectories:
        padded = np.array(traj + [traj[-1]] * (max_len - len(traj)))
        padded_trajectories.append(padded)

    trajectories_array = np.array(padded_trajectories)
    time_steps = np.arange(max_len)

    # Calculate statistics
    mean_trajectory = np.mean(trajectories_array, axis=0)
    std_trajectory = np.std(trajectories_array, axis=0)

    # Create figure with 2x2 grid: trajectories and histogram on left, text box on right
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(
        2, 2, width_ratios=[2, 1], height_ratios=[1, 1], hspace=0.3, wspace=0.3
    )
    ax1 = fig.add_subplot(gs[0, 0])  # Top left: trajectories
    ax2 = fig.add_subplot(gs[1, 0])  # Bottom left: histogram
    ax3 = fig.add_subplot(gs[:, 1])  # Right side (spans both rows): text box
    ax3.axis("off")  # Hide axes for text box subplot

    # --- Top panel: Ball trajectories ---
    # Plot individual trajectories (faint)
    for traj in trajectories_array:
        ax1.plot(time_steps, traj, color="gray", alpha=0.15, linewidth=0.8)

    # Plot mean trajectory (solid)
    ax1.plot(
        time_steps,
        mean_trajectory,
        color="blue",
        linewidth=3,
        label=f"Population mean (n={len(trajectories)})",
    )

    # Plot confidence interval
    ax1.fill_between(
        time_steps,
        mean_trajectory - std_trajectory,
        mean_trajectory + std_trajectory,
        color="blue",
        alpha=0.2,
        label="±1 SD",
    )

    # Mark initial position
    ax1.axhline(
        y=25.0, color="red", linestyle="--", alpha=0.5, label="Initial ball position"
    )

    ax1.set_xlabel("Time Step", fontsize=12)
    ax1.set_ylabel("Ball Position (x)", fontsize=12)
    ax1.set_title("Population Ball Trajectories", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # --- Bottom panel: Statistics ---
    success_rate = sum(1 for s in stats if s["reached_ball"]) / len(stats) * 100
    displacements = [s["displacement"] for s in stats if s["reached_ball"]]
    exposures = [s["exposure"] for s in stats]

    # Create text summary
    summary_text = f"""
    Population Statistics (n={len(stats)} flies, {n_steps} steps):
    
    Success Rate: {success_rate:.1f}% reached ball
    
    Ball Displacement (successful flies):
      Mean: {np.mean(displacements) if displacements else 0:.1f} ± {np.std(displacements) if displacements else 0:.1f} units
      Range: {min(displacements) if displacements else 0:.1f} - {max(displacements) if displacements else 0:.1f} units
    
    Habituation (all flies):
      Mean exposure: {np.mean(exposures):.1f} ± {np.std(exposures):.1f}
      Range: {min(exposures):.0f} - {max(exposures):.0f}
    """

    # Plot histogram of final displacements
    all_final_positions = trajectories_array[:, -1]
    ax2.hist(
        all_final_positions, bins=30, color="steelblue", alpha=0.7, edgecolor="black"
    )
    ax2.axvline(
        x=25.0, color="red", linestyle="--", linewidth=2, label="Initial position"
    )
    ax2.axvline(
        x=np.mean(all_final_positions),
        color="blue",
        linestyle="-",
        linewidth=2,
        label="Mean final position",
    )

    ax2.set_xlabel("Final Ball Position (x)", fontsize=12)
    ax2.set_ylabel("Number of Flies", fontsize=12)
    ax2.set_title(
        "Distribution of Final Ball Positions", fontsize=14, fontweight="bold"
    )
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis="y")

    # --- Third panel: Statistics text box in its own subplot ---
    ax3.text(
        0.5,
        0.5,
        summary_text,
        fontsize=11,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5, pad=1.5),
        family="monospace",
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved: {save_path}")
    plt.show()

    return fig


if __name__ == "__main__":
    # Run population simulation
    results = run_population_simulation(n_flies=50, n_steps=300)

    # Create visualization
    plot_population_trajectories(results)

    # Print summary statistics
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)

    stats = results["stats"]
    successful = [s for s in stats if s["reached_ball"]]

    print(
        f"Success rate: {len(successful)}/{len(stats)} ({len(successful)/len(stats)*100:.1f}%)"
    )
    print(
        f'Mean displacement (successful): {np.mean([s["displacement"] for s in successful]) if successful else 0:.1f} units'
    )
    print(f'Mean exposure (all flies): {np.mean([s["exposure"] for s in stats]):.1f}')
    print("=" * 60)
