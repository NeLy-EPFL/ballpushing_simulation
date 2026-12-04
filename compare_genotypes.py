#!/usr/bin/env python
"""
Genotype Comparison Script
===========================

Compare behavioral outcomes across different genotypes:
- Control (wild-type)
- LC10-2 (increased head pushing, minimal flailing)
- IR8a (increased flailing, more active)
"""

import numpy as np
import matplotlib.pyplot as plt
from ballpushing_simulation import Simulation


def run_genotype_comparison(n_flies_per_genotype=30, n_steps=300):
    """
    Run simulations for all genotypes and compare outcomes.

    Args:
        n_flies_per_genotype: Number of flies to simulate per genotype
        n_steps: Number of steps per simulation

    Returns:
        Dictionary with results for each genotype
    """
    genotypes = ["Control", "LC10-2", "IR8a"]
    results = {}

    for genotype in genotypes:
        print(f"\nRunning {genotype} genotype ({n_flies_per_genotype} flies)...")

        trajectories = []
        stats = []

        for i in range(n_flies_per_genotype):
            # Run individual simulation with corridor end
            sim = Simulation(corridor_length=50.0)
            fly = sim.add_fly(is_naive=True, genotype=genotype)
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

            # Count push/pull events
            push_count = sum(
                1
                for h in fly.history
                if h["outcome"].effects.get("push_direction") == "forward"
            )
            pull_count = sum(
                1
                for h in fly.history
                if h["outcome"].effects.get("push_direction") == "backward"
            )
            failed_push_count = sum(
                1 for h in fly.history if h["outcome"].effects.get("push_failed")
            )

            stats.append(
                {
                    "fly_id": i + 1,
                    "genotype": genotype,
                    "reached_ball": reached_ball,
                    "displacement": final_displacement,
                    "exposure": final_exposure,
                    "pushes": push_count,
                    "pulls": pull_count,
                    "failed_pushes": failed_push_count,
                }
            )

            if (i + 1) % 10 == 0:
                print(f"  Completed {i + 1}/{n_flies_per_genotype} flies...")

        results[genotype] = {
            "trajectories": trajectories,
            "stats": stats,
        }

    return results


def plot_genotype_comparison(results, save_path="genotype_comparison.png"):
    """
    Create comprehensive comparison plot across genotypes.

    Args:
        results: Dictionary from run_genotype_comparison
        save_path: Path to save figure
    """
    genotypes = list(results.keys())
    colors = {"Control": "#4472C4", "LC10-2": "#70AD47", "IR8a": "#C55A11"}

    # Create figure with 2x2 grid
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # --- Panel 1: Ball trajectories for each genotype ---
    ax1 = fig.add_subplot(gs[0, :])  # Top row, full width

    for genotype in genotypes:
        trajectories = results[genotype]["trajectories"]

        # Pad trajectories to same length
        max_len = max(len(t) for t in trajectories)
        padded = []
        for traj in trajectories:
            padded.append(np.array(traj + [traj[-1]] * (max_len - len(traj))))

        trajectories_array = np.array(padded)
        time_steps = np.arange(max_len)
        mean_traj = np.mean(trajectories_array, axis=0)
        std_traj = np.std(trajectories_array, axis=0)

        # Plot mean with confidence interval
        ax1.plot(
            time_steps,
            mean_traj,
            color=colors[genotype],
            linewidth=3,
            label=f"{genotype} (n={len(trajectories)})",
        )
        ax1.fill_between(
            time_steps,
            mean_traj - std_traj,
            mean_traj + std_traj,
            color=colors[genotype],
            alpha=0.2,
        )

    ax1.axhline(
        y=25.0, color="black", linestyle="--", alpha=0.5, label="Initial position"
    )
    ax1.axhline(
        y=50.0,
        color="red",
        linestyle="--",
        alpha=0.7,
        linewidth=2,
        label="Corridor end",
    )
    ax1.set_xlabel("Time Step", fontsize=13)
    ax1.set_ylabel("Ball Position (x)", fontsize=13)
    ax1.set_title(
        "Ball Trajectories by Genotype (with Corridor End)",
        fontsize=15,
        fontweight="bold",
    )
    ax1.legend(loc="upper left", fontsize=11)
    ax1.grid(True, alpha=0.3)

    # --- Panel 2: Final displacement comparison ---
    ax2 = fig.add_subplot(gs[1, 0])

    displacements_by_genotype = []
    labels = []
    for genotype in genotypes:
        stats = results[genotype]["stats"]
        displacements = [s["displacement"] for s in stats]
        displacements_by_genotype.append(displacements)
        labels.append(genotype)

    bp = ax2.boxplot(
        displacements_by_genotype, labels=labels, patch_artist=True, widths=0.6
    )

    for patch, genotype in zip(bp["boxes"], genotypes):
        patch.set_facecolor(colors[genotype])
        patch.set_alpha(0.7)

    # Overlay raw data points
    for i, (genotype, displacements) in enumerate(
        zip(genotypes, displacements_by_genotype)
    ):
        # Add jitter to x-coordinates for better visibility
        x_data = np.random.normal(i + 1, 0.04, len(displacements))
        ax2.scatter(
            x_data,
            displacements,
            alpha=0.4,
            s=30,
            color=colors[genotype],
            edgecolors="black",
            linewidths=0.5,
        )

    ax2.axhline(y=0, color="red", linestyle="--", alpha=0.5, linewidth=1)
    ax2.set_ylabel("Ball Displacement (units)", fontsize=12)
    ax2.set_title("Final Ball Displacement", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: Push/Pull ratio comparison ---
    ax3 = fig.add_subplot(gs[1, 1])

    x_pos = np.arange(len(genotypes))
    push_means = []
    pull_means = []
    push_stds = []
    pull_stds = []

    for genotype in genotypes:
        stats = results[genotype]["stats"]
        pushes = [s["pushes"] for s in stats]
        pulls = [s["pulls"] for s in stats]
        push_means.append(np.mean(pushes))
        pull_means.append(np.mean(pulls))
        push_stds.append(np.std(pushes))
        pull_stds.append(np.std(pulls))

    width = 0.35
    ax3.bar(
        x_pos - width / 2,
        push_means,
        width,
        yerr=push_stds,
        label="Forward Pushes",
        color="green",
        alpha=0.7,
        capsize=5,
    )
    ax3.bar(
        x_pos + width / 2,
        pull_means,
        width,
        yerr=pull_stds,
        label="Backward Pulls",
        color="red",
        alpha=0.7,
        capsize=5,
    )

    # Overlay raw data points for pushes and pulls
    for i, genotype in enumerate(genotypes):
        stats = results[genotype]["stats"]
        pushes = [s["pushes"] for s in stats]
        pulls = [s["pulls"] for s in stats]

        # Jitter for pushes (left bars)
        x_push = np.random.normal(i - width / 2, 0.02, len(pushes))
        ax3.scatter(
            x_push,
            pushes,
            alpha=0.5,
            s=20,
            color="darkgreen",
            edgecolors="black",
            linewidths=0.5,
            zorder=3,
        )

        # Jitter for pulls (right bars)
        x_pull = np.random.normal(i + width / 2, 0.02, len(pulls))
        ax3.scatter(
            x_pull,
            pulls,
            alpha=0.5,
            s=20,
            color="darkred",
            edgecolors="black",
            linewidths=0.5,
            zorder=3,
        )

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(genotypes)
    ax3.set_ylabel("Mean Count", fontsize=12)
    ax3.set_title("Push vs Pull Events", fontsize=14, fontweight="bold")
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis="y")

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved: {save_path}")
    plt.show()


def print_summary_statistics(results):
    """Print summary statistics for each genotype."""
    print("\n" + "=" * 80)
    print("GENOTYPE COMPARISON SUMMARY (WITH CORRIDOR END)")
    print("=" * 80)

    for genotype, data in results.items():
        stats = data["stats"]
        successful = [s for s in stats if s["reached_ball"]]

        print(f"\n{genotype}:")
        print(
            f"  Success rate: {len(successful)}/{len(stats)} ({len(successful)/len(stats)*100:.1f}%)"
        )

        if successful:
            displacements = [s["displacement"] for s in successful]
            print(
                f"  Mean displacement (successful): {np.mean(displacements):.1f} ± {np.std(displacements):.1f} units"
            )
            print(f"  Range: {min(displacements):.1f} - {max(displacements):.1f} units")

        pushes = [s["pushes"] for s in stats]
        pulls = [s["pulls"] for s in stats]
        failed_pushes = [s["failed_pushes"] for s in stats]
        print(f"  Mean forward pushes: {np.mean(pushes):.1f} ± {np.std(pushes):.1f}")
        print(f"  Mean backward pulls: {np.mean(pulls):.1f} ± {np.std(pulls):.1f}")
        print(
            f"  Mean failed pushes (extinction): {np.mean(failed_pushes):.1f} ± {np.std(failed_pushes):.1f}"
        )
        if np.mean(pulls) > 0:
            print(f"  Push/Pull ratio: {np.mean(pushes)/np.mean(pulls):.2f}")

    print("=" * 80)


if __name__ == "__main__":
    # Run comparison
    results = run_genotype_comparison(n_flies_per_genotype=100, n_steps=300)

    # Create visualization
    plot_genotype_comparison(results)

    # Print summary
    print_summary_statistics(results)
