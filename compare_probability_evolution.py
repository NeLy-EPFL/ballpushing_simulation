#!/usr/bin/env python
"""
Compare Probability Evolution Across Genotypes
===============================================

Compare how different genotypes' probabilities evolve when encountering
the corridor end and experiencing extinction.
"""

import numpy as np
import matplotlib.pyplot as plt
from ballpushing_simulation import Simulation


def analyze_genotype_probability_evolution(genotype, n_steps=400):
    """
    Run a single fly and track probability evolution for a genotype.

    Args:
        genotype: Fly genotype
        n_steps: Number of simulation steps

    Returns:
        Dictionary with tracked data
    """
    sim = Simulation(corridor_length=50.0)
    fly = sim.add_fly(is_naive=True, genotype=genotype)
    ball = sim.add_ball(position=(25.0, 0.0))

    # Track data
    ball_positions = []
    approach_probs = []
    stop_interaction_probs = []
    head_pushing_probs = []
    flailing_probs = []
    failed_push_events = []

    for step in range(n_steps):
        sim.step()

        ball_positions.append(ball.position[0])

        # Get probabilities
        near_ball_probs = fly.behavior_manager.behavior_probabilities.get(
            "near_ball", {}
        )
        approach_probs.append(near_ball_probs.get("approach_ball", 0))

        at_ball_probs = fly.behavior_manager.behavior_probabilities.get("at_ball", {})
        stop_interaction_probs.append(at_ball_probs.get("stop_interaction", 0))
        head_pushing_probs.append(at_ball_probs.get("head_pushing", 0))
        flailing_probs.append(at_ball_probs.get("flailing", 0))

        # Track failed pushes
        if fly.history:
            last_event = fly.history[-1]["outcome"].effects
            if last_event.get("push_failed"):
                failed_push_events.append(step)

    return {
        "genotype": genotype,
        "ball_positions": ball_positions,
        "approach_probs": approach_probs,
        "stop_interaction_probs": stop_interaction_probs,
        "head_pushing_probs": head_pushing_probs,
        "flailing_probs": flailing_probs,
        "failed_push_events": failed_push_events,
    }


def plot_genotype_probability_comparison(
    save_path="genotype_probability_comparison.png",
):
    """
    Compare probability evolution across all genotypes.
    """
    genotypes = ["Control", "LC10-2", "IR8a"]
    colors = {"Control": "#4472C4", "LC10-2": "#70AD47", "IR8a": "#C55A11"}

    print("Analyzing probability evolution for all genotypes...")
    data_dict = {}
    for genotype in genotypes:
        print(f"  Running {genotype}...")
        data_dict[genotype] = analyze_genotype_probability_evolution(
            genotype, n_steps=400
        )

    # Create figure with more vertical spacing
    fig = plt.figure(figsize=(16, 16))
    gs = fig.add_gridspec(4, 2, hspace=0.45, wspace=0.35)

    time_steps = np.arange(400)

    # --- Panel 1: Ball positions ---
    ax = fig.add_subplot(gs[0, :])
    for genotype in genotypes:
        data = data_dict[genotype]
        ax.plot(
            time_steps,
            data["ball_positions"],
            color=colors[genotype],
            linewidth=2,
            label=genotype,
            alpha=0.8,
        )

        # Mark failed pushes
        if data["failed_push_events"]:
            ax.scatter(
                data["failed_push_events"],
                [data["ball_positions"][i] for i in data["failed_push_events"]],
                color=colors[genotype],
                s=15,
                alpha=0.3,
                marker="x",
            )

    ax.axhline(y=50, color="red", linestyle="--", linewidth=2, label="Corridor end")
    ax.axhline(y=25, color="gray", linestyle=":", alpha=0.5, label="Initial position")
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Ball Position (x)", fontsize=12)
    ax.set_title(
        "Ball Position Across Genotypes (× = failed push)",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=10, ncol=2)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: Approach probability ---
    ax = fig.add_subplot(gs[1, 0])
    for genotype in genotypes:
        data = data_dict[genotype]
        ax.plot(
            time_steps,
            data["approach_probs"],
            color=colors[genotype],
            linewidth=2.5,
            label=genotype,
        )

    ax.axhline(y=0.15, color="black", linestyle=":", alpha=0.5, label="Initial (0.15)")
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title("Approach Ball Probability Evolution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.6])

    # --- Panel 3: Stop interaction probability ---
    ax = fig.add_subplot(gs[1, 1])
    for genotype in genotypes:
        data = data_dict[genotype]
        ax.plot(
            time_steps,
            data["stop_interaction_probs"],
            color=colors[genotype],
            linewidth=2.5,
            label=genotype,
        )

    ax.axhline(y=0.3, color="black", linestyle=":", alpha=0.5, label="Initial (0.3)")
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title(
        "Stop Interaction Probability (Disengagement)", fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.8])

    # --- Panel 4: Head pushing probability ---
    ax = fig.add_subplot(gs[2, 0])
    for genotype in genotypes:
        data = data_dict[genotype]
        ax.plot(
            time_steps,
            data["head_pushing_probs"],
            color=colors[genotype],
            linewidth=2.5,
            label=genotype,
        )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title("Head Pushing Probability Evolution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.6])

    # --- Panel 5: Flailing probability ---
    ax = fig.add_subplot(gs[2, 1])
    for genotype in genotypes:
        data = data_dict[genotype]
        ax.plot(
            time_steps,
            data["flailing_probs"],
            color=colors[genotype],
            linewidth=2.5,
            label=genotype,
        )

    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Probability", fontsize=12)
    ax.set_title("Flailing Probability Evolution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 0.6])

    # --- Panel 6: Summary statistics ---
    ax = fig.add_subplot(gs[3, :])
    ax.axis("off")

    summary_lines = ["GENOTYPE COMPARISON SUMMARY\n"]
    summary_lines.append(
        f"{'Genotype':<12} {'Ball End':<12} {'Failed Pushes':<15} {'Approach Δ':<15} {'Stop Int Δ':<15}"
    )
    summary_lines.append("-" * 80)

    for genotype in genotypes:
        data = data_dict[genotype]
        final_pos = data["ball_positions"][-1]
        n_failed = len(data["failed_push_events"])
        approach_delta = data["approach_probs"][-1] - 0.15
        stop_delta = data["stop_interaction_probs"][-1] - 0.3

        summary_lines.append(
            f"{genotype:<12} {final_pos:>6.1f} units  {n_failed:>4} events      "
            f"{approach_delta:>+6.3f}          {stop_delta:>+6.3f}"
        )

    summary_lines.append("\n")
    summary_lines.append("Key Observations:")
    summary_lines.append(f"  • Control: Baseline behavior with extinction learning")
    summary_lines.append(
        f"  • LC10-2: Higher head pushing, fewer backward pulls, stronger extinction response"
    )
    summary_lines.append(
        f"  • IR8a: Higher flailing, more active but less efficient, moderate extinction"
    )
    summary_lines.append(f"\nExtinction Learning:")
    summary_lines.append(
        f"  • Failed pushes at corridor end decrease approach probability"
    )
    summary_lines.append(
        f"  • Disengagement (stop_interaction) increases with repeated failures"
    )
    summary_lines.append(f"  • Genotypes show different sensitivity to extinction")

    summary_text = "\n".join(summary_lines)

    ax.text(
        0.5,
        0.5,
        summary_text,
        transform=ax.transAxes,
        fontsize=10,
        ha="center",
        va="center",
        family="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3, pad=1.5),
    )

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved: {save_path}")
    plt.show()


if __name__ == "__main__":
    plot_genotype_probability_comparison()
