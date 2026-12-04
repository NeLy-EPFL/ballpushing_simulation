"""
Complete demonstration of push/pull mechanics and learning.

This script demonstrates:
1. Ball pushing with forward/backward mechanics
2. Probability evolution based on push/pull outcomes
3. Visualization of ball trajectory and learning
"""

from ballpushing_simulation import (
    Simulation,
    plot_combined_analysis,
    analyze_learning_trajectory,
)


def run_learning_experiment(is_naive=True, n_steps=200, verbose=False):
    """
    Run a single learning experiment.

    Args:
        is_naive: Whether to use a naive fly
        n_steps: Number of simulation steps
        verbose: Print progress

    Returns:
        Tuple of (simulation, fly, learning_metrics)
    """
    print(f"\n{'='*70}")
    print(f"Running {'NAIVE' if is_naive else 'EXPERIENCED'} fly experiment")
    print(f"{'='*70}\n")

    # Create simulation
    sim = Simulation(corridor_length=50.0, corridor_width=5.0)

    # Add fly and ball
    fly = sim.add_fly(position=(0.0, 0.0), state="in_chamber", is_naive=is_naive)
    ball = sim.add_ball(position=(25.0, 0.0), radius=1.0)

    print(f"Initial ball position: {ball.position[0]:.2f}")
    print(
        f"Initial approach probability: "
        f"{fly.behavior_manager.behavior_probabilities['near_ball']['approach_ball']:.2f}"
    )
    print(
        f"Initial back_off probability: "
        f"{fly.behavior_manager.behavior_probabilities['near_ball']['back_off']:.2f}"
    )

    # Run simulation
    print(f"\nRunning {n_steps} steps...")
    sim.run(n_steps=n_steps, verbose=verbose)

    # Analyze results
    learning_metrics = analyze_learning_trajectory(fly)

    print(f"\n{'='*70}")
    print("RESULTS")
    print(f"{'='*70}")

    print(f"\nBall Movement:")
    print(f"  Final position: {ball.position[0]:.2f}")
    print(f"  Net displacement: {ball.position[0] - 25.0:.2f}")

    print(f"\nPush/Pull Statistics:")
    print(f"  Forward pushes: {learning_metrics['push_forward_count']}")
    print(f"  Backward pulls: {learning_metrics['pull_backward_count']}")
    print(f"  Net pushes: {learning_metrics['net_pushes']}")

    print(f"\nProbability Evolution:")
    print(
        f"  Approach probability: {learning_metrics['initial_approach_prob']:.3f} "
        f"→ {learning_metrics['final_approach_prob']:.3f} "
        f"(Δ{learning_metrics['approach_change']:+.3f})"
    )
    print(
        f"  Back-off probability: {learning_metrics['initial_backoff_prob']:.3f} "
        f"→ {learning_metrics['final_backoff_prob']:.3f} "
        f"(Δ{learning_metrics['backoff_change']:+.3f})"
    )

    # Behavior summary
    stats = sim.get_summary_statistics()
    print(f"\nTop Behaviors:")
    sorted_behaviors = sorted(
        stats["behavior_counts"].items(), key=lambda x: x[1], reverse=True
    )[:5]
    for behavior, count in sorted_behaviors:
        print(f"  {behavior}: {count}")

    return sim, fly, learning_metrics


def compare_naive_vs_experienced():
    """Compare naive and experienced flies."""

    print("\n" + "=" * 70)
    print("NAIVE vs EXPERIENCED FLY COMPARISON")
    print("=" * 70)

    # Run both experiments
    sim_naive, fly_naive, metrics_naive = run_learning_experiment(
        is_naive=True, n_steps=200
    )

    sim_exp, fly_exp, metrics_exp = run_learning_experiment(is_naive=False, n_steps=200)

    # Create visualizations
    print("\n" + "=" * 70)
    print("Generating visualizations...")
    print("=" * 70)

    print("\nPlotting NAIVE fly analysis...")
    plot_combined_analysis(
        sim_naive,
        fly_index=0,
        save_path="naive_fly_analysis.png",
        show=False,
    )
    print("  Saved: naive_fly_analysis.png")

    print("\nPlotting EXPERIENCED fly analysis...")
    plot_combined_analysis(
        sim_exp,
        fly_index=0,
        save_path="experienced_fly_analysis.png",
        show=False,
    )
    print("  Saved: experienced_fly_analysis.png")

    # Comparison summary
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)

    print("\nBall Displacement:")
    naive_disp = sim_naive.balls[0].position[0] - 25.0
    exp_disp = sim_exp.balls[0].position[0] - 25.0
    print(f"  Naive:       {naive_disp:+.2f}")
    print(f"  Experienced: {exp_disp:+.2f}")
    print(f"  Difference:  {exp_disp - naive_disp:+.2f}")

    print("\nForward Pushes:")
    print(f"  Naive:       {metrics_naive['push_forward_count']}")
    print(f"  Experienced: {metrics_exp['push_forward_count']}")

    print("\nBackward Pulls:")
    print(f"  Naive:       {metrics_naive['pull_backward_count']}")
    print(f"  Experienced: {metrics_exp['pull_backward_count']}")

    print("\nApproach Probability Change:")
    print(f"  Naive:       {metrics_naive['approach_change']:+.3f}")
    print(f"  Experienced: {metrics_exp['approach_change']:+.3f}")

    print("\n" + "=" * 70)
    print("Analysis complete! Check the PNG files for visualizations.")
    print("=" * 70)


def main():
    """Main function."""
    import sys

    if len(sys.argv) > 1:
        if sys.argv[1] == "naive":
            sim, fly, metrics = run_learning_experiment(is_naive=True, n_steps=200)
            print("\nGenerating visualization...")
            plot_combined_analysis(sim, fly_index=0, save_path="naive_analysis.png")
            print("Saved: naive_analysis.png")

        elif sys.argv[1] == "experienced":
            sim, fly, metrics = run_learning_experiment(is_naive=False, n_steps=200)
            print("\nGenerating visualization...")
            plot_combined_analysis(
                sim, fly_index=0, save_path="experienced_analysis.png"
            )
            print("Saved: experienced_analysis.png")

        elif sys.argv[1] == "compare":
            compare_naive_vs_experienced()
        else:
            print("Usage: python learning_demo.py [naive|experienced|compare]")
    else:
        # Default: run comparison
        compare_naive_vs_experienced()


if __name__ == "__main__":
    main()
