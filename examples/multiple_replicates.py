"""
Example showing how to run multiple simulations and analyze results.

This demonstrates:
1. Running multiple simulation replicates
2. Collecting data across simulations
3. Computing aggregate statistics
"""

from ballpushing_simulation import Simulation
import numpy as np


def run_replicate(replicate_id, n_steps=100):
    """Run a single simulation replicate."""

    sim = Simulation(corridor_length=50.0, corridor_width=5.0)
    sim.add_fly(position=(0.0, 0.0), state="in_chamber")
    sim.add_ball(position=(25.0, 0.0), radius=1.0)

    results = sim.run(n_steps=n_steps, verbose=False)
    stats = sim.get_summary_statistics()

    return {
        "replicate_id": replicate_id,
        "final_fly_position": sim.flies[0].position,
        "final_ball_position": sim.balls[0].position,
        "behavior_counts": stats["behavior_counts"],
        "results": results,
    }


def main():
    """Run multiple simulation replicates and analyze results."""

    n_replicates = 10
    n_steps = 100

    print(f"Running {n_replicates} simulation replicates...")
    print(f"Each simulation: {n_steps} steps\n")

    # Run all replicates
    all_results = []
    for i in range(n_replicates):
        print(f"Running replicate {i+1}/{n_replicates}...", end="\r")
        result = run_replicate(i, n_steps=n_steps)
        all_results.append(result)

    print(f"\nCompleted {n_replicates} replicates!\n")

    # Analyze results across replicates
    print("=" * 60)
    print("AGGREGATE ANALYSIS")
    print("=" * 60)

    # Collect all behavior types
    all_behaviors = set()
    for result in all_results:
        all_behaviors.update(result["behavior_counts"].keys())

    # Compute mean and std of behavior counts
    print("\nBehavior statistics across replicates:")
    for behavior in sorted(all_behaviors):
        counts = [r["behavior_counts"].get(behavior, 0) for r in all_results]
        mean_count = np.mean(counts)
        std_count = np.std(counts)
        print(f"  {behavior}: {mean_count:.1f} ± {std_count:.1f}")

    # Final positions
    print("\nFinal fly positions (x-coordinate):")
    fly_x_positions = [r["final_fly_position"][0] for r in all_results]
    print(f"  Mean: {np.mean(fly_x_positions):.2f}")
    print(f"  Std:  {np.std(fly_x_positions):.2f}")
    print(f"  Range: [{np.min(fly_x_positions):.2f}, {np.max(fly_x_positions):.2f}]")

    print("\nFinal ball positions (x-coordinate):")
    ball_x_positions = [r["final_ball_position"][0] for r in all_results]
    print(f"  Mean: {np.mean(ball_x_positions):.2f}")
    print(f"  Std:  {np.std(ball_x_positions):.2f}")
    print(f"  Range: [{np.min(ball_x_positions):.2f}, {np.max(ball_x_positions):.2f}]")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
