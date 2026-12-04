"""
Example comparing naive vs experienced fly behavior.

This script demonstrates:
1. The difference between naive and experienced animals
2. How behavioral probabilities affect outcomes
3. Tracking the progression through behavioral states
"""

from ballpushing_simulation import Simulation
import numpy as np


def run_single_trial(is_naive=True, n_steps=100, verbose=False):
    """
    Run a single trial with either a naive or experienced fly.

    Args:
        is_naive: Whether the fly is naive
        n_steps: Number of simulation steps
        verbose: Whether to print progress

    Returns:
        Dictionary with trial results
    """
    sim = Simulation(corridor_length=50.0, corridor_width=5.0)

    # Add fly at chamber start
    fly = sim.add_fly(position=(0.0, 0.0), state="in_chamber", is_naive=is_naive)

    # Add ball in middle of corridor
    ball = sim.add_ball(position=(25.0, 0.0), radius=1.0)

    # Run simulation
    results = sim.run(n_steps=n_steps, verbose=verbose)
    stats = sim.get_summary_statistics()

    # Analyze state transitions
    states_visited = [fly.history[i]["state"] for i in range(len(fly.history))]
    state_sequence = [
        fly.history[i]["outcome"].new_state for i in range(len(fly.history))
    ]

    # Count time in each state
    state_counts = {}
    for state in state_sequence:
        state_counts[state] = state_counts.get(state, 0) + 1

    # Check if fly reached ball
    reached_ball = any(
        "reached_ball" in fly.history[i]["outcome"].effects
        for i in range(len(fly.history))
    )

    # Count physical interactions
    interaction_behaviors = [
        "flailing",
        "leg_pushing",
        "head_pushing",
        "hindlegs_bracing",
    ]
    n_interactions = sum(
        stats["behavior_counts"].get(b, 0) for b in interaction_behaviors
    )

    return {
        "is_naive": is_naive,
        "final_fly_position": fly.position,
        "final_ball_position": ball.position,
        "ball_displacement": ball.position[0] - 25.0,
        "reached_ball": reached_ball,
        "n_interactions": n_interactions,
        "state_counts": state_counts,
        "behavior_counts": stats["behavior_counts"],
    }


def main():
    """Compare naive vs experienced flies across multiple trials."""

    n_trials = 10
    n_steps = 150

    print("=" * 70)
    print("NAIVE vs EXPERIENCED FLY BEHAVIOR COMPARISON")
    print("=" * 70)
    print(f"\nRunning {n_trials} trials for each condition...")
    print(f"Simulation length: {n_steps} steps\n")

    # Run trials for naive flies
    print("Running NAIVE fly trials...", end=" ")
    naive_results = []
    for i in range(n_trials):
        result = run_single_trial(is_naive=True, n_steps=n_steps, verbose=False)
        naive_results.append(result)
    print("✓")

    # Run trials for experienced flies
    print("Running EXPERIENCED fly trials...", end=" ")
    experienced_results = []
    for i in range(n_trials):
        result = run_single_trial(is_naive=False, n_steps=n_steps, verbose=False)
        experienced_results.append(result)
    print("✓")

    # Analyze and compare results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)

    # Success rates
    naive_reached = sum(r["reached_ball"] for r in naive_results)
    exp_reached = sum(r["reached_ball"] for r in experienced_results)

    print("\n1. Ball Reaching Success Rate:")
    print(
        f"   Naive flies:       {naive_reached}/{n_trials} ({100*naive_reached/n_trials:.1f}%)"
    )
    print(
        f"   Experienced flies: {exp_reached}/{n_trials} ({100*exp_reached/n_trials:.1f}%)"
    )

    # Interaction counts
    naive_interactions = [r["n_interactions"] for r in naive_results]
    exp_interactions = [r["n_interactions"] for r in experienced_results]

    print("\n2. Physical Interactions with Ball:")
    print(
        f"   Naive flies:       {np.mean(naive_interactions):.1f} ± {np.std(naive_interactions):.1f}"
    )
    print(
        f"   Experienced flies: {np.mean(exp_interactions):.1f} ± {np.std(exp_interactions):.1f}"
    )

    # Ball displacement
    naive_displacement = [r["ball_displacement"] for r in naive_results]
    exp_displacement = [r["ball_displacement"] for r in experienced_results]

    print("\n3. Ball Displacement (from initial position):")
    print(
        f"   Naive flies:       {np.mean(naive_displacement):.2f} ± {np.std(naive_displacement):.2f}"
    )
    print(
        f"   Experienced flies: {np.mean(exp_displacement):.2f} ± {np.std(exp_displacement):.2f}"
    )

    # Most common behaviors
    print("\n4. Most Common Behaviors:")

    # Aggregate behavior counts
    all_behaviors_naive = set()
    all_behaviors_exp = set()
    for r in naive_results:
        all_behaviors_naive.update(r["behavior_counts"].keys())
    for r in experienced_results:
        all_behaviors_exp.update(r["behavior_counts"].keys())

    print("\n   NAIVE flies:")
    naive_behavior_means = {}
    for behavior in all_behaviors_naive:
        counts = [r["behavior_counts"].get(behavior, 0) for r in naive_results]
        naive_behavior_means[behavior] = np.mean(counts)

    for behavior, mean_count in sorted(
        naive_behavior_means.items(), key=lambda x: x[1], reverse=True
    )[:5]:
        print(f"      - {behavior}: {mean_count:.1f}")

    print("\n   EXPERIENCED flies:")
    exp_behavior_means = {}
    for behavior in all_behaviors_exp:
        counts = [r["behavior_counts"].get(behavior, 0) for r in experienced_results]
        exp_behavior_means[behavior] = np.mean(counts)

    for behavior, mean_count in sorted(
        exp_behavior_means.items(), key=lambda x: x[1], reverse=True
    )[:5]:
        print(f"      - {behavior}: {mean_count:.1f}")

    # State time analysis
    print("\n5. Time Spent in Each State (avg steps):")

    all_states = set()
    for r in naive_results + experienced_results:
        all_states.update(r["state_counts"].keys())

    for state in sorted(all_states):
        naive_times = [r["state_counts"].get(state, 0) for r in naive_results]
        exp_times = [r["state_counts"].get(state, 0) for r in experienced_results]

        print(f"\n   {state}:")
        print(
            f"      Naive:       {np.mean(naive_times):.1f} ± {np.std(naive_times):.1f}"
        )
        print(f"      Experienced: {np.mean(exp_times):.1f} ± {np.std(exp_times):.1f}")

    print("\n" + "=" * 70)
    print("\nKey Insights:")
    print("- Naive flies are more likely to back off when seeing the ball")
    print("- Experienced flies engage in more physical interactions")
    print("- Ball displacement is typically higher with experienced flies")
    print("=" * 70)


if __name__ == "__main__":
    main()
