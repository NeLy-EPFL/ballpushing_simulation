"""
Basic example of running a ball-pushing simulation.

This script demonstrates how to:
1. Create a simulation environment
2. Add flies and balls
3. Run the simulation
4. Extract and display results
"""

from ballpushing_simulation import Simulation


def main():
    """Run a basic simulation example."""

    # Create the simulation environment
    print("Creating simulation...")
    sim = Simulation(
        corridor_length=50.0, corridor_width=5.0, chamber_position=0.0, dt=1.0
    )

    # Add a fly starting in the chamber
    print("Adding fly...")
    fly = sim.add_fly(position=(0.0, 0.0), state="in_chamber")

    # Add a ball in the middle of the corridor
    print("Adding ball...")
    ball = sim.add_ball(position=(25.0, 0.0), radius=1.0)

    # Run the simulation for 50 steps
    print("\nRunning simulation for 50 steps...")
    print("-" * 60)
    results = sim.run(n_steps=50, verbose=True)

    # Get and display summary statistics
    print("\n" + "=" * 60)
    print("SIMULATION SUMMARY")
    print("=" * 60)
    stats = sim.get_summary_statistics()

    print(f"\nTotal steps: {stats['total_steps']}")
    print(f"Number of flies: {stats['n_flies']}")
    print(f"Number of balls: {stats['n_balls']}")

    print("\nBehavior counts:")
    for behavior, count in sorted(stats["behavior_counts"].items()):
        print(f"  {behavior}: {count}")

    # Display final positions
    print("\nFinal positions:")
    print(f"  Fly: {fly.position}, State: {fly.state}")
    print(f"  Ball: {ball.position}, Moving: {ball.is_moving}")

    print("\n" + "=" * 60)
    print("Simulation complete!")


if __name__ == "__main__":
    main()
