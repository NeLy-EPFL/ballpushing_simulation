"""
Simulation module
=================

Main simulation class that orchestrates the ball-pushing experiment.
"""

from typing import List, Dict, Any, Optional
import numpy as np
from .fly import Fly
from .ball import Ball


class Simulation:
    """
    Main simulation class for the ball-pushing task.

    Manages the environment, flies, balls, and simulation loop.

    Attributes:
        corridor_length: Length of the corridor
        corridor_width: Width of the corridor
        chamber_position: Position of the starting chamber
        flies: List of Fly objects in the simulation
        balls: List of Ball objects in the simulation
        time_step: Current simulation time step
        dt: Time increment per step
    """

    def __init__(
        self,
        corridor_length: float = 50.0,
        corridor_width: float = 5.0,
        chamber_position: float = 0.0,
        dt: float = 1.0,
    ):
        """
        Initialize the simulation.

        Args:
            corridor_length: Length of the corridor
            corridor_width: Width of the corridor
            chamber_position: X-coordinate of the chamber
            dt: Time step size
        """
        self.corridor_length = corridor_length
        self.corridor_width = corridor_width
        self.chamber_position = chamber_position
        self.dt = dt

        self.flies: List[Fly] = []
        self.balls: List[Ball] = []
        self.time_step = 0
        self.history: List[Dict[str, Any]] = []

    def add_fly(
        self,
        position: Optional[tuple] = None,
        state: str = "in_chamber",
        is_naive: bool = True,
        genotype: str = "Control",
    ) -> Fly:
        """
        Add a fly to the simulation.

        Args:
            position: Initial position, defaults to chamber
            state: Initial state
            is_naive: Whether this is a naive animal (affects behavior probabilities)
            genotype: Genetic background ("Control", "LC10-2", "IR8a")

        Returns:
            The created Fly object
        """
        if position is None:
            position = (self.chamber_position, 0.0)

        fly = Fly(
            initial_position=position,
            initial_state=state,
            is_naive=is_naive,
            genotype=genotype,
        )
        self.flies.append(fly)
        return fly

    def add_ball(self, position: Optional[tuple] = None, radius: float = 1.0) -> Ball:
        """
        Add a ball to the simulation.

        Args:
            position: Initial position
            radius: Ball radius

        Returns:
            The created Ball object
        """
        if position is None:
            position = (self.corridor_length / 2, 0.0)

        ball = Ball(position=position, radius=radius, corridor_end=self.corridor_length)
        self.balls.append(ball)
        return ball

    def step(self) -> Dict[str, Any]:
        """
        Execute one simulation time step.

        Returns:
            Dictionary containing state information for this step
        """
        step_data = {"time_step": self.time_step, "fly_actions": [], "ball_states": []}

        # Update each fly
        for i, fly in enumerate(self.flies):
            # Select and execute behavior
            behavior = fly.select_behavior()

            # Get nearest ball if any exist
            ball = self.balls[0] if self.balls else None

            # Execute the behavior
            outcome = fly.execute_behavior(behavior, ball)

            step_data["fly_actions"].append(
                {
                    "fly_id": i,
                    "behavior": behavior,
                    "outcome": outcome,
                    "position": fly.position,
                    "state": fly.state,
                }
            )

        # Update each ball
        for i, ball in enumerate(self.balls):
            ball.update(self.dt)
            step_data["ball_states"].append(
                {
                    "ball_id": i,
                    "position": ball.position,
                    "velocity": ball.velocity,
                    "is_moving": ball.is_moving,
                }
            )

        self.time_step += 1
        self.history.append(step_data)

        return step_data

    def run(self, n_steps: int, verbose: bool = False) -> List[Dict[str, Any]]:
        """
        Run the simulation for a specified number of steps.

        Args:
            n_steps: Number of time steps to simulate
            verbose: Whether to print progress

        Returns:
            List of step data dictionaries
        """
        results = []

        for step in range(n_steps):
            step_data = self.step()
            results.append(step_data)

            if verbose and step % 10 == 0:
                print(f"Step {step}/{n_steps}")
                for fly_action in step_data["fly_actions"]:
                    print(
                        f"  Fly {fly_action['fly_id']}: {fly_action['behavior']} "
                        f"-> {fly_action['state']}"
                    )

        return results

    def reset(self) -> None:
        """Reset the simulation to initial conditions."""
        self.time_step = 0
        self.history = []
        self.flies = []
        self.balls = []

    def get_summary_statistics(self) -> Dict[str, Any]:
        """
        Calculate summary statistics from the simulation history.

        Returns:
            Dictionary of statistics
        """
        if not self.history:
            return {}

        stats = {
            "total_steps": self.time_step,
            "n_flies": len(self.flies),
            "n_balls": len(self.balls),
        }

        # Count behaviors
        behavior_counts = {}
        for step in self.history:
            for fly_action in step["fly_actions"]:
                behavior = fly_action["behavior"]
                behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1

        stats["behavior_counts"] = behavior_counts

        return stats
