"""
Fly module
==========

Defines the Fly class representing an individual fly agent in the simulation.
"""

from typing import Dict, Optional, Tuple, TYPE_CHECKING
import numpy as np
from .behaviors import BehaviorManager

if TYPE_CHECKING:
    from .ball import Ball


class Fly:
    """
    Represents an individual fly in the simulation.

    The fly has a position, internal state, and behavioral tendencies that
    change based on its history of interactions with the ball.

    Behavioral States:
        - in_chamber: Fly is in the small starting chamber (can turn around)
        - in_corridor: Fly is in the corridor (1D movement: forward/backward)
        - near_ball: Fly is within visual range of ball but not touching
        - at_ball: Fly is at physical interaction distance with the ball

    Attributes:
        position: Current (x, y) position in the corridor
        state: Current behavioral state
        behavior_manager: Manages behavior selection and probabilities
        history: Record of past behaviors and outcomes
        is_naive: Whether this is a naive animal (affects initial probabilities)
    """

    def __init__(
        self,
        initial_position: Tuple[float, float] = (0.0, 0.0),
        initial_state: str = "in_chamber",
        is_naive: bool = True,
        genotype: str = "Control",
    ):
        """
        Initialize a fly.

        Args:
            initial_position: Starting (x, y) coordinates
            initial_state: Initial behavioral state
            is_naive: If True, initialize with naive behavior probabilities
            genotype: Genetic background ("Control", "LC10-2", "IR8a")
        """
        self.position = initial_position
        self.state = initial_state
        self.is_naive = is_naive
        self.genotype = genotype
        self.behavior_manager = BehaviorManager(naive=is_naive, genotype=genotype)
        self.history = []

    def update_position(self, new_position: Tuple[float, float]) -> None:
        """Update the fly's position."""
        self.position = new_position

    def update_state(self, new_state: str) -> None:
        """Update the fly's behavioral state."""
        self.state = new_state

    def select_behavior(self) -> str:
        """
        Select the next behavior based on current state and probabilities.

        Returns:
            The selected behavior name
        """
        return self.behavior_manager.select_behavior(self.state)

    def execute_behavior(self, behavior: str, ball: Optional["Ball"] = None) -> Dict:
        """
        Execute a behavior and return the outcome.

        Args:
            behavior: Name of the behavior to execute
            ball: Optional Ball object if interaction is required

        Returns:
            Dictionary containing outcome information
        """
        outcome = self.behavior_manager.execute(behavior, self, ball)

        # Record in history before state change
        self.history.append(
            {
                "behavior": behavior,
                "state": self.state,
                "outcome": outcome,
                "position": self.position,
            }
        )

        # Update fly state based on outcome
        if outcome.new_state:
            self.update_state(outcome.new_state)

        # Update behavior probabilities based on outcome
        self.behavior_manager.update_probabilities(behavior, outcome)

        return outcome

    def get_distance_to(self, target_position: Tuple[float, float]) -> float:
        """Calculate Euclidean distance to a target position."""
        return np.sqrt(
            (self.position[0] - target_position[0]) ** 2
            + (self.position[1] - target_position[1]) ** 2
        )
