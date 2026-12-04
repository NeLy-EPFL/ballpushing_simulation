"""
Behavior types and outcomes
============================

Defines the different behavior types available to flies and their outcomes.
"""

from enum import Enum
from typing import Dict, Any


class BehaviorType(Enum):
    """Enumeration of possible fly behaviors."""

    # Chamber behaviors (can turn around in chamber)
    EXIT_CHAMBER = "exit_chamber"
    TURN_IN_CHAMBER = "turn_in_chamber"

    # Corridor behaviors (1D movement: forward or backward)
    WALK_FORWARD = "walk_forward"
    WALK_BACKWARD = "walk_backward"

    # Near ball behaviors (in visual range but not touching)
    BACK_OFF = "back_off"  # Most likely in naive animals
    APPROACH_BALL = "approach_ball"

    # Physical interaction behaviors (touching the ball)
    FLAILING = "flailing"
    LEG_PUSHING = "leg_pushing"
    HEAD_PUSHING = "head_pushing"
    HINDLEGS_BRACING = "hindlegs_bracing"
    STOP_INTERACTION = "stop_interaction"


class BehaviorOutcome:
    """
    Represents the outcome of a behavior execution.

    Attributes:
        success: Whether the behavior was successful
        new_state: The new state the fly should transition to
        effects: Dictionary of effects on the environment or fly
    """

    def __init__(self, success: bool, new_state: str, effects: Dict[str, Any] = None):
        """
        Initialize a behavior outcome.

        Args:
            success: Whether the behavior succeeded
            new_state: State to transition to
            effects: Optional dictionary of effects
        """
        self.success = success
        self.new_state = new_state
        self.effects = effects or {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert outcome to dictionary."""
        return {
            "success": self.success,
            "new_state": self.new_state,
            "effects": self.effects,
        }
