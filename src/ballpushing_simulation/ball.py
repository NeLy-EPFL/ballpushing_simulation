"""
Ball module
===========

Defines the Ball class representing a ball object in the simulation.
"""

from typing import Tuple, Optional


class Ball:
    """
    Represents a ball in the corridor that flies can interact with.

    The ball has physical properties and can be moved by fly interactions.

    Attributes:
        position: Current (x, y) position of the ball
        radius: Ball radius
        is_moving: Whether the ball is currently in motion
        velocity: Current velocity vector (vx, vy)
    """

    def __init__(
        self,
        position: Tuple[float, float] = (10.0, 0.0),
        radius: float = 1.0,
        corridor_end: Optional[float] = None,
    ):
        """
        Initialize a ball.

        Args:
            position: Initial (x, y) coordinates
            radius: Ball radius
            corridor_end: X-coordinate of corridor end (ball can't move beyond this)
        """
        self.position = position
        self.radius = radius
        self.is_moving = False
        self.velocity = (0.0, 0.0)
        self.corridor_end = corridor_end
        self.at_boundary = False  # Track if ball is stuck at corridor end

    def update_position(self, new_position: Tuple[float, float]) -> None:
        """Update the ball's position."""
        self.position = new_position

    def apply_force(self, force: Tuple[float, float], duration: float = 1.0) -> bool:
        """
        Apply a force to the ball, updating its velocity and position.

        Args:
            force: Force vector (fx, fy)
            duration: Duration of force application

        Returns:
            True if ball moved, False if stuck at boundary
        """
        # Check if ball is at corridor end and force is pushing further
        if self.corridor_end is not None:
            if self.position[0] >= self.corridor_end and force[0] > 0:
                # Ball is at end, trying to push forward - no movement
                self.at_boundary = True
                return False

        # Simple physics: velocity changes based on force
        # In a real simulation, you'd include mass, friction, etc.
        self.velocity = (
            self.velocity[0] + force[0] * duration,
            self.velocity[1] + force[1] * duration,
        )
        self.is_moving = True
        self.at_boundary = False
        return True

    def update(self, dt: float = 1.0) -> None:
        """
        Update ball state for one time step.

        Args:
            dt: Time step duration
        """
        if self.is_moving:
            # Update position based on velocity
            new_x = self.position[0] + self.velocity[0] * dt
            new_y = self.position[1] + self.velocity[1] * dt

            # Enforce corridor end boundary
            if self.corridor_end is not None and new_x > self.corridor_end:
                new_x = self.corridor_end
                self.velocity = (0.0, 0.0)
                self.is_moving = False
                self.at_boundary = True

            self.position = (new_x, new_y)

            # Apply friction/damping
            friction = 0.9
            self.velocity = (self.velocity[0] * friction, self.velocity[1] * friction)

            # Stop if velocity is very small
            if abs(self.velocity[0]) < 0.01 and abs(self.velocity[1]) < 0.01:
                self.velocity = (0.0, 0.0)
                self.is_moving = False

    def get_distance_to(self, position: Tuple[float, float]) -> float:
        """Calculate distance from ball center to a position."""
        import numpy as np

        return np.sqrt(
            (self.position[0] - position[0]) ** 2
            + (self.position[1] - position[1]) ** 2
        )
