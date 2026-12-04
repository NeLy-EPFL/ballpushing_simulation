"""
Tests for the Ball class
"""

import pytest
from ballpushing_simulation.ball import Ball


class TestBall:
    """Test cases for Ball class."""

    def test_initialization(self):
        """Test that a ball initializes correctly."""
        ball = Ball(position=(5.0, 2.0), radius=1.5)

        assert ball.position == (5.0, 2.0)
        assert ball.radius == 1.5
        assert ball.is_moving is False
        assert ball.velocity == (0.0, 0.0)

    def test_default_initialization(self):
        """Test that a ball initializes with default values."""
        ball = Ball()

        assert ball.position == (10.0, 0.0)
        assert ball.radius == 1.0

    def test_update_position(self):
        """Test updating ball position."""
        ball = Ball()
        ball.update_position((15.0, 5.0))

        assert ball.position == (15.0, 5.0)

    def test_apply_force(self):
        """Test applying force to ball."""
        ball = Ball()
        ball.apply_force((2.0, 1.0), duration=1.0)

        assert ball.is_moving is True
        assert ball.velocity == (2.0, 1.0)

    def test_update_with_velocity(self):
        """Test ball position updates with velocity."""
        ball = Ball(position=(0.0, 0.0))
        ball.apply_force((1.0, 0.0), duration=1.0)
        ball.update(dt=1.0)

        # Ball should have moved
        assert ball.position[0] > 0.0

    def test_friction_stops_ball(self):
        """Test that friction eventually stops the ball."""
        ball = Ball(position=(0.0, 0.0))
        ball.apply_force((0.05, 0.0), duration=1.0)

        # Update many times
        for _ in range(100):
            ball.update(dt=1.0)

        # Ball should have stopped
        assert ball.is_moving is False
        assert ball.velocity == (0.0, 0.0)

    def test_distance_calculation(self):
        """Test distance calculation from ball to position."""
        ball = Ball(position=(0.0, 0.0))
        distance = ball.get_distance_to((3.0, 4.0))

        assert distance == 5.0  # 3-4-5 triangle
