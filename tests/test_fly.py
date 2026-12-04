"""
Tests for the Fly class
"""

import pytest
from ballpushing_simulation.fly import Fly
from ballpushing_simulation.ball import Ball


class TestFly:
    """Test cases for Fly class."""

    def test_initialization(self):
        """Test that a fly initializes correctly."""
        fly = Fly(initial_position=(1.0, 2.0), initial_state="in_chamber")

        assert fly.position == (1.0, 2.0)
        assert fly.state == "in_chamber"
        assert len(fly.history) == 0

    def test_default_initialization(self):
        """Test that a fly initializes with default values."""
        fly = Fly()

        assert fly.position == (0.0, 0.0)
        assert fly.state == "in_chamber"

    def test_update_position(self):
        """Test updating fly position."""
        fly = Fly()
        fly.update_position((5.0, 3.0))

        assert fly.position == (5.0, 3.0)

    def test_update_state(self):
        """Test updating fly state."""
        fly = Fly()
        fly.update_state("facing_ball")

        assert fly.state == "facing_ball"

    def test_distance_calculation(self):
        """Test distance calculation to target."""
        fly = Fly(initial_position=(0.0, 0.0))
        distance = fly.get_distance_to((3.0, 4.0))

        assert distance == 5.0  # 3-4-5 triangle

    def test_behavior_selection(self):
        """Test that behavior selection returns a valid behavior."""
        fly = Fly(initial_state="in_chamber")
        behavior = fly.select_behavior()

        assert behavior in ["exit_chamber", "stay_in_chamber"]

    def test_behavior_execution_records_history(self):
        """Test that executing behaviors records history."""
        fly = Fly()
        ball = Ball()

        outcome = fly.execute_behavior("exit_chamber", ball)

        assert len(fly.history) == 1
        assert fly.history[0]["behavior"] == "exit_chamber"
