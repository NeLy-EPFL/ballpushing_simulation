"""
Tests for behavior management
"""

import pytest
from ballpushing_simulation.behaviors.behavior_manager import BehaviorManager
from ballpushing_simulation.behaviors.behavior_types import (
    BehaviorType,
    BehaviorOutcome,
)


class TestBehaviorTypes:
    """Test cases for behavior type definitions."""

    def test_behavior_enum_values(self):
        """Test that behavior enum has expected values."""
        assert BehaviorType.EXIT_CHAMBER.value == "exit_chamber"
        assert BehaviorType.APPROACH_BALL.value == "approach_ball"
        assert BehaviorType.PUSH_BALL.value == "push_ball"

    def test_behavior_outcome_creation(self):
        """Test creating a behavior outcome."""
        outcome = BehaviorOutcome(
            success=True, new_state="facing_ball", effects={"moved": True}
        )

        assert outcome.success is True
        assert outcome.new_state == "facing_ball"
        assert outcome.effects["moved"] is True

    def test_behavior_outcome_to_dict(self):
        """Test converting outcome to dictionary."""
        outcome = BehaviorOutcome(success=True, new_state="test")
        result = outcome.to_dict()

        assert isinstance(result, dict)
        assert "success" in result
        assert "new_state" in result
        assert "effects" in result


class TestBehaviorManager:
    """Test cases for BehaviorManager class."""

    def test_initialization(self):
        """Test that behavior manager initializes."""
        manager = BehaviorManager()

        assert "in_chamber" in manager.behavior_probabilities
        assert "facing_ball" in manager.behavior_probabilities
        assert "near_ball" in manager.behavior_probabilities

    def test_select_behavior_in_chamber(self):
        """Test behavior selection from chamber state."""
        manager = BehaviorManager()
        behavior = manager.select_behavior("in_chamber")

        assert behavior in ["exit_chamber", "stay_in_chamber"]

    def test_select_behavior_facing_ball(self):
        """Test behavior selection when facing ball."""
        manager = BehaviorManager()
        behavior = manager.select_behavior("facing_ball")

        assert behavior in ["approach_ball", "back_off", "circle_ball"]

    def test_probabilities_sum_to_one(self):
        """Test that probabilities for each state sum to ~1."""
        manager = BehaviorManager()

        for state, behaviors in manager.behavior_probabilities.items():
            total = sum(behaviors.values())
            assert abs(total - 1.0) < 0.001  # Within floating point tolerance

    def test_probability_update_on_success(self):
        """Test that successful behaviors increase in probability."""
        manager = BehaviorManager()
        initial_prob = manager.behavior_probabilities["in_chamber"]["exit_chamber"]

        outcome = BehaviorOutcome(success=True, new_state="facing_ball")
        manager.update_probabilities("exit_chamber", outcome)

        new_prob = manager.behavior_probabilities["in_chamber"]["exit_chamber"]
        assert new_prob > initial_prob

    def test_probability_update_on_failure(self):
        """Test that failed behaviors decrease in probability."""
        manager = BehaviorManager()
        initial_prob = manager.behavior_probabilities["in_chamber"]["exit_chamber"]

        outcome = BehaviorOutcome(success=False, new_state="in_chamber")
        manager.update_probabilities("exit_chamber", outcome)

        new_prob = manager.behavior_probabilities["in_chamber"]["exit_chamber"]
        assert new_prob < initial_prob
