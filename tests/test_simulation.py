"""
Tests for the Simulation class
"""

import pytest
from ballpushing_simulation.simulation import Simulation


class TestSimulation:
    """Test cases for Simulation class."""

    def test_initialization(self):
        """Test that simulation initializes correctly."""
        sim = Simulation(corridor_length=100.0, corridor_width=10.0)

        assert sim.corridor_length == 100.0
        assert sim.corridor_width == 10.0
        assert len(sim.flies) == 0
        assert len(sim.balls) == 0
        assert sim.time_step == 0

    def test_add_fly(self):
        """Test adding a fly to the simulation."""
        sim = Simulation()
        fly = sim.add_fly()

        assert len(sim.flies) == 1
        assert fly.state == "in_chamber"

    def test_add_ball(self):
        """Test adding a ball to the simulation."""
        sim = Simulation()
        ball = sim.add_ball(position=(20.0, 0.0))

        assert len(sim.balls) == 1
        assert ball.position == (20.0, 0.0)

    def test_single_step(self):
        """Test running a single simulation step."""
        sim = Simulation()
        sim.add_fly()
        sim.add_ball()

        step_data = sim.step()

        assert sim.time_step == 1
        assert "fly_actions" in step_data
        assert "ball_states" in step_data
        assert len(step_data["fly_actions"]) == 1
        assert len(step_data["ball_states"]) == 1

    def test_run_multiple_steps(self):
        """Test running multiple simulation steps."""
        sim = Simulation()
        sim.add_fly()
        sim.add_ball()

        results = sim.run(n_steps=10)

        assert sim.time_step == 10
        assert len(results) == 10
        assert len(sim.history) == 10

    def test_reset(self):
        """Test resetting the simulation."""
        sim = Simulation()
        sim.add_fly()
        sim.add_ball()
        sim.run(n_steps=5)

        sim.reset()

        assert sim.time_step == 0
        assert len(sim.flies) == 0
        assert len(sim.balls) == 0
        assert len(sim.history) == 0

    def test_summary_statistics(self):
        """Test getting summary statistics."""
        sim = Simulation()
        sim.add_fly()
        sim.add_ball()
        sim.run(n_steps=5)

        stats = sim.get_summary_statistics()

        assert stats["total_steps"] == 5
        assert stats["n_flies"] == 1
        assert stats["n_balls"] == 1
        assert "behavior_counts" in stats
