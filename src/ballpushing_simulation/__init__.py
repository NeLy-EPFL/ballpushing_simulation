"""
Ball Pushing Simulation
=======================

An individual-based model for simulating fly behavior in a ball-pushing task.

The simulation models flies in a corridor environment where they interact with balls,
exhibiting various behaviors with state-dependent probabilities.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from .fly import Fly
from .ball import Ball
from .simulation import Simulation
from .plotting import (
    plot_ball_trajectory,
    plot_probability_evolution,
    plot_combined_analysis,
    analyze_learning_trajectory,
)

__all__ = [
    "Fly",
    "Ball",
    "Simulation",
    "plot_ball_trajectory",
    "plot_probability_evolution",
    "plot_combined_analysis",
    "analyze_learning_trajectory",
]
