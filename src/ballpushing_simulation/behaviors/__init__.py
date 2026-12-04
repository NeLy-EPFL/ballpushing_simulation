"""
Behaviors module
================

Defines behavior selection, execution, and probability management for fly behaviors.
"""

from .behavior_manager import BehaviorManager
from .behavior_types import BehaviorType, BehaviorOutcome

__all__ = ["BehaviorManager", "BehaviorType", "BehaviorOutcome"]
