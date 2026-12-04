"""
Behavior Manager
================

Manages behavior selection based on state-dependent probabilities.
"""

from typing import Dict, Optional, TYPE_CHECKING
import numpy as np
from .behavior_types import BehaviorType, BehaviorOutcome

if TYPE_CHECKING:
    from ..fly import Fly
    from ..ball import Ball


class BehaviorManager:
    """
    Manages behavior selection and probability updates for a fly.

    The manager maintains state-dependent probability distributions for
    behaviors and updates them based on outcomes.
    """

    def __init__(self, naive: bool = True, genotype: str = "Control"):
        """
        Initialize the behavior manager with default probabilities.

        Args:
            naive: If True, initialize with naive animal probabilities
                   (high backing off, low approach/interaction)
            genotype: Genetic background affecting behavior.
                     "Control" - wild-type baseline
                     "LC10-2" - increased head pushing, decreased flailing
                     "IR8a" - increased flailing, more active overall
        """
        self.genotype = genotype

        # State-dependent behavior probabilities
        if naive:
            # Naive animal: prefers backing off, low interaction tendency
            self.behavior_probabilities: Dict[str, Dict[str, float]] = {
                "in_chamber": {
                    "exit_chamber": 0.8,
                    "turn_in_chamber": 0.2,
                },
                "in_corridor": {
                    "walk_forward": 0.95,  # Much higher - flies prefer forward
                    "walk_backward": 0.05,  # Very low - avoid walking backward
                },
                "near_ball": {
                    "back_off": 0.85,  # Very likely in naive animals at first
                    "approach_ball": 0.15,  # Low initially
                },
                "at_ball": {
                    # Physical interaction - less likely in naive animals
                    "flailing": 0.3,
                    "leg_pushing": 0.2,
                    "head_pushing": 0.1,
                    "hindlegs_bracing": 0.1,
                    "stop_interaction": 0.3,  # Likely to stop
                },
            }
        else:
            # Experienced animal: more willing to approach and interact
            self.behavior_probabilities: Dict[str, Dict[str, float]] = {
                "in_chamber": {
                    "exit_chamber": 0.9,
                    "turn_in_chamber": 0.1,
                },
                "in_corridor": {
                    "walk_forward": 0.8,
                    "walk_backward": 0.2,
                },
                "near_ball": {
                    "back_off": 0.3,
                    "approach_ball": 0.7,  # More likely to approach
                },
                "at_ball": {
                    "flailing": 0.2,
                    "leg_pushing": 0.3,
                    "head_pushing": 0.3,
                    "hindlegs_bracing": 0.15,
                    "stop_interaction": 0.05,
                },
            }

        # Learning rates for probability updates
        self.learning_rate = 0.1

        # Distance thresholds for state transitions
        self.visual_range = 10.0  # Distance at which fly can see ball
        self.interaction_distance = 2.0  # Distance for physical interaction

        # Push/pull success probabilities for each behavior
        self.push_probabilities = {
            "flailing": {
                "push_forward": 0.1,  # 10% chance to push forward
                "pull_backward": (
                    0.5
                ),  # 50% chance to pull backward (ineffective, often pulls)
                "no_effect": 0.4,  # 40% no effect
            },
            "leg_pushing": {
                "push_forward": 0.6,  # 60% chance to push forward
                "pull_backward": 0.05,  # 5% chance to pull backward
                "no_effect": 0.35,  # 35% no effect
            },
            "head_pushing": {
                "push_forward": 0.8,  # 80% chance to push forward
                "pull_backward": 0.02,  # 2% chance to pull backward
                "no_effect": 0.18,  # 18% no effect
            },
            "hindlegs_bracing": {
                "push_forward": 0.4,  # 40% chance to push forward (while bracing)
                "pull_backward": 0.1,  # 10% chance to pull backward
                "no_effect": 0.5,  # 50% no effect
            },
        }

        # Probability update factors for push/pull outcomes
        self.push_forward_reward = 0.25  # Base reward for successful push
        self.pull_backward_penalty = 0.3  # Base penalty for backward pull

        # Track push/pull history for adaptive learning
        self.successful_pushes = 0  # Count of forward pushes
        self.backward_pulls = 0  # Count of backward pulls
        self.failed_pushes = 0  # Count of pushes that had no effect (extinction)
        self.consecutive_failed_pushes = (
            0  # Consecutive failures (for extinction learning)
        )

        # Behavioral inertia - flies tend to continue current behavior
        self.walk_forward_bout_remaining = 0  # Steps remaining in forward bout
        self.walk_backward_bout_remaining = 0  # Steps remaining in backward bout
        self.min_bout_length = 3  # Minimum steps per bout
        self.max_bout_length = 8  # Maximum steps per bout

        # Exposure-based habituation
        self.ball_exposure_time = 0  # Time spent near ball without interacting
        self.habituation_threshold = 20  # Steps before habituation kicks in
        self.habituation_rate = 0.02  # Probability shift per step of exposure

        # Chamber boundary
        self.chamber_boundary = 1.0  # X position below which fly is back in chamber

        # Track probability history over time
        self.probability_history: list = []

        # Apply genotype-specific modifications
        self._apply_genotype_modifiers()

        self._record_probabilities()

    def _apply_genotype_modifiers(self) -> None:
        """Apply genotype-specific modifications to behavior probabilities."""
        if self.genotype == "LC10-2":
            # LC10-2: Increased head pushing, decreased/eliminated flailing
            # Better at efficient pushing
            if "at_ball" in self.behavior_probabilities:
                self.behavior_probabilities["at_ball"][
                    "flailing"
                ] = 0.05  # Minimal flailing
                self.behavior_probabilities["at_ball"][
                    "head_pushing"
                ] = 0.45  # Much more head pushing
                self.behavior_probabilities["at_ball"]["leg_pushing"] = 0.25
                self.behavior_probabilities["at_ball"]["hindlegs_bracing"] = 0.1
                self.behavior_probabilities["at_ball"]["stop_interaction"] = 0.15

            # Also more active in corridor (slightly)
            if "in_corridor" in self.behavior_probabilities:
                self.behavior_probabilities["in_corridor"]["walk_forward"] = 0.97
                self.behavior_probabilities["in_corridor"]["walk_backward"] = 0.03

        elif self.genotype == "IR8a":
            # IR8a: Stressed profile – high flailing & pulling, inefficient strategies.
            if "at_ball" in self.behavior_probabilities:
                self.behavior_probabilities["at_ball"][
                    "flailing"
                ] = 0.55  # More flailing under stress
                self.behavior_probabilities["at_ball"]["head_pushing"] = 0.07
                self.behavior_probabilities["at_ball"]["leg_pushing"] = 0.14
                self.behavior_probabilities["at_ball"]["hindlegs_bracing"] = 0.12
                self.behavior_probabilities["at_ball"]["stop_interaction"] = 0.12

            # Moderated corridor locomotion (avoid overpowering forward progress)
            if "in_corridor" in self.behavior_probabilities:
                self.behavior_probabilities["in_corridor"]["walk_forward"] = 0.93
                self.behavior_probabilities["in_corridor"]["walk_backward"] = 0.07

            if "near_ball" in self.behavior_probabilities:
                # More anxious: higher back_off, lower approach
                self.behavior_probabilities["near_ball"]["back_off"] = 0.82
                self.behavior_probabilities["near_ball"]["approach_ball"] = 0.18

            # Habituation comparable to control (stress maintains engagement)
            self.habituation_threshold = 20
            self.habituation_rate = 0.02

            # Stress tracking (used to bias selection after repeated failures)
            self.stress_level = 0.0
            self.max_stress = 1.0

    def _record_probabilities(self) -> None:
        """Record current probabilities for tracking over time."""
        import copy

        self.probability_history.append(
            {
                "step": len(self.probability_history),
                "probabilities": copy.deepcopy(self.behavior_probabilities),
            }
        )

    def select_behavior(self, state: str) -> str:
        """
        Select a behavior based on current state probabilities.

        Args:
            state: Current behavioral state

        Returns:
            Selected behavior name
        """
        if state not in self.behavior_probabilities:
            return "turn_in_chamber"  # Default fallback

        # Apply behavioral inertia in corridor
        if state == "in_corridor":
            if self.walk_forward_bout_remaining > 0:
                return "walk_forward"
            elif self.walk_backward_bout_remaining > 0:
                return "walk_backward"

        behaviors = list(self.behavior_probabilities[state].keys())
        probabilities = list(self.behavior_probabilities[state].values())

        # Apply exposure-based habituation in near_ball state
        if (
            state == "near_ball"
            and self.ball_exposure_time >= self.habituation_threshold
        ):
            # Shift probabilities toward approach
            approach_idx = (
                behaviors.index("approach_ball") if "approach_ball" in behaviors else -1
            )
            backoff_idx = behaviors.index("back_off") if "back_off" in behaviors else -1

            if approach_idx >= 0 and backoff_idx >= 0:
                # Gradual shift based on exposure time
                habituation_strength = min(
                    (self.ball_exposure_time - self.habituation_threshold)
                    * self.habituation_rate,
                    0.3,  # Max 30% shift
                )
                probabilities[approach_idx] = min(
                    0.95, probabilities[approach_idx] + habituation_strength
                )
                probabilities[backoff_idx] = max(
                    0.05, probabilities[backoff_idx] - habituation_strength
                )

        # Normalize probabilities (in case they don't sum to 1)
        total = sum(probabilities)
        probabilities = [p / total for p in probabilities]

        return np.random.choice(behaviors, p=probabilities)

    def execute(
        self, behavior: str, fly: "Fly", ball: Optional["Ball"] = None
    ) -> BehaviorOutcome:
        """
        Execute a behavior and return its outcome.

        Args:
            behavior: Name of behavior to execute
            fly: The fly executing the behavior
            ball: Optional ball object for interactions

        Returns:
            BehaviorOutcome object
        """
        # Chamber behaviors
        if behavior == "exit_chamber":
            # Fly exits chamber and enters corridor
            fly.update_position((5.0, fly.position[1]))
            return BehaviorOutcome(
                success=True, new_state="in_corridor", effects={"exited_chamber": True}
            )

        elif behavior == "turn_in_chamber":
            # Fly turns around in chamber (position doesn't change much)
            return BehaviorOutcome(
                success=True, new_state="in_chamber", effects={"turned": True}
            )

        # Corridor behaviors (1D movement)
        elif behavior == "walk_forward":
            # Move forward in corridor (positive x direction)
            # Initialize bout if needed
            if self.walk_forward_bout_remaining <= 0:
                self.walk_forward_bout_remaining = np.random.randint(
                    self.min_bout_length, self.max_bout_length + 1
                )
                self.walk_backward_bout_remaining = 0  # Stop backward bout

            step_size = np.random.uniform(0.3, 1.0)  # Variable step size
            new_x = fly.position[0] + step_size
            fly.update_position((new_x, fly.position[1]))
            self.walk_forward_bout_remaining -= 1

            # Check if fly is now near ball
            if ball:
                distance = fly.get_distance_to(ball.position)
                if distance <= self.visual_range:
                    self.walk_forward_bout_remaining = 0  # End bout when reaching ball
                    return BehaviorOutcome(
                        success=True,
                        new_state="near_ball",
                        effects={"moved": step_size, "sees_ball": True},
                    )

            return BehaviorOutcome(
                success=True, new_state="in_corridor", effects={"moved": step_size}
            )

        elif behavior == "walk_backward":
            # Move backward in corridor (negative x direction)
            # Initialize bout if needed
            if self.walk_backward_bout_remaining <= 0:
                self.walk_backward_bout_remaining = np.random.randint(
                    self.min_bout_length, self.max_bout_length + 1
                )
                self.walk_forward_bout_remaining = 0  # Stop forward bout

            step_size = np.random.uniform(0.2, 0.7)
            new_x = fly.position[0] - step_size
            fly.update_position((new_x, fly.position[1]))
            self.walk_backward_bout_remaining -= 1

            # Check if fly walked back into chamber
            if new_x <= self.chamber_boundary:
                fly.update_position((0.0, fly.position[1]))  # Reset to chamber center
                self.walk_backward_bout_remaining = 0  # End bout
                return BehaviorOutcome(
                    success=True,
                    new_state="in_chamber",
                    effects={"returned_to_chamber": True, "moved": -step_size},
                )

            return BehaviorOutcome(
                success=True, new_state="in_corridor", effects={"moved": -step_size}
            )

        # Near ball behaviors (in visual range)
        elif behavior == "back_off":
            # Fly backs away from ball
            # Keep accumulating exposure time - fly is still near ball, just retreating momentarily
            self.ball_exposure_time += 1

            step_size = np.random.uniform(0.5, 1.5)
            new_x = fly.position[0] - step_size
            fly.update_position((new_x, fly.position[1]))

            # Check if still in visual range
            if ball:
                distance = fly.get_distance_to(ball.position)
                if distance > self.visual_range:
                    # Don't reset exposure - habituation persists across visits
                    return BehaviorOutcome(
                        success=True,
                        new_state="in_corridor",
                        effects={"backed_off": True, "moved": -step_size},
                    )

            return BehaviorOutcome(
                success=True,
                new_state="near_ball",
                effects={"backed_off": True, "moved": -step_size},
            )

        elif behavior == "approach_ball":
            # Increment exposure time - fly is getting closer
            self.ball_exposure_time += 1

            if ball:
                # Move towards ball
                direction_x = ball.position[0] - fly.position[0]
                distance = fly.get_distance_to(ball.position)

                if distance > 0:
                    step_size = np.random.uniform(0.3, 0.8)
                    new_x = fly.position[0] + step_size * (direction_x / distance)
                    fly.update_position((new_x, fly.position[1]))

                    # Check if close enough for physical interaction
                    new_distance = fly.get_distance_to(ball.position)
                    if new_distance <= self.interaction_distance:
                        return BehaviorOutcome(
                            success=True,
                            new_state="at_ball",
                            effects={"reached_ball": True, "moved": step_size},
                        )

                return BehaviorOutcome(
                    success=True,
                    new_state="near_ball",
                    effects={"approaching": True, "moved": step_size},
                )

            return BehaviorOutcome(success=False, new_state="near_ball", effects={})

        # Physical interaction behaviors
        elif behavior == "flailing":
            return self._execute_ball_interaction(behavior, fly, ball)

        elif behavior == "leg_pushing":
            return self._execute_ball_interaction(behavior, fly, ball)

        elif behavior == "head_pushing":
            return self._execute_ball_interaction(behavior, fly, ball)

        elif behavior == "hindlegs_bracing":
            return self._execute_ball_interaction(behavior, fly, ball)

        elif behavior == "stop_interaction":
            # Stop interacting and back off slightly
            new_x = fly.position[0] - 0.5
            fly.update_position((new_x, fly.position[1]))
            return BehaviorOutcome(
                success=True,
                new_state="near_ball",
                effects={"stopped_interaction": True, "moved": -0.5},
            )

        # Default outcome
        return BehaviorOutcome(success=True, new_state=fly.state, effects={})

    def _execute_ball_interaction(
        self, behavior: str, fly: "Fly", ball: Optional["Ball"]
    ) -> BehaviorOutcome:
        """
        Execute a physical interaction behavior with push/pull mechanics.

        Args:
            behavior: The interaction behavior name
            fly: The fly performing the interaction
            ball: The ball being interacted with

        Returns:
            BehaviorOutcome with push/pull information
        """
        if not ball or behavior not in self.push_probabilities:
            return BehaviorOutcome(success=False, new_state="at_ball", effects={})

        # Determine push/pull outcome
        probs = self.push_probabilities[behavior]
        outcome_type = np.random.choice(
            ["push_forward", "pull_backward", "no_effect"],
            p=[probs["push_forward"], probs["pull_backward"], probs["no_effect"]],
        )

        effects = {behavior: True}

        if outcome_type == "push_forward":
            # Push ball forward (positive x direction)
            if behavior == "flailing":
                force_magnitude = np.random.uniform(0.05, 0.15)
            elif behavior == "leg_pushing":
                force_magnitude = np.random.uniform(0.2, 0.5)
            elif behavior == "head_pushing":
                force_magnitude = np.random.uniform(0.3, 0.7)
            else:  # hindlegs_bracing
                force_magnitude = np.random.uniform(0.15, 0.35)

            force = (force_magnitude, 0.0)
            ball_moved = ball.apply_force(force)  # Returns False if at corridor end

            if ball_moved:
                effects.update(
                    {
                        "ball_moved": True,
                        "push_direction": "forward",
                        "force": force,
                    }
                )
            else:
                # Ball at corridor end - push had no effect (extinction)
                effects.update(
                    {
                        "ball_moved": False,
                        "push_failed": True,
                        "at_corridor_end": True,
                    }
                )

        elif outcome_type == "pull_backward":
            # Pull ball backward (negative x direction) - e.g., from flailing
            if behavior == "flailing":
                force_magnitude = np.random.uniform(-0.15, -0.05)
            elif behavior == "leg_pushing":
                force_magnitude = np.random.uniform(-0.1, -0.03)
            elif behavior == "head_pushing":
                force_magnitude = np.random.uniform(-0.08, -0.02)
            else:  # hindlegs_bracing
                force_magnitude = np.random.uniform(-0.12, -0.05)

            force = (force_magnitude, 0.0)
            ball.apply_force(force)
            effects.update(
                {
                    "ball_moved": True,
                    "push_direction": "backward",
                    "force": force,
                }
            )
        else:
            # No effect on ball
            effects["ball_moved"] = False

        return BehaviorOutcome(success=True, new_state="at_ball", effects=effects)

    def update_probabilities(self, behavior: str, outcome: BehaviorOutcome) -> None:
        """
        Update behavior probabilities based on outcome.

        This implements reinforcement learning where:
        - Pushing ball forward increases approach/interaction probabilities
        - Pulling ball backward increases backing off probability
        - General success/failure also affects probabilities

        Args:
            behavior: The behavior that was executed
            outcome: The outcome of the behavior
        """
        # Check for push/pull outcomes
        push_direction = outcome.effects.get("push_direction", None)
        push_failed = outcome.effects.get("push_failed", False)

        # Passive stress decay each update for IR8a (if no negative event overrides later)
        if self.genotype == "IR8a":
            self.stress_level = max(0.0, self.stress_level - 0.01)

        if push_failed:
            # Ball at corridor end - push had no effect (extinction learning)
            self.failed_pushes += 1
            self.consecutive_failed_pushes += 1
            if self.genotype == "IR8a":
                # Extinction without movement is frustrating – raise stress modestly
                self.stress_level = min(self.max_stress, self.stress_level + 0.1)

            # Extinction: No reward means reduced motivation to engage
            # Effect scales with consecutive failures
            extinction_penalty = 0.1 * min(self.consecutive_failed_pushes / 3.0, 1.5)

            # Decrease approach probability (extinction)
            if "approach_ball" in self.behavior_probabilities.get("near_ball", {}):
                current = self.behavior_probabilities["near_ball"]["approach_ball"]
                self.behavior_probabilities["near_ball"]["approach_ball"] = max(
                    0.05, current - extinction_penalty
                )

            # Increase back_off and stop_interaction
            if "back_off" in self.behavior_probabilities.get("near_ball", {}):
                current = self.behavior_probabilities["near_ball"]["back_off"]
                self.behavior_probabilities["near_ball"]["back_off"] = min(
                    0.95, current + extinction_penalty
                )

            # Renormalize near_ball state
            if "near_ball" in self.behavior_probabilities:
                total = sum(self.behavior_probabilities["near_ball"].values())
                for b in self.behavior_probabilities["near_ball"]:
                    self.behavior_probabilities["near_ball"][b] /= total

            # Increase stop_interaction at ball
            if "at_ball" in self.behavior_probabilities:
                if "stop_interaction" in self.behavior_probabilities["at_ball"]:
                    current_stop = self.behavior_probabilities["at_ball"][
                        "stop_interaction"
                    ]
                    self.behavior_probabilities["at_ball"]["stop_interaction"] = min(
                        0.7, current_stop + extinction_penalty * 0.5
                    )

                    # Renormalize at_ball state
                    total = sum(self.behavior_probabilities["at_ball"].values())
                    for b in self.behavior_probabilities["at_ball"]:
                        self.behavior_probabilities["at_ball"][b] /= total

        elif push_direction == "forward":
            # Successful forward push - reinforce approach and interaction
            self.successful_pushes += 1
            self.consecutive_failed_pushes = 0  # Reset extinction counter

            # Adaptive reward: increases with experience (logistic growth)
            # Early pushes get normal reward, later pushes get amplified reward
            experience_factor = 1.0 + (self.successful_pushes / 5.0)  # Ramps up quickly
            adaptive_reward = min(self.push_forward_reward * experience_factor, 0.4)
            if self.genotype == "IR8a":
                # Stress blunts learning from success
                adaptive_reward *= 1.0 - 0.5 * self.stress_level
                # Successful push relieves stress
                self.stress_level = max(0.0, self.stress_level - 0.2)

            # Increase approach_ball probability in near_ball state
            if "approach_ball" in self.behavior_probabilities.get("near_ball", {}):
                current = self.behavior_probabilities["near_ball"]["approach_ball"]
                self.behavior_probabilities["near_ball"]["approach_ball"] = min(
                    0.95, current + adaptive_reward
                )

            # Decrease back_off probability
            if "back_off" in self.behavior_probabilities.get("near_ball", {}):
                current = self.behavior_probabilities["near_ball"]["back_off"]
                self.behavior_probabilities["near_ball"]["back_off"] = max(
                    0.05, current - adaptive_reward
                )

            # Renormalize near_ball state
            if "near_ball" in self.behavior_probabilities:
                total = sum(self.behavior_probabilities["near_ball"].values())
                for b in self.behavior_probabilities["near_ball"]:
                    self.behavior_probabilities["near_ball"][b] /= total

            # Increase the probability of the successful interaction behavior
            if "at_ball" in self.behavior_probabilities:
                if behavior in self.behavior_probabilities["at_ball"]:
                    current = self.behavior_probabilities["at_ball"][behavior]
                    self.behavior_probabilities["at_ball"][behavior] = min(
                        0.9, current + adaptive_reward * 0.5
                    )

                    # Decrease stop_interaction
                    if "stop_interaction" in self.behavior_probabilities["at_ball"]:
                        current_stop = self.behavior_probabilities["at_ball"][
                            "stop_interaction"
                        ]
                        self.behavior_probabilities["at_ball"]["stop_interaction"] = (
                            max(0.01, current_stop - adaptive_reward * 0.5)
                        )

                    # Renormalize at_ball state
                    total = sum(self.behavior_probabilities["at_ball"].values())
                    for b in self.behavior_probabilities["at_ball"]:
                        self.behavior_probabilities["at_ball"][b] /= total

        elif push_direction == "backward":
            # Pulled ball backward - this is scary, especially early on!
            self.backward_pulls += 1
            was_flailing_pull = behavior == "flailing"
            if self.genotype == "IR8a":
                # Strong stress escalation on aversive outcomes
                increment = 0.35 if was_flailing_pull else 0.25
                self.stress_level = min(self.max_stress, self.stress_level + increment)

            # Adaptive penalty: MUCH stronger early, weaker later (if fly persists)
            # Early pulls (when exposure is low) are very inhibitory
            if self.ball_exposure_time < 30:
                # Early exposure - backward pull is very scary
                inexperience_factor = 2.0 - (self.ball_exposure_time / 30.0)
            else:
                # High exposure - fly is more tolerant of pulls
                inexperience_factor = 0.5

            adaptive_penalty = min(
                self.pull_backward_penalty * inexperience_factor, 0.6
            )
            if self.genotype == "IR8a":
                # Stress amplifies penalty – more aversive impact
                adaptive_penalty *= 1.0 + 1.5 * self.stress_level

            # Strongly increase back_off probability in near_ball state
            if "back_off" in self.behavior_probabilities.get("near_ball", {}):
                current = self.behavior_probabilities["near_ball"]["back_off"]
                self.behavior_probabilities["near_ball"]["back_off"] = min(
                    0.95, current + adaptive_penalty
                )

            # Strongly decrease approach_ball probability
            if "approach_ball" in self.behavior_probabilities.get("near_ball", {}):
                current = self.behavior_probabilities["near_ball"]["approach_ball"]
                self.behavior_probabilities["near_ball"]["approach_ball"] = max(
                    0.05, current - adaptive_penalty
                )

            # Renormalize near_ball state
            if "near_ball" in self.behavior_probabilities:
                total = sum(self.behavior_probabilities["near_ball"].values())
                for b in self.behavior_probabilities["near_ball"]:
                    self.behavior_probabilities["near_ball"][b] /= total

            # Strongly decrease the probability of the behavior that caused backward pull
            if "at_ball" in self.behavior_probabilities:
                if behavior in self.behavior_probabilities["at_ball"]:
                    current = self.behavior_probabilities["at_ball"][behavior]
                    self.behavior_probabilities["at_ball"][behavior] = max(
                        0.01, current - adaptive_penalty * 0.5
                    )

                    # Strongly increase stop_interaction
                    if "stop_interaction" in self.behavior_probabilities["at_ball"]:
                        current_stop = self.behavior_probabilities["at_ball"][
                            "stop_interaction"
                        ]
                        self.behavior_probabilities["at_ball"]["stop_interaction"] = (
                            min(0.7, current_stop + adaptive_penalty * 0.5)
                        )
                    # Under stress, IR8a may further bias toward flailing
                    if (
                        self.genotype == "IR8a"
                        and "flailing" in self.behavior_probabilities["at_ball"]
                    ):
                        fl_current = self.behavior_probabilities["at_ball"]["flailing"]
                        self.behavior_probabilities["at_ball"]["flailing"] = min(
                            0.95,
                            fl_current + adaptive_penalty * 0.2 * self.stress_level,
                        )

                    # Renormalize at_ball state
                    total = sum(self.behavior_probabilities["at_ball"].values())
                    for b in self.behavior_probabilities["at_ball"]:
                        self.behavior_probabilities["at_ball"][b] /= total

        else:
            # Standard success/failure learning (no push/pull)
            for state, behaviors in self.behavior_probabilities.items():
                if behavior in behaviors:
                    if outcome.success:
                        # Increase probability of successful behavior
                        self.behavior_probabilities[state][
                            behavior
                        ] += self.learning_rate * (
                            1 - self.behavior_probabilities[state][behavior]
                        )
                    else:
                        # Decrease probability of failed behavior
                        self.behavior_probabilities[state][behavior] *= (
                            1 - self.learning_rate
                        )

                    # Renormalize probabilities for this state
                    total = sum(self.behavior_probabilities[state].values())
                    for b in self.behavior_probabilities[state]:
                        self.behavior_probabilities[state][b] /= total
                    break

        # Record updated probabilities
        self._record_probabilities()
