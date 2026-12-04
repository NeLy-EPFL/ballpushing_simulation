# Push/Pull Mechanics and Learning

## Overview

The simulation now includes realistic push/pull mechanics where physical interactions with the ball can result in:
- **Forward pushes**: Ball moves in +x direction (toward corridor end)
- **Backward pulls**: Ball moves in -x direction (toward chamber)
- **No effect**: Interaction doesn't move the ball

These outcomes have **different probabilities** for each behavior and **influence future behavioral probabilities** through reinforcement learning.

## Push/Pull Probabilities

Each physical interaction behavior has specific probabilities for push/pull outcomes:

### Flailing
```python
{
    "push_forward": 0.1,    # 10% chance
    "pull_backward": 0.2,   # 20% chance - higher pull than push!
    "no_effect": 0.7,       # 70% no effect
}
```
**Characteristics**: Uncoordinated leg movements, more likely to pull than push

### Leg Pushing
```python
{
    "push_forward": 0.6,    # 60% chance
    "pull_backward": 0.05,  # 5% chance
    "no_effect": 0.35,      # 35% no effect
}
```
**Characteristics**: Directed push with legs, reliable forward movement

### Head Pushing
```python
{
    "push_forward": 0.8,    # 80% chance - most effective!
    "pull_backward": 0.02,  # 2% chance
    "no_effect": 0.18,      # 18% no effect
}
```
**Characteristics**: Strong, directed push, highest success rate

### Hindlegs Bracing
```python
{
    "push_forward": 0.4,    # 40% chance
    "pull_backward": 0.1,   # 10% chance
    "no_effect": 0.5,       # 50% no effect
}
```
**Characteristics**: Stabilization behavior, moderate push capability

## Force Magnitudes

When interactions do affect the ball, force magnitudes vary by behavior:

| Behavior | Forward Push | Backward Pull |
|----------|--------------|---------------|
| Flailing | 0.05 - 0.15 | -0.15 - -0.05 |
| Leg Pushing | 0.2 - 0.5 | -0.1 - -0.03 |
| Head Pushing | 0.3 - 0.7 | -0.08 - -0.02 |
| Hindlegs Bracing | 0.15 - 0.35 | -0.12 - -0.05 |

## Reinforcement Learning

### Forward Push Outcomes

When a fly **successfully pushes the ball forward**:

1. **`near_ball` state adjustments**:
   - `approach_ball` probability **increases** by +0.15
   - `back_off` probability **decreases** by -0.15
   
2. **`at_ball` state adjustments**:
   - The successful behavior probability **increases** by +0.075
   - `stop_interaction` probability **decreases** by -0.075

**Result**: Fly becomes **more confident** - more likely to approach and interact

### Backward Pull Outcomes

When a fly **accidentally pulls the ball backward**:

1. **`near_ball` state adjustments**:
   - `back_off` probability **increases** by +0.15
   - `approach_ball` probability **decreases** by -0.15
   
2. **`at_ball` state adjustments**:
   - The behavior that caused the pull **decreases** by -0.075
   - `stop_interaction` probability **increases** by +0.075

**Result**: Fly becomes **more cautious** - more likely to back off and stop interacting

### No Effect Outcomes

When interaction has **no effect on the ball**:
- Standard success/failure learning applies (slower, general learning rate of 0.1)
- No dramatic probability changes

## Probability Tracking

The `BehaviorManager` now tracks probability evolution over time:

```python
fly.behavior_manager.probability_history
```

Each entry contains:
```python
{
    "step": int,  # Behavior count
    "probabilities": {
        "in_chamber": {...},
        "in_corridor": {...},
        "near_ball": {...},
        "at_ball": {...},
    }
}
```

## Visualization Functions

### 1. Ball Trajectory
```python
from ballpushing_simulation import plot_ball_trajectory

plot_ball_trajectory(
    history=simulation.history,
    save_path="ball_trajectory.png",
    show=True
)
```

**Plots**:
- Ball X position over time (corridor position)
- Ball Y position over time (should be stable)
- Net displacement from initial position

### 2. Probability Evolution
```python
from ballpushing_simulation import plot_probability_evolution

plot_probability_evolution(
    fly=simulation.flies[0],
    save_path="probabilities.png",
    show=True
)
```

**Plots**:
- `near_ball` state probabilities (approach vs back_off)
- `at_ball` state probabilities (all interaction behaviors)

### 3. Combined Analysis
```python
from ballpushing_simulation import plot_combined_analysis

plot_combined_analysis(
    simulation=simulation,
    fly_index=0,
    save_path="complete_analysis.png",
    show=True
)
```

**Creates comprehensive figure with**:
- Ball trajectory
- Probability evolution for key states
- Behavior frequency counts
- Push/pull outcome statistics

### 4. Learning Trajectory Analysis
```python
from ballpushing_simulation import analyze_learning_trajectory

metrics = analyze_learning_trajectory(fly)
```

**Returns dictionary with**:
```python
{
    'initial_approach_prob': float,
    'final_approach_prob': float,
    'approach_change': float,
    'initial_backoff_prob': float,
    'final_backoff_prob': float,
    'backoff_change': float,
    'total_behaviors': int,
    'push_forward_count': int,
    'pull_backward_count': int,
    'net_pushes': int,
}
```

## Usage Example

```python
from ballpushing_simulation import Simulation, plot_combined_analysis

# Create simulation
sim = Simulation()

# Add naive fly and ball
fly = sim.add_fly(is_naive=True)
ball = sim.add_ball(position=(25.0, 0.0))

# Run simulation
sim.run(n_steps=200)

# Visualize results
plot_combined_analysis(sim, save_path="analysis.png")

# Check learning
print(f"Initial approach prob: "
      f"{fly.behavior_manager.probability_history[0]['probabilities']['near_ball']['approach_ball']}")
print(f"Final approach prob: "
      f"{fly.behavior_manager.probability_history[-1]['probabilities']['near_ball']['approach_ball']}")

# Count outcomes
push_forward = sum(1 for h in fly.history 
                   if h['outcome'].effects.get('push_direction') == 'forward')
pull_backward = sum(1 for h in fly.history 
                    if h['outcome'].effects.get('push_direction') == 'backward')

print(f"Forward pushes: {push_forward}")
print(f"Backward pulls: {pull_backward}")
print(f"Ball displacement: {ball.position[0] - 25.0:.2f}")
```

## Running the Examples

### Basic learning demo
```bash
python examples/learning_demo.py
```

### Specific conditions
```bash
# Naive fly only
python examples/learning_demo.py naive

# Experienced fly only
python examples/learning_demo.py experienced

# Side-by-side comparison
python examples/learning_demo.py compare
```

## Expected Behaviors

### Naive Fly
- Starts with 70% back_off probability
- Low interaction tendency
- **If it gets lucky** with forward pushes → probability shifts toward approach
- **If it pulls backward** → becomes even more cautious
- Typically slower learning, more variable outcomes

### Experienced Fly
- Starts with 70% approach probability
- High interaction tendency
- Quickly accumulates forward pushes
- Small backward pulls don't discourage much
- More consistent ball displacement

## Parameters You Can Tune

In `BehaviorManager.__init__()`:

```python
# Learning rate for standard updates
self.learning_rate = 0.1

# Reward for forward pushes
self.push_forward_reward = 0.15

# Penalty for backward pulls
self.pull_backward_penalty = 0.15

# Distance thresholds
self.visual_range = 10.0
self.interaction_distance = 2.0
```

In `push_probabilities`:
- Adjust push/pull/no_effect probabilities for each behavior
- Modify force magnitude ranges

## Future Enhancements

Potential additions:
1. **Cumulative bracing effect**: Bracing increases next push success
2. **Fatigue**: Interaction probability decreases after many attempts
3. **Ball weight**: Heavier balls harder to push
4. **Momentum**: Track consecutive pushes for "flow state"
5. **Social learning**: Multiple flies influence each other
6. **State memory**: Remember last N outcomes, not just last one
