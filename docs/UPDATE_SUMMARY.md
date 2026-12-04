# Update Summary: Push/Pull Mechanics and Learning

## What's New

### 1. Push/Pull Mechanics for Ball Interactions ✨

Each physical interaction behavior now has probabilistic outcomes:
- **Forward push**: Ball moves toward end of corridor (+x)
- **Backward pull**: Ball moves toward chamber (-x)  
- **No effect**: Interaction doesn't move ball

**Different behaviors have different probabilities**:
- `head_pushing`: 80% forward, 2% backward (most effective!)
- `leg_pushing`: 60% forward, 5% backward (reliable)
- `flailing`: 10% forward, **20% backward** (risky - more pulls than pushes!)
- `hindlegs_bracing`: 40% forward, 10% backward

### 2. Reinforcement Learning Based on Push/Pull 🧠

**Forward pushes reward approach behavior**:
- `approach_ball` probability increases (+0.15)
- `back_off` probability decreases (-0.15)
- Successful interaction behavior reinforced

**Backward pulls punish approach behavior**:
- `back_off` probability increases (+0.15)
- `approach_ball` probability decreases (-0.15)
- Behavior that caused pull weakened

This creates realistic learning dynamics where flies become more/less confident based on outcomes!

### 3. Probability Tracking Over Time 📊

The behavior manager now records probability changes:
```python
fly.behavior_manager.probability_history
```

Track how probabilities evolve throughout the simulation.

### 4. Visualization Tools 📈

**New plotting functions**:
- `plot_ball_trajectory()` - Ball position over time
- `plot_probability_evolution()` - How probabilities change
- `plot_combined_analysis()` - Comprehensive analysis figure
- `analyze_learning_trajectory()` - Learning metrics

**Example output includes**:
- Ball displacement from initial position
- Evolution of approach/back-off probabilities
- Push/pull event counts
- Behavior frequencies

### 5. New Example Script 🎯

`examples/learning_demo.py` - Complete demonstration:
```bash
# Compare naive vs experienced flies
python examples/learning_demo.py compare

# Just naive fly
python examples/learning_demo.py naive

# Just experienced fly
python examples/learning_demo.py experienced
```

Generates PNG visualizations automatically!

## Updated Files

### Core Modules
- ✅ `behaviors/behavior_manager.py`
  - Added `push_probabilities` dictionary
  - New `_execute_ball_interaction()` method
  - Enhanced `update_probabilities()` for push/pull learning
  - Added `_record_probabilities()` and `probability_history`

- ✅ `fly.py`
  - Added `is_naive` attribute
  - Updated documentation

- ✅ `simulation.py`
  - Added `is_naive` parameter to `add_fly()`

### New Modules
- ✨ `plotting.py` - Visualization functions
  - `plot_ball_trajectory()`
  - `plot_probability_evolution()`
  - `plot_combined_analysis()`
  - `analyze_learning_trajectory()`

### Examples
- ✨ `examples/learning_demo.py` - Complete push/pull demo
- 📝 `examples/naive_vs_experienced.py` - Updated for new mechanics

### Documentation
- 📚 `docs/PUSH_PULL_MECHANICS.md` - Complete guide
- 📚 `docs/BEHAVIORAL_MODEL.md` - Updated behavioral states

## Quick Start

```python
from ballpushing_simulation import (
    Simulation,
    plot_combined_analysis,
    analyze_learning_trajectory
)

# Create simulation with naive fly
sim = Simulation()
fly = sim.add_fly(is_naive=True)
ball = sim.add_ball(position=(25.0, 0.0))

# Run
sim.run(n_steps=200)

# Analyze
metrics = analyze_learning_trajectory(fly)
print(f"Forward pushes: {metrics['push_forward_count']}")
print(f"Backward pulls: {metrics['pull_backward_count']}")
print(f"Approach probability change: {metrics['approach_change']:+.3f}")

# Visualize
plot_combined_analysis(sim, save_path="analysis.png")
```

## Key Insights from Simulations

**Naive flies**:
- Start cautious (70% back_off)
- Learn from push/pull outcomes
- Variable ball displacement
- If they get early forward pushes → become confident
- If they pull backward early → become more fearful

**Experienced flies**:
- Start confident (70% approach)
- Accumulate many forward pushes quickly
- Consistent ball displacement
- Less affected by occasional backward pulls

## Tunable Parameters

In `BehaviorManager`:
```python
self.push_forward_reward = 0.15  # How much forward push increases approach
self.pull_backward_penalty = 0.15  # How much backward pull increases back-off
self.learning_rate = 0.1  # General learning rate
```

In `push_probabilities`:
- Adjust success rates for each behavior
- Modify force magnitude ranges

## What to Plot

For your research, key visualizations:

1. **Ball trajectory** - Shows task performance
2. **Approach/back-off probabilities** - Shows learning dynamics
3. **Push/pull counts** - Shows interaction quality
4. **Behavior frequencies** - Shows strategy selection

All can be generated with `plot_combined_analysis()`!

## Next Steps

Try the demo:
```bash
cd examples
python learning_demo.py compare
```

This will generate:
- `naive_fly_analysis.png` - Complete analysis for naive fly
- `experienced_fly_analysis.png` - Complete analysis for experienced fly
- Console output with detailed statistics

## Questions?

Check the documentation:
- `docs/PUSH_PULL_MECHANICS.md` - Detailed mechanics
- `docs/BEHAVIORAL_MODEL.md` - State/behavior reference

Or explore the examples:
- `examples/learning_demo.py` - Push/pull demonstration
- `examples/naive_vs_experienced.py` - Behavioral comparison
