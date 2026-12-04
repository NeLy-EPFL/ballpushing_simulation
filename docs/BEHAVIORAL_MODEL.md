# Behavioral Model Documentation

## Overview

This document describes the behavioral states and transitions in the ball-pushing simulation, tailored to match realistic fly behavior in a corridor-based ball-pushing task.

## Spatial Structure

### Chamber
- Small space at the start (x=0)
- Fly can turn around within it
- Main action: exiting into the corridor

### Corridor
- Linear space extending from chamber
- Fly moves in 1D (forward/backward along x-axis)
- Higher probability of forward movement than backward
- Ball is positioned somewhere in the corridor

## Behavioral States

### 1. `in_chamber`
**Description**: Fly is in the starting chamber
**Available Behaviors**:
- `exit_chamber` (p=0.8 naive, 0.9 experienced)
- `turn_in_chamber` (p=0.2 naive, 0.1 experienced)

**Transitions**:
- `exit_chamber` → `in_corridor`

---

### 2. `in_corridor`
**Description**: Fly has exited chamber and is walking in the corridor
**Movement**: 1D along x-axis only
**Available Behaviors**:
- `walk_forward` (p=0.7 naive, 0.8 experienced) - move in +x direction
- `walk_backward` (p=0.3 naive, 0.2 experienced) - move in -x direction

**Transitions**:
- `walk_forward` → `near_ball` (if distance to ball ≤ visual_range)
- Stays in `in_corridor` otherwise

**Note**: Forward movement is more likely than backward, reflecting natural exploratory behavior

---

### 3. `near_ball`
**Description**: Fly is within visual range of the ball (≤10 units) but not touching it
**Critical State**: This is where naive vs experienced flies differ most!

**Available Behaviors**:
- **NAIVE FLIES**:
  - `back_off` (p=0.7) - **MOST LIKELY** - retreat from ball
  - `approach_ball` (p=0.3) - move closer to ball

- **EXPERIENCED FLIES**:
  - `back_off` (p=0.3)
  - `approach_ball` (p=0.7) - **MOST LIKELY** - approach ball

**Transitions**:
- `approach_ball` → `at_ball` (if distance ≤ interaction_distance)
- `back_off` → `in_corridor` (if distance > visual_range)
- Otherwise stays in `near_ball`

---

### 4. `at_ball`
**Description**: Fly is at physical interaction distance with the ball (≤2 units)
**Available Behaviors** (all physical interactions):

- **NAIVE FLIES** (less interactive):
  - `flailing` (p=0.3) - uncoordinated leg movements, 30% chance of accidental push
  - `leg_pushing` (p=0.2) - directed push with front/middle legs
  - `head_pushing` (p=0.1) - forceful push with head
  - `hindlegs_bracing` (p=0.1) - stabilize body for pushing
  - `stop_interaction` (p=0.3) - **likely to stop**

- **EXPERIENCED FLIES** (more interactive):
  - `flailing` (p=0.2)
  - `leg_pushing` (p=0.3) - **common**
  - `head_pushing` (p=0.3) - **common**
  - `hindlegs_bracing` (p=0.15)
  - `stop_interaction` (p=0.05) - **rare**

**Transitions**:
- `stop_interaction` → `near_ball`
- Otherwise stays in `at_ball`

## Behavior Details

### Flailing
- Uncoordinated leg movements
- 30% chance of accidental ball push
- Force: 0.05-0.15 units (weak)

### Leg Pushing
- Directed push with legs
- Always moves ball
- Force: 0.2-0.5 units (medium)

### Head Pushing
- Strong, directed push
- Always moves ball
- Force: 0.3-0.7 units (strong)

### Hindlegs Bracing
- Stabilization behavior
- Doesn't directly push ball
- Could enhance subsequent pushes (future implementation)

## Distance Thresholds

```python
visual_range = 10.0  # Can see ball within this distance
interaction_distance = 2.0  # Can physically interact within this distance
```

## Key Differences: Naive vs Experienced

| Aspect | Naive | Experienced |
|--------|-------|-------------|
| **Back off probability** | 70% | 30% |
| **Approach probability** | 30% | 70% |
| **Interaction tendency** | Low | High |
| **Stop interaction** | 30% | 5% |
| **Primary response** | Avoidance | Engagement |

## Learning Mechanism

The simulation includes a reinforcement learning component:
- **Successful behaviors** → probability increases
- **Failed behaviors** → probability decreases
- Learning rate: 0.1 (10% adjustment per outcome)
- Probabilities are renormalized after each update

## Movement Mechanics

### Step Sizes
- `walk_forward`: 0.3-1.0 units (variable)
- `walk_backward`: 0.2-0.7 units (smaller than forward)
- `back_off`: 0.5-1.5 units (retreat distance)
- `approach_ball`: 0.3-0.8 units (cautious approach)

### 1D Constraint
- Y-coordinate remains constant
- All movement is along X-axis (corridor length)
- Reflects narrow corridor geometry

## Usage Examples

### Create a naive fly
```python
sim = Simulation()
naive_fly = sim.add_fly(is_naive=True)
```

### Create an experienced fly
```python
sim = Simulation()
experienced_fly = sim.add_fly(is_naive=False)
```

### Track state transitions
```python
for entry in fly.history:
    print(f"Behavior: {entry['behavior']}")
    print(f"From state: {entry['state']}")
    print(f"To state: {entry['outcome'].new_state}")
    print(f"Effects: {entry['outcome'].effects}")
```

## Future Extensions

Possible enhancements to the model:
1. **Bracing effects**: Make bracing enhance subsequent pushes
2. **Learning curves**: Track how probabilities change over time
3. **Fatigue**: Reduce interaction probability after many attempts
4. **Ball properties**: Different ball weights affect push success
5. **Social learning**: Multiple flies influencing each other
6. **Sensory noise**: Probabilistic detection of ball position
