# Ball Pushing Simulation

An individual-based model for simulating fly behavior in ball-pushing tasks.

## Overview

This package provides a flexible framework for simulating flies interacting with balls in a corridor environment. The simulation is designed to model realistic behavioral sequences with state-dependent probabilities that can be modified by experience.

### Key Features

- **Modular design**: Separate modules for flies, balls, behaviors, and simulation management
- **State-dependent behaviors**: Flies exhibit different behaviors based on their current state
- **Adaptive probabilities**: Behavior probabilities update based on outcomes (reinforcement learning)
- **Individual-based modeling**: Each fly is a separate agent with its own history and tendencies
- **Extensible framework**: Easy to add new behaviors, states, and environmental features

## Installation

### From source

```bash
# Clone the repository
git clone https://github.com/NeLy-EPFL/ballpushing_simulation.git
cd ballpushing_simulation

# Install in development mode
pip install -e .

# Or install with development dependencies
pip install -e ".[dev]"
```

### Requirements

- Python >= 3.8
- numpy >= 1.20.0
- matplotlib >= 3.3.0
- scipy >= 1.6.0

## Quick Start

```python
from ballpushing_simulation import Simulation

# Create a simulation
sim = Simulation(corridor_length=50.0, corridor_width=5.0)

# Add a fly and a ball
fly = sim.add_fly(position=(0.0, 0.0), state="in_chamber")
ball = sim.add_ball(position=(25.0, 0.0), radius=1.0)

# Run the simulation
results = sim.run(n_steps=100, verbose=True)

# Get summary statistics
stats = sim.get_summary_statistics()
print(stats)
```

## Project Structure

```
ballpushing_simulation/
├── src/
│   └── ballpushing_simulation/
│       ├── __init__.py           # Package initialization
│       ├── fly.py                # Fly agent class
│       ├── ball.py               # Ball object class
│       ├── simulation.py         # Main simulation class
│       └── behaviors/            # Behavior module
│           ├── __init__.py
│           ├── behavior_types.py    # Behavior definitions
│           └── behavior_manager.py  # Behavior selection logic
├── tests/                        # Unit tests
│   ├── test_fly.py
│   ├── test_ball.py
│   ├── test_simulation.py
│   └── test_behaviors.py
├── examples/                     # Example scripts
│   ├── basic_simulation.py
│   └── multiple_replicates.py
├── pyproject.toml               # Package configuration
├── requirements.txt             # Dependencies
└── README.md                    # This file
```

## Core Concepts

### Behavioral States

Flies transition through different behavioral states:

1. **in_chamber**: Fly is in the starting chamber
2. **facing_ball**: Fly has exited chamber and faces the ball
3. **near_ball**: Fly is close enough to interact with the ball

### Available Behaviors

#### Chamber behaviors
- `exit_chamber`: Leave the chamber
- `stay_in_chamber`: Remain in the chamber

#### Approach behaviors
- `approach_ball`: Move towards the ball
- `back_off`: Move away from the ball
- `circle_ball`: Circle around the ball

#### Interaction behaviors
- `push_ball`: Apply force to push the ball
- `inspect_ball`: Examine the ball without moving it
- `climb_ball`: Attempt to climb on the ball
- `leave_ball`: Disengage from the ball

### Probability Adaptation

The simulation implements a simple reinforcement learning mechanism:
- Successful behaviors increase in probability
- Failed behaviors decrease in probability
- Probabilities are state-dependent and normalized

## Usage Examples

### Basic Simulation

```python
from ballpushing_simulation import Simulation

sim = Simulation()
sim.add_fly()
sim.add_ball()
results = sim.run(n_steps=50)
```

See `examples/basic_simulation.py` for a complete example.

### Multiple Replicates

```python
# Run multiple simulations for statistical analysis
n_replicates = 10
all_results = []

for i in range(n_replicates):
    sim = Simulation()
    sim.add_fly()
    sim.add_ball()
    results = sim.run(n_steps=100)
    all_results.append(sim.get_summary_statistics())
```

See `examples/multiple_replicates.py` for a complete example.

## Development

### Running Tests

```bash
# Install development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run tests with coverage
pytest --cov=ballpushing_simulation --cov-report=html
```

### Code Formatting

```bash
# Format code with black
black src/ tests/ examples/

# Check code style
flake8 src/ tests/ examples/

# Type checking
mypy src/
```

## Visualizing the Model

### Generating Model Schematics

The package includes a script to generate visual schematics of the behavioral model:

```bash
# Generate DOT, PNG, and SVG schematics with auto-detected state transitions
python scripts/generate_schematic.py --auto-transitions --svg model_schematic.svg

# Customize with a manual behavior→state mapping
python scripts/generate_schematic.py --mapping my_mapping.json

# Generate only DOT file (useful if Graphviz not installed)
python scripts/generate_schematic.py --dot model.dot
```

The schematic shows:
- **States** as oval nodes (in_chamber, in_corridor, near_ball, at_ball)
- **Behaviors** as rounded boxes, color-coded by category:
  - Green: approach behaviors (exit_chamber, walk_forward, approach_ball)
  - Red: avoidance behaviors (back_off, walk_backward, stop_interaction)
  - Blue: interaction behaviors (flailing, leg_pushing, head_pushing, hindlegs_bracing)
  - Gray: other behaviors
- **Edges** from state→behavior labeled with probabilities (thicker = higher probability)
- **Dashed edges** from behavior→next_state (auto-detected or from mapping file)
- **Legend** explaining color categories

The schematic automatically updates when you add/remove states or behaviors—just re-run the script!

## Extending the Simulation

### Adding New Behaviors

1. Add behavior to `BehaviorType` enum in `behaviors/behavior_types.py`
2. Add behavior probabilities to `BehaviorManager.__init__()` in `behaviors/behavior_manager.py`
3. Implement behavior logic in `BehaviorManager.execute()`
4. Re-run `scripts/generate_schematic.py` to update the visual model

### Adding New States

1. Define state transitions in behavior outcomes
2. Add state-specific behavior probabilities in `BehaviorManager`
3. Update fly state transitions in `Fly` class
4. Re-run `scripts/generate_schematic.py` to visualize changes

### Customizing Physics

Modify the `Ball.update()` and `Ball.apply_force()` methods to implement custom physics (e.g., different friction models, collision detection).

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this simulation in your research, please cite:

```
@software{ballpushing_simulation,
  title = {Ball Pushing Simulation: Individual-based model for fly ball-pushing behavior},
  author = {Your Name},
  year = {2025},
  url = {https://github.com/NeLy-EPFL/ballpushing_simulation}
}
```

## Contact

For questions or suggestions, please open an issue on GitHub.
