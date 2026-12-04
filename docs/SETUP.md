# Setup and Installation Guide

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- git (for cloning the repository)

## Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/NeLy-EPFL/ballpushing_simulation.git
cd ballpushing_simulation
```

### 2. Create a Virtual Environment (Recommended)

#### On macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

#### On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install the Package

#### For Users (Basic Installation):
```bash
pip install -e .
```

#### For Developers (With Dev Tools):
```bash
pip install -e ".[dev]"
```

Or install requirements separately:
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt  # Optional, for development
```

### 4. Verify Installation

```bash
python -c "import ballpushing_simulation; print(ballpushing_simulation.__version__)"
```

You should see: `0.1.0`

### 5. Run Tests (Optional)

```bash
pytest
```

### 6. Run Example

```bash
python examples/basic_simulation.py
```

## Troubleshooting

### Import Error: No module named 'ballpushing_simulation'

**Solution**: Make sure you installed the package with `pip install -e .` from the repository root.

### numpy/scipy Installation Issues

**Solution**: Some systems may need build tools:
- **macOS**: Install Xcode Command Line Tools: `xcode-select --install`
- **Linux**: Install build-essential: `sudo apt-get install build-essential`
- **Windows**: Install Microsoft C++ Build Tools

### pytest not found

**Solution**: Install dev requirements: `pip install -r requirements-dev.txt`

## Development Workflow

1. **Make changes** to the code in `src/ballpushing_simulation/`
2. **Add tests** in `tests/`
3. **Run tests**: `pytest`
4. **Format code**: `black src/ tests/`
5. **Check style**: `flake8 src/ tests/`
6. **Commit changes**: `git add . && git commit -m "Your message"`

## Updating the Package

```bash
git pull origin main
pip install -e .  # Reinstall if dependencies changed
```

## Uninstallation

```bash
pip uninstall ballpushing_simulation
```
