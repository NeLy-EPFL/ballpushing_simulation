#!/usr/bin/env python3
"""
Generate model schematic
------------------------

Reads the BehaviorManager's `behavior_probabilities` and generates a
flexible DOT diagram. Optionally renders to PNG/SVG if `dot` is available.

Usage:
    python scripts/generate_schematic.py \
        --dot model_schematic.dot \
        --png model_schematic.png \
        --svg model_schematic.svg \
        [--mapping overrides.json] \
        [--auto-transitions]

Options:
    --mapping overrides.json
            JSON file mapping behavior -> next_state, e.g. {"approach_ball":"at_ball"}.
    --auto-transitions
            Parse behavior_manager.py and auto-detect behavior -> new_state dashed edges.

Visuals:
    - States are oval nodes; behaviors are rounded boxes.
    - Edges from state -> behavior are labeled with probabilities and scaled by penwidth.
    - Behavior -> next_state edges are dashed (from mapping or auto-detected).
    - Behaviors are color-coded by category (approach/avoid/interaction/other) with legend.

The script is designed to be robust to additions/removals of states and behaviors.
"""

import argparse
import json
import inspect
import os
import re
import shutil
import subprocess
from typing import Dict, List, Set

try:
    # Import the BehaviorManager to read default probabilities
    from ballpushing_simulation.behaviors.behavior_manager import BehaviorManager
except Exception:
    BehaviorManager = None


def _categorize_behavior(name: str) -> str:
    """Categorize a behavior for coloring.

    Categories: approach, avoid, interaction, other.
    """
    name_l = name.lower()
    if name_l in {"approach_ball", "exit_chamber", "walk_forward"}:
        return "approach"
    if name_l in {"back_off", "walk_backward", "turn_in_chamber", "stop_interaction"}:
        return "avoid"
    if name_l in {"flailing", "leg_pushing", "head_pushing", "hindlegs_bracing"}:
        return "interaction"
    return "other"


CATEGORY_STYLE = {
    "approach": {"fill": "#e6ffe6", "border": "#118811"},
    "avoid": {"fill": "#ffe6e6", "border": "#aa2222"},
    "interaction": {"fill": "#e6f0ff", "border": "#2255aa"},
    "other": {"fill": "#f5f5f5", "border": "#666666"},
}


def parse_transitions_from_source() -> Dict[str, Set[str]]:
    """Parse behavior_manager.py to infer behavior -> new_state edges.

    Heuristics:
      - Find blocks like: `elif behavior == "XYZ":` or `if behavior == "XYZ":`
      - Within the following lines until next `elif/if behavior ==` or end of execute,
        collect `new_state="STATE"` occurrences.
    Returns mapping behavior -> set(next_states).
    """
    mapping: Dict[str, Set[str]] = {}
    if BehaviorManager is None:
        return mapping
    try:
        src_file = inspect.getsourcefile(BehaviorManager)
        if not src_file or not os.path.exists(src_file):
            return mapping
        with open(src_file, "r") as f:
            text = f.read()
    except Exception:
        return mapping

    # Narrow to execute function to reduce noise
    m_exec = re.search(r"def\s+execute\(.*?\):([\s\S]+?)\n\s*def\s+", text)
    block = m_exec.group(1) if m_exec else text

    # Regex patterns
    behavior_header = re.compile(r"\b(?:elif|if)\s+behavior\s*==\s*\"([^\"]+)\"\s*:\s*")
    new_state_pat = re.compile(r"new_state\s*=\s*\"([^\"]+)\"")

    # Split by lines, iterate to gather states under each behavior block
    lines: List[str] = block.splitlines()
    current_behavior: str = ""
    for line in lines:
        bh = behavior_header.search(line)
        if bh:
            current_behavior = bh.group(1)
            mapping.setdefault(current_behavior, set())
            continue
        if current_behavior:
            ns = new_state_pat.search(line)
            if ns:
                mapping.setdefault(current_behavior, set()).add(ns.group(1))
        # If line starts a new top-level elif behavior, above code will switch

    return mapping


def build_dot(
    probabilities: Dict[str, Dict[str, float]],
    mapping: Dict[str, str] | Dict[str, List[str]] | Dict[str, Set[str]] | None = None,
    title: str | None = "Ball-pushing behavioral model",
) -> str:
    """Construct a DOT string for the model.

    - States are rounded nodes (left)
    - Behaviors are rectangular nodes (middle)
    - Edges from state -> behavior labeled with initial probability
    - If mapping provided or detect mapping, draw behavior -> next_state edges (dashed)
    """
    if mapping is None:
        mapping = {}

    lines = [
        "digraph Model {",
        "  rankdir=LR;",
        '  labelloc="t";',
        f'  label="{title}";' if title else "",
        "  node [fontsize=11];",
        "  edge [fontsize=10];",
        "  // style nodes",
    ]

    # Create clusters for states and behaviors
    state_nodes = []
    behavior_nodes = set()

    for state, behs in probabilities.items():
        state_nodes.append(state)
        for b in behs.keys():
            behavior_nodes.add(b)

    # State nodes
    for s in state_nodes:
        lines.append(
            f'  "{s}" [shape=oval, style=filled, fillcolor="#f0f8ff", penwidth=1.2];'
        )

    # Behavior nodes with category color
    for b in sorted(behavior_nodes):
        cat = _categorize_behavior(b)
        colors = CATEGORY_STYLE.get(cat, CATEGORY_STYLE["other"])
        lines.append(
            f'  "{b}" [shape=box, style="rounded,filled", fillcolor="{colors["fill"]}", color="{colors["border"]}", penwidth=1.2];'
        )

    lines.append("  // edges from states to behaviors")
    for state, behs in probabilities.items():
        for b, p in behs.items():
            # label probability with 2 decimal
            label = f"{p:.2f}"
            penw = 0.8 + 4.2 * float(p)
            lines.append(
                f'  "{state}" -> "{b}" [label="{label}", color="#444444", penwidth={penw:.2f}];'
            )

    # Optionally draw behavior->next_state (dashed) using mapping
    if mapping:
        lines.append("  // behavior -> next state (mapping)")
        for b, ns in mapping.items():
            if isinstance(ns, (list, set, tuple)):
                for one in ns:
                    lines.append(
                        f'  "{b}" -> "{one}" [style=dashed, color="#aa0000", arrowhead=vee];'
                    )
            else:
                lines.append(
                    f'  "{b}" -> "{ns}" [style=dashed, color="#aa0000", arrowhead=vee];'
                )

    # Legend
    lines += [
        "  subgraph cluster_legend {",
        '    label="Legend";',
        "    fontsize=10;",
        '    labelloc="t";',
        "    style=dashed;",
        '    legend_approach [label="approach", shape=box, style=filled, fillcolor="%s", color="%s"];'
        % (CATEGORY_STYLE["approach"]["fill"], CATEGORY_STYLE["approach"]["border"]),
        '    legend_avoid [label="avoid", shape=box, style=filled, fillcolor="%s", color="%s"];'
        % (CATEGORY_STYLE["avoid"]["fill"], CATEGORY_STYLE["avoid"]["border"]),
        '    legend_inter [label="interaction", shape=box, style=filled, fillcolor="%s", color="%s"];'
        % (
            CATEGORY_STYLE["interaction"]["fill"],
            CATEGORY_STYLE["interaction"]["border"],
        ),
        '    legend_other [label="other", shape=box, style=filled, fillcolor="%s", color="%s"];'
        % (CATEGORY_STYLE["other"]["fill"], CATEGORY_STYLE["other"]["border"]),
        "  }",
    ]

    lines.append("}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--png",
        default="model_schematic.png",
        help="Output PNG path (if dot available)",
    )
    p.add_argument(
        "--svg", default=None, help="Optional SVG output path (if dot available)"
    )
    p.add_argument("--dot", default="model_schematic.dot", help="Output DOT path")
    p.add_argument(
        "--mapping", default=None, help="Optional JSON mapping behavior->next_state"
    )
    p.add_argument(
        "--auto-transitions",
        action="store_true",
        help="Auto-detect behavior->new_state transitions from source",
    )
    args = p.parse_args()

    mapping = {}
    if args.mapping:
        with open(args.mapping, "r") as fh:
            mapping = json.load(fh)

    if BehaviorManager is None:
        print(
            "Warning: Could not import BehaviorManager; generating an example schematic using default states."
        )
        # Fallback example probabilities
        probabilities = {
            "in_chamber": {"exit_chamber": 0.8, "turn_in_chamber": 0.2},
            "in_corridor": {"walk_forward": 0.9, "walk_backward": 0.1},
            "near_ball": {"back_off": 0.8, "approach_ball": 0.2},
            "at_ball": {
                "leg_pushing": 0.3,
                "head_pushing": 0.2,
                "stop_interaction": 0.5,
            },
        }
    else:
        bm = BehaviorManager(naive=True)
        probabilities = bm.behavior_probabilities

    # Auto transitions from source (if requested)
    auto_mapping: Dict[str, Set[str]] = {}
    if args.auto_transitions:
        auto_mapping = parse_transitions_from_source()
        # Merge provided mapping (overrides/extends auto)
        for k, v in mapping.items():
            if isinstance(v, (list, set, tuple)):
                auto_mapping.setdefault(k, set()).update(v)
            else:
                auto_mapping.setdefault(k, set()).add(v)
        mapping = auto_mapping

    dot_text = build_dot(probabilities, mapping=mapping)

    # Save DOT
    with open(args.dot, "w") as fh:
        fh.write(dot_text)

    print(f"DOT saved to: {args.dot}")

    # Attempt to render to PNG using `dot` if available
    dot_exec = shutil.which("dot")
    if dot_exec:
        try:
            subprocess.run([dot_exec, "-Tpng", args.dot, "-o", args.png], check=True)
            print(f"Rendered PNG: {args.png}")
            if args.svg:
                subprocess.run(
                    [dot_exec, "-Tsvg", args.dot, "-o", args.svg], check=True
                )
                print(f"Rendered SVG: {args.svg}")
        except subprocess.CalledProcessError:
            print("Failed to render DOT to PNG using dot; DOT file saved.")
    else:
        print(
            "Graphviz `dot` not found on PATH. Install Graphviz to render PNG, or render the DOT file elsewhere."
        )


if __name__ == "__main__":
    main()
