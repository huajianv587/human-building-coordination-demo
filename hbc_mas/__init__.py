"""TU Delft PhD research prototype: Multi-Agent Systems for Human-Building Coordination.

Synthetic, deterministic, Python standard-library-only prototype demonstrating:
- Multi-agent negotiation between occupant agents and a building coordinator agent
- Explicit inspectable coordination graph with facts, constraints, conflicts, and provenance
- Simple baseline comparisons and reproducible evaluation across synthetic scenarios

NOTE: Not a validated building physics simulator (e.g., EnergyPlus/Modelica) and not a
learned or empirically validated occupant comfort model.
"""

from .evaluation import format_comparison_table, run_evaluation
from .graph import CoordinationGraph, GraphEdge, GraphNode
from .models import (
    ASSUMPTIONS_AND_LIMITATIONS,
    ActionCategory,
    ConstraintKind,
    MessageKind,
    PolicyName,
)
from .negotiation import run_negotiation
from .scenarios import get_scenario_by_id, get_scenarios

__version__ = "0.1.0"

__all__ = [
    "ASSUMPTIONS_AND_LIMITATIONS",
    "ActionCategory",
    "ConstraintKind",
    "CoordinationGraph",
    "GraphEdge",
    "GraphNode",
    "MessageKind",
    "PolicyName",
    "__version__",
    "format_comparison_table",
    "get_scenario_by_id",
    "get_scenarios",
    "run_evaluation",
    "run_negotiation",
]
