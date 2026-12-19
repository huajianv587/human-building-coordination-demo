"""Explicit inspectable coordination graph for facts, constraints, conflicts, and provenance."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

from .models import Scenario

PROVENANCE_RELATIONS = frozenset(
    {
        "DERIVED_FROM",
        "CONSTRAINED_BY",
        "SUPPORTS",
        "CONFLICTS_WITH",
        "APPLIES_TO_ZONE",
        "APPLIES_TO_SLOT",
        "PROPOSED_IN",
    }
)


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    node_type: str
    label: str
    attributes: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "node_type": self.node_type,
            "label": self.label,
            "attributes": self.attributes,
        }


@dataclass(frozen=True)
class GraphEdge:
    edge_id: str
    source_id: str
    relation: str
    target_id: str
    attributes: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "relation": self.relation,
            "target_id": self.target_id,
            "attributes": self.attributes,
        }


def _dot_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


class CoordinationGraph:
    """Directed typed property graph with deterministic IDs and provenance tracing."""

    def __init__(self) -> None:
        self.nodes: dict[str, GraphNode] = {}
        self.edges: dict[str, GraphEdge] = {}
        self._outgoing: dict[str, list[GraphEdge]] = {}
        self._edge_keys: dict[tuple[str, str, str], str] = {}

    def add_node(
        self,
        node_id: str,
        node_type: str,
        label: str,
        attributes: dict[str, Any] | None = None,
    ) -> GraphNode:
        node = GraphNode(
            node_id=node_id,
            node_type=node_type,
            label=label,
            attributes=dict(attributes or {}),
        )
        self.nodes[node_id] = node
        self._outgoing.setdefault(node_id, [])
        return node

    def add_edge(
        self,
        source_id: str,
        relation: str,
        target_id: str,
        attributes: dict[str, Any] | None = None,
        edge_id: str | None = None,
    ) -> GraphEdge:
        if source_id not in self.nodes:
            raise ValueError(f"Edge source node does not exist: {source_id}")
        if target_id not in self.nodes:
            raise ValueError(f"Edge target node does not exist: {target_id}")

        key = (source_id, relation, target_id)
        if edge_id is None and key in self._edge_keys:
            return self.edges[self._edge_keys[key]]

        resolved_id = (
            edge_id
            if edge_id is not None
            else f"edge:{source_id}--{relation}--{target_id}"
        )
        edge = GraphEdge(
            edge_id=resolved_id,
            source_id=source_id,
            relation=relation,
            target_id=target_id,
            attributes=dict(attributes or {}),
        )
        if resolved_id in self.edges:
            return self.edges[resolved_id]
        self.edges[resolved_id] = edge
        self._edge_keys[key] = resolved_id
        self._outgoing.setdefault(source_id, []).append(edge)
        return edge

    @classmethod
    def build_from_scenario(cls, scenario: Scenario) -> "CoordinationGraph":
        graph = cls()
        b_id = f"building:{scenario.building_id}"
        graph.add_node(
            b_id,
            "Building",
            scenario.building_id,
            {
                "scenario_id": scenario.scenario_id,
                "title": scenario.title,
                "expected_feasible": scenario.expected_feasible,
            },
        )

        # Zones
        for zone in sorted(scenario.zones, key=lambda z: z.zone_id):
            z_node = f"zone:{zone.zone_id}"
            graph.add_node(z_node, "Zone", zone.name, zone.to_dict())
            graph.add_edge(b_id, "HAS_ZONE", z_node)

        # TimeSlots, TariffSignals, GridCaps
        ordered_slots = scenario.ordered_slots()
        prev_slot_node: str | None = None
        for slot in ordered_slots:
            s_node = f"slot:{slot.slot_id}"
            graph.add_node(s_node, "TimeSlot", slot.label, slot.to_dict())
            graph.add_edge(b_id, "HAS_SLOT", s_node)
            if prev_slot_node is not None:
                graph.add_edge(prev_slot_node, "FOLLOWS_SLOT", s_node)
            prev_slot_node = s_node

            tariff_node = f"tariff:{slot.slot_id}"
            graph.add_node(
                tariff_node,
                "TariffSignal",
                f"{slot.label} tariff {slot.tariff_per_kwh:.2f}/kWh",
                {
                    "slot_id": slot.slot_id,
                    "tariff_per_kwh": round(slot.tariff_per_kwh, 4),
                    "is_peak": slot.is_peak,
                },
            )
            graph.add_edge(s_node, "HAS_TARIFF", tariff_node)

            cap_node = f"grid_cap:{slot.slot_id}"
            graph.add_node(
                cap_node,
                "GridCap",
                f"{slot.label} cap {slot.building_power_cap_kw:.2f} kW",
                {
                    "slot_id": slot.slot_id,
                    "building_power_cap_kw": round(slot.building_power_cap_kw, 4),
                    "is_peak": slot.is_peak,
                },
            )
            graph.add_edge(s_node, "HAS_GRID_CAP", cap_node)

        # Occupants & Preferences
        for occ in sorted(scenario.occupants, key=lambda o: o.occupant_id):
            o_node = f"occupant:{occ.occupant_id}"
            graph.add_node(o_node, "Occupant", occ.name, occ.to_dict())

            p_node = f"pref:{occ.occupant_id}"
            graph.add_node(
                p_node,
                "Preference",
                f"{occ.name} prefers {occ.preferred_temp_c:.1f}C (+/-{occ.tolerance_c:.1f}C)",
                {
                    "occupant_id": occ.occupant_id,
                    "preferred_temp_c": round(occ.preferred_temp_c, 4),
                    "tolerance_c": round(occ.tolerance_c, 4),
                    "comfort_weight": round(occ.comfort_weight, 4),
                    "flexibility": round(occ.flexibility, 4),
                },
            )
            graph.add_edge(o_node, "HAS_PREFERENCE", p_node)

        # OccupancyFacts
        for entry in sorted(
            scenario.occupancy, key=lambda e: (e.slot_id, e.zone_id, e.occupant_id)
        ):
            fact_node = f"occupancy:{entry.occupant_id}:{entry.zone_id}:{entry.slot_id}"
            graph.add_node(
                fact_node,
                "OccupancyFact",
                f"{entry.occupant_id} in {entry.zone_id} @ {entry.slot_id}",
                entry.to_dict(),
            )
            graph.add_edge(f"occupant:{entry.occupant_id}", "HAS_OCCUPANCY", fact_node)
            graph.add_edge(fact_node, "OCCUPIES_ZONE", f"zone:{entry.zone_id}")
            graph.add_edge(fact_node, "OCCUPIES_SLOT", f"slot:{entry.slot_id}")

        # HardConstraints
        for hc in sorted(scenario.hard_constraints, key=lambda c: c.constraint_id):
            c_node = f"constraint:{hc.constraint_id}"
            graph.add_node(c_node, "HardConstraint", hc.reason, hc.to_dict())
            owner_occ_node = f"occupant:{hc.owner_id}"
            owner_node = owner_occ_node if owner_occ_node in graph.nodes else b_id
            graph.add_edge(owner_node, "IMPOSES_CONSTRAINT", c_node)
            graph.add_edge(c_node, "APPLIES_TO_ZONE", f"zone:{hc.zone_id}")
            for slot_id in sorted(hc.slot_ids):
                graph.add_edge(c_node, "APPLIES_TO_SLOT", f"slot:{slot_id}")

        return graph

    def provenance_trace(self, node_id: str, max_depth: int = 4) -> dict[str, Any]:
        """Walk outgoing provenance relations from node_id up to max_depth."""
        if node_id not in self.nodes:
            raise KeyError(f"Node not found in graph: {node_id}")

        visited_nodes: set[str] = {node_id}
        collected_edges: set[str] = set()
        queue: deque[tuple[str, int]] = deque([(node_id, 0)])

        while queue:
            current_id, depth = queue.popleft()
            if depth >= max_depth:
                continue
            outgoing = sorted(
                self._outgoing.get(current_id, []), key=lambda e: e.edge_id
            )
            for edge in outgoing:
                if edge.relation not in PROVENANCE_RELATIONS:
                    continue
                collected_edges.add(edge.edge_id)
                if edge.target_id not in visited_nodes:
                    visited_nodes.add(edge.target_id)
                    queue.append((edge.target_id, depth + 1))

        supporting_node_ids = sorted(n for n in visited_nodes if n != node_id)
        edge_ids = sorted(collected_edges)
        return {
            "root_node_id": node_id,
            "node_ids": supporting_node_ids,
            "edge_ids": edge_ids,
            "nodes": [self.nodes[nid].to_dict() for nid in supporting_node_ids],
            "edges": [self.edges[eid].to_dict() for eid in edge_ids],
        }

    def format_provenance_text(self, node_id: str, max_depth: int = 3) -> str:
        """Human-readable provenance chain for CLI inspection."""
        if node_id not in self.nodes:
            return f"[missing node: {node_id}]"
        root = self.nodes[node_id]
        lines = [f"{root.node_type} {root.node_id}: {root.label}"]
        trace = self.provenance_trace(node_id, max_depth=max_depth)
        for edge in trace["edges"]:
            target = self.nodes[edge["target_id"]]
            lines.append(
                f"  - {edge['source_id']} --[{edge['relation']}]--> "
                f"{target.node_id} ({target.node_type}: {target.label})"
            )
        return "\n".join(lines)

    def summary(self) -> dict[str, Any]:
        node_counts = Counter(n.node_type for n in self.nodes.values())
        edge_counts = Counter(e.relation for e in self.edges.values())
        return {
            "total_nodes": len(self.nodes),
            "total_edges": len(self.edges),
            "nodes_by_type": {k: node_counts[k] for k in sorted(node_counts)},
            "edges_by_relation": {k: edge_counts[k] for k in sorted(edge_counts)},
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "nodes": [self.nodes[nid].to_dict() for nid in sorted(self.nodes)],
            "edges": [self.edges[eid].to_dict() for eid in sorted(self.edges)],
        }

    def to_dot(self, graph_name: str = "coordination_graph") -> str:
        """Export as deterministic Graphviz DOT text."""
        lines = [f'digraph "{_dot_escape(graph_name)}" {{', "  rankdir=LR;"]
        for nid in sorted(self.nodes):
            node = self.nodes[nid]
            label = f"{node.node_type}\\n{node.node_id}\\n{node.label}"
            lines.append(f'  "{_dot_escape(nid)}" [label="{_dot_escape(label)}"];')
        for eid in sorted(self.edges):
            edge = self.edges[eid]
            lines.append(
                f'  "{_dot_escape(edge.source_id)}" -> "{_dot_escape(edge.target_id)}" '
                f'[label="{_dot_escape(edge.relation)}"];'
            )
        lines.append("}")
        return "\n".join(lines)
