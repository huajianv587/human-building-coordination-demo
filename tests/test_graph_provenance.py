"""Tests for coordination graph integrity, schema, provenance, and DOT export."""

from __future__ import annotations

import unittest

from hbc_mas.negotiation import run_negotiation
from hbc_mas.scenarios import get_scenarios


class TestGraphProvenance(unittest.TestCase):
    def test_all_scenario_graphs_have_no_dangling_edges_and_expected_types(self) -> None:
        required_types = {
            "Building",
            "Zone",
            "TimeSlot",
            "Occupant",
            "OccupancyFact",
            "Preference",
            "HardConstraint",
            "TariffSignal",
            "GridCap",
            "Recommendation",
        }
        for scenario in get_scenarios():
            with self.subTest(scenario=scenario.scenario_id):
                result, graph = run_negotiation(scenario)
                self.assertGreater(len(graph.nodes), 0)
                self.assertGreater(len(graph.edges), 0)

                present_types = {node.node_type for node in graph.nodes.values()}
                self.assertTrue(
                    required_types.issubset(present_types),
                    f"Missing node types: {required_types - present_types}",
                )

                for edge in graph.edges.values():
                    self.assertIn(edge.source_id, graph.nodes)
                    self.assertIn(edge.target_id, graph.nodes)

                if result.feasible:
                    self.assertIn("NegotiationRound", present_types)
                else:
                    self.assertIn("Conflict", present_types)

    def test_every_recommendation_has_reasons_and_valid_provenance(self) -> None:
        for scenario in get_scenarios():
            with self.subTest(scenario=scenario.scenario_id):
                result, graph = run_negotiation(scenario)
                self.assertEqual(
                    len(result.recommendations),
                    len(scenario.zones) * len(scenario.time_slots),
                )
                for rec in result.recommendations:
                    self.assertTrue(rec.reasons, f"Empty reasons on {rec.recommendation_id}")
                    self.assertTrue(
                        rec.provenance_node_ids,
                        f"Empty provenance nodes on {rec.recommendation_id}",
                    )
                    self.assertTrue(
                        rec.provenance_edge_ids,
                        f"Empty provenance edges on {rec.recommendation_id}",
                    )
                    for nid in rec.provenance_node_ids:
                        self.assertIn(nid, graph.nodes)
                    for eid in rec.provenance_edge_ids:
                        self.assertIn(eid, graph.edges)

                    trace = graph.provenance_trace(rec.recommendation_id, max_depth=3)
                    node_types = {n["node_type"] for n in trace["nodes"]}
                    self.assertIn("Zone", node_types)
                    self.assertIn("TimeSlot", node_types)
                    if result.feasible:
                        self.assertIn("GridCap", node_types)
                        self.assertIn("TariffSignal", node_types)
                    else:
                        self.assertIn("Conflict", node_types)

    def test_dot_export_and_human_readable_provenance(self) -> None:
        scenario = get_scenarios()[0]
        result, graph = run_negotiation(scenario)
        dot = graph.to_dot(graph_name=scenario.scenario_id)
        self.assertTrue(dot.startswith(f'digraph "{scenario.scenario_id}"'))
        self.assertTrue(dot.endswith("}"))
        self.assertIn("->", dot)

        first_rec = result.recommendations[0]
        text = graph.format_provenance_text(first_rec.recommendation_id)
        self.assertIn(first_rec.recommendation_id, text)
        self.assertIn("--[", text)


if __name__ == "__main__":
    unittest.main()
