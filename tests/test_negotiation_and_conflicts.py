"""Tests for multi-agent negotiation, conflict resolution, and baseline comparison."""

from __future__ import annotations

import unittest

from hbc_mas.baselines import run_comfort_greedy_baseline, run_energy_first_baseline
from hbc_mas.models import ActionCategory, ConstraintKind
from hbc_mas.negotiation import run_negotiation
from hbc_mas.scenarios import get_scenario_by_id
from hbc_mas.thermal import validate_schedule


class TestNegotiationAndConflicts(unittest.TestCase):
    def test_shared_zone_conflict_compromises_inside_hard_bounds(self) -> None:
        scenario = get_scenario_by_id("shared_zone_conflict")
        mas_res, _ = run_negotiation(scenario)

        self.assertTrue(mas_res.feasible)
        self.assertEqual(len(mas_res.violations), 0)
        self.assertGreater(len(mas_res.negotiation_trace), 0)
        self.assertIsNotNone(mas_res.temperatures)
        assert mas_res.temperatures is not None

        for slot in scenario.ordered_slots():
            temp = mas_res.temperatures["zone_studio"][slot.slot_id]
            self.assertGreaterEqual(temp, 20.5 - 1e-6)
            self.assertLessEqual(temp, 22.0 + 1e-6)

        self.assertGreater(mas_res.metrics["jain_fairness_index"], 0.85)
        self.assertEqual(
            validate_schedule(scenario, mas_res.temperatures),
            [],
        )

    def test_peak_demand_response_preheats_and_beats_baselines(self) -> None:
        scenario = get_scenario_by_id("peak_demand_response")
        comfort_res = run_comfort_greedy_baseline(scenario)
        energy_res = run_energy_first_baseline(scenario)
        mas_res, _ = run_negotiation(scenario)

        # Comfort-greedy must violate the tight peak building power cap
        self.assertFalse(comfort_res.feasible)
        self.assertTrue(
            any(v.kind == ConstraintKind.BUILDING_POWER_CAP for v in comfort_res.violations)
        )

        # Negotiated MAS achieves 0 violations
        self.assertTrue(mas_res.feasible)
        self.assertEqual(mas_res.metrics["hard_constraint_violations"], 0)
        self.assertGreater(len(mas_res.negotiation_trace), 0)
        self.assertIsNotNone(mas_res.temperatures)
        assert mas_res.temperatures is not None

        # Pre-heating before peak slot_3 (12:00-13:00): slot_2 should be warmer than mean pref 21.5C
        preheat_temps = [
            mas_res.temperatures[z.zone_id]["slot_2"] for z in scenario.zones
        ]
        self.assertTrue(
            any(t > 21.5 for t in preheat_temps),
            f"Expected pre-heating above 21.5C at slot_2, got {preheat_temps}",
        )
        self.assertTrue(
            any(
                rec.action_category == ActionCategory.PRE_CONDITION_BEFORE_PEAK
                for rec in mas_res.recommendations
            )
        )

        # Comfort should exceed energy-first baseline
        self.assertGreater(
            mas_res.metrics["mean_comfort_score"],
            energy_res.metrics["mean_comfort_score"],
        )

    def test_hard_constraint_priority_protects_lab_under_power_cap(self) -> None:
        scenario = get_scenario_by_id("hard_constraint_priority")
        comfort_res = run_comfort_greedy_baseline(scenario)
        energy_res = run_energy_first_baseline(scenario)
        mas_res, _ = run_negotiation(scenario)

        # Comfort-greedy violates power cap; energy-first violates lab equipment bound
        self.assertFalse(comfort_res.feasible)
        self.assertTrue(
            any(v.kind == ConstraintKind.BUILDING_POWER_CAP for v in comfort_res.violations)
        )
        self.assertFalse(energy_res.feasible)
        self.assertTrue(
            any(v.kind == ConstraintKind.EQUIPMENT_THERMAL for v in energy_res.violations)
        )

        # MAS satisfies both lab bounds and feeder cap simultaneously
        self.assertTrue(mas_res.feasible)
        self.assertEqual(len(mas_res.violations), 0)
        assert mas_res.temperatures is not None
        for slot_id in ("slot_1", "slot_2", "slot_3", "slot_4"):
            lab_temp = mas_res.temperatures["zone_precision_lab"][slot_id]
            self.assertGreaterEqual(lab_temp, 21.5 - 1e-6)
            self.assertLessEqual(lab_temp, 22.5 + 1e-6)


if __name__ == "__main__":
    unittest.main()
