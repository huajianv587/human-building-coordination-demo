"""Tests for static, power-cap, and temporal ramp-rate infeasibility detection."""

from __future__ import annotations

import unittest

from hbc_mas.models import (
    ActionCategory,
    ConstraintKind,
    HardConstraint,
    OccupancyEntry,
    Occupant,
    Scenario,
    TimeSlot,
    Zone,
)
from hbc_mas.negotiation import run_negotiation
from hbc_mas.scenarios import get_scenario_by_id


class TestInfeasibility(unittest.TestCase):
    def test_infeasible_occupant_clash_escalates_with_conflict_nodes(self) -> None:
        scenario = get_scenario_by_id("infeasible_occupant_clash")
        result, graph = run_negotiation(scenario)

        self.assertFalse(result.feasible)
        self.assertIsNone(result.temperatures)
        self.assertGreater(len(result.conflicts), 0)
        self.assertTrue(
            all(
                rec.action_category == ActionCategory.INFEASIBLE_ESCALATION
                for rec in result.recommendations
            )
        )
        for conflict in result.conflicts:
            self.assertIn(conflict.conflict_id, graph.nodes)
            self.assertTrue(conflict.relaxation_suggestions)
            self.assertTrue(conflict.involved_node_ids)

    def test_infeasible_power_cap_escalates_with_shortfall_and_suggestions(self) -> None:
        scenario = get_scenario_by_id("infeasible_power_cap")
        result, graph = run_negotiation(scenario)

        self.assertFalse(result.feasible)
        self.assertIsNone(result.temperatures)
        self.assertGreater(len(result.conflicts), 0)
        self.assertTrue(
            any(c.kind == ConstraintKind.BUILDING_POWER_CAP for c in result.conflicts)
        )
        for conflict in result.conflicts:
            self.assertIn(conflict.conflict_id, graph.nodes)
            self.assertIn("kW", conflict.summary)
            self.assertTrue(conflict.relaxation_suggestions)

    def test_temporal_ramp_rate_infeasibility_detected(self) -> None:
        custom = Scenario(
            scenario_id="custom_ramp_infeasible",
            title="Custom Ramp Infeasible",
            description="Zone starts at 16.0C, max ramp 1.0C/slot, must hit 22.0C by slot_1.",
            expected_feasible=False,
            building_id="bldg_ramp",
            time_slots=(
                TimeSlot("slot_0", 0, "09:00-10:00", 10.0, 0.15, 10.0, False),
                TimeSlot("slot_1", 1, "10:00-11:00", 10.0, 0.15, 10.0, False),
            ),
            zones=(
                Zone(
                    zone_id="zone_slow",
                    name="Slow Thermal Zone",
                    initial_temp_c=16.0,
                    envelope_loss_coeff=0.10,
                    thermal_capacity_kw_per_c=1.0,
                    max_hvac_power_kw=10.0,
                    max_ramp_c_per_slot=1.0,
                    safety_min_c=14.0,
                    safety_max_c=28.0,
                    unoccupied_setback_c=16.0,
                ),
            ),
            occupants=(
                Occupant("occ_a", "A", "staff", 22.0, 0.5, 1.0, 0.5),
            ),
            occupancy=(
                OccupancyEntry("occ_a", "zone_slow", "slot_1", "work"),
            ),
            hard_constraints=(
                HardConstraint(
                    constraint_id="hc_fast_jump",
                    owner_id="occ_a",
                    zone_id="zone_slow",
                    slot_ids=("slot_1",),
                    min_temp_c=22.0,
                    max_temp_c=None,
                    kind=ConstraintKind.OCCUPANT_THERMAL,
                    reason="Requires >= 22.0C by slot_1 (unreachable from 16.0C at 1.0C/slot).",
                ),
            ),
        )
        result, graph = run_negotiation(custom)
        self.assertFalse(result.feasible)
        self.assertIsNone(result.temperatures)
        self.assertTrue(
            any(c.kind == ConstraintKind.RAMP_RATE for c in result.conflicts),
            f"Expected RAMP_RATE conflict, got {result.conflicts}",
        )
        for conflict in result.conflicts:
            self.assertIn(conflict.conflict_id, graph.nodes)


if __name__ == "__main__":
    unittest.main()
