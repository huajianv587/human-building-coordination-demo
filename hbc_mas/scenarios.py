"""Deterministic synthetic scenarios for multi-agent human-building coordination."""

from __future__ import annotations

from .models import (
    ConstraintKind,
    HardConstraint,
    OccupancyEntry,
    Occupant,
    Scenario,
    TimeSlot,
    Zone,
)


def _scenario_shared_zone_conflict() -> Scenario:
    slots = (
        TimeSlot("slot_0", 0, "09:00-10:00", 8.0, 0.16, 10.0, False),
        TimeSlot("slot_1", 1, "10:00-11:00", 9.0, 0.18, 10.0, False),
        TimeSlot("slot_2", 2, "11:00-12:00", 10.0, 0.22, 10.0, False),
        TimeSlot("slot_3", 3, "12:00-13:00", 10.5, 0.28, 8.0, True),
        TimeSlot("slot_4", 4, "13:00-14:00", 10.0, 0.20, 10.0, False),
        TimeSlot("slot_5", 5, "14:00-15:00", 9.0, 0.16, 10.0, False),
    )
    zones = (
        Zone(
            zone_id="zone_studio",
            name="Shared Design Studio",
            initial_temp_c=20.5,
            envelope_loss_coeff=0.20,
            thermal_capacity_kw_per_c=1.0,
            max_hvac_power_kw=8.0,
            max_ramp_c_per_slot=2.5,
            safety_min_c=16.0,
            safety_max_c=28.0,
            unoccupied_setback_c=18.0,
        ),
    )
    occupants = (
        Occupant(
            occupant_id="occ_alex",
            name="Alex",
            role="designer",
            preferred_temp_c=19.5,
            tolerance_c=1.0,
            comfort_weight=1.0,
            flexibility=0.60,
        ),
        Occupant(
            occupant_id="occ_priya",
            name="Priya",
            role="researcher",
            preferred_temp_c=23.0,
            tolerance_c=1.0,
            comfort_weight=1.5,
            flexibility=0.35,
        ),
    )
    all_slot_ids = tuple(s.slot_id for s in slots)
    occupancy = tuple(
        OccupancyEntry(occ.occupant_id, "zone_studio", slot_id, "design_work")
        for slot_id in all_slot_ids
        for occ in occupants
    )
    constraints = (
        HardConstraint(
            constraint_id="hc_alex_max",
            owner_id="occ_alex",
            zone_id="zone_studio",
            slot_ids=all_slot_ids,
            min_temp_c=None,
            max_temp_c=22.0,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="Alex thermal upper bound <= 22.0C in shared studio.",
        ),
        HardConstraint(
            constraint_id="hc_priya_min",
            owner_id="occ_priya",
            zone_id="zone_studio",
            slot_ids=all_slot_ids,
            min_temp_c=20.5,
            max_temp_c=None,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="Priya thermal lower bound >= 20.5C in shared studio.",
        ),
    )
    return Scenario(
        scenario_id="shared_zone_conflict",
        title="Shared Zone Preference Conflict",
        description=(
            "Two occupants share a design studio with conflicting preferred temperatures "
            "(19.5C vs 23.0C) and overlapping hard bounds ([20.5, 22.0]C)."
        ),
        expected_feasible=True,
        building_id="tudelft_demo_bldg_a",
        time_slots=slots,
        zones=zones,
        occupants=occupants,
        occupancy=occupancy,
        hard_constraints=constraints,
        notes="Demonstrates weighted compromise and fairness-aware negotiation.",
    )


def _scenario_peak_demand_response() -> Scenario:
    slots = (
        TimeSlot("slot_0", 0, "09:00-10:00", 5.0, 0.15, 12.0, False),
        TimeSlot("slot_1", 1, "10:00-11:00", 5.0, 0.15, 12.0, False),
        TimeSlot("slot_2", 2, "11:00-12:00", 4.0, 0.15, 12.0, False),
        TimeSlot("slot_3", 3, "12:00-13:00", 4.0, 0.45, 5.5, True),
        TimeSlot("slot_4", 4, "13:00-14:00", 5.0, 0.45, 5.5, True),
        TimeSlot("slot_5", 5, "14:00-15:00", 6.0, 0.15, 10.0, False),
    )
    zones = (
        Zone(
            zone_id="zone_office_north",
            name="North Office",
            initial_temp_c=20.0,
            envelope_loss_coeff=0.25,
            thermal_capacity_kw_per_c=1.0,
            max_hvac_power_kw=9.0,
            max_ramp_c_per_slot=2.5,
            safety_min_c=16.0,
            safety_max_c=28.0,
            unoccupied_setback_c=18.0,
        ),
        Zone(
            zone_id="zone_seminar_south",
            name="South Seminar Room",
            initial_temp_c=20.0,
            envelope_loss_coeff=0.25,
            thermal_capacity_kw_per_c=1.0,
            max_hvac_power_kw=9.0,
            max_ramp_c_per_slot=2.5,
            safety_min_c=16.0,
            safety_max_c=28.0,
            unoccupied_setback_c=18.0,
        ),
    )
    occupants = (
        Occupant(
            occupant_id="occ_ben",
            name="Ben",
            role="engineer",
            preferred_temp_c=21.5,
            tolerance_c=1.0,
            comfort_weight=1.0,
            flexibility=0.65,
        ),
        Occupant(
            occupant_id="occ_sara",
            name="Sara",
            role="lecturer",
            preferred_temp_c=21.5,
            tolerance_c=1.0,
            comfort_weight=1.1,
            flexibility=0.55,
        ),
    )
    all_slot_ids = tuple(s.slot_id for s in slots)
    occupancy = tuple(
        [
            OccupancyEntry("occ_ben", "zone_office_north", s_id, "desk_work")
            for s_id in all_slot_ids
        ]
        + [
            OccupancyEntry("occ_sara", "zone_seminar_south", s_id, "seminar")
            for s_id in all_slot_ids
        ]
    )
    constraints = (
        HardConstraint(
            constraint_id="hc_north_floor",
            owner_id="occ_ben",
            zone_id="zone_office_north",
            slot_ids=all_slot_ids,
            min_temp_c=19.0,
            max_temp_c=25.0,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="North Office comfort floor >= 19.0C and ceiling <= 25.0C.",
        ),
        HardConstraint(
            constraint_id="hc_south_floor",
            owner_id="occ_sara",
            zone_id="zone_seminar_south",
            slot_ids=all_slot_ids,
            min_temp_c=19.0,
            max_temp_c=25.0,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="South Seminar Room comfort floor >= 19.0C and ceiling <= 25.0C.",
        ),
    )
    return Scenario(
        scenario_id="peak_demand_response",
        title="Peak Demand Response with Pre-Conditioning",
        description=(
            "Cold-weather two-zone building facing a peak tariff (0.45/kWh) and tight "
            "5.5 kW power cap during 12:00-14:00. Pre-heating at 11:00 reduces peak load."
        ),
        expected_feasible=True,
        building_id="tudelft_demo_bldg_b",
        time_slots=slots,
        zones=zones,
        occupants=occupants,
        occupancy=occupancy,
        hard_constraints=constraints,
        notes=(
            "Comfort-greedy baseline violates the 5.5 kW cap; energy-first sacrifices "
            "comfort; negotiated MAS pre-conditions before peak to achieve 0 violations."
        ),
    )


def _scenario_hard_constraint_priority() -> Scenario:
    slots = (
        TimeSlot("slot_0", 0, "09:00-10:00", 5.0, 0.16, 10.0, False),
        TimeSlot("slot_1", 1, "10:00-11:00", 5.0, 0.18, 10.0, False),
        TimeSlot("slot_2", 2, "11:00-12:00", 5.0, 0.35, 6.0, True),
        TimeSlot("slot_3", 3, "12:00-13:00", 5.0, 0.35, 5.8, True),
        TimeSlot("slot_4", 4, "13:00-14:00", 6.0, 0.20, 10.0, False),
        TimeSlot("slot_5", 5, "14:00-15:00", 6.0, 0.16, 10.0, False),
    )
    zones = (
        Zone(
            zone_id="zone_precision_lab",
            name="Precision Optics Lab",
            initial_temp_c=22.0,
            envelope_loss_coeff=0.25,
            thermal_capacity_kw_per_c=1.0,
            max_hvac_power_kw=8.0,
            max_ramp_c_per_slot=2.5,
            safety_min_c=16.0,
            safety_max_c=28.0,
            unoccupied_setback_c=22.0,
        ),
        Zone(
            zone_id="zone_open_office",
            name="Open Office",
            initial_temp_c=21.0,
            envelope_loss_coeff=0.25,
            thermal_capacity_kw_per_c=1.0,
            max_hvac_power_kw=8.0,
            max_ramp_c_per_slot=3.0,
            safety_min_c=16.0,
            safety_max_c=28.0,
            unoccupied_setback_c=18.0,
        ),
    )
    occupants = (
        Occupant(
            occupant_id="occ_lab_mgr",
            name="Mina",
            role="lab_manager",
            preferred_temp_c=22.0,
            tolerance_c=0.5,
            comfort_weight=2.0,
            flexibility=0.20,
        ),
        Occupant(
            occupant_id="occ_office_flex",
            name="Tom",
            role="phd_candidate",
            preferred_temp_c=21.5,
            tolerance_c=1.5,
            comfort_weight=0.8,
            flexibility=0.75,
        ),
    )
    all_slot_ids = tuple(s.slot_id for s in slots)
    lab_critical_slots = ("slot_1", "slot_2", "slot_3", "slot_4")
    occupancy = tuple(
        [
            OccupancyEntry("occ_lab_mgr", "zone_precision_lab", s_id, "experiment")
            for s_id in lab_critical_slots
        ]
        + [
            OccupancyEntry("occ_office_flex", "zone_open_office", s_id, "desk_work")
            for s_id in all_slot_ids
        ]
    )
    constraints = (
        HardConstraint(
            constraint_id="hc_lab_equipment",
            owner_id="tudelft_demo_bldg_c",
            zone_id="zone_precision_lab",
            slot_ids=lab_critical_slots,
            min_temp_c=21.5,
            max_temp_c=22.5,
            kind=ConstraintKind.EQUIPMENT_THERMAL,
            reason="Precision optics equipment requires [21.5, 22.5]C stability.",
        ),
        HardConstraint(
            constraint_id="hc_office_floor",
            owner_id="occ_office_flex",
            zone_id="zone_open_office",
            slot_ids=all_slot_ids,
            min_temp_c=17.5,
            max_temp_c=None,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="Open office minimum acceptable floor >= 17.5C.",
        ),
    )
    return Scenario(
        scenario_id="hard_constraint_priority",
        title="Equipment Hard Constraint Priority Under Cap",
        description=(
            "A precision lab with strict [21.5, 22.5]C equipment bounds shares a "
            "power-capped feeder with a flexible open office during 11:00-13:00."
        ),
        expected_feasible=True,
        building_id="tudelft_demo_bldg_c",
        time_slots=slots,
        zones=zones,
        occupants=occupants,
        occupancy=occupancy,
        hard_constraints=constraints,
        notes=(
            "Comfort-greedy violates the power cap; energy-first violates the lab "
            "equipment constraint; negotiated MAS shifts load onto the flexible office."
        ),
    )


def _scenario_infeasible_occupant_clash() -> Scenario:
    slots = (
        TimeSlot("slot_0", 0, "09:00-10:00", 8.0, 0.16, 10.0, False),
        TimeSlot("slot_1", 1, "10:00-11:00", 8.0, 0.20, 10.0, False),
        TimeSlot("slot_2", 2, "11:00-12:00", 8.0, 0.20, 10.0, False),
        TimeSlot("slot_3", 3, "12:00-13:00", 9.0, 0.18, 10.0, False),
    )
    zones = (
        Zone(
            zone_id="zone_meeting_room",
            name="Shared Archive Meeting Room",
            initial_temp_c=21.5,
            envelope_loss_coeff=0.20,
            thermal_capacity_kw_per_c=1.0,
            max_hvac_power_kw=8.0,
            max_ramp_c_per_slot=2.5,
            safety_min_c=16.0,
            safety_max_c=28.0,
            unoccupied_setback_c=18.0,
        ),
    )
    occupants = (
        Occupant(
            occupant_id="occ_medical",
            name="Elena",
            role="visitor",
            preferred_temp_c=24.0,
            tolerance_c=0.5,
            comfort_weight=1.5,
            flexibility=0.20,
        ),
        Occupant(
            occupant_id="occ_archivist",
            name="Daan",
            role="archivist",
            preferred_temp_c=19.5,
            tolerance_c=0.5,
            comfort_weight=1.5,
            flexibility=0.20,
        ),
    )
    clash_slots = ("slot_1", "slot_2")
    occupancy = tuple(
        OccupancyEntry(occ.occupant_id, "zone_meeting_room", s_id, "meeting")
        for s_id in clash_slots
        for occ in occupants
    )
    constraints = (
        HardConstraint(
            constraint_id="hc_medical_min",
            owner_id="occ_medical",
            zone_id="zone_meeting_room",
            slot_ids=clash_slots,
            min_temp_c=23.0,
            max_temp_c=None,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="Medical comfort accommodation requires >= 23.0C.",
        ),
        HardConstraint(
            constraint_id="hc_archive_max",
            owner_id="occ_archivist",
            zone_id="zone_meeting_room",
            slot_ids=clash_slots,
            min_temp_c=None,
            max_temp_c=20.5,
            kind=ConstraintKind.EQUIPMENT_THERMAL,
            reason="Archive material preservation policy requires <= 20.5C.",
        ),
    )
    return Scenario(
        scenario_id="infeasible_occupant_clash",
        title="Infeasible Hard-Bound Clash",
        description=(
            "Direct contradiction in a shared meeting room during 10:00-12:00: "
            "medical lower bound (>= 23.0C) vs archive upper bound (<= 20.5C)."
        ),
        expected_feasible=False,
        building_id="tudelft_demo_bldg_d",
        time_slots=slots,
        zones=zones,
        occupants=occupants,
        occupancy=occupancy,
        hard_constraints=constraints,
        notes="Expected to escalate cleanly as infeasible with Conflict graph nodes.",
    )


def _scenario_infeasible_power_cap() -> Scenario:
    slots = (
        TimeSlot("slot_0", 0, "09:00-10:00", 2.0, 0.18, 12.0, False),
        TimeSlot("slot_1", 1, "10:00-11:00", 2.0, 0.18, 12.0, False),
        TimeSlot("slot_2", 2, "11:00-12:00", 2.0, 0.50, 3.0, True),
        TimeSlot("slot_3", 3, "12:00-13:00", 2.0, 0.25, 12.0, False),
    )
    zones = (
        Zone(
            zone_id="zone_clinic",
            name="Campus Clinic",
            initial_temp_c=20.0,
            envelope_loss_coeff=0.30,
            thermal_capacity_kw_per_c=1.4,
            max_hvac_power_kw=12.0,
            max_ramp_c_per_slot=2.0,
            safety_min_c=16.0,
            safety_max_c=25.0,
            unoccupied_setback_c=19.0,
        ),
        Zone(
            zone_id="zone_lab",
            name="Bio-Imaging Lab",
            initial_temp_c=20.0,
            envelope_loss_coeff=0.30,
            thermal_capacity_kw_per_c=1.4,
            max_hvac_power_kw=12.0,
            max_ramp_c_per_slot=2.0,
            safety_min_c=16.0,
            safety_max_c=25.0,
            unoccupied_setback_c=19.0,
        ),
    )
    occupants = (
        Occupant(
            occupant_id="occ_nurse",
            name="Lotte",
            role="clinician",
            preferred_temp_c=22.0,
            tolerance_c=1.0,
            comfort_weight=1.8,
            flexibility=0.25,
        ),
        Occupant(
            occupant_id="occ_bio",
            name="Omar",
            role="researcher",
            preferred_temp_c=22.0,
            tolerance_c=1.0,
            comfort_weight=1.8,
            flexibility=0.25,
        ),
    )
    all_slot_ids = tuple(s.slot_id for s in slots)
    occupancy = tuple(
        [
            OccupancyEntry("occ_nurse", "zone_clinic", s_id, "care")
            for s_id in all_slot_ids
        ]
        + [
            OccupancyEntry("occ_bio", "zone_lab", s_id, "lab_work")
            for s_id in all_slot_ids
        ]
    )
    constraints = (
        HardConstraint(
            constraint_id="hc_clinic_min",
            owner_id="occ_nurse",
            zone_id="zone_clinic",
            slot_ids=all_slot_ids,
            min_temp_c=21.0,
            max_temp_c=None,
            kind=ConstraintKind.OCCUPANT_THERMAL,
            reason="Clinic heating floor >= 21.0C.",
        ),
        HardConstraint(
            constraint_id="hc_lab_min",
            owner_id="occ_bio",
            zone_id="zone_lab",
            slot_ids=all_slot_ids,
            min_temp_c=21.0,
            max_temp_c=None,
            kind=ConstraintKind.EQUIPMENT_THERMAL,
            reason="Bio-Imaging Lab heating floor >= 21.0C.",
        ),
    )
    return Scenario(
        scenario_id="infeasible_power_cap",
        title="Infeasible Emergency Power Cap",
        description=(
            "Two cold-weather zones with >= 21.0C hard heating floors face a 3.0 kW "
            "emergency grid cap at 11:00-12:00 that is infeasible even with maximum "
            "prior pre-heating."
        ),
        expected_feasible=False,
        building_id="tudelft_demo_bldg_e",
        time_slots=slots,
        zones=zones,
        occupants=occupants,
        occupancy=occupancy,
        hard_constraints=constraints,
        notes="Demonstrates provable building power-cap infeasibility detection.",
    )


def get_scenarios() -> list[Scenario]:
    """Return all deterministic synthetic scenarios in canonical order."""
    return [
        _scenario_shared_zone_conflict(),
        _scenario_peak_demand_response(),
        _scenario_hard_constraint_priority(),
        _scenario_infeasible_occupant_clash(),
        _scenario_infeasible_power_cap(),
    ]


def get_scenario_by_id(scenario_id: str) -> Scenario:
    """Lookup a deterministic scenario by ID."""
    for scenario in get_scenarios():
        if scenario.scenario_id == scenario_id:
            return scenario
    valid = ", ".join(s.scenario_id for s in get_scenarios())
    raise KeyError(f"Unknown scenario '{scenario_id}'. Valid scenarios: {valid}")
