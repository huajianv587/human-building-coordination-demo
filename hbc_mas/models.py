"""Data models, enums, and explicit assumptions for the HBC-MAS prototype."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

ASSUMPTIONS_AND_LIMITATIONS: dict[str, Any] = {
    "status": "Synthetic research prototype (non-validated, stdlib-only, deterministic).",
    "data_provenance": (
        "All buildings, zones, occupants, occupancy schedules, outdoor temperatures, "
        "tariffs, and grid power caps are hand-crafted synthetic fixtures. No real "
        "building telemetry, personal data, or external datasets are used."
    ),
    "thermal_model_proxy": (
        "1R1C-inspired discrete-time linear thermal drift proxy: "
        "T_passive(t) = T(t-1) + alpha * (T_out(t) - T(t-1)); "
        "P_hvac(t) = C * |T(t) - T_passive(t)| (1-hour slot => kW proxy == kWh proxy). "
        "Omits solar gains, internal gains, latent loads, humidity, air exchange, "
        "HVAC COP/part-load curves, and inter-zone heat transfer. Not an EnergyPlus "
        "or Modelica validated building model."
    ),
    "comfort_model_proxy": (
        "Piecewise-quadratic distance-from-preferred-temperature proxy on [0, 1]. "
        "Omits PMV/PPD variables (metabolic rate, clothing, air speed, radiant temp), "
        "individual adaptation, and learned or stochastic preference models."
    ),
    "agent_model": (
        "Deterministic, non-strategic cooperative agents using fixed bounded-rational "
        "concession rules and coordinate-descent counter-proposals with dual scarcity "
        "prices. Does not model deception, strategic gaming, or reinforcement learning."
    ),
    "solver_guarantees": (
        "Uses exact 1D interval bound propagation (static + forward/backward temporal "
        "reachability + per-slot power-cap lower bound) combined with discrete "
        "coordinate descent and continuous cap-enforcement refinement. This is a "
        "heuristic optimizer rather than a global MILP/NLP solver: rare tightly coupled "
        "multi-slot power-cap instances could remain unresolved even if a global "
        "solution exists."
    ),
    "fairness_metric": (
        "Jain's fairness index over per-occupant mean comfort scores across occupied "
        "slots; purely illustrative and not a normative policy recommendation."
    ),
}


class PolicyName(str, Enum):
    COMFORT_GREEDY_BASELINE = "comfort_greedy_baseline"
    ENERGY_FIRST_BASELINE = "energy_first_baseline"
    NEGOTIATED_MAS = "negotiated_mas"


class ConstraintKind(str, Enum):
    OCCUPANT_THERMAL = "occupant_thermal"
    EQUIPMENT_THERMAL = "equipment_thermal"
    BUILDING_SAFETY = "building_safety"
    RAMP_RATE = "ramp_rate"
    ZONE_HVAC_CAP = "zone_hvac_cap"
    BUILDING_POWER_CAP = "building_power_cap"


class MessageKind(str, Enum):
    INITIAL_PROPOSAL = "initial_proposal"
    BUILDING_COUNTER = "building_counter"
    OCCUPANT_CONCESSION = "occupant_concession"
    OCCUPANT_ACCEPT = "occupant_accept"
    PRECONDITION_REQUEST = "precondition_request"
    CONFLICT_ALERT = "conflict_alert"
    AGREEMENT = "agreement"


class ActionCategory(str, Enum):
    MAINTAIN_PREFERRED = "maintain_preferred"
    COMPROMISE_SHARED_ZONE = "compromise_shared_zone"
    PRE_CONDITION_BEFORE_PEAK = "pre_condition_before_peak"
    DEMAND_RESPONSE_SETBACK = "demand_response_setback"
    HARD_BOUND_ENFORCED = "hard_bound_enforced"
    UNOCCUPIED_SETBACK = "unoccupied_setback"
    INFEASIBLE_ESCALATION = "infeasible_escalation"


@dataclass(frozen=True)
class TimeSlot:
    slot_id: str
    index: int
    label: str
    outdoor_temp_c: float
    tariff_per_kwh: float
    building_power_cap_kw: float
    is_peak: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "index": self.index,
            "label": self.label,
            "outdoor_temp_c": round(self.outdoor_temp_c, 4),
            "tariff_per_kwh": round(self.tariff_per_kwh, 4),
            "building_power_cap_kw": round(self.building_power_cap_kw, 4),
            "is_peak": self.is_peak,
        }


@dataclass(frozen=True)
class Zone:
    zone_id: str
    name: str
    initial_temp_c: float
    envelope_loss_coeff: float
    thermal_capacity_kw_per_c: float
    max_hvac_power_kw: float
    max_ramp_c_per_slot: float
    safety_min_c: float = 16.0
    safety_max_c: float = 28.0
    unoccupied_setback_c: float = 18.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "name": self.name,
            "initial_temp_c": round(self.initial_temp_c, 4),
            "envelope_loss_coeff": round(self.envelope_loss_coeff, 4),
            "thermal_capacity_kw_per_c": round(self.thermal_capacity_kw_per_c, 4),
            "max_hvac_power_kw": round(self.max_hvac_power_kw, 4),
            "max_ramp_c_per_slot": round(self.max_ramp_c_per_slot, 4),
            "safety_min_c": round(self.safety_min_c, 4),
            "safety_max_c": round(self.safety_max_c, 4),
            "unoccupied_setback_c": round(self.unoccupied_setback_c, 4),
        }


@dataclass(frozen=True)
class Occupant:
    occupant_id: str
    name: str
    role: str
    preferred_temp_c: float
    tolerance_c: float
    comfort_weight: float
    flexibility: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "occupant_id": self.occupant_id,
            "name": self.name,
            "role": self.role,
            "preferred_temp_c": round(self.preferred_temp_c, 4),
            "tolerance_c": round(self.tolerance_c, 4),
            "comfort_weight": round(self.comfort_weight, 4),
            "flexibility": round(self.flexibility, 4),
        }


@dataclass(frozen=True)
class OccupancyEntry:
    occupant_id: str
    zone_id: str
    slot_id: str
    activity: str = "work"

    def to_dict(self) -> dict[str, Any]:
        return {
            "occupant_id": self.occupant_id,
            "zone_id": self.zone_id,
            "slot_id": self.slot_id,
            "activity": self.activity,
        }


@dataclass(frozen=True)
class HardConstraint:
    constraint_id: str
    owner_id: str
    zone_id: str
    slot_ids: tuple[str, ...]
    min_temp_c: float | None
    max_temp_c: float | None
    kind: ConstraintKind
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "constraint_id": self.constraint_id,
            "owner_id": self.owner_id,
            "zone_id": self.zone_id,
            "slot_ids": list(self.slot_ids),
            "min_temp_c": None if self.min_temp_c is None else round(self.min_temp_c, 4),
            "max_temp_c": None if self.max_temp_c is None else round(self.max_temp_c, 4),
            "kind": self.kind.value,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    title: str
    description: str
    expected_feasible: bool
    building_id: str
    time_slots: tuple[TimeSlot, ...]
    zones: tuple[Zone, ...]
    occupants: tuple[Occupant, ...]
    occupancy: tuple[OccupancyEntry, ...]
    hard_constraints: tuple[HardConstraint, ...]
    notes: str = ""

    def slot_map(self) -> dict[str, TimeSlot]:
        return {slot.slot_id: slot for slot in self.time_slots}

    def zone_map(self) -> dict[str, Zone]:
        return {zone.zone_id: zone for zone in self.zones}

    def occupant_map(self) -> dict[str, Occupant]:
        return {occ.occupant_id: occ for occ in self.occupants}

    def occupants_in(self, zone_id: str, slot_id: str) -> list[Occupant]:
        occ_map = self.occupant_map()
        ids = sorted(
            {
                entry.occupant_id
                for entry in self.occupancy
                if entry.zone_id == zone_id and entry.slot_id == slot_id
            }
        )
        return [occ_map[occ_id] for occ_id in ids]

    def ordered_slots(self) -> list[TimeSlot]:
        return sorted(self.time_slots, key=lambda s: (s.index, s.slot_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "title": self.title,
            "description": self.description,
            "expected_feasible": self.expected_feasible,
            "building_id": self.building_id,
            "time_slots": [s.to_dict() for s in self.ordered_slots()],
            "zones": [z.to_dict() for z in sorted(self.zones, key=lambda z: z.zone_id)],
            "occupants": [
                o.to_dict() for o in sorted(self.occupants, key=lambda o: o.occupant_id)
            ],
            "occupancy": [
                e.to_dict()
                for e in sorted(
                    self.occupancy,
                    key=lambda e: (e.slot_id, e.zone_id, e.occupant_id),
                )
            ],
            "hard_constraints": [
                c.to_dict()
                for c in sorted(self.hard_constraints, key=lambda c: c.constraint_id)
            ],
            "notes": self.notes,
        }


@dataclass(frozen=True)
class NegotiationMessage:
    round_index: int
    sender_id: str
    recipient_id: str
    kind: MessageKind
    zone_id: str
    slot_id: str
    proposed_temp_c: float
    shadow_price: float
    reason: str
    provenance_node_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "kind": self.kind.value,
            "zone_id": self.zone_id,
            "slot_id": self.slot_id,
            "proposed_temp_c": round(self.proposed_temp_c, 4),
            "shadow_price": round(self.shadow_price, 4),
            "reason": self.reason,
            "provenance_node_ids": list(self.provenance_node_ids),
        }


@dataclass(frozen=True)
class Violation:
    kind: ConstraintKind
    zone_id: str | None
    slot_id: str
    constraint_id: str
    magnitude: float
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "zone_id": self.zone_id,
            "slot_id": self.slot_id,
            "constraint_id": self.constraint_id,
            "magnitude": round(self.magnitude, 4),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ConflictRecord:
    conflict_id: str
    kind: ConstraintKind
    zone_id: str | None
    slot_id: str | None
    involved_node_ids: tuple[str, ...]
    summary: str
    relaxation_suggestions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "kind": self.kind.value,
            "zone_id": self.zone_id,
            "slot_id": self.slot_id,
            "involved_node_ids": list(self.involved_node_ids),
            "summary": self.summary,
            "relaxation_suggestions": list(self.relaxation_suggestions),
        }


@dataclass(frozen=True)
class Recommendation:
    recommendation_id: str
    zone_id: str
    slot_id: str
    recommended_temp_c: float | None
    action_category: ActionCategory
    reasons: tuple[str, ...]
    provenance_node_ids: tuple[str, ...]
    provenance_edge_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "recommendation_id": self.recommendation_id,
            "zone_id": self.zone_id,
            "slot_id": self.slot_id,
            "recommended_temp_c": (
                None
                if self.recommended_temp_c is None
                else round(self.recommended_temp_c, 4)
            ),
            "action_category": self.action_category.value,
            "reasons": list(self.reasons),
            "provenance_node_ids": list(self.provenance_node_ids),
            "provenance_edge_ids": list(self.provenance_edge_ids),
        }


@dataclass(frozen=True)
class PolicyResult:
    scenario_id: str
    policy_name: PolicyName
    feasible: bool
    temperatures: dict[str, dict[str, float]] | None
    recommendations: tuple[Recommendation, ...]
    negotiation_trace: tuple[NegotiationMessage, ...]
    conflicts: tuple[ConflictRecord, ...]
    violations: tuple[Violation, ...]
    metrics: dict[str, Any]
    graph_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        ordered_temps: dict[str, dict[str, float]] | None = None
        if self.temperatures is not None:
            ordered_temps = {
                z_id: {
                    s_id: round(temp, 4)
                    for s_id, temp in sorted(slot_map.items())
                }
                for z_id, slot_map in sorted(self.temperatures.items())
            }
        return {
            "scenario_id": self.scenario_id,
            "policy_name": self.policy_name.value,
            "feasible": self.feasible,
            "temperatures": ordered_temps,
            "recommendations": [r.to_dict() for r in self.recommendations],
            "negotiation_trace": [m.to_dict() for m in self.negotiation_trace],
            "conflicts": [c.to_dict() for c in self.conflicts],
            "violations": [v.to_dict() for v in self.violations],
            "metrics": self.metrics,
            "graph_summary": self.graph_summary,
        }
