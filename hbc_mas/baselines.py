"""Simple baseline policies for comparison against the negotiated MAS coordinator."""

from __future__ import annotations

from .models import (
    ActionCategory,
    PolicyName,
    PolicyResult,
    Recommendation,
    Scenario,
)
from .thermal import evaluate_schedule_metrics, passive_temp_c, validate_schedule


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def run_comfort_greedy_baseline(scenario: Scenario) -> PolicyResult:
    """Naive occupant-comfort baseline: sets each occupied zone to mean preferred temp.

    Ignores building power caps, ramp limits, tariffs, and non-safety hard constraints,
    so violations are intentionally surfaced during evaluation.
    """
    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)
    temps: dict[str, dict[str, float]] = {}
    recommendations: list[Recommendation] = []

    for zone in zones:
        temps[zone.zone_id] = {}
        for slot in ordered_slots:
            occupants = scenario.occupants_in(zone.zone_id, slot.slot_id)
            if occupants:
                raw_target = sum(o.preferred_temp_c for o in occupants) / len(occupants)
                chosen = _clamp(raw_target, zone.safety_min_c, zone.safety_max_c)
                category = ActionCategory.MAINTAIN_PREFERRED
                reason = (
                    f"Comfort-greedy baseline set {zone.zone_id}@{slot.slot_id} to "
                    f"mean preferred {chosen:.2f}C (ignoring caps/tariffs/hard bounds)."
                )
            else:
                chosen = _clamp(
                    zone.unoccupied_setback_c, zone.safety_min_c, zone.safety_max_c
                )
                category = ActionCategory.UNOCCUPIED_SETBACK
                reason = (
                    f"Comfort-greedy baseline set unoccupied {zone.zone_id}@{slot.slot_id} "
                    f"to setback {chosen:.2f}C."
                )
            temps[zone.zone_id][slot.slot_id] = round(chosen, 4)
            recommendations.append(
                Recommendation(
                    recommendation_id=(
                        f"rec:comfort_greedy:{scenario.scenario_id}:"
                        f"{zone.zone_id}:{slot.slot_id}"
                    ),
                    zone_id=zone.zone_id,
                    slot_id=slot.slot_id,
                    recommended_temp_c=chosen,
                    action_category=category,
                    reasons=(reason,),
                    provenance_node_ids=(
                        f"zone:{zone.zone_id}",
                        f"slot:{slot.slot_id}",
                    ),
                    provenance_edge_ids=(),
                )
            )

    violations = validate_schedule(scenario, temps)
    metrics = evaluate_schedule_metrics(
        scenario=scenario,
        temperatures=temps,
        violations=violations,
        feasible=len(violations) == 0,
        negotiation_rounds=0,
    )
    return PolicyResult(
        scenario_id=scenario.scenario_id,
        policy_name=PolicyName.COMFORT_GREEDY_BASELINE,
        feasible=len(violations) == 0,
        temperatures=temps,
        recommendations=tuple(recommendations),
        negotiation_trace=(),
        conflicts=(),
        violations=tuple(violations),
        metrics=metrics,
    )


def run_energy_first_baseline(scenario: Scenario) -> PolicyResult:
    """Naive energy-first baseline: tracks passive drift inside building safety limits.

    Minimizes HVAC energy proxy while ignoring occupant preferences and occupant/equipment
    hard constraints.
    """
    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)
    temps: dict[str, dict[str, float]] = {}
    recommendations: list[Recommendation] = []

    for zone in zones:
        temps[zone.zone_id] = {}
        prev_temp = zone.initial_temp_c
        delta_p = zone.max_hvac_power_kw / max(zone.thermal_capacity_kw_per_c, 1e-9)
        for slot in ordered_slots:
            t_passive = passive_temp_c(
                prev_temp, slot.outdoor_temp_c, zone.envelope_loss_coeff
            )
            low = max(
                zone.safety_min_c,
                prev_temp - zone.max_ramp_c_per_slot,
                t_passive - delta_p,
            )
            high = min(
                zone.safety_max_c,
                prev_temp + zone.max_ramp_c_per_slot,
                t_passive + delta_p,
            )
            chosen = (
                _clamp(t_passive, low, high)
                if low <= high
                else _clamp(t_passive, zone.safety_min_c, zone.safety_max_c)
            )
            temps[zone.zone_id][slot.slot_id] = round(chosen, 4)
            prev_temp = chosen
            recommendations.append(
                Recommendation(
                    recommendation_id=(
                        f"rec:energy_first:{scenario.scenario_id}:"
                        f"{zone.zone_id}:{slot.slot_id}"
                    ),
                    zone_id=zone.zone_id,
                    slot_id=slot.slot_id,
                    recommended_temp_c=chosen,
                    action_category=ActionCategory.DEMAND_RESPONSE_SETBACK,
                    reasons=(
                        f"Energy-first baseline tracked passive drift {t_passive:.2f}C "
                        f"clamped to safety/ramp/HVAC limits -> {chosen:.2f}C "
                        "(ignoring occupant/equipment bounds)."
                    ),
                    provenance_node_ids=(
                        f"zone:{zone.zone_id}",
                        f"slot:{slot.slot_id}",
                    ),
                    provenance_edge_ids=(),
                )
            )

    violations = validate_schedule(scenario, temps)
    metrics = evaluate_schedule_metrics(
        scenario=scenario,
        temperatures=temps,
        violations=violations,
        feasible=len(violations) == 0,
        negotiation_rounds=0,
    )
    return PolicyResult(
        scenario_id=scenario.scenario_id,
        policy_name=PolicyName.ENERGY_FIRST_BASELINE,
        feasible=len(violations) == 0,
        temperatures=temps,
        recommendations=tuple(recommendations),
        negotiation_trace=(),
        conflicts=(),
        violations=tuple(violations),
        metrics=metrics,
    )
