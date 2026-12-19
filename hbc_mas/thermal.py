"""Synthetic thermal, energy-proxy, comfort-proxy, and constraint validation functions.

IMPORTANT:
Every physics and human-comfort calculation in this module is an explicit, simplified
synthetic proxy designed for reproducible multi-agent coordination experiments.
It is NOT a validated building energy simulator (e.g., EnergyPlus/Modelica) and NOT
an empirically validated thermal comfort model (e.g., PMV/PPD or learned preferences).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .models import ConstraintKind, Occupant, Scenario, Violation, Zone


def passive_temp_c(prev_temp_c: float, outdoor_temp_c: float, alpha: float) -> float:
    """1R1C-inspired linear thermal drift proxy for a single 1-hour slot.

    T_passive(t) = T(t-1) + alpha * (T_out(t) - T(t-1))
    """
    return prev_temp_c + alpha * (outdoor_temp_c - prev_temp_c)


def zone_hvac_power_kw(
    zone: Zone,
    prev_temp_c: float,
    target_temp_c: float,
    outdoor_temp_c: float,
) -> float:
    """Synthetic HVAC power proxy (kW; equals kWh proxy for 1-hour slots).

    P_hvac(t) = C * |T(t) - T_passive(t)|
    """
    t_passive = passive_temp_c(prev_temp_c, outdoor_temp_c, zone.envelope_loss_coeff)
    return zone.thermal_capacity_kw_per_c * abs(target_temp_c - t_passive)


def occupant_comfort_score(occupant: Occupant, temp_c: float) -> float:
    """Synthetic piecewise-quadratic comfort proxy in [0.0, 1.0].

    - Within preference +/- tolerance: gentle quadratic drop from 1.0 to 0.85.
    - Beyond tolerance: steeper linear-quadratic drop clamped at 0.0.
    """
    distance = abs(temp_c - occupant.preferred_temp_c)
    tol = max(occupant.tolerance_c, 1e-6)
    if distance <= tol:
        return 1.0 - 0.15 * (distance / tol) ** 2
    excess = distance - tol
    return max(0.0, 0.85 - 0.25 * excess - 0.05 * (excess**2))


def occupant_discomfort_cost(occupant: Occupant, temp_c: float) -> float:
    """Weighted discomfort proxy used inside the coordinator objective."""
    return occupant.comfort_weight * (1.0 - occupant_comfort_score(occupant, temp_c))


def jain_fairness_index(values: list[float]) -> float:
    """Jain's fairness index: (sum x_i)^2 / (n * sum x_i^2)."""
    if not values:
        return 1.0
    denom = len(values) * sum(v * v for v in values)
    if denom <= 1e-12:
        return 0.0
    total = sum(values)
    return (total * total) / denom


def validate_schedule(
    scenario: Scenario,
    temperatures: dict[str, dict[str, float]],
    tol: float = 1e-6,
) -> list[Violation]:
    """Check a proposed temperature schedule against all hard scenario constraints."""
    violations: list[Violation] = []
    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)

    for zone in zones:
        prev_temp = zone.initial_temp_c
        for slot in ordered_slots:
            temp = temperatures[zone.zone_id][slot.slot_id]

            # Building safety bounds
            if temp < zone.safety_min_c - tol:
                mag = zone.safety_min_c - temp
                violations.append(
                    Violation(
                        kind=ConstraintKind.BUILDING_SAFETY,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        constraint_id=f"safety_min:{zone.zone_id}",
                        magnitude=mag,
                        detail=(
                            f"{zone.zone_id} at {slot.slot_id}: {temp:.2f}C < "
                            f"safety_min {zone.safety_min_c:.2f}C"
                        ),
                    )
                )
            if temp > zone.safety_max_c + tol:
                mag = temp - zone.safety_max_c
                violations.append(
                    Violation(
                        kind=ConstraintKind.BUILDING_SAFETY,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        constraint_id=f"safety_max:{zone.zone_id}",
                        magnitude=mag,
                        detail=(
                            f"{zone.zone_id} at {slot.slot_id}: {temp:.2f}C > "
                            f"safety_max {zone.safety_max_c:.2f}C"
                        ),
                    )
                )

            # Ramp-rate limit
            ramp = abs(temp - prev_temp)
            if ramp > zone.max_ramp_c_per_slot + tol:
                mag = ramp - zone.max_ramp_c_per_slot
                violations.append(
                    Violation(
                        kind=ConstraintKind.RAMP_RATE,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        constraint_id=f"ramp:{zone.zone_id}",
                        magnitude=mag,
                        detail=(
                            f"{zone.zone_id} at {slot.slot_id}: |{temp:.2f} - "
                            f"{prev_temp:.2f}| = {ramp:.2f}C > "
                            f"max_ramp {zone.max_ramp_c_per_slot:.2f}C"
                        ),
                    )
                )

            # Per-zone HVAC power cap
            power = zone_hvac_power_kw(zone, prev_temp, temp, slot.outdoor_temp_c)
            if power > zone.max_hvac_power_kw + tol:
                mag = power - zone.max_hvac_power_kw
                violations.append(
                    Violation(
                        kind=ConstraintKind.ZONE_HVAC_CAP,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        constraint_id=f"zone_hvac_cap:{zone.zone_id}",
                        magnitude=mag,
                        detail=(
                            f"{zone.zone_id} at {slot.slot_id}: power {power:.2f} kW > "
                            f"max_hvac_power {zone.max_hvac_power_kw:.2f} kW"
                        ),
                    )
                )

            prev_temp = temp

    # Explicit occupant/equipment/safety hard constraints
    for hc in sorted(scenario.hard_constraints, key=lambda c: c.constraint_id):
        if hc.zone_id not in temperatures:
            continue
        for slot_id in hc.slot_ids:
            if slot_id not in temperatures[hc.zone_id]:
                continue
            temp = temperatures[hc.zone_id][slot_id]
            if hc.min_temp_c is not None and temp < hc.min_temp_c - tol:
                mag = hc.min_temp_c - temp
                violations.append(
                    Violation(
                        kind=hc.kind,
                        zone_id=hc.zone_id,
                        slot_id=slot_id,
                        constraint_id=hc.constraint_id,
                        magnitude=mag,
                        detail=(
                            f"{hc.constraint_id} ({hc.kind.value}) violated at "
                            f"{hc.zone_id}/{slot_id}: {temp:.2f}C < min {hc.min_temp_c:.2f}C"
                        ),
                    )
                )
            if hc.max_temp_c is not None and temp > hc.max_temp_c + tol:
                mag = temp - hc.max_temp_c
                violations.append(
                    Violation(
                        kind=hc.kind,
                        zone_id=hc.zone_id,
                        slot_id=slot_id,
                        constraint_id=hc.constraint_id,
                        magnitude=mag,
                        detail=(
                            f"{hc.constraint_id} ({hc.kind.value}) violated at "
                            f"{hc.zone_id}/{slot_id}: {temp:.2f}C > max {hc.max_temp_c:.2f}C"
                        ),
                    )
                )

    # Building-wide power cap per slot
    for slot in ordered_slots:
        total_power = 0.0
        for zone in zones:
            if slot.index == ordered_slots[0].index:
                prev_temp = zone.initial_temp_c
            else:
                prev_slot_id = ordered_slots[ordered_slots.index(slot) - 1].slot_id
                prev_temp = temperatures[zone.zone_id][prev_slot_id]
            temp = temperatures[zone.zone_id][slot.slot_id]
            total_power += zone_hvac_power_kw(zone, prev_temp, temp, slot.outdoor_temp_c)

        if total_power > slot.building_power_cap_kw + tol:
            mag = total_power - slot.building_power_cap_kw
            violations.append(
                Violation(
                    kind=ConstraintKind.BUILDING_POWER_CAP,
                    zone_id=None,
                    slot_id=slot.slot_id,
                    constraint_id=f"building_power_cap:{slot.slot_id}",
                    magnitude=mag,
                    detail=(
                        f"Building power at {slot.slot_id}: {total_power:.2f} kW > "
                        f"cap {slot.building_power_cap_kw:.2f} kW"
                    ),
                )
            )

    violations.sort(
        key=lambda v: (
            v.slot_id,
            "" if v.zone_id is None else v.zone_id,
            v.kind.value,
            v.constraint_id,
        )
    )
    return violations


def compute_slot_powers(
    scenario: Scenario,
    temperatures: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Return {slot_id: {zone_id: hvac_power_kw}} for a schedule."""
    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)
    powers: dict[str, dict[str, float]] = {}

    for t_idx, slot in enumerate(ordered_slots):
        slot_map: dict[str, float] = {}
        for zone in zones:
            prev_temp = (
                zone.initial_temp_c
                if t_idx == 0
                else temperatures[zone.zone_id][ordered_slots[t_idx - 1].slot_id]
            )
            curr_temp = temperatures[zone.zone_id][slot.slot_id]
            slot_map[zone.zone_id] = zone_hvac_power_kw(
                zone, prev_temp, curr_temp, slot.outdoor_temp_c
            )
        powers[slot.slot_id] = slot_map
    return powers


def evaluate_schedule_metrics(
    scenario: Scenario,
    temperatures: dict[str, dict[str, float]] | None,
    violations: list[Violation],
    feasible: bool,
    negotiation_rounds: int,
) -> dict[str, Any]:
    """Compute reproducible evaluation metrics (all floats rounded to 4 decimals)."""
    by_kind = Counter(v.kind.value for v in violations)
    violations_by_kind = {k: by_kind[k] for k in sorted(by_kind)}

    if temperatures is None:
        return {
            "feasible": feasible,
            "mean_comfort_score": None,
            "min_occupant_comfort": None,
            "jain_fairness_index": None,
            "total_energy_proxy_kwh": None,
            "peak_power_proxy_kw": None,
            "energy_cost_proxy": None,
            "hard_constraint_violations": len(violations),
            "violations_by_kind": violations_by_kind,
            "negotiation_rounds": negotiation_rounds,
        }

    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)

    # Energy proxy metrics (1-hour slots => kW proxy == kWh proxy)
    slot_powers = compute_slot_powers(scenario, temperatures)
    total_energy = 0.0
    total_cost = 0.0
    peak_power = 0.0
    for slot in ordered_slots:
        slot_total = sum(slot_powers[slot.slot_id].values())
        total_energy += slot_total
        total_cost += slot_total * slot.tariff_per_kwh
        if slot_total > peak_power:
            peak_power = slot_total

    # Comfort proxy metrics across occupied entries
    all_comfort_scores: list[float] = []
    per_occupant_scores: dict[str, list[float]] = {}
    for zone in zones:
        for slot in ordered_slots:
            temp = temperatures[zone.zone_id][slot.slot_id]
            for occ in scenario.occupants_in(zone.zone_id, slot.slot_id):
                score = occupant_comfort_score(occ, temp)
                all_comfort_scores.append(score)
                per_occupant_scores.setdefault(occ.occupant_id, []).append(score)

    occ_means = [
        sum(scores) / len(scores)
        for _, scores in sorted(per_occupant_scores.items())
        if scores
    ]

    mean_comfort = (
        sum(all_comfort_scores) / len(all_comfort_scores) if all_comfort_scores else None
    )
    min_occ_comfort = min(all_comfort_scores) if all_comfort_scores else None
    fairness = jain_fairness_index(occ_means) if occ_means else None

    return {
        "feasible": feasible,
        "mean_comfort_score": (
            None if mean_comfort is None else round(mean_comfort, 4)
        ),
        "min_occupant_comfort": (
            None if min_occ_comfort is None else round(min_occ_comfort, 4)
        ),
        "jain_fairness_index": None if fairness is None else round(fairness, 4),
        "total_energy_proxy_kwh": round(total_energy, 4),
        "peak_power_proxy_kw": round(peak_power, 4),
        "energy_cost_proxy": round(total_cost, 4),
        "hard_constraint_violations": len(violations),
        "violations_by_kind": violations_by_kind,
        "negotiation_rounds": negotiation_rounds,
    }
