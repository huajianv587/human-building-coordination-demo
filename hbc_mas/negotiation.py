"""Hard-constraint propagation, conflict detection, and multi-round negotiation."""

from __future__ import annotations

from typing import Any

from .agents import BuildingAgent, OccupantAgent
from .graph import CoordinationGraph
from .models import (
    ActionCategory,
    ConflictRecord,
    ConstraintKind,
    MessageKind,
    NegotiationMessage,
    PolicyName,
    PolicyResult,
    Recommendation,
    Scenario,
    Zone,
)
from .thermal import (
    evaluate_schedule_metrics,
    occupant_discomfort_cost,
    passive_temp_c,
    validate_schedule,
    zone_hvac_power_kw,
)


def _min_achievable_zone_power(
    zone: Zone,
    prev_low: float,
    prev_high: float,
    curr_low: float,
    curr_high: float,
    outdoor_temp_c: float,
) -> float:
    """Minimum possible HVAC power for zone in a slot over interval boxes."""
    alpha = zone.envelope_loss_coeff
    p_low = passive_temp_c(prev_low, outdoor_temp_c, alpha)
    p_high = passive_temp_c(prev_high, outdoor_temp_c, alpha)
    lo_pass, hi_pass = min(p_low, p_high), max(p_low, p_high)

    if curr_high < lo_pass:
        gap = lo_pass - curr_high
    elif curr_low > hi_pass:
        gap = curr_low - hi_pass
    else:
        gap = 0.0
    return zone.thermal_capacity_kw_per_c * gap


def propagate_hard_bounds(
    scenario: Scenario,
    graph: CoordinationGraph,
) -> tuple[
    dict[tuple[str, str], tuple[float, float]],
    dict[tuple[str, str], tuple[list[str], list[str]]],
    list[ConflictRecord],
]:
    """Propagate static and temporal hard bounds and record explicit conflicts in graph.

    Steps:
    1. Static intersection of building safety bounds and HardConstraints per (zone, slot).
    2. Forward/backward reachability propagation for ramp-rate and zone HVAC power caps.
    3. Per-slot building power-cap lower-bound feasibility check.
    """
    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)

    bounds: dict[tuple[str, str], tuple[float, float]] = {}
    sources: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    conflicts: list[ConflictRecord] = []

    # 1. Static intersection
    for zone in zones:
        for slot in ordered_slots:
            key = (zone.zone_id, slot.slot_id)
            bounds[key] = (zone.safety_min_c, zone.safety_max_c)
            sources[key] = ([f"zone:{zone.zone_id}"], [f"zone:{zone.zone_id}"])

    for hc in sorted(scenario.hard_constraints, key=lambda c: c.constraint_id):
        c_node = f"constraint:{hc.constraint_id}"
        for slot_id in sorted(hc.slot_ids):
            key = (hc.zone_id, slot_id)
            if key not in bounds:
                continue
            low, high = bounds[key]
            low_src, high_src = sources[key]
            if hc.min_temp_c is not None:
                if hc.min_temp_c > low + 1e-9:
                    low = hc.min_temp_c
                    low_src = [c_node]
                elif abs(hc.min_temp_c - low) <= 1e-9 and c_node not in low_src:
                    low_src.append(c_node)
            if hc.max_temp_c is not None:
                if hc.max_temp_c < high - 1e-9:
                    high = hc.max_temp_c
                    high_src = [c_node]
                elif abs(hc.max_temp_c - high) <= 1e-9 and c_node not in high_src:
                    high_src.append(c_node)
            bounds[key] = (low, high)
            sources[key] = (low_src, high_src)

    # Check static local conflicts
    static_conflict_keys: set[tuple[str, str]] = set()
    for zone in zones:
        for slot in ordered_slots:
            key = (zone.zone_id, slot.slot_id)
            low, high = bounds[key]
            if low > high + 1e-9:
                static_conflict_keys.add(key)
                low_src, high_src = sources[key]
                gap = low - high
                involved = sorted(
                    set(low_src)
                    | set(high_src)
                    | {f"zone:{zone.zone_id}", f"slot:{slot.slot_id}"}
                )
                conflict_id = f"conflict:static:{zone.zone_id}:{slot.slot_id}"
                summary = (
                    f"Direct hard-bound clash in {zone.zone_id} at {slot.slot_id}: "
                    f"minimum {low:.2f}C exceeds maximum {high:.2f}C (gap {gap:.2f}C)."
                )
                suggestions = (
                    f"Relax one of the conflicting bounds by at least {gap:.2f}C.",
                    f"Reassign conflicting occupant or policy outside {slot.slot_id}.",
                )
                conflicts.append(
                    ConflictRecord(
                        conflict_id=conflict_id,
                        kind=ConstraintKind.OCCUPANT_THERMAL,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        involved_node_ids=tuple(involved),
                        summary=summary,
                        relaxation_suggestions=suggestions,
                    )
                )

    # 2. Forward & backward temporal reachability propagation
    if not static_conflict_keys:
        for zone in zones:
            delta_p = zone.max_hvac_power_kw / max(zone.thermal_capacity_kw_per_c, 1e-9)
            alpha = zone.envelope_loss_coeff
            one_minus_alpha = 1.0 - alpha

            changed = True
            iters = 0
            while changed and iters < len(ordered_slots) * 4 + 4:
                changed = False
                iters += 1

                # Forward pass
                for t_idx, slot in enumerate(ordered_slots):
                    key = (zone.zone_id, slot.slot_id)
                    low, high = bounds[key]
                    low_src, high_src = sources[key]
                    if t_idx == 0:
                        p_lo = zone.initial_temp_c
                        p_hi = zone.initial_temp_c
                        p_lo_src = [f"zone:{zone.zone_id}"]
                        p_hi_src = [f"zone:{zone.zone_id}"]
                    else:
                        prev_key = (zone.zone_id, ordered_slots[t_idx - 1].slot_id)
                        p_lo, p_hi = bounds[prev_key]
                        p_lo_src, p_hi_src = sources[prev_key]

                    pass_lo = passive_temp_c(p_lo, slot.outdoor_temp_c, alpha)
                    pass_hi = passive_temp_c(p_hi, slot.outdoor_temp_c, alpha)
                    new_lo = max(
                        p_lo - zone.max_ramp_c_per_slot,
                        min(pass_lo, pass_hi) - delta_p,
                    )
                    new_hi = min(
                        p_hi + zone.max_ramp_c_per_slot,
                        max(pass_lo, pass_hi) + delta_p,
                    )

                    if new_lo > low + 1e-9:
                        low = new_lo
                        low_src = sorted(set(low_src) | set(p_lo_src) | {f"zone:{zone.zone_id}"})
                        changed = True
                    if new_hi < high - 1e-9:
                        high = new_hi
                        high_src = sorted(set(high_src) | set(p_hi_src) | {f"zone:{zone.zone_id}"})
                        changed = True

                    bounds[key] = (low, high)
                    sources[key] = (low_src, high_src)

                    if low > high + 1e-9:
                        gap = low - high
                        prev_ref = (
                            f"initial_temp={zone.initial_temp_c:.2f}C"
                            if t_idx == 0
                            else f"slot {ordered_slots[t_idx - 1].slot_id}"
                        )
                        involved = sorted(
                            set(low_src)
                            | set(high_src)
                            | {f"zone:{zone.zone_id}", f"slot:{slot.slot_id}"}
                        )
                        # Classify as RAMP_RATE vs ZONE_HVAC_CAP
                        kind = (
                            ConstraintKind.RAMP_RATE
                            if zone.max_ramp_c_per_slot <= delta_p + 1e-6
                            else ConstraintKind.ZONE_HVAC_CAP
                        )
                        conflict_id = f"conflict:temporal:{zone.zone_id}:{slot.slot_id}"
                        summary = (
                            f"Temporal {kind.value} infeasibility in {zone.zone_id} at "
                            f"{slot.slot_id} (from {prev_ref}): reachable bound "
                            f"[{low:.2f}, {high:.2f}]C is empty (gap {gap:.2f}C)."
                        )
                        suggestions = (
                            f"Increase max_ramp_c_per_slot or max_hvac_power_kw for {zone.zone_id}.",
                            f"Start pre-conditioning earlier or relax hard bounds by >= {gap:.2f}C.",
                        )
                        conflicts.append(
                            ConflictRecord(
                                conflict_id=conflict_id,
                                kind=kind,
                                zone_id=zone.zone_id,
                                slot_id=slot.slot_id,
                                involved_node_ids=tuple(involved),
                                summary=summary,
                                relaxation_suggestions=suggestions,
                            )
                        )
                        changed = False
                        break

                if conflicts:
                    break

                # Backward pass
                for t_idx in range(len(ordered_slots) - 2, -1, -1):
                    slot = ordered_slots[t_idx]
                    next_slot = ordered_slots[t_idx + 1]
                    key = (zone.zone_id, slot.slot_id)
                    next_key = (zone.zone_id, next_slot.slot_id)
                    low, high = bounds[key]
                    low_src, high_src = sources[key]
                    n_lo, n_hi = bounds[next_key]
                    n_lo_src, n_hi_src = sources[next_key]

                    new_lo = n_lo - zone.max_ramp_c_per_slot
                    new_hi = n_hi + zone.max_ramp_c_per_slot
                    if one_minus_alpha > 1e-9:
                        new_lo = max(
                            new_lo,
                            (n_lo - delta_p - alpha * next_slot.outdoor_temp_c)
                            / one_minus_alpha,
                        )
                        new_hi = min(
                            new_hi,
                            (n_hi + delta_p - alpha * next_slot.outdoor_temp_c)
                            / one_minus_alpha,
                        )

                    if new_lo > low + 1e-9:
                        low = new_lo
                        low_src = sorted(set(low_src) | set(n_lo_src) | {f"zone:{zone.zone_id}"})
                        changed = True
                    if new_hi < high - 1e-9:
                        high = new_hi
                        high_src = sorted(set(high_src) | set(n_hi_src) | {f"zone:{zone.zone_id}"})
                        changed = True

                    bounds[key] = (low, high)
                    sources[key] = (low_src, high_src)

                    if low > high + 1e-9:
                        gap = low - high
                        involved = sorted(
                            set(low_src)
                            | set(high_src)
                            | {
                                f"zone:{zone.zone_id}",
                                f"slot:{slot.slot_id}",
                                f"slot:{next_slot.slot_id}",
                            }
                        )
                        kind = (
                            ConstraintKind.RAMP_RATE
                            if zone.max_ramp_c_per_slot <= delta_p + 1e-6
                            else ConstraintKind.ZONE_HVAC_CAP
                        )
                        conflict_id = f"conflict:backward:{zone.zone_id}:{slot.slot_id}"
                        summary = (
                            f"Backward {kind.value} infeasibility in {zone.zone_id} at "
                            f"{slot.slot_id} required by {next_slot.slot_id}: "
                            f"[{low:.2f}, {high:.2f}]C is empty (gap {gap:.2f}C)."
                        )
                        suggestions = (
                            f"Relax hard bounds in {next_slot.slot_id} by at least {gap:.2f}C.",
                            f"Increase max_ramp_c_per_slot or max_hvac_power_kw for {zone.zone_id}.",
                        )
                        conflicts.append(
                            ConflictRecord(
                                conflict_id=conflict_id,
                                kind=kind,
                                zone_id=zone.zone_id,
                                slot_id=slot.slot_id,
                                involved_node_ids=tuple(involved),
                                summary=summary,
                                relaxation_suggestions=suggestions,
                            )
                        )
                        changed = False
                        break

                if conflicts:
                    break

            if conflicts:
                break

    # 3. Per-slot building power-cap lower-bound feasibility check
    if not conflicts:
        for t_idx, slot in enumerate(ordered_slots):
            min_total_power = 0.0
            involved_nodes: set[str] = {
                f"grid_cap:{slot.slot_id}",
                f"slot:{slot.slot_id}",
            }
            for zone in zones:
                curr_lo, curr_hi = bounds[(zone.zone_id, slot.slot_id)]
                if t_idx == 0:
                    prev_lo = prev_hi = zone.initial_temp_c
                else:
                    prev_lo, prev_hi = bounds[
                        (zone.zone_id, ordered_slots[t_idx - 1].slot_id)
                    ]
                z_min_p = _min_achievable_zone_power(
                    zone, prev_lo, prev_hi, curr_lo, curr_hi, slot.outdoor_temp_c
                )
                min_total_power += z_min_p
                if z_min_p > 1e-6:
                    involved_nodes.add(f"zone:{zone.zone_id}")
                    lo_src, hi_src = sources[(zone.zone_id, slot.slot_id)]
                    involved_nodes.update(lo_src)
                    involved_nodes.update(hi_src)

            if min_total_power > slot.building_power_cap_kw + 1e-6:
                shortfall = min_total_power - slot.building_power_cap_kw
                conflict_id = f"conflict:power_cap:{slot.slot_id}"
                summary = (
                    f"Building power cap infeasible at {slot.slot_id}: minimum "
                    f"achievable power {min_total_power:.2f} kW exceeds cap "
                    f"{slot.building_power_cap_kw:.2f} kW (shortfall {shortfall:.2f} kW)."
                )
                suggestions = (
                    f"Raise building_power_cap_kw at {slot.slot_id} by at least {shortfall:.2f} kW.",
                    "Relax hard lower/upper temperature bounds or allow higher pre-heating in earlier slots.",
                )
                conflicts.append(
                    ConflictRecord(
                        conflict_id=conflict_id,
                        kind=ConstraintKind.BUILDING_POWER_CAP,
                        zone_id=None,
                        slot_id=slot.slot_id,
                        involved_node_ids=tuple(sorted(involved_nodes)),
                        summary=summary,
                        relaxation_suggestions=suggestions,
                    )
                )

    # Record conflicts inside the coordination graph
    for conflict in conflicts:
        graph.add_node(
            conflict.conflict_id,
            "Conflict",
            conflict.summary,
            conflict.to_dict(),
        )
        for target_id in conflict.involved_node_ids:
            if target_id in graph.nodes:
                graph.add_edge(conflict.conflict_id, "CONFLICTS_WITH", target_id)

    return bounds, sources, conflicts


def _build_infeasible_result(
    scenario: Scenario,
    graph: CoordinationGraph,
    conflicts: list[ConflictRecord],
    trace: list[NegotiationMessage],
    rounds_run: int,
) -> tuple[PolicyResult, CoordinationGraph]:
    recommendations: list[Recommendation] = []
    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)

    for zone in zones:
        for slot in ordered_slots:
            rec_id = f"rec:{scenario.scenario_id}:{zone.zone_id}:{slot.slot_id}"
            matching_conflicts = [
                c
                for c in conflicts
                if (c.zone_id is None or c.zone_id == zone.zone_id)
                and (c.slot_id is None or c.slot_id == slot.slot_id)
            ] or conflicts

            reasons = [
                "No feasible setpoint satisfies all hard constraints simultaneously.",
                *[c.summary for c in matching_conflicts],
                *[
                    f"Suggested relaxation: {s}"
                    for c in matching_conflicts
                    for s in c.relaxation_suggestions[:1]
                ],
            ]
            graph.add_node(
                rec_id,
                "Recommendation",
                f"ESCALATE {zone.zone_id}@{slot.slot_id} (infeasible)",
                {
                    "zone_id": zone.zone_id,
                    "slot_id": slot.slot_id,
                    "recommended_temp_c": None,
                    "action_category": ActionCategory.INFEASIBLE_ESCALATION.value,
                    "reasons": reasons,
                },
            )
            graph.add_edge(rec_id, "APPLIES_TO_ZONE", f"zone:{zone.zone_id}")
            graph.add_edge(rec_id, "APPLIES_TO_SLOT", f"slot:{slot.slot_id}")
            for conflict in matching_conflicts:
                graph.add_edge(rec_id, "CONFLICTS_WITH", conflict.conflict_id)

            prov = graph.provenance_trace(rec_id, max_depth=3)
            recommendations.append(
                Recommendation(
                    recommendation_id=rec_id,
                    zone_id=zone.zone_id,
                    slot_id=slot.slot_id,
                    recommended_temp_c=None,
                    action_category=ActionCategory.INFEASIBLE_ESCALATION,
                    reasons=tuple(reasons),
                    provenance_node_ids=tuple(prov["node_ids"]),
                    provenance_edge_ids=tuple(prov["edge_ids"]),
                )
            )

    metrics = evaluate_schedule_metrics(
        scenario=scenario,
        temperatures=None,
        violations=[],
        feasible=False,
        negotiation_rounds=rounds_run,
    )
    result = PolicyResult(
        scenario_id=scenario.scenario_id,
        policy_name=PolicyName.NEGOTIATED_MAS,
        feasible=False,
        temperatures=None,
        recommendations=tuple(recommendations),
        negotiation_trace=tuple(trace),
        conflicts=tuple(conflicts),
        violations=(),
        metrics=metrics,
        graph_summary=graph.summary(),
    )
    return result, graph


def run_negotiation(
    scenario: Scenario,
    max_rounds: int = 12,
) -> tuple[PolicyResult, CoordinationGraph]:
    """Execute hard-bound propagation, multi-round negotiation, and provenance assembly."""
    graph = CoordinationGraph.build_from_scenario(scenario)
    bounds, bound_sources, conflicts = propagate_hard_bounds(scenario, graph)

    if conflicts:
        return _build_infeasible_result(
            scenario=scenario,
            graph=graph,
            conflicts=conflicts,
            trace=[],
            rounds_run=0,
        )

    ordered_slots = scenario.ordered_slots()
    zones = sorted(scenario.zones, key=lambda z: z.zone_id)
    occupants_by_id = scenario.occupant_map()

    occ_agents: dict[str, OccupantAgent] = {
        occ.occupant_id: OccupantAgent(
            occupant=occ,
            constraints=tuple(
                hc
                for hc in scenario.hard_constraints
                if hc.owner_id == occ.occupant_id
            ),
        )
        for occ in sorted(scenario.occupants, key=lambda o: o.occupant_id)
    }
    building_agent = BuildingAgent(scenario)

    trace: list[NegotiationMessage] = []
    current_proposals: dict[tuple[str, str, str], float] = {}
    cumulative_discomfort: dict[str, float] = {
        occ_id: 0.0 for occ_id in sorted(occ_agents)
    }

    # Round 0: Occupant initial proposals
    r0_node = f"round:{scenario.scenario_id}:0"
    graph.add_node(
        r0_node,
        "NegotiationRound",
        "Round 0: Initial occupant proposals",
        {"round_index": 0},
    )
    for zone in zones:
        for slot in ordered_slots:
            hard_int = bounds[(zone.zone_id, slot.slot_id)]
            for occ in scenario.occupants_in(zone.zone_id, slot.slot_id):
                prop, reason = occ_agents[occ.occupant_id].initial_proposal(
                    zone.zone_id, slot.slot_id, hard_int
                )
                current_proposals[(occ.occupant_id, zone.zone_id, slot.slot_id)] = prop
                prov_nodes = tuple(
                    sorted(
                        {
                            f"occupant:{occ.occupant_id}",
                            f"pref:{occ.occupant_id}",
                            f"occupancy:{occ.occupant_id}:{zone.zone_id}:{slot.slot_id}",
                            f"zone:{zone.zone_id}",
                            f"slot:{slot.slot_id}",
                            *bound_sources[(zone.zone_id, slot.slot_id)][0],
                            *bound_sources[(zone.zone_id, slot.slot_id)][1],
                        }
                    )
                )
                trace.append(
                    NegotiationMessage(
                        round_index=0,
                        sender_id=occ.occupant_id,
                        recipient_id=scenario.building_id,
                        kind=MessageKind.INITIAL_PROPOSAL,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        proposed_temp_c=prop,
                        shadow_price=0.0,
                        reason=reason,
                        provenance_node_ids=prov_nodes,
                    )
                )

    shadow_prices = {slot.slot_id: 0.0 for slot in ordered_slots}
    prev_temps: dict[str, dict[str, float]] | None = None
    best_temps: dict[str, dict[str, float]] | None = None
    rounds_run = 0

    for round_idx in range(1, max_rounds + 1):
        rounds_run = round_idx
        r_node = f"round:{scenario.scenario_id}:{round_idx}"
        graph.add_node(
            r_node,
            "NegotiationRound",
            f"Round {round_idx}: Building counter & occupant response",
            {"round_index": round_idx},
        )

        # Fairness-aware effective weights
        effective_weights = {
            occ_id: occupants_by_id[occ_id].comfort_weight
            * (1.0 + 0.35 * cumulative_discomfort[occ_id])
            for occ_id in sorted(occ_agents)
        }
        cap_penalty_weight = 6.0 * (1.8**round_idx)

        candidate_temps = building_agent.propose_counter_schedule(
            feasible_bounds=bounds,
            current_temps=prev_temps,
            target_prefs=current_proposals,
            effective_weights=effective_weights,
            shadow_prices=shadow_prices,
            cap_penalty_weight=cap_penalty_weight,
        )

        # Detect slot power-cap pressure & update dual scarcity prices
        for t_idx, slot in enumerate(ordered_slots):
            slot_power = sum(
                zone_hvac_power_kw(
                    z,
                    z.initial_temp_c
                    if t_idx == 0
                    else candidate_temps[z.zone_id][ordered_slots[t_idx - 1].slot_id],
                    candidate_temps[z.zone_id][slot.slot_id],
                    slot.outdoor_temp_c,
                )
                for z in zones
            )
            excess = slot_power - slot.building_power_cap_kw
            if excess > 1e-4:
                shadow_prices[slot.slot_id] = round(
                    shadow_prices[slot.slot_id] + 0.6 * (excess + 0.25), 4
                )
                trace.append(
                    NegotiationMessage(
                        round_index=round_idx,
                        sender_id=scenario.building_id,
                        recipient_id="all_occupants",
                        kind=MessageKind.CONFLICT_ALERT,
                        zone_id="all_zones",
                        slot_id=slot.slot_id,
                        proposed_temp_c=0.0,
                        shadow_price=shadow_prices[slot.slot_id],
                        reason=(
                            f"Grid cap pressured at {slot.slot_id}: "
                            f"{slot_power:.2f} kW > cap {slot.building_power_cap_kw:.2f} kW; "
                            f"raised shadow price to {shadow_prices[slot.slot_id]:.2f}."
                        ),
                        provenance_node_ids=(
                            f"grid_cap:{slot.slot_id}",
                            f"slot:{slot.slot_id}",
                        ),
                    )
                )

        # Building counter-proposal messages & precondition alerts
        for t_idx, slot in enumerate(ordered_slots):
            next_slot = ordered_slots[t_idx + 1] if t_idx + 1 < len(ordered_slots) else None
            for zone in zones:
                temp = candidate_temps[zone.zone_id][slot.slot_id]
                occupants = scenario.occupants_in(zone.zone_id, slot.slot_id)
                if not occupants:
                    continue
                mean_pref = sum(o.preferred_temp_c for o in occupants) / len(occupants)
                is_precondition = (
                    next_slot is not None
                    and (
                        next_slot.is_peak
                        or next_slot.building_power_cap_kw < slot.building_power_cap_kw
                    )
                    and temp > mean_pref + 0.2
                )
                msg_kind = (
                    MessageKind.PRECONDITION_REQUEST
                    if is_precondition
                    else MessageKind.BUILDING_COUNTER
                )
                msg_reason = (
                    f"Pre-heating {zone.zone_id} to {temp:.2f}C (above mean pref "
                    f"{mean_pref:.2f}C) before peak/capped slot {next_slot.slot_id}."
                    if is_precondition and next_slot is not None
                    else (
                        f"Counter-proposal {temp:.2f}C for {zone.zone_id}@{slot.slot_id} "
                        f"(tariff={slot.tariff_per_kwh:.2f}, shadow={shadow_prices[slot.slot_id]:.2f})."
                    )
                )
                trace.append(
                    NegotiationMessage(
                        round_index=round_idx,
                        sender_id=scenario.building_id,
                        recipient_id=",".join(o.occupant_id for o in occupants),
                        kind=msg_kind,
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        proposed_temp_c=temp,
                        shadow_price=shadow_prices[slot.slot_id],
                        reason=msg_reason,
                        provenance_node_ids=tuple(
                            sorted(
                                {
                                    f"zone:{zone.zone_id}",
                                    f"slot:{slot.slot_id}",
                                    f"tariff:{slot.slot_id}",
                                    f"grid_cap:{slot.slot_id}",
                                }
                            )
                        ),
                    )
                )

        # Occupant responses
        all_accepted = True
        for zone in zones:
            for slot in ordered_slots:
                hard_int = bounds[(zone.zone_id, slot.slot_id)]
                offered = candidate_temps[zone.zone_id][slot.slot_id]
                for occ in scenario.occupants_in(zone.zone_id, slot.slot_id):
                    key = (occ.occupant_id, zone.zone_id, slot.slot_id)
                    new_prop, accepted, reason = occ_agents[
                        occ.occupant_id
                    ].respond_to_counter(
                        zone_id=zone.zone_id,
                        slot_id=slot.slot_id,
                        offered_temp_c=offered,
                        current_proposal_c=current_proposals[key],
                        shadow_price=shadow_prices[slot.slot_id],
                        cumulative_discomfort=cumulative_discomfort[occ.occupant_id],
                        hard_interval=hard_int,
                    )
                    current_proposals[key] = new_prop
                    if not accepted:
                        all_accepted = False
                    trace.append(
                        NegotiationMessage(
                            round_index=round_idx,
                            sender_id=occ.occupant_id,
                            recipient_id=scenario.building_id,
                            kind=(
                                MessageKind.OCCUPANT_ACCEPT
                                if accepted
                                else MessageKind.OCCUPANT_CONCESSION
                            ),
                            zone_id=zone.zone_id,
                            slot_id=slot.slot_id,
                            proposed_temp_c=new_prop,
                            shadow_price=shadow_prices[slot.slot_id],
                            reason=reason,
                            provenance_node_ids=(
                                f"occupant:{occ.occupant_id}",
                                f"pref:{occ.occupant_id}",
                                f"zone:{zone.zone_id}",
                                f"slot:{slot.slot_id}",
                            ),
                        )
                    )

        # Update cumulative discomfort memory
        for occ_id in sorted(occ_agents):
            occ = occupants_by_id[occ_id]
            d_sum = 0.0
            for zone in zones:
                for slot in ordered_slots:
                    if any(
                        o.occupant_id == occ_id
                        for o in scenario.occupants_in(zone.zone_id, slot.slot_id)
                    ):
                        d_sum += occupant_discomfort_cost(
                            occ, candidate_temps[zone.zone_id][slot.slot_id]
                        )
            cumulative_discomfort[occ_id] = d_sum / max(len(ordered_slots), 1)

        max_delta = float("inf")
        if prev_temps is not None:
            max_delta = max(
                abs(candidate_temps[z.zone_id][s.slot_id] - prev_temps[z.zone_id][s.slot_id])
                for z in zones
                for s in ordered_slots
            )

        best_temps = candidate_temps
        prev_temps = candidate_temps
        violations_now = validate_schedule(scenario, candidate_temps)

        if all_accepted and not violations_now and max_delta < 0.05:
            trace.append(
                NegotiationMessage(
                    round_index=round_idx,
                    sender_id=scenario.building_id,
                    recipient_id="all_occupants",
                    kind=MessageKind.AGREEMENT,
                    zone_id="all_zones",
                    slot_id="all_slots",
                    proposed_temp_c=0.0,
                    shadow_price=0.0,
                    reason=(
                        f"Converged with agreement and 0 hard violations in round {round_idx}."
                    ),
                    provenance_node_ids=(r_node,),
                )
            )
            break

    assert best_temps is not None
    final_temps = building_agent.enforce_building_power_caps(bounds, best_temps)
    violations = validate_schedule(scenario, final_temps)

    if violations:
        post_conflicts: list[ConflictRecord] = []
        for idx, v in enumerate(violations):
            cid = f"conflict:post_solve:{idx}:{v.constraint_id}:{v.slot_id}"
            involved = [f"slot:{v.slot_id}"]
            if v.zone_id is not None:
                involved.append(f"zone:{v.zone_id}")
            if v.kind == ConstraintKind.BUILDING_POWER_CAP:
                involved.append(f"grid_cap:{v.slot_id}")
            record = ConflictRecord(
                conflict_id=cid,
                kind=v.kind,
                zone_id=v.zone_id,
                slot_id=v.slot_id,
                involved_node_ids=tuple(sorted(involved)),
                summary=f"Post-negotiation unresolved violation: {v.detail}",
                relaxation_suggestions=(
                    f"Relax {v.constraint_id} by at least {v.magnitude:.2f}.",
                    "Inspect whether tighter pre-conditioning or a global solver is required.",
                ),
            )
            post_conflicts.append(record)
            graph.add_node(cid, "Conflict", record.summary, record.to_dict())
            for nid in record.involved_node_ids:
                if nid in graph.nodes:
                    graph.add_edge(cid, "CONFLICTS_WITH", nid)
        return _build_infeasible_result(
            scenario=scenario,
            graph=graph,
            conflicts=post_conflicts,
            trace=trace,
            rounds_run=rounds_run,
        )

    # Build Recommendations with explicit categories, reasons, and graph provenance
    recommendations: list[Recommendation] = []
    final_round_node = f"round:{scenario.scenario_id}:{rounds_run}"

    for zone in zones:
        for t_idx, slot in enumerate(ordered_slots):
            temp = final_temps[zone.zone_id][slot.slot_id]
            occupants = scenario.occupants_in(zone.zone_id, slot.slot_id)
            low_b, high_b = bounds[(zone.zone_id, slot.slot_id)]
            low_src, high_src = bound_sources[(zone.zone_id, slot.slot_id)]
            next_slot = ordered_slots[t_idx + 1] if t_idx + 1 < len(ordered_slots) else None

            reasons: list[str] = []
            supporting_constraints: set[str] = set()
            for hc in scenario.hard_constraints:
                if hc.zone_id == zone.zone_id and slot.slot_id in hc.slot_ids:
                    supporting_constraints.add(f"constraint:{hc.constraint_id}")

            at_hard_bound = (
                (abs(temp - low_b) <= 0.05 and any(s.startswith("constraint:") for s in low_src))
                or (abs(temp - high_b) <= 0.05 and any(s.startswith("constraint:") for s in high_src))
            )

            mean_pref = (
                sum(o.preferred_temp_c for o in occupants) / len(occupants)
                if occupants
                else zone.unoccupied_setback_c
            )
            is_precondition = (
                next_slot is not None
                and (
                    next_slot.is_peak
                    or next_slot.building_power_cap_kw < slot.building_power_cap_kw
                )
                and temp > mean_pref + 0.25
            )
            is_dr_setback = (
                (slot.is_peak or shadow_prices[slot.slot_id] > 0.0)
                and bool(occupants)
                and temp < mean_pref - 0.25
            )
            is_shared_conflict = (
                len(occupants) >= 2
                and (
                    max(o.preferred_temp_c for o in occupants)
                    - min(o.preferred_temp_c for o in occupants)
                )
                >= 1.0
            )

            if not occupants:
                category = ActionCategory.UNOCCUPIED_SETBACK
                reasons.append(
                    f"Zone unoccupied at {slot.label}; set to {temp:.2f}C "
                    f"(setback target {zone.unoccupied_setback_c:.1f}C) to conserve energy proxy."
                )
            elif is_precondition and next_slot is not None:
                category = ActionCategory.PRE_CONDITION_BEFORE_PEAK
                reasons.append(
                    f"Pre-conditioned to {temp:.2f}C (above mean preference {mean_pref:.2f}C) "
                    f"ahead of peak/capped slot {next_slot.label} "
                    f"(cap {next_slot.building_power_cap_kw:.1f} kW, tariff {next_slot.tariff_per_kwh:.2f}/kWh)."
                )
            elif is_dr_setback:
                category = ActionCategory.DEMAND_RESPONSE_SETBACK
                reasons.append(
                    f"Demand-response setback to {temp:.2f}C (below mean preference {mean_pref:.2f}C) "
                    f"to respect tariff {slot.tariff_per_kwh:.2f}/kWh and grid cap {slot.building_power_cap_kw:.1f} kW."
                )
            elif at_hard_bound:
                category = ActionCategory.HARD_BOUND_ENFORCED
                reasons.append(
                    f"Setpoint {temp:.2f}C sits at enforced hard bound [{low_b:.2f}, {high_b:.2f}]C."
                )
            elif is_shared_conflict:
                category = ActionCategory.COMPROMISE_SHARED_ZONE
                prefs_str = ", ".join(
                    f"{o.name}={o.preferred_temp_c:.1f}C" for o in occupants
                )
                reasons.append(
                    f"Shared-zone compromise at {temp:.2f}C balancing conflicting preferences ({prefs_str}) "
                    f"inside hard bounds [{low_b:.2f}, {high_b:.2f}]C."
                )
            else:
                category = ActionCategory.MAINTAIN_PREFERRED
                reasons.append(
                    f"Maintained near preferred {mean_pref:.2f}C at {temp:.2f}C "
                    f"within all hard constraints."
                )

            if is_shared_conflict and category != ActionCategory.COMPROMISE_SHARED_ZONE:
                prefs_str = ", ".join(
                    f"{o.name}={o.preferred_temp_c:.1f}C" for o in occupants
                )
                reasons.append(f"Balances shared-zone preferences ({prefs_str}).")
            if supporting_constraints:
                reasons.append(
                    "Active hard constraints: " + ", ".join(sorted(supporting_constraints)) + "."
                )

            rec_id = f"rec:{scenario.scenario_id}:{zone.zone_id}:{slot.slot_id}"
            graph.add_node(
                rec_id,
                "Recommendation",
                f"{zone.zone_id}@{slot.slot_id}: {temp:.2f}C ({category.value})",
                {
                    "zone_id": zone.zone_id,
                    "slot_id": slot.slot_id,
                    "recommended_temp_c": round(temp, 4),
                    "action_category": category.value,
                    "reasons": reasons,
                },
            )
            graph.add_edge(rec_id, "APPLIES_TO_ZONE", f"zone:{zone.zone_id}")
            graph.add_edge(rec_id, "APPLIES_TO_SLOT", f"slot:{slot.slot_id}")
            graph.add_edge(rec_id, "DERIVED_FROM", f"tariff:{slot.slot_id}")
            graph.add_edge(rec_id, "CONSTRAINED_BY", f"grid_cap:{slot.slot_id}")
            if final_round_node in graph.nodes:
                graph.add_edge(rec_id, "PROPOSED_IN", final_round_node)
            if is_precondition and next_slot is not None:
                graph.add_edge(rec_id, "DERIVED_FROM", f"grid_cap:{next_slot.slot_id}")
                graph.add_edge(rec_id, "DERIVED_FROM", f"tariff:{next_slot.slot_id}")
            for occ in occupants:
                graph.add_edge(
                    rec_id,
                    "SUPPORTS",
                    f"occupancy:{occ.occupant_id}:{zone.zone_id}:{slot.slot_id}",
                )
                graph.add_edge(rec_id, "DERIVED_FROM", f"pref:{occ.occupant_id}")
            for c_node in sorted(supporting_constraints):
                if c_node in graph.nodes:
                    graph.add_edge(rec_id, "CONSTRAINED_BY", c_node)

            prov = graph.provenance_trace(rec_id, max_depth=3)
            recommendations.append(
                Recommendation(
                    recommendation_id=rec_id,
                    zone_id=zone.zone_id,
                    slot_id=slot.slot_id,
                    recommended_temp_c=temp,
                    action_category=category,
                    reasons=tuple(reasons),
                    provenance_node_ids=tuple(prov["node_ids"]),
                    provenance_edge_ids=tuple(prov["edge_ids"]),
                )
            )

    metrics = evaluate_schedule_metrics(
        scenario=scenario,
        temperatures=final_temps,
        violations=violations,
        feasible=len(violations) == 0,
        negotiation_rounds=rounds_run,
    )
    result = PolicyResult(
        scenario_id=scenario.scenario_id,
        policy_name=PolicyName.NEGOTIATED_MAS,
        feasible=len(violations) == 0,
        temperatures=final_temps,
        recommendations=tuple(recommendations),
        negotiation_trace=tuple(trace),
        conflicts=(),
        violations=tuple(violations),
        metrics=metrics,
        graph_summary=graph.summary(),
    )
    return result, graph
