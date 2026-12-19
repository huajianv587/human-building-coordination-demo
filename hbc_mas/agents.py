"""Cooperative occupant agents and building coordinator agent (deterministic proxies)."""

from __future__ import annotations

from dataclasses import dataclass

from .models import HardConstraint, Occupant, Scenario, TimeSlot, Zone
from .thermal import occupant_discomfort_cost, passive_temp_c, zone_hvac_power_kw


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _local_feasible_interval(
    zone: Zone,
    slots: list[TimeSlot],
    t_idx: int,
    bound: tuple[float, float],
    temps: dict[str, dict[str, float]],
) -> tuple[float, float]:
    """Exact 1D feasible interval for T[z, t] given neighbors T[z, t-1] and T[z, t+1]."""
    low, high = bound
    slot = slots[t_idx]
    prev_temp = (
        zone.initial_temp_c
        if t_idx == 0
        else temps[zone.zone_id][slots[t_idx - 1].slot_id]
    )
    delta_p = zone.max_hvac_power_kw / max(zone.thermal_capacity_kw_per_c, 1e-9)

    # Ramp and HVAC constraints from slot t-1 -> t
    low = max(low, prev_temp - zone.max_ramp_c_per_slot)
    high = min(high, prev_temp + zone.max_ramp_c_per_slot)
    p_prev = passive_temp_c(prev_temp, slot.outdoor_temp_c, zone.envelope_loss_coeff)
    low = max(low, p_prev - delta_p)
    high = min(high, p_prev + delta_p)

    # Ramp and HVAC constraints from slot t -> t+1
    if t_idx + 1 < len(slots):
        next_slot = slots[t_idx + 1]
        next_temp = temps[zone.zone_id][next_slot.slot_id]
        low = max(low, next_temp - zone.max_ramp_c_per_slot)
        high = min(high, next_temp + zone.max_ramp_c_per_slot)

        one_minus_alpha = 1.0 - zone.envelope_loss_coeff
        if one_minus_alpha > 1e-9:
            inv_low = (
                next_temp - delta_p - zone.envelope_loss_coeff * next_slot.outdoor_temp_c
            ) / one_minus_alpha
            inv_high = (
                next_temp + delta_p - zone.envelope_loss_coeff * next_slot.outdoor_temp_c
            ) / one_minus_alpha
            low = max(low, inv_low)
            high = min(high, inv_high)

    return low, high


def _grid_points(low: float, high: float, step: float = 0.1) -> list[float]:
    if high < low - 1e-9:
        return []
    if abs(high - low) <= 1e-9:
        return [low]
    pts: list[float] = [low]
    k = int(low / step) + 1
    while True:
        val = round(k * step, 4)
        if val >= high - 1e-6:
            break
        if val > low + 1e-6:
            pts.append(val)
        k += 1
    pts.append(high)
    return pts


@dataclass
class OccupantAgent:
    """Deterministic bounded-rational cooperative occupant agent."""

    occupant: Occupant
    constraints: tuple[HardConstraint, ...]

    @property
    def occupant_id(self) -> str:
        return self.occupant.occupant_id

    def initial_proposal(
        self,
        zone_id: str,
        slot_id: str,
        hard_interval: tuple[float, float],
    ) -> tuple[float, str]:
        low, high = hard_interval
        proposed = _clamp(self.occupant.preferred_temp_c, low, high)
        if abs(proposed - self.occupant.preferred_temp_c) > 1e-6:
            reason = (
                f"{self.occupant.name} prefers {self.occupant.preferred_temp_c:.1f}C "
                f"in {zone_id}@{slot_id}, clamped to hard interval "
                f"[{low:.2f}, {high:.2f}]C -> {proposed:.2f}C."
            )
        else:
            reason = (
                f"{self.occupant.name} requests preferred {proposed:.2f}C "
                f"in {zone_id}@{slot_id} (tolerance +/-{self.occupant.tolerance_c:.1f}C)."
            )
        return proposed, reason

    def respond_to_counter(
        self,
        zone_id: str,
        slot_id: str,
        offered_temp_c: float,
        current_proposal_c: float,
        shadow_price: float,
        cumulative_discomfort: float,
        hard_interval: tuple[float, float],
        accept_tol_c: float = 0.15,
    ) -> tuple[float, bool, str]:
        """Compute bounded concession toward the building coordinator's offer."""
        low, high = hard_interval
        offered = _clamp(offered_temp_c, low, high)
        gap = offered - current_proposal_c

        if abs(gap) <= accept_tol_c:
            return (
                offered,
                True,
                (
                    f"{self.occupant.name} accepts {offered:.2f}C in "
                    f"{zone_id}@{slot_id} (within {accept_tol_c:.2f}C of proposal "
                    f"{current_proposal_c:.2f}C)."
                ),
            )

        # Fairness memory reduces willingness to concede further when already burdened.
        fairness_factor = 1.0 / (1.0 + 0.5 * cumulative_discomfort)
        price_urgency = 1.0 + 0.4 * max(0.0, shadow_price)
        step_fraction = _clamp(
            self.occupant.flexibility * price_urgency * fairness_factor,
            0.2,
            0.9,
        )
        new_proposal = _clamp(current_proposal_c + step_fraction * gap, low, high)
        accepted = abs(new_proposal - offered) <= accept_tol_c

        if accepted:
            reason = (
                f"{self.occupant.name} accepts {offered:.2f}C in {zone_id}@{slot_id} "
                f"after flexing (flex={self.occupant.flexibility:.2f}, "
                f"shadow={shadow_price:.2f})."
            )
            return offered, True, reason

        reason = (
            f"{self.occupant.name} concedes from {current_proposal_c:.2f}C to "
            f"{new_proposal:.2f}C toward {offered:.2f}C in {zone_id}@{slot_id} "
            f"(flex={self.occupant.flexibility:.2f}, shadow={shadow_price:.2f}, "
            f"cum_discomfort={cumulative_discomfort:.2f})."
        )
        return new_proposal, False, reason


class BuildingAgent:
    """Coordinator agent balancing occupant comfort, energy cost, and hard grid caps."""

    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.ordered_slots = scenario.ordered_slots()
        self.zones = sorted(scenario.zones, key=lambda z: z.zone_id)
        self.shadow_prices: dict[str, float] = {
            slot.slot_id: 0.0 for slot in self.ordered_slots
        }

    def _build_initial_feasible(
        self,
        feasible_bounds: dict[tuple[str, str], tuple[float, float]],
    ) -> dict[str, dict[str, float]]:
        temps: dict[str, dict[str, float]] = {}
        for zone in self.zones:
            temps[zone.zone_id] = {}
            prev_temp = zone.initial_temp_c
            for slot in self.ordered_slots:
                low, high = feasible_bounds[(zone.zone_id, slot.slot_id)]
                delta_p = zone.max_hvac_power_kw / max(
                    zone.thermal_capacity_kw_per_c, 1e-9
                )
                p_prev = passive_temp_c(
                    prev_temp, slot.outdoor_temp_c, zone.envelope_loss_coeff
                )
                step_low = max(
                    low,
                    prev_temp - zone.max_ramp_c_per_slot,
                    p_prev - delta_p,
                )
                step_high = min(
                    high,
                    prev_temp + zone.max_ramp_c_per_slot,
                    p_prev + delta_p,
                )
                occupants = self.scenario.occupants_in(zone.zone_id, slot.slot_id)
                if occupants:
                    seed = sum(o.preferred_temp_c for o in occupants) / len(occupants)
                else:
                    seed = zone.unoccupied_setback_c
                if step_low <= step_high:
                    chosen = _clamp(seed, step_low, step_high)
                else:
                    chosen = _clamp(seed, low, high)
                temps[zone.zone_id][slot.slot_id] = chosen
                prev_temp = chosen
        return temps

    def propose_counter_schedule(
        self,
        feasible_bounds: dict[tuple[str, str], tuple[float, float]],
        current_temps: dict[str, dict[str, float]] | None,
        target_prefs: dict[tuple[str, str, str], float],
        effective_weights: dict[str, float],
        shadow_prices: dict[str, float],
        cap_penalty_weight: float,
        num_sweeps: int = 8,
    ) -> dict[str, dict[str, float]]:
        """Run deterministic coordinate descent on a 0.1C grid within exact 1D bounds."""
        if current_temps is None:
            temps = self._build_initial_feasible(feasible_bounds)
        else:
            temps = {z_id: dict(s_map) for z_id, s_map in current_temps.items()}

        slots = self.ordered_slots
        for _ in range(num_sweeps):
            max_change = 0.0
            for t_idx, slot in enumerate(slots):
                cap_t = slot.building_power_cap_kw
                eff_tariff_t = slot.tariff_per_kwh + shadow_prices.get(slot.slot_id, 0.0)
                next_slot = slots[t_idx + 1] if t_idx + 1 < len(slots) else None

                # Precompute current total slot power for t and t+1
                other_base_t: dict[str, float] = {}
                total_t = 0.0
                for z in self.zones:
                    p_z = zone_hvac_power_kw(
                        z,
                        z.initial_temp_c
                        if t_idx == 0
                        else temps[z.zone_id][slots[t_idx - 1].slot_id],
                        temps[z.zone_id][slot.slot_id],
                        slot.outdoor_temp_c,
                    )
                    other_base_t[z.zone_id] = p_z
                    total_t += p_z

                other_base_next: dict[str, float] = {}
                total_next = 0.0
                if next_slot is not None:
                    for z in self.zones:
                        p_z_next = zone_hvac_power_kw(
                            z,
                            temps[z.zone_id][slot.slot_id],
                            temps[z.zone_id][next_slot.slot_id],
                            next_slot.outdoor_temp_c,
                        )
                        other_base_next[z.zone_id] = p_z_next
                        total_next += p_z_next

                for zone in self.zones:
                    bound = feasible_bounds[(zone.zone_id, slot.slot_id)]
                    low, high = _local_feasible_interval(zone, slots, t_idx, bound, temps)
                    candidates = _grid_points(low, high, step=0.1)
                    if not candidates:
                        continue

                    old_val = temps[zone.zone_id][slot.slot_id]
                    if low - 1e-6 <= old_val <= high + 1e-6:
                        candidates.append(old_val)

                    prev_temp = (
                        zone.initial_temp_c
                        if t_idx == 0
                        else temps[zone.zone_id][slots[t_idx - 1].slot_id]
                    )
                    occupants = self.scenario.occupants_in(zone.zone_id, slot.slot_id)
                    other_power_t = total_t - other_base_t[zone.zone_id]

                    if next_slot is not None:
                        next_temp = temps[zone.zone_id][next_slot.slot_id]
                        other_power_next = total_next - other_base_next[zone.zone_id]
                        cap_next = next_slot.building_power_cap_kw
                        eff_tariff_next = next_slot.tariff_per_kwh + shadow_prices.get(
                            next_slot.slot_id, 0.0
                        )
                    else:
                        next_temp = 0.0
                        other_power_next = 0.0
                        cap_next = 0.0
                        eff_tariff_next = 0.0

                    best_val = old_val
                    best_cost = float("inf")

                    for cand in candidates:
                        # Comfort / unoccupied setback term
                        if occupants:
                            comfort_cost = 0.0
                            for occ in occupants:
                                target_pref = target_prefs.get(
                                    (occ.occupant_id, zone.zone_id, slot.slot_id),
                                    occ.preferred_temp_c,
                                )
                                w = effective_weights.get(
                                    occ.occupant_id, occ.comfort_weight
                                )
                                # Blend true discomfort proxy with gentle pull to current proposal
                                comfort_cost += w * (
                                    1.0
                                    - (
                                        1.0
                                        - occupant_discomfort_cost(occ, cand)
                                        / max(occ.comfort_weight, 1e-9)
                                    )
                                )
                                comfort_cost += 0.08 * w * ((cand - target_pref) ** 2)
                        else:
                            comfort_cost = 0.02 * ((cand - zone.unoccupied_setback_c) ** 2)

                        # Slot t energy & cap penalty
                        p_t = zone_hvac_power_kw(
                            zone, prev_temp, cand, slot.outdoor_temp_c
                        )
                        tot_t = other_power_t + p_t
                        excess_t = max(0.0, tot_t - cap_t)
                        cost = (
                            comfort_cost
                            + eff_tariff_t * p_t
                            + cap_penalty_weight * (excess_t**2)
                        )

                        # Slot t+1 energy & cap penalty (enables emergent pre-conditioning)
                        if next_slot is not None:
                            p_next = zone_hvac_power_kw(
                                zone, cand, next_temp, next_slot.outdoor_temp_c
                            )
                            tot_next = other_power_next + p_next
                            excess_next = max(0.0, tot_next - cap_next)
                            cost += eff_tariff_next * p_next + cap_penalty_weight * (
                                excess_next**2
                            )

                        if cost < best_cost - 1e-12:
                            best_cost = cost
                            best_val = cand

                    if best_val != old_val:
                        new_p_t = zone_hvac_power_kw(
                            zone, prev_temp, best_val, slot.outdoor_temp_c
                        )
                        total_t = other_power_t + new_p_t
                        other_base_t[zone.zone_id] = new_p_t
                        if next_slot is not None:
                            new_p_next = zone_hvac_power_kw(
                                zone, best_val, next_temp, next_slot.outdoor_temp_c
                            )
                            total_next = other_power_next + new_p_next
                            other_base_next[zone.zone_id] = new_p_next
                        max_change = max(max_change, abs(best_val - old_val))
                        temps[zone.zone_id][slot.slot_id] = best_val

            if max_change < 1e-6:
                break

        return temps

    def _slot_total_power(
        self,
        temps: dict[str, dict[str, float]],
        t_idx: int,
    ) -> float:
        slot = self.ordered_slots[t_idx]
        total = 0.0
        for z in self.zones:
            prev_temp = (
                z.initial_temp_c
                if t_idx == 0
                else temps[z.zone_id][self.ordered_slots[t_idx - 1].slot_id]
            )
            total += zone_hvac_power_kw(
                z, prev_temp, temps[z.zone_id][slot.slot_id], slot.outdoor_temp_c
            )
        return total

    def _zone_flex_priority(self, zone: Zone, slot_id: str) -> float:
        """Lower score => adjust this zone first when shedding power."""
        occupants = self.scenario.occupants_in(zone.zone_id, slot_id)
        if not occupants:
            return 0.0
        return sum(o.comfort_weight * (1.0 - o.flexibility) for o in occupants) / len(
            occupants
        )

    def enforce_building_power_caps(
        self,
        feasible_bounds: dict[tuple[str, str], tuple[float, float]],
        temps: dict[str, dict[str, float]],
        max_passes: int = 24,
        tol: float = 1e-6,
    ) -> dict[str, dict[str, float]]:
        """Deterministic continuous refinement to eliminate residual power-cap excess."""
        refined = {z_id: dict(s_map) for z_id, s_map in temps.items()}
        slots = self.ordered_slots

        for pass_idx in range(max_passes):
            any_excess = False
            any_progress = False
            # On later passes, allow shedding slot t even if slot t+1 is also over cap,
            # breaking discretization deadlocks along chained capped/pre-heated slots.
            strict_next_cap = pass_idx < 4
            for t_idx, slot in enumerate(slots):
                excess = self._slot_total_power(refined, t_idx) - slot.building_power_cap_kw
                if excess <= tol:
                    continue
                any_excess = True

                # Step 1: Adjust zones directly in slot t toward passive_temp_c.
                ordered_zones = sorted(
                    self.zones,
                    key=lambda z: (self._zone_flex_priority(z, slot.slot_id), z.zone_id),
                )
                for zone in ordered_zones:
                    if excess <= tol:
                        break
                    prev_temp = (
                        zone.initial_temp_c
                        if t_idx == 0
                        else refined[zone.zone_id][slots[t_idx - 1].slot_id]
                    )
                    curr_temp = refined[zone.zone_id][slot.slot_id]
                    p_passive = passive_temp_c(
                        prev_temp, slot.outdoor_temp_c, zone.envelope_loss_coeff
                    )
                    diff = curr_temp - p_passive
                    if abs(diff) <= 1e-9:
                        continue

                    bound = feasible_bounds[(zone.zone_id, slot.slot_id)]
                    low, high = _local_feasible_interval(zone, slots, t_idx, bound, refined)
                    needed_delta_t = (excess + 1e-3) / max(
                        zone.thermal_capacity_kw_per_c, 1e-9
                    )

                    if diff > 0:
                        target = max(p_passive, curr_temp - needed_delta_t, low)
                    else:
                        target = min(p_passive, curr_temp + needed_delta_t, high)

                    # Avoid pushing slot t+1 above its cap during the strict initial passes.
                    if strict_next_cap and t_idx + 1 < len(slots):
                        next_slot = slots[t_idx + 1]
                        next_cap = next_slot.building_power_cap_kw
                        old_p_next = zone_hvac_power_kw(
                            zone,
                            curr_temp,
                            refined[zone.zone_id][next_slot.slot_id],
                            next_slot.outdoor_temp_c,
                        )
                        new_p_next = zone_hvac_power_kw(
                            zone,
                            target,
                            refined[zone.zone_id][next_slot.slot_id],
                            next_slot.outdoor_temp_c,
                        )
                        other_next = self._slot_total_power(refined, t_idx + 1) - old_p_next
                        if other_next + new_p_next > next_cap + tol:
                            alpha_lo, alpha_hi = 0.0, 1.0
                            for _ in range(24):
                                mid = 0.5 * (alpha_lo + alpha_hi)
                                cand = curr_temp + mid * (target - curr_temp)
                                p_n = zone_hvac_power_kw(
                                    zone,
                                    cand,
                                    refined[zone.zone_id][next_slot.slot_id],
                                    next_slot.outdoor_temp_c,
                                )
                                if other_next + p_n <= next_cap + tol:
                                    alpha_lo = mid
                                else:
                                    alpha_hi = mid
                            target = curr_temp + alpha_lo * (target - curr_temp)

                    old_p = zone_hvac_power_kw(
                        zone, prev_temp, curr_temp, slot.outdoor_temp_c
                    )
                    new_p = zone_hvac_power_kw(
                        zone, prev_temp, target, slot.outdoor_temp_c
                    )
                    if new_p < old_p - 1e-12:
                        refined[zone.zone_id][slot.slot_id] = target
                        any_progress = True
                        excess = (
                            self._slot_total_power(refined, t_idx)
                            - slot.building_power_cap_kw
                        )

                # Step 2: Pre-condition slot t-1 using its power-cap slack if slot t still exceeds cap.
                if excess > tol and t_idx > 0:
                    prev_slot = slots[t_idx - 1]
                    slack_prev = (
                        prev_slot.building_power_cap_kw
                        - self._slot_total_power(refined, t_idx - 1)
                    )
                    for zone in sorted(self.zones, key=lambda z: z.zone_id):
                        if excess <= tol or slack_prev <= tol:
                            break
                        one_minus_alpha = 1.0 - zone.envelope_loss_coeff
                        if one_minus_alpha <= 1e-9:
                            continue
                        curr_t = refined[zone.zone_id][slot.slot_id]
                        prev_t = refined[zone.zone_id][prev_slot.slot_id]
                        p_passive = passive_temp_c(
                            prev_t, slot.outdoor_temp_c, zone.envelope_loss_coeff
                        )
                        if abs(curr_t - p_passive) <= 1e-9:
                            continue
                        direction = 1.0 if curr_t > p_passive else -1.0
                        prev_bound = feasible_bounds[(zone.zone_id, prev_slot.slot_id)]
                        p_low, p_high = _local_feasible_interval(
                            zone, slots, t_idx - 1, prev_bound, refined
                        )
                        prev_prev = (
                            zone.initial_temp_c
                            if t_idx - 1 == 0
                            else refined[zone.zone_id][slots[t_idx - 2].slot_id]
                        )
                        old_p_prev = zone_hvac_power_kw(
                            zone, prev_prev, prev_t, prev_slot.outdoor_temp_c
                        )
                        limit = p_high if direction > 0 else p_low
                        max_delta = abs(limit - prev_t)
                        if max_delta <= 1e-9:
                            continue

                        best_prev = prev_t
                        lo_s, hi_s = 0.0, 1.0
                        for _ in range(28):
                            mid = 0.5 * (lo_s + hi_s)
                            cand_prev = prev_t + mid * (limit - prev_t)
                            new_p_prev = zone_hvac_power_kw(
                                zone, prev_prev, cand_prev, prev_slot.outdoor_temp_c
                            )
                            if new_p_prev - old_p_prev <= slack_prev + tol:
                                best_prev = cand_prev
                                lo_s = mid
                            else:
                                hi_s = mid

                        old_p_t = zone_hvac_power_kw(
                            zone, prev_t, curr_t, slot.outdoor_temp_c
                        )
                        new_p_t = zone_hvac_power_kw(
                            zone, best_prev, curr_t, slot.outdoor_temp_c
                        )
                        if new_p_t < old_p_t - 1e-12:
                            refined[zone.zone_id][prev_slot.slot_id] = best_prev
                            any_progress = True
                            excess = (
                                self._slot_total_power(refined, t_idx)
                                - slot.building_power_cap_kw
                            )
                            slack_prev = (
                                prev_slot.building_power_cap_kw
                                - self._slot_total_power(refined, t_idx - 1)
                            )

            if not any_excess:
                break
            if not any_progress and not strict_next_cap:
                break

        def _is_schedule_feasible(candidate: dict[str, dict[str, float]]) -> bool:
            for t_idx, slot in enumerate(slots):
                if (
                    self._slot_total_power(candidate, t_idx)
                    > slot.building_power_cap_kw + tol
                ):
                    return False
            for zone in self.zones:
                prev_t = zone.initial_temp_c
                for slot in slots:
                    low, high = feasible_bounds[(zone.zone_id, slot.slot_id)]
                    val = candidate[zone.zone_id][slot.slot_id]
                    if val < low - tol or val > high + tol:
                        return False
                    if abs(val - prev_t) > zone.max_ramp_c_per_slot + tol:
                        return False
                    if (
                        zone_hvac_power_kw(zone, prev_t, val, slot.outdoor_temp_c)
                        > zone.max_hvac_power_kw + tol
                    ):
                        return False
                    prev_t = val
            return True

        # Return the cleanest rounded schedule (2 -> 4 -> 6 decimals, else unrounded)
        # that preserves full constraint feasibility.
        for decimals in (2, 4, 6):
            candidate = {
                z_id: {s_id: round(val, decimals) for s_id, val in s_map.items()}
                for z_id, s_map in refined.items()
            }
            if _is_schedule_feasible(candidate):
                return candidate
        return refined
