# Multi-Agent Systems for Human-Building Coordination (Synthetic Prototype)

A small, deterministic, Python standard-library-only research prototype exploring the TU Delft PhD topic **"Multi-Agent Systems for Human-Building Coordination."**

It models occupant agents and a building coordinator agent negotiating thermal comfort, energy-proxy costs, and hard physical/policy constraints across discrete time slots. Every fact, preference, hard constraint, conflict, negotiation round, and recommendation is stored in an explicit, inspectable directed property graph with traceable provenance.

> **Important Disclaimer — Scope, Proxies, and Limitations**
>
> - **Synthetic fixtures only:** All buildings, zones, occupants, occupancy schedules, outdoor temperatures, tariffs, and grid power caps are hand-crafted synthetic scenarios. No real building telemetry, personal data, or external datasets are used.
> - **Not a validated building model:** Thermal drift and HVAC power are simplified 1R1C-inspired linear proxies (details below). They omit solar/internal gains, humidity, latent loads, ventilation, HVAC COP/part-load curves, and inter-zone heat transfer. This is **not** an EnergyPlus or Modelica simulator.
> - **Not a learned or empirically validated comfort model:** Occupant comfort uses a piecewise-quadratic distance-from-preferred-temperature proxy on `[0, 1]`. It omits PMV/PPD parameters (metabolic rate, clothing, radiant temperature, air speed), human adaptation, and learned/stochastic preferences.
> - **Cooperative, non-strategic agents:** Agents follow deterministic bounded-rational concession rules with fairness memory and coordinate-descent counter-proposals with dual scarcity prices. Strategic gaming, deception, and reinforcement learning are out of scope.
> - **Heuristic solver:** Hard-bound propagation is exact for local static intersections and forward/backward 1D temporal reachability, and uses a per-slot lower-bound check for building power caps. Schedule synthesis uses discrete coordinate descent (`0.1°C` grid) followed by continuous cap-enforcement refinement, not a global MILP/NLP solver. Rare tightly coupled multi-slot power-cap instances could remain unresolved even if a global solution exists.
> - **Fairness metric:** Jain's fairness index is computed over per-occupant mean comfort scores strictly as an illustrative indicator, not a normative policy recommendation.
> - **Authorship & review note:** This is an AI-assisted synthetic technical prototype prepared locally for independent inspection prior to any publication, GitHub push, or CV wording. It does not represent peer-reviewed, field-validated, or independently authored production research.

---

## Repository Structure

```text
tu-delft-human-building-demo/
├── hbc_mas/
│   ├── __init__.py       # Package exports
│   ├── models.py         # Enums, frozen dataclasses, ASSUMPTIONS_AND_LIMITATIONS
│   ├── thermal.py        # Thermal/energy/comfort proxies, Jain fairness, validation, metrics
│   ├── graph.py          # Explicit CoordinationGraph, provenance traversal, JSON & DOT export
│   ├── agents.py         # OccupantAgent (bounded concession) & BuildingAgent (coordinator)
│   ├── negotiation.py    # Hard-bound propagation, conflict detection, multi-round negotiation
│   ├── baselines.py      # comfort_greedy_baseline & energy_first_baseline
│   ├── scenarios.py      # 5 deterministic synthetic scenarios (3 feasible, 2 infeasible)
│   ├── evaluation.py     # Reproducible evaluation runner, table formatter, SHA-256 digest
│   └── demo.py           # argparse CLI demo
├── tests/
│   ├── __init__.py
│   ├── test_graph_provenance.py
│   ├── test_negotiation_and_conflicts.py
│   ├── test_infeasibility.py
│   └── test_reproducibility.py
├── .gitignore
└── README.md
```

Requirements: **Python 3** standard library only (tested locally on Python 3.15.0). No downloads, third-party packages, credentials, or external services.

---

## Synthetic Proxy Equations

Each time slot represents 1 hour (so kW proxy equals kWh proxy per slot).

1. **Passive thermal drift proxy:**
   `T_passive(t) = T(t-1) + alpha * (T_out(t) - T(t-1))`
2. **HVAC power proxy (kW):**
   `P_hvac(t) = C * |T(t) - T_passive(t)|`
3. **Comfort proxy (`[0, 1]`):**
   For distance `d = |T - T_pref|` and tolerance `tol`:
   - If `d <= tol`: `1.0 - 0.15 * (d / tol)^2`
   - Else: `max(0.0, 0.85 - 0.25 * (d - tol) - 0.05 * (d - tol)^2)`
4. **Fairness proxy (Jain's index):**
   `(sum_i x_i)^2 / (n * sum_i x_i^2)` over per-occupant mean comfort scores across occupied slots.

---

## Explicit Coordination Graph Schema

`CoordinationGraph` (`hbc_mas/graph.py`) stores typed nodes and directed relations with deterministic IDs:

- **Node types:** `Building`, `Zone`, `TimeSlot`, `Occupant`, `OccupancyFact`, `Preference`, `HardConstraint`, `TariffSignal`, `GridCap`, `NegotiationRound`, `Recommendation`, `Conflict`
- **Relations:** `HAS_ZONE`, `HAS_SLOT`, `FOLLOWS_SLOT`, `OCCUPIES_ZONE`, `OCCUPIES_SLOT`, `HAS_OCCUPANCY`, `HAS_PREFERENCE`, `IMPOSES_CONSTRAINT`, `APPLIES_TO_ZONE`, `APPLIES_TO_SLOT`, `HAS_TARIFF`, `HAS_GRID_CAP`, `CONFLICTS_WITH`, `DERIVED_FROM`, `CONSTRAINED_BY`, `SUPPORTS`, `PROPOSED_IN`

`graph.provenance_trace(node_id)` walks outgoing provenance relations (`DERIVED_FROM`, `CONSTRAINED_BY`, `SUPPORTS`, `CONFLICTS_WITH`, `APPLIES_TO_ZONE`, `APPLIES_TO_SLOT`, `PROPOSED_IN`) so every recommendation or escalation links back to the exact facts, preferences, tariffs, grid caps, hard constraints, negotiation round, or conflict records that produced it.

---

## Policies and Synthetic Scenarios

**Policies:**
- `comfort_greedy_baseline`: Sets occupied zones to the mean preferred temperature (clamped only to building safety bounds) and unoccupied zones to setback. Ignores tariffs, power caps, ramp limits, and non-safety hard constraints.
- `energy_first_baseline`: Tracks passive thermal drift clamped to building safety, ramp, and per-zone HVAC limits. Ignores occupant preferences and occupant/equipment hard constraints.
- `negotiated_mas`: Propagates static and temporal hard bounds (detecting and escalating infeasible conflicts before negotiating), then runs multi-round negotiation between `OccupantAgent` instances and `BuildingAgent` using dual scarcity shadow prices, fairness-memory weighting, lookahead pre-conditioning, and continuous cap-enforcement refinement.

**Deterministic Scenarios (`hbc_mas/scenarios.py`):**
1. `shared_zone_conflict` (feasible): Two occupants share a design studio with conflicting preferences (`19.5°C` vs `23.0°C`) and overlapping hard bounds (`[20.5, 22.0]°C`).
2. `peak_demand_response` (feasible): Two cold-weather zones face a peak tariff (`0.45/kWh`) and tight `5.5 kW` power cap during `12:00-14:00`. Pre-heating at `11:00` avoids peak cap violations.
3. `hard_constraint_priority` (feasible): A precision optics lab with strict `[21.5, 22.5]°C` equipment bounds shares a capped feeder (`6.0 kW` / `5.8 kW`) with a flexible open office during `11:00-13:00`.
4. `infeasible_occupant_clash` (infeasible): Shared meeting room during `10:00-12:00` has contradictory hard bounds (`>= 23.0°C` vs `<= 20.5°C`).
5. `infeasible_power_cap` (infeasible): Two cold-weather zones with `>= 21.0°C` hard heating floors face a `3.0 kW` emergency grid cap at `11:00-12:00` (and infeasible early-slot heating caps under initial conditions).

---

## Commands

Run from this directory (`tu-delft-human-building-demo`):

```bash
# 1. Run all automated tests (11 tests: graph/provenance, negotiation, infeasibility, reproducibility)
python3 -m unittest discover -s tests -v

# 2. Run the full evaluation across all 5 scenarios & verify byte-identical reproducibility
python3 -m hbc_mas.demo --verify-reproducibility

# 3. Inspect negotiation rounds and graph provenance for peak demand response
python3 -m hbc_mas.demo --scenario peak_demand_response --show-trace --show-provenance

# 4. Inspect conflict escalation and relaxation suggestions for an infeasible scenario
python3 -m hbc_mas.demo --scenario infeasible_power_cap --show-provenance
python3 -m hbc_mas.demo --scenario infeasible_occupant_clash --show-provenance

# 5. Optional: export canonical JSON report (+ graph) or Graphviz DOT for a single scenario
python3 -m hbc_mas.demo --scenario peak_demand_response --export-json out/peak.json --export-dot out/peak.dot
```

---

## Verified Local Results

All outputs below were produced directly by running the commands above on Python 3.15.0.

### Automated Tests (`python3 -m unittest discover -s tests -v`)

```text
Ran 11 tests in 0.188s

OK
```

### Evaluation Comparison (`python3 -m hbc_mas.demo --verify-reproducibility`)

```text
=== TU Delft PhD Prototype: Multi-Agent Human-Building Coordination ===
Note: Synthetic data & simplified proxies only (not a validated building/comfort model).

scenario                    policy                   feas  comfort  min_c   fair  energy   peak   cost viol rnd
---------------------------------------------------------------------------------------------------------------
shared_zone_conflict        comfort_greedy_baseline  yes     0.634  0.634  1.000   14.80   3.25   2.90    0   0
shared_zone_conflict        energy_first_baseline    NO      0.060  0.000  0.500    4.74   1.40   1.00    6   0
shared_zone_conflict        negotiated_mas           yes     0.626  0.441  0.962   15.38   3.70   2.99    0   5
peak_demand_response        comfort_greedy_baseline  NO      1.000  1.000  1.000   52.25  10.50  12.94    2   0
peak_demand_response        energy_first_baseline    NO      0.000  0.000  0.000   28.25   6.00   7.69   13   0
peak_demand_response        negotiated_mas           yes     0.869  0.514  1.000   51.35  10.78  11.00    0   8
hard_constraint_priority    comfort_greedy_baseline  NO      1.000  1.000  1.000   49.62   8.75  11.61    2   0
hard_constraint_priority    energy_first_baseline    NO      0.015  0.000  0.500   25.38   5.50   6.25    9   0
hard_constraint_priority    negotiated_mas           yes     0.869  0.471  0.988   45.66  10.00  10.12    0  12
infeasible_occupant_clash   comfort_greedy_baseline  NO      0.259  0.259  1.000   10.50   5.75   2.04    7   0
infeasible_occupant_clash   energy_first_baseline    NO      0.015  0.000  0.500    2.56   1.40   0.48    2   0
infeasible_occupant_clash   negotiated_mas           NO        N/A    N/A    N/A     N/A    N/A    N/A    0   0
infeasible_power_cap        comfort_greedy_baseline  NO      1.000  1.000  1.000   71.12  20.72  19.35    4   0
infeasible_power_cap        energy_first_baseline    NO      0.000  0.000  0.000   40.88  11.76  11.94    9   0
infeasible_power_cap        negotiated_mas           NO        N/A    N/A    N/A     N/A    N/A    N/A    0   0

Reproducibility SHA-256: 0c8a019c7cd90ea847a0f2fd59f00e1184e6a239f8ba1b50f4dba3ab84ddd83a
Reproducibility check PASSED: two runs byte-identical (sha256=0c8a019c7cd90ea847a0f2fd59f00e1184e6a239f8ba1b50f4dba3ab84ddd83a).
```

Key observations from the synthetic comparison (proxies only):
- On `shared_zone_conflict`, both `comfort_greedy_baseline` and `negotiated_mas` satisfy hard bounds (`viol=0`), while `energy_first_baseline` violates hard bounds (`viol=6`). Because `negotiated_mas` weights Priya higher (`1.5` vs `1.0`) and includes energy tariff terms, it produces slightly different fairness (`0.962` vs `1.000`) and comfort (`0.626` vs `0.634`) than the unweighted midpoint baseline.
- On `peak_demand_response`, `comfort_greedy_baseline` achieves `comfort=1.000` only by violating the `5.5 kW` peak cap (`viol=2`), and `energy_first_baseline` violates hard comfort floors (`viol=13`). `negotiated_mas` pre-conditions before peak, achieving `viol=0`, `comfort=0.869`, `fair=1.000`, and lower energy cost proxy (`11.00` vs `12.94`).
- On `hard_constraint_priority`, `comfort_greedy_baseline` violates the feeder power cap (`viol=2`), and `energy_first_baseline` violates the precision lab equipment bounds (`viol=9`). `negotiated_mas` satisfies both (`viol=0`, `comfort=0.869`, `fair=0.988`).
- On both infeasible scenarios, `negotiated_mas` stops during hard-bound propagation (`rnd=0`), refuses to emit an invalid schedule (`feas=NO`, `N/A` metrics), and records explicit `Conflict` nodes with relaxation suggestions.

### Example: Pre-Conditioning Provenance (`peak_demand_response`)

```text
rec:peak_demand_response:zone_office_north:slot_2 22.90C pre_condition_before_peak
  Reason: Pre-conditioned to 22.90C (above mean preference 21.50C) ahead of peak/capped slot 12:00-13:00 (cap 5.5 kW, tariff 0.45/kWh).
  Reason: Active hard constraints: constraint:hc_north_floor.
Recommendation rec:peak_demand_response:zone_office_north:slot_2: zone_office_north@slot_2: 22.90C (pre_condition_before_peak)
  - rec:peak_demand_response:zone_office_north:slot_2 --[APPLIES_TO_SLOT]--> slot:slot_2 (TimeSlot: 11:00-12:00)
  - rec:peak_demand_response:zone_office_north:slot_2 --[APPLIES_TO_ZONE]--> zone:zone_office_north (Zone: North Office)
  - rec:peak_demand_response:zone_office_north:slot_2 --[CONSTRAINED_BY]--> constraint:hc_north_floor (HardConstraint: North Office comfort floor >= 19.0C and ceiling <= 25.0C.)
  - rec:peak_demand_response:zone_office_north:slot_2 --[CONSTRAINED_BY]--> grid_cap:slot_2 (GridCap: 11:00-12:00 cap 12.00 kW)
  - rec:peak_demand_response:zone_office_north:slot_2 --[DERIVED_FROM]--> grid_cap:slot_3 (GridCap: 12:00-13:00 cap 5.50 kW)
  - rec:peak_demand_response:zone_office_north:slot_2 --[DERIVED_FROM]--> pref:occ_ben (Preference: Ben prefers 21.5C (+/-1.0C))
  - rec:peak_demand_response:zone_office_north:slot_2 --[DERIVED_FROM]--> tariff:slot_2 (TariffSignal: 11:00-12:00 tariff 0.15/kWh)
  - rec:peak_demand_response:zone_office_north:slot_2 --[DERIVED_FROM]--> tariff:slot_3 (TariffSignal: 12:00-13:00 tariff 0.45/kWh)
  - rec:peak_demand_response:zone_office_north:slot_2 --[PROPOSED_IN]--> round:peak_demand_response:8 (NegotiationRound: Round 8: Building counter & occupant response)
  - rec:peak_demand_response:zone_office_north:slot_2 --[SUPPORTS]--> occupancy:occ_ben:zone_office_north:slot_2 (OccupancyFact: occ_ben in zone_office_north @ slot_2)
```

### Example: Detected Conflicts (Infeasible Scenarios)

From `infeasible_occupant_clash`:
```text
conflict:static:zone_meeting_room:slot_1 [occupant_thermal]: Direct hard-bound clash in zone_meeting_room at slot_1: minimum 23.00C exceeds maximum 20.50C (gap 2.50C).
  Involved: constraint:hc_archive_max, constraint:hc_medical_min, slot:slot_1, zone:zone_meeting_room
  Suggest: Relax one of the conflicting bounds by at least 2.50C.
```

From `infeasible_power_cap`:
```text
conflict:power_cap:slot_0 [building_power_cap]: Building power cap infeasible at slot_0: minimum achievable power 17.92 kW exceeds cap 12.00 kW (shortfall 5.92 kW).
  Involved nodes: constraint:hc_clinic_min, constraint:hc_lab_min, grid_cap:slot_0, slot:slot_0, zone:zone_clinic, zone:zone_lab
  Relaxation suggestion: Raise building_power_cap_kw at slot_0 by at least 5.92 kW.
conflict:power_cap:slot_1 [building_power_cap]: Building power cap infeasible at slot_1: minimum achievable power 14.00 kW exceeds cap 12.00 kW (shortfall 2.00 kW).
  Involved nodes: constraint:hc_clinic_min, constraint:hc_lab_min, grid_cap:slot_1, slot:slot_1, zone:zone_clinic, zone:zone_lab
  Relaxation suggestion: Raise building_power_cap_kw at slot_1 by at least 2.00 kW.
conflict:power_cap:slot_2 [building_power_cap]: Building power cap infeasible at slot_2: minimum achievable power 10.08 kW exceeds cap 3.00 kW (shortfall 7.08 kW).
  Involved nodes: constraint:hc_clinic_min, constraint:hc_lab_min, grid_cap:slot_2, slot:slot_2, zone:zone_clinic, zone:zone_lab
  Relaxation suggestion: Raise building_power_cap_kw at slot_2 by at least 7.08 kW.
```
