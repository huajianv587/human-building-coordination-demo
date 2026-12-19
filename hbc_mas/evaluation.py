"""Reproducible evaluation harness comparing baselines and negotiated MAS."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .baselines import run_comfort_greedy_baseline, run_energy_first_baseline
from .models import ASSUMPTIONS_AND_LIMITATIONS, PolicyResult
from .negotiation import run_negotiation
from .scenarios import get_scenario_by_id, get_scenarios


def canonical_json(data: Any) -> str:
    """Serialize data as deterministic canonical JSON."""
    return json.dumps(data, sort_keys=True, indent=2, ensure_ascii=True)


def run_evaluation(scenario_ids: list[str] | None = None) -> dict[str, Any]:
    """Run all three policies across selected scenarios and compute a SHA-256 digest."""
    if scenario_ids is None:
        scenarios = get_scenarios()
    else:
        scenarios = [get_scenario_by_id(sid) for sid in scenario_ids]

    comparison_rows: list[dict[str, Any]] = []
    detailed_results: dict[str, dict[str, Any]] = {}

    for scenario in scenarios:
        comfort_res = run_comfort_greedy_baseline(scenario)
        energy_res = run_energy_first_baseline(scenario)
        mas_res, graph = run_negotiation(scenario)

        results: list[PolicyResult] = [comfort_res, energy_res, mas_res]
        detailed_results[scenario.scenario_id] = {
            "scenario": scenario.to_dict(),
            "policies": {res.policy_name.value: res.to_dict() for res in results},
            "graph_summary": graph.summary(),
        }

        for res in results:
            m = res.metrics
            comparison_rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "expected_feasible": scenario.expected_feasible,
                    "policy": res.policy_name.value,
                    "feasible": m["feasible"],
                    "mean_comfort": m["mean_comfort_score"],
                    "min_comfort": m["min_occupant_comfort"],
                    "fairness": m["jain_fairness_index"],
                    "energy_kwh_proxy": m["total_energy_proxy_kwh"],
                    "peak_kw_proxy": m["peak_power_proxy_kw"],
                    "cost_proxy": m["energy_cost_proxy"],
                    "violations": m["hard_constraint_violations"],
                    "rounds": m["negotiation_rounds"],
                }
            )

    core_payload = {
        "prototype_metadata": {
            "name": "tu-delft-human-building-demo",
            "topic": "Multi-Agent Systems for Human-Building Coordination",
            "version": "0.1.0",
            "deterministic_seed_free": True,
            "stdlib_only": True,
            "scenario_count": len(scenarios),
        },
        "assumptions_and_limitations": ASSUMPTIONS_AND_LIMITATIONS,
        "comparison_table": comparison_rows,
        "results": detailed_results,
    }
    digest = hashlib.sha256(canonical_json(core_payload).encode("utf-8")).hexdigest()
    return {
        **core_payload,
        "reproducibility_sha256": digest,
    }


def _fmt_num(value: Any, width: int, decimals: int = 3) -> str:
    if value is None:
        return "N/A".rjust(width)
    return f"{float(value):.{decimals}f}".rjust(width)


def format_comparison_table(report: dict[str, Any]) -> str:
    """Format the evaluation comparison rows as a clean aligned text table."""
    header = (
        f"{'scenario':<27} {'policy':<24} {'feas':<5} "
        f"{'comfort':>7} {'min_c':>6} {'fair':>6} "
        f"{'energy':>7} {'peak':>6} {'cost':>6} {'viol':>4} {'rnd':>3}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for row in report["comparison_table"]:
        feas_str = "yes" if row["feasible"] else "NO"
        lines.append(
            f"{row['scenario_id']:<27} {row['policy']:<24} {feas_str:<5} "
            f"{_fmt_num(row['mean_comfort'], 7)} "
            f"{_fmt_num(row['min_comfort'], 6)} "
            f"{_fmt_num(row['fairness'], 6)} "
            f"{_fmt_num(row['energy_kwh_proxy'], 7, 2)} "
            f"{_fmt_num(row['peak_kw_proxy'], 6, 2)} "
            f"{_fmt_num(row['cost_proxy'], 6, 2)} "
            f"{row['violations']:>4} {row['rounds']:>3}"
        )
    return "\n".join(lines)
