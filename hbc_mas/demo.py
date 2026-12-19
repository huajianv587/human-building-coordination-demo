"""Runnable CLI demo for the TU Delft HBC-MAS synthetic research prototype."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .evaluation import canonical_json, format_comparison_table, run_evaluation
from .negotiation import run_negotiation
from .scenarios import get_scenario_by_id, get_scenarios


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Synthetic, deterministic multi-agent human-building coordination demo "
            "(Python stdlib only; non-validated proxies)."
        )
    )
    parser.add_argument(
        "--scenario",
        default="all",
        help="Scenario ID to run, or 'all' (default: all).",
    )
    parser.add_argument(
        "--show-trace",
        action="store_true",
        help="Print round-by-round negotiation messages.",
    )
    parser.add_argument(
        "--show-provenance",
        action="store_true",
        help="Print recommendations with reasons, conflicts, and graph provenance chains.",
    )
    parser.add_argument(
        "--export-json",
        type=Path,
        default=None,
        help="Write canonical JSON evaluation report (plus graph for single scenario) to PATH.",
    )
    parser.add_argument(
        "--export-dot",
        type=Path,
        default=None,
        help="Write Graphviz DOT representation of a single scenario graph to PATH.",
    )
    parser.add_argument(
        "--verify-reproducibility",
        action="store_true",
        help="Run the evaluation twice and verify byte-identical JSON and SHA-256 hash.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.scenario == "all":
        scenario_ids: list[str] | None = None
        selected_scenarios = get_scenarios()
    else:
        try:
            selected = get_scenario_by_id(args.scenario)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        scenario_ids = [selected.scenario_id]
        selected_scenarios = [selected]

    if args.export_dot is not None and len(selected_scenarios) != 1:
        print(
            "Error: --export-dot requires a single --scenario <scenario_id>.",
            file=sys.stderr,
        )
        return 2

    report = run_evaluation(scenario_ids=scenario_ids)
    print("=== TU Delft PhD Prototype: Multi-Agent Human-Building Coordination ===")
    print("Note: Synthetic data & simplified proxies only (not a validated building/comfort model).")
    print()
    print(format_comparison_table(report))
    print()
    print(f"Reproducibility SHA-256: {report['reproducibility_sha256']}")

    if args.verify_reproducibility:
        report_repeat = run_evaluation(scenario_ids=scenario_ids)
        first_json = canonical_json(report)
        second_json = canonical_json(report_repeat)
        if first_json != second_json:
            print("REPRODUCIBILITY CHECK FAILED: JSON outputs differ.", file=sys.stderr)
            return 1
        print(
            f"Reproducibility check PASSED: two runs byte-identical "
            f"(sha256={report_repeat['reproducibility_sha256']})."
        )

    if args.show_trace or args.show_provenance or args.export_dot is not None:
        for scenario in selected_scenarios:
            mas_result, graph = run_negotiation(scenario)
            if args.show_trace:
                print()
                print(f"--- Negotiation Trace: {scenario.scenario_id} ---")
                if not mas_result.negotiation_trace:
                    print("  (Stopped during hard-bound propagation before negotiation rounds.)")
                for msg in mas_result.negotiation_trace:
                    print(
                        f"  [R{msg.round_index}] {msg.sender_id} -> {msg.recipient_id} "
                        f"({msg.kind.value}, {msg.zone_id}@{msg.slot_id}, "
                        f"T={msg.proposed_temp_c:.2f}C, shadow={msg.shadow_price:.2f}): "
                        f"{msg.reason}"
                    )

            if args.show_provenance:
                print()
                print(f"--- Recommendations & Provenance: {scenario.scenario_id} ---")
                print(
                    f"  Graph summary: {graph.summary()['total_nodes']} nodes, "
                    f"{graph.summary()['total_edges']} edges"
                )
                if mas_result.conflicts:
                    print("  Detected Conflicts:")
                    for c in mas_result.conflicts:
                        print(f"    * {c.conflict_id} [{c.kind.value}]: {c.summary}")
                        print(f"      Involved nodes: {', '.join(c.involved_node_ids)}")
                        for sug in c.relaxation_suggestions:
                            print(f"      Relaxation suggestion: {sug}")
                for rec in mas_result.recommendations:
                    temp_label = (
                        "ESCALATE"
                        if rec.recommended_temp_c is None
                        else f"{rec.recommended_temp_c:.2f}C"
                    )
                    print(
                        f"  * {rec.recommendation_id}: {temp_label} "
                        f"[{rec.action_category.value}]"
                    )
                    for reason in rec.reasons:
                        print(f"      Reason: {reason}")
                    print(
                        graph.format_provenance_text(rec.recommendation_id, max_depth=2)
                    )

            if args.export_dot is not None:
                args.export_dot.parent.mkdir(parents=True, exist_ok=True)
                args.export_dot.write_text(
                    graph.to_dot(graph_name=scenario.scenario_id) + "\n",
                    encoding="utf-8",
                )
                print(f"\nExported DOT graph to: {args.export_dot}")

    if args.export_json is not None:
        export_payload = dict(report)
        if len(selected_scenarios) == 1:
            _, single_graph = run_negotiation(selected_scenarios[0])
            export_payload["graph"] = single_graph.to_dict()
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(
            canonical_json(export_payload) + "\n",
            encoding="utf-8",
        )
        print(f"\nExported canonical JSON report to: {args.export_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
