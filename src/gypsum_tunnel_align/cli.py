"""Command-line interface for gypsum_tunnel_align demo, benchmark, fault-replay, and server."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from gypsum_tunnel_align.board_batch_replay.api import (
    run_fault_replay,
    run_scaling_benchmark,
)
from gypsum_tunnel_align.changeover_adjudicator.api import ChangeoverPolicy
from gypsum_tunnel_align.deck_board_ingest.api import make_synthetic_mixed_grade_samples
from gypsum_tunnel_align.http_api import make_http_server
from gypsum_tunnel_align.orchestrator import GypsumTunnelOrchestrator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gypsum_tunnel_align",
        description="Multi-deck fiber-gypsum steam drying tunnel batch-invariant aggregator",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_p = sub.add_parser("demo", help="Run end-to-end synthetic tunnel demo")
    demo_p.add_argument("--seed", type=int, default=9909, help="Deterministic RNG seed")
    demo_p.add_argument("--db", type=str, default=":memory:", help="SQLite checkpoint path")

    bench_p = sub.add_parser("bench", help="Run streaming O(N) throughput and memory benchmark")
    bench_p.add_argument("--items", type=int, default=800, help="Total board samples to stream")
    bench_p.add_argument("--batches", type=int, default=8, help="Number of streaming batches")
    bench_p.add_argument("--seed", type=int, default=9909, help="Deterministic RNG seed")

    fault_p = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode batch parity, watermark gating, locking, retraction, and rollback",
    )
    fault_p.add_argument("--seed", type=int, default=9909, help="Deterministic RNG seed")

    serve_p = sub.add_parser("serve", help="Start pure-stdlib HTTP alignment API server")
    serve_p.add_argument("--host", type=str, default="0.0.0.0", help="Bind host")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument("--db", type=str, default=":memory:", help="SQLite WAL path")

    changeover_p = sub.add_parser(
        "changeover",
        help="Run a mixed-grade changeover trial and adjudicate a strategy",
    )
    changeover_p.add_argument("--seed", type=int, default=9909, help="Deterministic RNG seed")
    changeover_p.add_argument("--count", type=int, default=32, help="Mixed-grade board samples to simulate")
    changeover_p.add_argument("--from-grade", type=str, default="std", help="Grade being phased out")
    changeover_p.add_argument("--to-grade", type=str, default="highdensity", help="Grade being phased in")
    changeover_p.add_argument("--max-waste", type=int, default=8, help="Maximum scrapped boards allowed")
    changeover_p.add_argument("--db", type=str, default=":memory:", help="SQLite checkpoint path")

    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Parse arguments and execute the requested subcommand, returning (exit_code, payload)."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        orch = GypsumTunnelOrchestrator(db_path=args.db)
        try:
            payload = orch.run_demo(seed=args.seed)
            return (0, payload)
        finally:
            orch.close()

    if args.command == "bench":
        res = run_scaling_benchmark(
            total_items=args.items,
            batch_count=args.batches,
            seed=args.seed,
        )
        return (0, res.to_dict())

    if args.command in ("fault-replay", "fuzz"):
        rep = run_fault_replay(seed=args.seed)
        return (0 if rep.all_passed else 1, rep.to_dict())

    if args.command == "changeover":
        orch = GypsumTunnelOrchestrator(db_path=args.db)
        try:
            samples = make_synthetic_mixed_grade_samples(count=args.count, seed=args.seed)
            policy = ChangeoverPolicy(max_waste_boards=args.max_waste)
            trial = orch.run_changeover_trial(
                samples,
                from_grade=args.from_grade,
                to_grade=args.to_grade,
                changeover_key=f"changeover-{args.seed}",
                seed=args.seed,
                policy=policy,
            )
            decision = trial["decision"]
            payload = {
                "status": trial["status"],
                "changeover_key": trial["changeover_key"],
                "active_rule_version": trial["active_rule_version"],
                "chosen_strategy": decision["chosen_strategy"],
                "feasible": decision["feasible"],
                "rationale": decision["rationale"],
                "mixed_batch_invariance_passed": trial["mixed_batch_invariance"]["passed"],
                "live_steam_untouched": trial["live_steam_untouched"],
                "rollback_reproducible": trial["replay"]["reproducible"],
                "evidence_digest": decision["evidence_digest"],
                "candidates": [
                    {
                        "strategy": c["strategy"],
                        "feasible": c["feasible"],
                        "waste_board_count": c["metrics"]["waste_board_count"],
                        "changeover_duration_sec": c["metrics"]["changeover_duration_sec"],
                        "grade_acceptances": [
                            {
                                "grade_id": g["grade_id"],
                                "passed": g["passed"],
                                "pass_rate": g["pass_rate"],
                                "failure_reasons": g["failure_reasons"],
                            }
                            for g in c["grade_acceptances"]
                        ],
                    }
                    for c in decision["candidates"]
                ],
            }
            return (0 if decision["feasible"] else 1, payload)
        finally:
            orch.close()

    if args.command == "serve":
        orch = GypsumTunnelOrchestrator(db_path=args.db)
        server = make_http_server(args.host, args.port, orch)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            orch.close()
        return (0, None)

    return (2, {"error": f"Unknown command: {args.command}"})


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload is not None:
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main())
