"""CLI entry point for Agent Eval Hub."""

import argparse
import json
from typing import Sequence

from agenthub.agent import SupportAgent
from agenthub.evaluator import run_evaluation
from agenthub.store import ReviewStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agenthub",
        description="Agent Eval Hub - RAG, Tool-Calling Agent, Review Queue & AI Evals",
    )
    parser.add_argument("--db", default="agenthub.db", help="SQLite DB path.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Run the agent on a query and log to review queue.")
    p_ask.add_argument("query", help="User support query.")

    sub.add_parser("queue", help="List agent runs pending human review.")
    sub.add_parser("runs", help="List all recorded agent runs.")

    p_decide = sub.add_parser("decide", help="Approve or reject a pending agent action.")
    p_decide.add_argument("run_id", type=int, help="Run ID.")
    p_decide.add_argument("decision", choices=["approve", "reject"], help="Review decision.")
    p_decide.add_argument("--note", default="", help="Optional reviewer note.")

    sub.add_parser("eval", help="Run the golden AI evaluation suite.")
    sub.add_parser("webhooks", help="List signed outbound webhook events.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    store = ReviewStore(args.db)
    agent = SupportAgent()

    try:
        if args.command == "ask":
            response = agent.run(args.query)
            record = store.record_run(response)
            print(json.dumps({"run_id": record["id"], "review_status": record["review_status"], **response.to_dict()}, indent=2))
        elif args.command == "queue":
            rows = store.list_runs(status="PENDING")
            print(json.dumps(rows, indent=2))
        elif args.command == "runs":
            print(json.dumps(store.list_runs(), indent=2))
        elif args.command == "decide":
            status = "APPROVED" if args.decision == "approve" else "REJECTED"
            updated = store.decide(args.run_id, status, note=args.note)
            print(json.dumps(updated, indent=2))
        elif args.command == "eval":
            report = run_evaluation(agent)
            print(
                f"Eval Summary: {report['passed']}/{report['total']} passed "
                f"({report['pass_rate'] * 100:.1f}%) | "
                f"Schema: {report['schema_validity_rate'] * 100:.0f}% | "
                f"Retrieval@2: {report['retrieval_hit_rate'] * 100:.0f}% | "
                f"Tools: {report['tool_accuracy_rate'] * 100:.0f}%"
            )
            for case in report["cases"]:
                flag = "PASS" if case["passed"] else "FAIL"
                print(f"  [{flag}] {case['id']} -> {case['got_action']} ({case['latency_ms']} ms)")
            return 0 if report["passed"] == report["total"] else 1
        elif args.command == "webhooks":
            print(json.dumps(store.list_webhooks(), indent=2))
        return 0
    except (ValueError, LookupError) as exc:
        print(f"Error: {exc}")
        return 1
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
