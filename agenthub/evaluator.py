"""Automated evaluation harness for RAG, tool calling, and structured outputs."""

import json
from pathlib import Path
import time
from typing import Any, Dict, List

from agenthub.agent import SupportAgent
from agenthub.schemas import validate_agent_response

DEFAULT_CASES_PATH = Path(__file__).resolve().parent.parent / "evals" / "golden_cases.json"


def run_evaluation(
    agent: SupportAgent | None = None,
    cases_path: Path = DEFAULT_CASES_PATH,
) -> Dict[str, Any]:
    runner = agent if agent is not None else SupportAgent()
    cases: List[Dict[str, Any]] = json.loads(cases_path.read_text(encoding="utf-8"))

    results: List[Dict[str, Any]] = []
    passed_count = 0
    schema_ok_count = 0
    retrieval_ok_count = 0
    tool_ok_count = 0

    for case in cases:
        t0 = time.perf_counter()
        response = runner.run(case["query"])
        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        payload = response.to_dict()

        schema_errors = validate_agent_response(payload)
        schema_ok = len(schema_errors) == 0

        cited_ids = [c["doc_id"] for c in payload["citations"]]
        expected_doc = case["expected_doc_id"]
        retrieval_ok = expected_doc in cited_ids

        called_tools = sorted(tc["tool_name"] for tc in payload["tool_calls"])
        expected_tools = sorted(case["expected_tools"])
        tool_ok = called_tools == expected_tools

        action_ok = payload["proposed_action"] == case["expected_action"]
        review_ok = payload["needs_review"] == case["expected_needs_review"]

        passed = all([schema_ok, retrieval_ok, tool_ok, action_ok, review_ok])
        if schema_ok:
            schema_ok_count += 1
        if retrieval_ok:
            retrieval_ok_count += 1
        if tool_ok:
            tool_ok_count += 1
        if passed:
            passed_count += 1

        results.append(
            {
                "id": case["id"],
                "passed": passed,
                "schema_ok": schema_ok,
                "retrieval_ok": retrieval_ok,
                "tool_ok": tool_ok,
                "action_ok": action_ok,
                "review_ok": review_ok,
                "latency_ms": latency_ms,
                "got_action": payload["proposed_action"],
            }
        )

    total = len(cases)
    return {
        "total": total,
        "passed": passed_count,
        "pass_rate": round(passed_count / total, 4) if total else 0.0,
        "schema_validity_rate": round(schema_ok_count / total, 4) if total else 0.0,
        "retrieval_hit_rate": round(retrieval_ok_count / total, 4) if total else 0.0,
        "tool_accuracy_rate": round(tool_ok_count / total, 4) if total else 0.0,
        "cases": results,
    }
