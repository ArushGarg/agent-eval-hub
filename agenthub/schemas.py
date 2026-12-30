"""Structured output schemas and runtime validation."""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class ToolCallRecord:
    tool_name: str
    arguments: Dict[str, Any]
    result_summary: str


@dataclass(frozen=True)
class Citation:
    doc_id: str
    title: str
    score: float
    snippet: str


@dataclass
class AgentResponse:
    query: str
    answer: str
    citations: List[Citation] = field(default_factory=list)
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    confidence: float = 0.0
    proposed_action: str = "ANSWER_ONLY"
    needs_review: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_agent_response(payload: Dict[str, Any]) -> List[str]:
    """Validate structured agent output against the required contract."""
    errors: List[str] = []
    required = {
        "query": str,
        "answer": str,
        "citations": list,
        "tool_calls": list,
        "confidence": (int, float),
        "proposed_action": str,
        "needs_review": bool,
    }
    for key, expected_type in required.items():
        if key not in payload:
            errors.append(f"Missing required field '{key}'.")
        elif not isinstance(payload[key], expected_type):
            errors.append(f"Field '{key}' has invalid type {type(payload[key]).__name__}.")

    if "confidence" in payload and isinstance(payload["confidence"], (int, float)):
        if not (0.0 <= float(payload["confidence"]) <= 1.0):
            errors.append("Field 'confidence' must be between 0.0 and 1.0.")

    if "citations" in payload and isinstance(payload["citations"], list):
        for idx, cit in enumerate(payload["citations"]):
            if not isinstance(cit, dict) or not {"doc_id", "title", "score", "snippet"} <= cit.keys():
                errors.append(f"Citation at index {idx} is missing required keys.")

    if "tool_calls" in payload and isinstance(payload["tool_calls"], list):
        for idx, tc in enumerate(payload["tool_calls"]):
            if not isinstance(tc, dict) or not {"tool_name", "arguments", "result_summary"} <= tc.keys():
                errors.append(f"Tool call at index {idx} is missing required keys.")

    if "proposed_action" in payload and isinstance(payload["proposed_action"], str):
        allowed = {"ANSWER_ONLY", "DRAFT_REFUND", "ESCALATE_TICKET"}
        if payload["proposed_action"] not in allowed:
            errors.append(f"Unknown proposed_action '{payload['proposed_action']}'.")

    return errors
