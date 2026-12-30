"""Tool-calling support agent with structured outputs and human-review routing."""

from typing import List

from agenthub.retriever import HybridRetriever
from agenthub.schemas import AgentResponse, Citation, ToolCallRecord, validate_agent_response
from agenthub.tools import create_default_tools, extract_order_id


class SupportAgent:
    """Deterministic RAG + tool-calling agent with pluggable LLM extension point."""

    def __init__(self, retriever: HybridRetriever | None = None) -> None:
        self.retriever = retriever if retriever is not None else HybridRetriever()
        self.tools = create_default_tools()

    def run(self, query: str) -> AgentResponse:
        q_lower = query.lower()
        hits = self.retriever.search(query, top_k=2)
        citations: List[Citation] = [
            Citation(
                doc_id=doc.doc_id,
                title=doc.title,
                score=score,
                snippet=doc.content[:140] + ("..." if len(doc.content) > 140 else ""),
            )
            for doc, score in hits
        ]

        tool_calls: List[ToolCallRecord] = []
        order_id = extract_order_id(query)
        proposed_action = "ANSWER_ONLY"
        needs_review = False
        answer_parts: List[str] = []

        if order_id:
            order_res = self.tools["lookup_order"].handler(order_id=order_id)
            tool_calls.append(
                ToolCallRecord(
                    tool_name="lookup_order",
                    arguments={"order_id": order_id},
                    result_summary=str(order_res),
                )
            )
            if "refund" in q_lower or "return" in q_lower:
                elig = self.tools["check_refund_eligibility"].handler(order_id=order_id)
                tool_calls.append(
                    ToolCallRecord(
                        tool_name="check_refund_eligibility",
                        arguments={"order_id": order_id},
                        result_summary=str(elig),
                    )
                )
                if elig["eligible"]:
                    proposed_action = "DRAFT_REFUND"
                    needs_review = bool(elig["requires_human_review"])
                    review_note = (
                        " Human finance review is required because the amount exceeds 5000 INR."
                        if needs_review
                        else ""
                    )
                    answer_parts.append(
                        f"Order {order_id} is eligible for a refund of {elig['amount_inr']} INR.{review_note}"
                    )
                else:
                    answer_parts.append(f"Order {order_id} is not eligible for a refund: {elig['reason']}")
            elif "delay" in q_lower or "late" in q_lower or "escalat" in q_lower:
                if order_res.get("found") and order_res.get("status") == "DELAYED":
                    proposed_action = "ESCALATE_TICKET"
                    needs_review = True
                    answer_parts.append(
                        f"Order {order_id} is delayed ({order_res['days_since_delivery']} days). "
                        "Prepared a support escalation ticket for review."
                    )
                elif order_res.get("found"):
                    answer_parts.append(f"Order {order_id} status is {order_res['status']}.")
                else:
                    answer_parts.append(f"Order {order_id} was not found.")
            elif order_res.get("found"):
                answer_parts.append(
                    f"Order {order_id} for {order_res['customer']} is {order_res['status']} "
                    f"(amount: {order_res['amount_inr']} INR)."
                )
            else:
                answer_parts.append(f"Order {order_id} was not found.")

        if hits:
            top_doc, top_score = hits[0]
            if not answer_parts:
                answer_parts.append(top_doc.content)
            else:
                answer_parts.append(f"Policy reference ({top_doc.title}): {top_doc.content}")
            confidence = round(min(0.98, max(0.35, top_score + (0.25 if tool_calls else 0.0))), 2)
        else:
            if not answer_parts:
                answer_parts.append("I could not find relevant policy documentation for this query.")
            confidence = 0.25

        response = AgentResponse(
            query=query,
            answer=" ".join(answer_parts),
            citations=citations,
            tool_calls=tool_calls,
            confidence=confidence,
            proposed_action=proposed_action,
            needs_review=needs_review,
        )
        errors = validate_agent_response(response.to_dict())
        if errors:
            raise ValueError(f"Agent response failed schema validation: {errors}")
        return response
