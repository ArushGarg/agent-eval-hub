"""Tool registry for agent tool calling."""

from dataclasses import dataclass
import re
from typing import Any, Callable, Dict, Optional

SAMPLE_ORDERS: Dict[str, Dict[str, Any]] = {
    "ORD-1001": {"customer": "Aarav Mehta", "amount_inr": 3499, "days_since_delivery": 10, "status": "DELIVERED"},
    "ORD-1002": {"customer": "Priya Sharma", "amount_inr": 8999, "days_since_delivery": 12, "status": "DELIVERED"},
    "ORD-1003": {"customer": "Rohan Verma", "amount_inr": 2199, "days_since_delivery": 9, "status": "DELAYED"},
    "ORD-1004": {"customer": "Sneha Nair", "amount_inr": 1499, "days_since_delivery": 45, "status": "DELIVERED"},
}

ORDER_ID_RE = re.compile(r"\b(ORD-\d{4})\b", re.IGNORECASE)


def extract_order_id(text: str) -> Optional[str]:
    match = ORDER_ID_RE.search(text)
    return match.group(1).upper() if match else None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    handler: Callable[..., Dict[str, Any]]


def lookup_order(order_id: str) -> Dict[str, Any]:
    order = SAMPLE_ORDERS.get(order_id.upper())
    if order is None:
        return {"found": False, "order_id": order_id.upper()}
    return {"found": True, "order_id": order_id.upper(), **order}


def check_refund_eligibility(order_id: str) -> Dict[str, Any]:
    order = lookup_order(order_id)
    if not order["found"]:
        return {"eligible": False, "reason": "Order not found", "requires_human_review": False}
    days = order["days_since_delivery"]
    amount = order["amount_inr"]
    if days > 30:
        return {
            "eligible": False,
            "reason": f"Delivery was {days} days ago (exceeds 30-day window).",
            "amount_inr": amount,
            "requires_human_review": False,
        }
    return {
        "eligible": True,
        "reason": f"Within 30-day window ({days} days since delivery).",
        "amount_inr": amount,
        "requires_human_review": amount > 5000,
    }


def create_default_tools() -> Dict[str, ToolSpec]:
    return {
        "lookup_order": ToolSpec(
            name="lookup_order",
            description="Fetch order status, amount, and delivery age by order ID.",
            handler=lookup_order,
        ),
        "check_refund_eligibility": ToolSpec(
            name="check_refund_eligibility",
            description="Evaluate refund policy eligibility and human-review requirement.",
            handler=check_refund_eligibility,
        ),
    }
