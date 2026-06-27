"""
Mock tools the agent can call. In a real system these would hit actual
order/payment/ticketing systems -- here they return realistic fake data
so the agent's tool-use logic can be demonstrated end-to-end without
needing a real backend.
"""
import random


def check_order_status(order_id: str) -> dict:
    statuses = ["Shipped", "In transit", "Delivered", "Processing"]
    return {
        "order_id": order_id,
        "status": random.choice(statuses),
        "estimated_delivery": "June 30, 2026",
    }


def initiate_refund(order_id: str, reason: str) -> dict:
    return {
        "order_id": order_id,
        "refund_status": "initiated",
        "amount": "$42.50",
        "reason": reason,
    }


def escalate_to_human(query: str, reason: str) -> dict:
    ticket_id = f"TICKET-{random.randint(10000, 99999)}"
    print(f"[ESCALATION LOGGED] {ticket_id} | reason={reason} | query={query}")
    return {"escalated": True, "ticket_id": ticket_id}


# Gemini's function-declaration format: "type": "function" plus name,
# description, and a JSON-schema "parameters" object (no extra wrapper key).
TOOLS = [
    {
        "type": "function",
        "name": "check_order_status",
        "description": "Look up the current shipping status of a customer's order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The customer's order number.",
                }
            },
            "required": ["order_id"],
        },
    },
    {
        "type": "function",
        "name": "initiate_refund",
        "description": "Start a refund for a customer's order.",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string", "description": "The customer's order number."},
                "reason": {"type": "string", "description": "Why the refund is being requested."},
            },
            "required": ["order_id", "reason"],
        },
    },
    {
        "type": "function",
        "name": "escalate_to_human",
        "description": (
            "Escalate the conversation to a human support agent when the "
            "assistant cannot resolve the issue or the customer is upset."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The customer's original message."},
                "reason": {"type": "string", "description": "Why this needs a human."},
            },
            "required": ["query", "reason"],
        },
    },
]

TOOL_FUNCTIONS = {
    "check_order_status": check_order_status,
    "initiate_refund": initiate_refund,
    "escalate_to_human": escalate_to_human,
}