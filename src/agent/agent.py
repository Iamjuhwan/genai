"""
The agent (Gemini version): retrieves grounding context from the RAG index,
then lets Gemini decide whether to answer directly or call a tool, looping
through Gemini's Interactions API until a final text answer comes back.

Requires GEMINI_API_KEY set in a .env file in the project root
(see .env.example).

Run from the project root, as an interactive CLI:
    python src/agent/agent.py
"""
import json
import os

from dotenv import load_dotenv
from google import genai

from retriever import retrieve
from tools import TOOLS, TOOL_FUNCTIONS

load_dotenv()

MODEL = "gemini-3-flash-preview"
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

SYSTEM_PROMPT = """You are a customer support assistant for Acme Retail.
Use the retrieved context below to ground your answers. If the customer's
request requires looking something up or taking an action (checking an
order, issuing a refund, escalating), use the available tools rather than
guessing. Keep responses concise and friendly."""


def build_prompt(user_query: str, retrieved_docs) -> str:
    context = "\n\n".join(f"[{d['intent']}] {d['text']}" for d in retrieved_docs)
    return f"{SYSTEM_PROMPT}\n\nRetrieved context:\n{context}\n\nCustomer: {user_query}"


def run_agent(user_query: str, max_turns: int = 4, return_trace: bool = False):
    """Run the agent. If return_trace is True, returns (answer, tools_called)
    instead of just the answer string -- used by the eval harness to check
    whether the agent invoked the right tool for a given query."""
    retrieved_docs = retrieve(user_query, k=3)
    prompt = build_prompt(user_query, retrieved_docs)
    tools_called = []

    interaction = client.interactions.create(
        model=MODEL,
        input=prompt,
        tools=TOOLS,
    )

    for _ in range(max_turns):
        function_calls = [s for s in interaction.steps if s.type == "function_call"]
        if not function_calls:
            answer = interaction.output_text
            return (answer, tools_called) if return_trace else answer

        # Execute every tool call from this turn (handles parallel calls too)
        # and send all results back together.
        results = []
        for call in function_calls:
            tools_called.append(call.name)
            fn = TOOL_FUNCTIONS[call.name]
            output = fn(**call.arguments)
            results.append({
                "type": "function_result",
                "name": call.name,
                "call_id": call.id,
                "result": [{"type": "text", "text": json.dumps(output)}],
            })

        interaction = client.interactions.create(
            model=MODEL,
            input=results,
            tools=TOOLS,
            previous_interaction_id=interaction.id,
        )

    fallback = "I'm having trouble resolving this -- let me escalate you to a human agent."
    return (fallback, tools_called) if return_trace else fallback


if __name__ == "__main__":
    print("Type a customer support question (or 'quit' to exit).\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue
        answer = run_agent(query)
        print(f"\nAssistant: {answer}\n")