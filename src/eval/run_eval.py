"""
Evaluation harness for the support agent.

Two parts:
1. Retrieval evaluation (fast, local, no API calls) -- runs over the full
   eval set and checks whether the right intent shows up in retrieval.
2. Answer-quality evaluation (calls the live agent, costs a few API calls
   and a bit of time) -- runs over a smaller sample and scores semantic
   similarity to the reference answer, plus whether the agent called the
   expected tool for that intent.

Run from the project root:
    python src/eval/run_eval.py
"""
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "agent"))

from retriever import retrieve  # noqa: E402
from agent import run_agent  # noqa: E402

EVAL_PATH = PROJECT_ROOT / "data" / "processed" / "eval_seed.jsonl"
RESULTS_PATH = PROJECT_ROOT / "data" / "processed" / "eval_results.json"

ANSWER_SAMPLE_SIZE = 30  # how many examples go through the full live agent

# Which tool (if any) should fire for each intent. Intents not listed here
# are assumed to be answered directly from retrieved context, no tool call.
EXPECTED_TOOL_BY_INTENT = {
    "track_order": "check_order_status",
    "get_refund": "initiate_refund",
    "complaint": "escalate_to_human",
    "contact_human_agent": "escalate_to_human",
}


def load_eval_set():
    rows = []
    with open(EVAL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def evaluate_retrieval(rows, k=3):
    """For every example, check whether the correct intent shows up among
    the top-k retrieved docs (hit@k), and whether it's the top result (hit@1).
    """
    hits_at_1, hits_at_k = 0, 0
    for row in rows:
        retrieved = retrieve(row["query"], k=k)
        retrieved_intents = [d["intent"] for d in retrieved]
        if retrieved_intents and retrieved_intents[0] == row["intent"]:
            hits_at_1 += 1
        if row["intent"] in retrieved_intents:
            hits_at_k += 1

    n = len(rows)
    return {
        "n_examples": n,
        "intent_hit_at_1": round(hits_at_1 / n, 4),
        f"intent_hit_at_{k}": round(hits_at_k / n, 4),
    }


def evaluate_answers(rows, sample_size):
    from sentence_transformers import SentenceTransformer, util

    random.seed(42)
    sample = random.sample(rows, min(sample_size, len(rows)))
    model = SentenceTransformer("all-MiniLM-L6-v2")

    records = []
    for row in sample:
        try:
            answer, tools_called = run_agent(row["query"], return_trace=True)
        except Exception as e:
            answer, tools_called = f"[ERROR: {e}]", []

        expected_tool = EXPECTED_TOOL_BY_INTENT.get(row["intent"])
        tool_correct = (
            expected_tool in tools_called if expected_tool else len(tools_called) == 0
        )

        emb = model.encode([answer, row["reference_answer"]])
        similarity = float(util.cos_sim(emb[0], emb[1])[0][0])

        records.append({
            "query": row["query"],
            "intent": row["intent"],
            "generated_answer": answer,
            "reference_answer": row["reference_answer"],
            "similarity": round(similarity, 4),
            "tools_called": tools_called,
            "expected_tool": expected_tool,
            "tool_routing_correct": tool_correct,
        })

    avg_similarity = round(sum(r["similarity"] for r in records) / len(records), 4)
    tool_accuracy = round(
        sum(r["tool_routing_correct"] for r in records) / len(records), 4
    )
    return {
        "n_examples": len(records),
        "avg_semantic_similarity": avg_similarity,
        "tool_routing_accuracy": tool_accuracy,
        "records": records,
    }


def main():
    rows = load_eval_set()
    print(f"Loaded {len(rows)} eval examples.\n")

    print("Running retrieval evaluation (fast, no API calls)...")
    retrieval_results = evaluate_retrieval(rows)
    print(json.dumps(retrieval_results, indent=2))

    print(
        f"\nRunning answer-quality evaluation on a sample of {ANSWER_SAMPLE_SIZE} "
        f"(calls the live agent -- costs a few API calls, takes a minute)..."
    )
    answer_results = evaluate_answers(rows, ANSWER_SAMPLE_SIZE)
    print(f"\nAverage semantic similarity to reference answers: "
          f"{answer_results['avg_semantic_similarity']}")
    print(f"Tool-routing accuracy: {answer_results['tool_routing_accuracy']}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {"retrieval": retrieval_results, "answers": answer_results}, f, indent=2
        )

    print(f"\nFull results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()