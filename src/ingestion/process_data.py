"""
Clean the raw Bitext data and turn it into two artifacts:

1. data/processed/knowledge_base.jsonl
   - One row per unique (intent, response) pair -> what the RAG retriever
     will search over and answer from.

2. data/processed/eval_seed.jsonl
   - A sample of (query, reference_answer, intent) pairs held out for
     evaluating the system later. Not used for retrieval.

Run from the project root:
    python src/ingestion/process_data.py
"""
import json
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "bitext_support.parquet"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Bitext uses {{PLACEHOLDER}} tokens for things like order numbers and names.
# Replace the common ones with realistic sample values so retrieved text
# reads like a real support answer instead of a template.
PLACEHOLDER_VALUES = {
    "ORDER_NUMBER": "ORD-48213",
    "INVOICE_NUMBER": "INV-90217",
    "ACCOUNT_NUMBER": "ACC-553210",
    "REFUND_AMOUNT": "$42.50",
    "DELIVERY_CITY": "Austin",
    "DELIVERY_COUNTRY": "the United States",
    "CLIENT_FIRST_NAME": "Jordan",
    "CLIENT_LAST_NAME": "Reyes",
    "PERSON_NAME": "Jordan Reyes",
    "COMPANY_NAME": "Acme Retail",
    "WEBSITE_URL": "acme-retail.com",
    "SUPPORT_EMAIL": "support@acme-retail.com",
    "SUPPORT_PHONE_NUMBER": "1-800-555-0192",
    "STORE_LOCATION": "the downtown branch",
    "CURRENCY_SYMBOL": "$",
    "DATE": "June 20",
    "TIME": "2:00 PM",
}

PLACEHOLDER_PATTERN = re.compile(r"\{\{([A-Z_]+)\}\}")


def fill_placeholders(text: str) -> str:
    def replace(match):
        key = match.group(1)
        return PLACEHOLDER_VALUES.get(key, key.replace("_", " ").title())
    return PLACEHOLDER_PATTERN.sub(replace, text)


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"{RAW_PATH} not found. Run src/ingestion/download_data.py first."
        )

    df = pd.read_parquet(RAW_PATH)
    print(f"Loaded {len(df):,} rows. Columns: {list(df.columns)}")

    df["instruction"] = df["instruction"].apply(fill_placeholders)
    df["response"] = df["response"].apply(fill_placeholders)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # --- Knowledge base: dedupe by (intent, response) so the retriever
    # doesn't index thousands of near-identical phrasings of the same answer.
    kb = df.drop_duplicates(subset=["intent", "response"]).reset_index(drop=True)
    kb_path = PROCESSED_DIR / "knowledge_base.jsonl"
    with open(kb_path, "w", encoding="utf-8") as f:
        for i, row in kb.iterrows():
            f.write(json.dumps({
                "id": f"doc_{i}",
                "intent": row["intent"],
                "category": row["category"],
                "text": row["response"],
            }) + "\n")

    # --- Eval seed set: sample up to 10 queries per intent, so every intent
    # is represented when you build out the evaluation harness later.
    sampled_frames = [
        group.sample(min(10, len(group)), random_state=42)
        for _, group in df.groupby("intent")
    ]
    eval_rows = pd.concat(sampled_frames).reset_index(drop=True)
    eval_path = PROCESSED_DIR / "eval_seed.jsonl"
    with open(eval_path, "w", encoding="utf-8") as f:
        for i, row in eval_rows.iterrows():
            f.write(json.dumps({
                "id": f"eval_{i}",
                "query": row["instruction"],
                "reference_answer": row["response"],
                "intent": row["intent"],
                "category": row["category"],
            }) + "\n")

    print(f"Knowledge base: {len(kb):,} unique docs -> {kb_path}")
    print(f"Eval seed set:  {len(eval_rows):,} examples -> {eval_path}")


if __name__ == "__main__":
    main()