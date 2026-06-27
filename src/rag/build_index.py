"""
Embed the knowledge base into a local, persistent ChromaDB collection.

Uses Chroma's bundled default embedding function (all-MiniLM-L6-v2 via
onnxruntime) -- runs fully on your CPU, no API key, no per-call cost.
The model itself (~80MB) is downloaded once on first run and cached locally.

Run from the project root:
    python src/rag/build_index.py
"""
import json
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KB_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_base.jsonl"
CHROMA_DIR = PROJECT_ROOT / "data" / "processed" / "chroma_db"
COLLECTION_NAME = "support_knowledge_base"
BATCH_SIZE = 256


def load_knowledge_base():
    ids, docs, metadatas = [], [], []
    with open(KB_PATH, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["id"])
            docs.append(row["text"])
            metadatas.append({"intent": row["intent"], "category": row["category"]})
    return ids, docs, metadatas


def main():
    if not KB_PATH.exists():
        raise FileNotFoundError(
            f"{KB_PATH} not found. Run src/ingestion/process_data.py first."
        )

    ids, docs, metadatas = load_knowledge_base()
    print(f"Loaded {len(docs):,} documents from knowledge base.")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Start fresh each run so re-running after a data change doesn't leave
    # stale or duplicate vectors sitting in the collection.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    total = len(docs)
    for start in range(0, total, BATCH_SIZE):
        end = min(start + BATCH_SIZE, total)
        collection.add(
            ids=ids[start:end],
            documents=docs[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"Embedded {end:,}/{total:,}")

    print(f"\nDone. Collection '{COLLECTION_NAME}' persisted to:\n{CHROMA_DIR}")


if __name__ == "__main__":
    main()