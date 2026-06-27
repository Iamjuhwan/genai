"""
Quick sanity check: run a handful of test queries against the index and
print the top matches, so you can eyeball whether retrieval is sane before
building the agent layer on top of it.

Run from the project root:
    python src/rag/query_index.py
"""
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "data" / "processed" / "chroma_db"
COLLECTION_NAME = "support_knowledge_base"

TEST_QUERIES = [
    "how do I get a refund on my order",
    "I want to cancel my subscription",
    "my package never arrived",
    "how do I reset my password",
]


def main():
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    for query in TEST_QUERIES:
        results = collection.query(query_texts=[query], n_results=3)
        print(f"\nQuery: {query}")
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            print(f"  [{meta['intent']}] (distance={dist:.3f}) {doc[:90]}...")


if __name__ == "__main__":
    main()