"""
Thin wrapper around the persisted Chroma collection built by
src/rag/build_index.py.
"""
from pathlib import Path

import chromadb

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "data" / "processed" / "chroma_db"
COLLECTION_NAME = "support_knowledge_base"

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_collection(COLLECTION_NAME)
    return _collection


def retrieve(query: str, k: int = 3):
    collection = _get_collection()
    results = collection.query(query_texts=[query], n_results=k)
    docs = []
    for text, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        docs.append({
            "text": text,
            "intent": meta["intent"],
            "category": meta["category"],
            "distance": dist,
        })
    return docs