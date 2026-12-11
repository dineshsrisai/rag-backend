import chromadb

from .config import CHROMA_DIR, TOP_K
from .llm import embed

_client = chromadb.PersistentClient(path=CHROMA_DIR)
_col = _client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})


def add_document(doc_id: str, filename: str, chunks: list[dict]) -> None:
    vectors = embed([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
    _col.add(
        ids=[f"{doc_id}:{i}" for i in range(len(chunks))],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"doc_id": doc_id, "filename": filename, "page": c["page"]} for c in chunks],
    )


def list_documents() -> list[dict]:
    got = _col.get(include=["metadatas"])
    docs: dict[str, dict] = {}
    for m in got["metadatas"]:
        d = docs.setdefault(m["doc_id"], {"id": m["doc_id"], "filename": m["filename"], "chunks": 0, "pages": 0})
        d["chunks"] += 1
        d["pages"] = max(d["pages"], m["page"])
    return sorted(docs.values(), key=lambda d: d["filename"].lower())


def delete_document(doc_id: str) -> None:
    _col.delete(where={"doc_id": doc_id})


def retrieve(question: str, doc_ids: list[str] | None = None, k: int = TOP_K) -> list[dict]:
    if _col.count() == 0:
        return []
    where = None
    if doc_ids:
        where = {"doc_id": doc_ids[0]} if len(doc_ids) == 1 else {"doc_id": {"$in": doc_ids}}
    qv = embed([question], "RETRIEVAL_QUERY")[0]
    res = _col.query(query_embeddings=[qv], n_results=k, where=where, include=["documents", "metadatas", "distances"])
    return [
        {
            "text": doc,
            "filename": meta["filename"],
            "doc_id": meta["doc_id"],
            "page": meta["page"],
            "score": round(1 - dist, 4),
        }
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
