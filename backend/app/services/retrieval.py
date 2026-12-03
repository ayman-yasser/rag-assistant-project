import logging
import re
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("rag_backend.retrieval")

STOP_ACRONYMS = {"NASA", "ISS", "THE", "AND", "FOR", "WHY", "WHAT", "HOW", "WHO", "ARE"}
KNOWN_ACRONYMS = {
    "MELFI", "HLS", "JWST", "ISIM", "NPR", "SLS",
    "EVA", "CIR", "ECLSS", "EXPRESS", "GLACIER", "MSG",
}


def extract_query_acronyms(question: str) -> list[str]:
    """Extract uppercase acronyms plus known domain acronyms (case-insensitively)."""
    acronyms: list[str] = []
    for token in re.findall(r"\b[A-Z][A-Z0-9-]{2,}\b", question):
        if token not in STOP_ACRONYMS and token not in acronyms:
            acronyms.append(token)
    for word in re.findall(r"\b[a-zA-Z][a-zA-Z0-9-]{2,}\b", question):
        upper = word.upper()
        if upper in KNOWN_ACRONYMS and upper not in acronyms:
            acronyms.append(upper)
    return acronyms


class RetrievalService:
    """Loads persisted ChromaDB and SentenceTransformer once at startup."""

    def __init__(
        self,
        vector_store_path: Path,
        collection_name: str,
        embedding_model_name: str,
        default_top_k: int = 5,
        default_min_similarity: float = 0.30,
    ) -> None:
        if not vector_store_path.exists():
            raise FileNotFoundError(
                f"Vector store not found at {vector_store_path}. Run notebooks/rag_pipeline.ipynb first."
            )

        self.embedding_model_name = embedding_model_name
        self.default_top_k = default_top_k
        self.default_min_similarity = default_min_similarity

        self.embedder = SentenceTransformer(embedding_model_name)
        self.client = chromadb.PersistentClient(path=str(vector_store_path))
        self.collection = self.client.get_collection(name=collection_name)
        logger.info("Loaded '%s' with %d chunks.", collection_name, self.collection.count())

    def chunk_count(self) -> int:
        return int(self.collection.count())

    def retrieve(self, question: str, top_k: int | None = None, min_similarity: float | None = None) -> list[dict]:
        """Hybrid retrieval: dense cosine search + acronym lookup + light lexical reranking."""
        k = top_k if top_k is not None else self.default_top_k
        threshold = min_similarity if min_similarity is not None else self.default_min_similarity

        q_vec = self.embedder.encode([question], normalize_embeddings=True)[0]
        q_norm = float(np.linalg.norm(q_vec))

        res = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=k * 3,
            include=["documents", "metadatas", "distances"],
        )

        candidates: dict[str, dict] = {}
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            candidates[cid] = {
                "source": meta["source"],
                "doc_title": meta.get("doc_title", meta["source"]),
                "page": int(meta["page"]),
                "similarity": round(float(1.0 - dist), 4),
                "text": doc,
            }

        # Exact acronym lookup for rare technical terms (e.g., MELFI, NPR, HLS, JWST)
        acronyms = extract_query_acronyms(question)
        for acr in acronyms[:3]:
            kw = self.collection.get(
                where_document={"$contains": acr},
                limit=25,
                include=["documents", "metadatas", "embeddings"],
            )
            for cid, doc, meta, vec in zip(kw["ids"], kw["documents"], kw["metadatas"], kw["embeddings"]):
                v = np.asarray(vec, dtype=np.float32)
                denom = q_norm * float(np.linalg.norm(v))
                sim = round(float(np.dot(q_vec, v) / denom) if denom > 0 else 0.0, 4)
                if cid not in candidates or sim > candidates[cid]["similarity"]:
                    candidates[cid] = {
                        "source": meta["source"],
                        "doc_title": meta.get("doc_title", meta["source"]),
                        "page": int(meta["page"]),
                        "similarity": sim,
                        "text": doc,
                    }

        q_terms = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
        ranked: list[dict] = []
        for item in candidates.values():
            doc_lower = item["text"].lower()
            overlap = sum(1 for t in q_terms if t in doc_lower) / max(len(q_terms), 1)
            acr_bonus = 0.15 if any(a.lower() in doc_lower for a in acronyms) else 0.0
            if item["similarity"] >= threshold or (acr_bonus > 0 and item["similarity"] >= 0.25):
                item["score"] = round(item["similarity"] + 0.15 * overlap + acr_bonus, 4)
                ranked.append(item)

        ranked.sort(key=lambda x: x["score"], reverse=True)
        return ranked[:k]
