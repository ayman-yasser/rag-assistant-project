import logging
import re
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger("rag_backend.retrieval")

STOP_ACRONYMS = {"NASA", "ISS", "THE", "AND", "FOR", "WHY", "WHAT", "HOW", "WHO", "ARE"}


class RetrievalService:
    """Loads the persisted ChromaDB vector store and embedding model once at startup."""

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
                f"Persisted vector store not found at {vector_store_path}. "
                "Run notebooks/rag_pipeline.ipynb first to build and export it."
            )

        self.vector_store_path = vector_store_path
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name
        self.default_top_k = default_top_k
        self.default_min_similarity = default_min_similarity

        logger.info("Loading embedding model '%s'...", embedding_model_name)
        self.embedder = SentenceTransformer(embedding_model_name)

        logger.info("Opening persisted ChromaDB store at '%s'...", vector_store_path)
        self.client = chromadb.PersistentClient(path=str(vector_store_path))
        self.collection = self.client.get_collection(name=collection_name)
        logger.info(
            "Loaded collection '%s' with %d chunks.",
            collection_name,
            self.collection.count(),
        )

    def chunk_count(self) -> int:
        return int(self.collection.count())

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[dict]:
        """Hybrid retrieval: dense cosine search + exact acronym lookup + light lexical reranking."""
        k = top_k if top_k is not None else self.default_top_k
        threshold = min_similarity if min_similarity is not None else self.default_min_similarity

        q_vec = self.embedder.encode([question], normalize_embeddings=True)[0]
        results = self.collection.query(
            query_embeddings=[q_vec.tolist()],
            n_results=k * 3,
            include=["documents", "metadatas", "distances"],
        )

        candidates: dict[str, dict] = {}
        for cid, doc, meta, dist in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            candidates[cid] = {
                "source": meta["source"],
                "doc_title": meta.get("doc_title", meta["source"]),
                "page": int(meta["page"]),
                "similarity": round(float(1.0 - dist), 4),
                "text": doc,
            }

        # Exact acronym lookup for rare technical acronyms (e.g., MELFI, NPR, HLS, JWST)
        acronyms = [
            token
            for token in re.findall(r"\b[A-Z][A-Z0-9-]{2,}\b", question)
            if token not in STOP_ACRONYMS
        ]
        for acr in acronyms[:3]:
            kw_res = self.collection.get(
                where_document={"$contains": acr},
                limit=10,
                include=["documents", "metadatas", "embeddings"],
            )
            for cid, doc, meta, vec in zip(
                kw_res["ids"],
                kw_res["documents"],
                kw_res["metadatas"],
                kw_res["embeddings"],
            ):
                sim = round(float(np.dot(q_vec, np.asarray(vec, dtype=np.float32))), 4)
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
        for candidate in candidates.values():
            doc_lower = candidate["text"].lower()
            lexical_overlap = sum(1 for t in q_terms if t in doc_lower) / max(len(q_terms), 1)
            acr_bonus = 0.15 if any(a in candidate["text"] for a in acronyms) else 0.0
            if candidate["similarity"] >= threshold or (acr_bonus > 0 and candidate["similarity"] >= 0.25):
                candidate["score"] = round(candidate["similarity"] + 0.15 * lexical_overlap + acr_bonus, 4)
                ranked.append(candidate)

        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked[:k]
