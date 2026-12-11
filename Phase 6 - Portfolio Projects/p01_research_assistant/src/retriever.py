# src/retriever.py
import os, json
from dataclasses import dataclass
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

EMBED_MODEL = "openai/text-embedding-3-small"


@dataclass
class RetrievedChunk:
    text: str
    source: str
    page: int
    chunk_index: int
    score: float


class Retriever:
    """Semantic search over the ResearchIndex."""

    def __init__(self, index: "ResearchIndex"):
        self._index = index
        # Inisialisasi OpenAI client menggunakan OpenRouter
        self._embed_client = OpenAI(
            api_key=os.environ["OPENROUTER_KEY"],
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/",
                "X-Title": "Python For GenAI",
            },
        )

    def _embed(self, text: str) -> list[float]:
        resp = self._embed_client.embeddings.create(model=EMBED_MODEL, input=[text])
        return resp.data[0].embedding

    def retrieve(
        self,
        query: str,
        k: int = 6,
        source_filter: list[str] | None = None,
        min_score: float = 0.25,
    ) -> list[RetrievedChunk]:
        """Return top-k relevant chunks, optionally filtered by source filename."""
        if self._index.total_chunks == 0:
            return []

        q_emb = self._embed(query)
        n = min(k * 2, self._index.total_chunks)  # over-fetch then filter

        query_kwargs: dict = {
            "query_embeddings": [q_emb],
            "n_results": n,
            "include": ["documents", "distances", "metadatas"],
        }
        if source_filter:
            query_kwargs["where"] = {"source": {"$in": source_filter}}

        results = self._index._collection.query(**query_kwargs)

        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            score = round(1.0 - dist / 2.0, 4)  # cosine distance → similarity
            if score >= min_score:
                chunks.append(RetrievedChunk(
                    text=text,
                    source=meta["source"],
                    page=meta.get("page", 0),
                    chunk_index=meta.get("chunk_index", 0),
                    score=score,
                ))

        return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]
