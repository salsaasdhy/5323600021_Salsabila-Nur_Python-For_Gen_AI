# ============================================================
# Module 17 - Memory & State
# 17.8 Exercise 1
# ------------------------------------------------------------
# Build a HybridMemory class that combines WindowMemory (for recency)
# and VectorMemory (for long-term relevance). When building the context
# for an LLM call, merge the recent window with the top-3 semantically
# relevant past turns, deduplicating any overlap.
# ============================================================


import os, time, uuid, shutil
import chromadb
from openai import OpenAI
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# Inisialisasi OpenAI client menggunakan OpenRouter
openai_client = OpenAI(
    api_key=os.environ["OPENROUTER_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


# ── Dari subbab sebelumnya (diperlukan agar file ini bisa jalan) ──

@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
    """
    Keeps the last `max_turns` user-assistant turn pairs.
    Oldest messages are silently dropped when the limit is exceeded.
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {role!r}")
        self._messages.append(Message(role=role, content=content))
        max_messages = self.max_turns * 2
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def get_messages(self, system_prompt: Optional[str] = None) -> list[dict]:
        """Return messages ready for an LLM API call."""
        result = []
        if system_prompt:
            result.append({"role": "system", "content": system_prompt})
        result.extend({"role": m.role, "content": m.content} for m in self._messages)
        return result

    def clear(self) -> None:
        self._messages.clear()

    def token_estimate(self, chars_per_token: float = 4.0) -> int:
        total_chars = sum(len(m.content) for m in self._messages)
        return int(total_chars / chars_per_token)

    def __len__(self) -> int:
        return len(self._messages)

    def __repr__(self) -> str:
        return f"WindowMemory(turns={len(self._messages)//2}, max={self.max_turns})"


def embed(texts: list[str]) -> list[list[float]]:
    resp = openai_client.embeddings.create(model="openai/text-embedding-3-small", input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


class VectorMemory:
    """
    Stores all conversation turns as embeddings.
    At query time, retrieves only the most semantically relevant past turns.
    Scales to thousands of turns without cost proportional to history length.
    """

    def __init__(self, session_id: str, persist_dir: str = "/tmp/vector_memory"):
        self.session_id = session_id
        chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = chroma.get_or_create_collection(
            name=f"memory_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add_turn(self, role: str, content: str) -> None:
        """Embed and store a single message turn."""
        embedding = embed([content])[0]
        self._collection.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=[embedding],
            metadatas=[{
                "role": role,
                "session": self.session_id,
                "timestamp": time.time(),
            }],
        )

    def recall(
        self,
        query: str,
        k: int = 5,
        role_filter: Optional[str] = None,
    ) -> list[dict]:
        """Return the k most relevant past turns for a query."""
        n = min(k, self._collection.count())
        if n == 0:
            return []

        q_embedding = embed([query])[0]
        where = {"role": {"$eq": role_filter}} if role_filter else None

        kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results": n,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)

        return [
            {
                "content": doc,
                "role": meta["role"],
                "timestamp": meta["timestamp"],
                "relevance": round(1 - dist / 2, 4),
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            )
        ]

    def get_relevant_context(self, current_query: str, k: int = 4) -> str:
        """Format recalled memories as a context string for the LLM."""
        memories = self.recall(current_query, k=k)
        if not memories:
            return ""

        # Sort by timestamp to restore chronological order
        memories.sort(key=lambda m: m["timestamp"])

        lines = ["Relevant conversation history:"]
        for m in memories:
            lines.append(f"{m['role'].upper()}: {m['content'][:120]}")
        return "\n".join(lines)

    @property
    def size(self) -> int:
        return self._collection.count()

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 1 - HybridMemory = WindowMemory (recency) + VectorMemory (relevansi jangka panjang)


class HybridMemory:
    def __init__(self, session_id: str, window_turns: int = 2, recall_k: int = 3,
                 persist_dir: str = "/tmp/hybrid_memory"):
        self.window = WindowMemory(max_turns=window_turns)
        self.vector = VectorMemory(session_id, persist_dir=persist_dir)
        self.recall_k = recall_k

    def add(self, role: str, content: str) -> None:
        self.window.add(role, content)       # untuk recency
        self.vector.add_turn(role, content)  # semua turn disimpan untuk recall

    def build_messages(self, user_query: str, system_prompt: str = "You are a helpful assistant.") -> list[dict]:
        recent = self.window.get_messages()
        recent_contents = {m["content"] for m in recent}

        # Ambil kandidat lebih banyak, lalu buang yang sudah ada di window (dedup)
        recalled = self.vector.recall(user_query, k=self.recall_k + len(recent))
        relevant_past = [m for m in recalled if m["content"] not in recent_contents][: self.recall_k]
        relevant_past.sort(key=lambda m: m["timestamp"])

        system = system_prompt
        if relevant_past:
            lines = [f"{m['role'].upper()}: {m['content']}" for m in relevant_past]
            system += "\n\nRelevant earlier conversation:\n" + "\n".join(lines)

        return [{"role": "system", "content": system}, *recent, {"role": "user", "content": user_query}]

    def chat(self, user_query: str) -> str:
        messages = self.build_messages(user_query)
        response = openai_client.chat.completions.create(
            model="openai/gpt-4o-mini",
            max_tokens=300,
            messages=messages,
        )
        answer = response.choices[0].message.content
        self.add("user", user_query)
        self.add("assistant", answer)
        return answer


if __name__ == "__main__":
    mem = HybridMemory("hybrid_demo", window_turns=2, recall_k=3, persist_dir="/tmp/hybrid_memory_test")

    history = [
        ("user", "My favourite programming language is Rust."),
        ("assistant", "Rust is great for performance and memory safety!"),
        ("user", "I live in Surabaya and work as a data engineer."),
        ("assistant", "Nice! Surabaya has a growing tech scene."),
        ("user", "Let's talk about chunking strategies for RAG."),
        ("assistant", "Sure, recursive splitting is a good default."),
        ("user", "And what overlap should I use?"),
        ("assistant", "Around 10-15% of the chunk size."),
    ]
    for role, content in history:
        mem.add(role, content)

    query = "Which city do I live in and what language do I like?"
    messages = mem.build_messages(query)

    print("========== KONTEKS YANG DIKIRIM KE LLM ==========")
    for m in messages:
        print(f"[{m['role']}] {m['content']}\n")

    print("========== JAWABAN ==========")
    print(mem.chat(query))

    shutil.rmtree("/tmp/hybrid_memory_test", ignore_errors=True)
