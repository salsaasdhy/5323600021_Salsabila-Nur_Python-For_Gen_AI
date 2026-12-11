# 17.8 Exercise 1: HybridMemory (WindowMemory + VectorMemory with Deduplication)
# Butuh OPENROUTER_API_KEY
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

LLM_MODEL = "openai/gpt-4o-mini"
EMBED_MODEL = "openai/text-embedding-3-small"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


def embed(texts: list[str]) -> list[list[float]]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
    return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]


@dataclass
class Message:
    role: str
    content: str
    turn_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)


class WindowMemory:
    """Menyimpan N pasang turn terakhir untuk recency."""

    def __init__(self, max_turns: int = 3):
        self.max_turns = max_turns
        self._messages: list[Message] = []

    def add(self, msg: Message) -> None:
        self._messages.append(msg)
        max_messages = self.max_turns * 2
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:]

    def get_recent(self) -> list[Message]:
        return list(self._messages)


class VectorMemory:
    """Menyimpan seluruh riwayat percakapan dalam bentuk embedding untuk relevansi jangka panjang."""

    def __init__(self, session_id: str, persist_dir: str = "/tmp/hybrid_vec_mem"):
        self.session_id = session_id
        chroma = chromadb.PersistentClient(path=persist_dir)
        self._collection = chroma.get_or_create_collection(
            name=f"hybrid_{session_id.replace('-', '_')}",
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, msg: Message) -> None:
        self._collection.add(
            ids=[msg.turn_id],
            documents=[msg.content],
            embeddings=[embed([msg.content])[0]],
            metadatas=[{
                "role": msg.role,
                "turn_id": msg.turn_id,
                "timestamp": msg.timestamp,
            }],
        )

    def recall(self, query: str, k: int = 3) -> list[Message]:
        total = self._collection.count()
        if total == 0:
            return []
        res = self._collection.query(
            query_embeddings=[embed([query])[0]],
            n_results=min(k, total),
            include=["documents", "metadatas"],
        )
        recalled: list[Message] = []
        for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
            recalled.append(
                Message(
                    role=meta["role"],
                    content=doc,
                    turn_id=meta["turn_id"],
                    timestamp=meta["timestamp"],
                )
            )
        return recalled


class HybridMemory:
    """
    Menggabungkan WindowMemory (recency) dan VectorMemory (long-term relevance).
    Saat membangun konteks LLM, menggabungkan jendela terbaru dengan top-3
    turn masa lalu yang relevan secara semantik serta menghapus duplikat.
    """

    def __init__(
        self,
        session_id: str,
        window_turns: int = 2,
        top_k_semantic: int = 3,
        persist_dir: str = "/tmp/hybrid_vec_mem",
    ):
        self.window = WindowMemory(max_turns=window_turns)
        self.vector = VectorMemory(session_id=session_id, persist_dir=persist_dir)
        self.top_k_semantic = top_k_semantic

    def add(self, role: str, content: str) -> None:
        if role not in ("user", "assistant"):
            raise ValueError(f"role must be 'user' or 'assistant', got {role!r}")
        msg = Message(role=role, content=content)
        self.window.add(msg)
        self.vector.add(msg)

    def build_messages(self, current_query: str, system_prompt: Optional[str] = None) -> list[dict]:
        recent_msgs = self.window.get_recent()
        recent_ids = {m.turn_id for m in recent_msgs}

        # Ambil kandidat lebih banyak agar setelah deduplikasi dengan window tetap bisa dapat hingga top-3
        semantic_candidates = self.vector.recall(
            current_query, k=self.top_k_semantic + len(recent_ids)
        )

        # Deduplikasi overlap berdasarkan turn_id (dan fallback teks identik)
        recent_texts = {(m.role, m.content) for m in recent_msgs}
        unique_long_term: list[Message] = []
        for m in semantic_candidates:
            if m.turn_id in recent_ids or (m.role, m.content) in recent_texts:
                continue
            unique_long_term.append(m)
            if len(unique_long_term) == self.top_k_semantic:
                break

        # Urutkan memori jangka panjang secara kronologis
        unique_long_term.sort(key=lambda m: m.timestamp)

        effective_system = system_prompt or "You are a helpful AI assistant."
        if unique_long_term:
            recalled_block = "\n".join(
                f"- [{m.role.upper()}]: {m.content}" for m in unique_long_term
            )
            effective_system += (
                "\n\nRelevant earlier conversation turns (long-term memory):\n"
                f"{recalled_block}"
            )

        messages: list[dict] = [{"role": "system", "content": effective_system}]
        messages.extend({"role": m.role, "content": m.content} for m in recent_msgs)
        messages.append({"role": "user", "content": current_query})
        return messages

    def chat(self, user_query: str, system_prompt: Optional[str] = None) -> str:
        messages = self.build_messages(user_query, system_prompt=system_prompt)
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            max_tokens=256,
            messages=messages,
        )
        reply = resp.choices[0].message.content.strip()
        self.add("user", user_query)
        self.add("assistant", reply)
        return reply


if __name__ == "__main__":
    TEST_DIR = "/tmp/hybrid_mem_ex1"
    shutil.rmtree(TEST_DIR, ignore_errors=True)

    hm = HybridMemory(session_id="user_keiko_01", window_turns=2, top_k_semantic=3, persist_dir=TEST_DIR)

    history = [
        ("user", "My production database is PostgreSQL 16 hosted on AWS RDS."),
        ("assistant", "Got it, PostgreSQL 16 on AWS RDS is a solid choice."),
        ("user", "For local vector search experiments, I use ChromaDB."),
        ("assistant", "ChromaDB works great for local prototyping."),
        ("user", "Let's switch topic: what is the capital of Japan?"),
        ("assistant", "The capital of Japan is Tokyo."),
        ("user", "And what currency do they use?"),
        ("assistant", "Japan uses the Japanese Yen (JPY)."),
    ]
    for role, text in history:
        hm.add(role, text)

    query = "Which database did I say I use in production?"
    built = hm.build_messages(query)

    print("=== Konteks yang Dibangun HybridMemory ===")
    for m in built:
        print(f"[{m['role'].upper()}]\n{m['content']}\n")

    answer = hm.chat(query)
    print(f"=== Jawaban LLM ===\n{answer}")

    shutil.rmtree(TEST_DIR, ignore_errors=True)
