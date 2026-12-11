# 17.8 Exercise 3: Extend PersistentSession with search_history(query: str) -> list[dict]
# Menggunakan cosine similarity murni di Python/NumPy tanpa Vector DB tambahan.
# Butuh OPENROUTER_API_KEY
import json
import math
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMBED_MODEL = "openai/text-embedding-3-small"

client = OpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "https://github.com/",
        "X-Title": "Python For GenAI",
    },
)


def embed_text(text: str) -> list[float]:
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return resp.data[0].embedding


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Hitung cosine similarity murni di Python tanpa vector database eksternal."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


@dataclass
class PersistentSession:
    """
    SQLite-backed session memory dengan pencarian semantik bawaan
    menggunakan cosine similarity yang dihitung langsung di Python.
    """

    db_path: str
    session_id: str
    max_window: int = 20

    def __post_init__(self):
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT    NOT NULL,
                role        TEXT    NOT NULL,
                content     TEXT    NOT NULL,
                embedding   TEXT    NOT NULL,
                timestamp   REAL    NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages (session_id, timestamp);
        """)
        self._conn.commit()

    def add_message(self, role: str, content: str) -> None:
        vec = embed_text(content)
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, embedding, timestamp) VALUES (?,?,?,?,?)",
            (self.session_id, role, content, json.dumps(vec), time.time()),
        )
        self._conn.commit()

    def get_recent_messages(self, n: Optional[int] = None) -> list[dict]:
        limit = n or self.max_window
        rows = self._conn.execute(
            """SELECT role, content, timestamp FROM messages
               WHERE session_id=?
               ORDER BY timestamp DESC, id DESC LIMIT ?""",
            (self.session_id, limit),
        ).fetchall()
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in reversed(rows)]

    def search_history(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Meng-embed query lalu mencari pesan masa lalu paling relevan
        menggunakan cosine similarity yang dihitung di Python.
        """
        rows = self._conn.execute(
            "SELECT id, role, content, embedding, timestamp FROM messages WHERE session_id=?",
            (self.session_id,),
        ).fetchall()

        if not rows:
            return []

        query_vec = embed_text(query)
        scored_messages: list[dict] = []

        for msg_id, role, content, emb_json, ts in rows:
            msg_vec = json.loads(emb_json)
            sim = cosine_similarity(query_vec, msg_vec)
            scored_messages.append({
                "id": msg_id,
                "role": role,
                "content": content,
                "timestamp": ts,
                "similarity": round(sim, 4),
            })

        scored_messages.sort(key=lambda item: item["similarity"], reverse=True)
        return scored_messages[:top_k]

    def close(self) -> None:
        self._conn.close()


if __name__ == "__main__":
    DB_FILE = "/tmp/persistent_search_ex3.db"
    Path(DB_FILE).unlink(missing_ok=True)

    session = PersistentSession(db_path=DB_FILE, session_id="keiko_session_17")

    conversation = [
        ("user", "We decided to deploy the Solidity smart contract on a local Ganache network."),
        ("assistant", "Understood. Ganache is ideal for local prototype testing without gas fees."),
        ("user", "For the frontend, we use React.js and Vite with separate CSS stylesheets."),
        ("assistant", "Keeping CSS modular and separate from JSX improves maintainability."),
        ("user", "The backend API is built with Node.js Express and connected to MySQL."),
        ("assistant", "Node.js with Express and MySQL handles relational stock logs cleanly."),
    ]

    for role, text in conversation:
        session.add_message(role, text)

    query = "What blockchain tool are we using for testing?"
    print(f"Search Query: '{query}'\n")
    matches = session.search_history(query, top_k=3)

    for m in matches:
        print(f"  [Cosine Sim: {m['similarity']:.4f}] ({m['role']}) {m['content']}")

    session.close()
    Path(DB_FILE).unlink(missing_ok=True)
