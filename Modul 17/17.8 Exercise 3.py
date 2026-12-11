# ============================================================
# Module 17 - Memory & State
# 17.8 Exercise 3
# ------------------------------------------------------------
# Extend PersistentSession with a search_history(query: str) ->
# list[dict] method that embeds the query and finds the most relevant
# past messages using cosine similarity computed in Python (no
# additional vector DB needed).
# ============================================================


import os, math, json, time, sqlite3
from openai import OpenAI
from pathlib import Path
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

# ── Embedding ─────────────────────────────────────────────────────────────────
def embed_texts(texts: list[str], model: str = "openai/text-embedding-3-small") -> list[list[float]]:
    """Embed a list of texts. Handles batching for large inputs."""
    BATCH_SIZE = 100  # OpenAI accepts up to 2048 per call; use 100 for safety
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = openai_client.embeddings.create(model=model, input=batch)
        batch_embeddings = [e.embedding for e in sorted(response.data, key=lambda x: x.index)]
        all_embeddings.extend(batch_embeddings)

    return all_embeddings


@dataclass
class PersistentSession:
    """
    SQLite-backed memory store for cross-session persistence.
    Stores message history, entity facts, and session summaries.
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
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                timestamp   REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entities (
                session_id  TEXT NOT NULL,
                name        TEXT NOT NULL,
                type        TEXT NOT NULL,
                attributes  TEXT NOT NULL,
                updated_at  REAL NOT NULL,
                PRIMARY KEY (session_id, name)
            );
            CREATE TABLE IF NOT EXISTS summaries (
                session_id  TEXT PRIMARY KEY,
                content     TEXT NOT NULL,
                updated_at  REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages (session_id, timestamp);
        """)
        self._conn.commit()

    # ── Messages ───────────────────────────────────────────
    def add_message(self, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?,?,?,?)",
            (self.session_id, role, content, time.time())
        )
        self._conn.commit()

    def get_recent_messages(self, n: Optional[int] = None) -> list[dict]:
        limit = n or self.max_window
        rows = self._conn.execute(
            """SELECT role, content FROM messages
               WHERE session_id=?
               ORDER BY timestamp DESC LIMIT ?""",
            (self.session_id, limit)
        ).fetchall()
        return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def message_count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?",
            (self.session_id,)
        ).fetchone()[0]

    # ── Entities ───────────────────────────────────────────
    def upsert_entity(self, name: str, entity_type: str, attributes: dict) -> None:
        existing = self._conn.execute(
            "SELECT attributes FROM entities WHERE session_id=? AND name=?",
            (self.session_id, name)
        ).fetchone()

        if existing:
            merged = json.loads(existing[0])
            merged.update(attributes)
        else:
            merged = attributes

        self._conn.execute(
            """INSERT OR REPLACE INTO entities
               (session_id, name, type, attributes, updated_at)
               VALUES (?,?,?,?,?)""",
            (self.session_id, name, entity_type, json.dumps(merged), time.time())
        )
        self._conn.commit()

    def get_entities(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT name, type, attributes FROM entities WHERE session_id=?",
            (self.session_id,)
        ).fetchall()
        return [
            {"name": r[0], "type": r[1], "attributes": json.loads(r[2])}
            for r in rows
        ]

    # ── Summary ────────────────────────────────────────────
    def save_summary(self, summary: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO summaries (session_id, content, updated_at) VALUES (?,?,?)",
            (self.session_id, summary, time.time())
        )
        self._conn.commit()

    def load_summary(self) -> Optional[str]:
        row = self._conn.execute(
            "SELECT content FROM summaries WHERE session_id=?",
            (self.session_id,)
        ).fetchone()
        return row[0] if row else None

    def close(self) -> None:
        self._conn.close()

# ── Akhir kode dari subbab sebelumnya ──


# ── Latihan ──


# Exercise 3 - PersistentSession.search_history(query)
# Embed query, cari pesan lama paling relevan dengan cosine similarity
# yang dihitung di Python (tanpa vector DB). Embedding pesan di-cache di SQLite.


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SearchablePersistentSession(PersistentSession):
    def _init_schema(self) -> None:
        super()._init_schema()
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS message_embeddings (
                message_id  INTEGER PRIMARY KEY,
                embedding   TEXT NOT NULL
            )
        """)
        self._conn.commit()

    def _ensure_embeddings(self) -> None:
        """Embed pesan yang belum punya embedding (sekali saja, lalu di-cache)."""
        rows = self._conn.execute(
            """SELECT m.id, m.content FROM messages m
               LEFT JOIN message_embeddings e ON e.message_id = m.id
               WHERE m.session_id = ? AND e.message_id IS NULL""",
            (self.session_id,),
        ).fetchall()
        if not rows:
            return
        vectors = embed_texts([content for _, content in rows])
        self._conn.executemany(
            "INSERT INTO message_embeddings (message_id, embedding) VALUES (?, ?)",
            [(mid, json.dumps(vec)) for (mid, _), vec in zip(rows, vectors)],
        )
        self._conn.commit()

    def search_history(self, query: str, k: int = 3) -> list[dict]:
        self._ensure_embeddings()
        q_vec = embed_texts([query])[0]
        rows = self._conn.execute(
            """SELECT m.role, m.content, m.timestamp, e.embedding
               FROM messages m JOIN message_embeddings e ON e.message_id = m.id
               WHERE m.session_id = ?""",
            (self.session_id,),
        ).fetchall()
        scored = [
            {"role": role, "content": content, "timestamp": ts,
             "similarity": round(cosine(q_vec, json.loads(emb)), 4)}
            for role, content, ts, emb in rows
        ]
        return sorted(scored, key=lambda r: r["similarity"], reverse=True)[:k]


if __name__ == "__main__":
    DB = "searchable_session.db"
    s = SearchablePersistentSession(DB, session_id="user_rina")

    for role, content in [
        ("user", "I'm planning a trip to Yogyakarta next month."),
        ("assistant", "Great! Don't miss Borobudur and Prambanan temples."),
        ("user", "My laptop has 16 GB RAM, can I run a local embedding model?"),
        ("assistant", "Yes, small models like all-MiniLM run fine on 16 GB RAM."),
        ("user", "I'm allergic to peanuts, so be careful with food suggestions."),
        ("assistant", "Noted! I'll avoid peanut-based dishes like pecel or gado-gado."),
    ]:
        s.add_message(role, content)

    for query in ["What food should I avoid?", "Which temples did you recommend?", "hardware specs"]:
        print(f"\n========== SEARCH: {query} ==========")
        for r in s.search_history(query, k=2):
            print(f"  [{r['similarity']:.4f}] {r['role']}: {r['content']}")

    s.close()
    Path(DB).unlink()
