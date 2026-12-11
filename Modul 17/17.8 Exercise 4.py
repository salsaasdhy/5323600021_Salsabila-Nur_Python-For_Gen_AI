# ============================================================
# Module 17 - Memory & State
# 17.8 Exercise 4
# ------------------------------------------------------------
# Build a multi-user memory system: a MemoryManager class that routes to
# the correct PersistentSession by user_id, enforces a maximum history
# size per user (deleting oldest messages when exceeded), and supports
# export_session(user_id) → JSON.
# ============================================================


import json, time, sqlite3
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


# ── Dari subbab sebelumnya (diperlukan agar file ini bisa jalan) ──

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


# Exercise 4 - MemoryManager multi-user
# Routing ke PersistentSession per user_id, batas riwayat per user
# (pesan terlama dihapus saat melebihi batas), dan export_session → JSON.


class MemoryManager:
    def __init__(self, db_path: str = "multi_user_memory.db", max_history: int = 6):
        self.db_path = db_path
        self.max_history = max_history
        self._sessions: dict[str, PersistentSession] = {}

    def _session(self, user_id: str) -> PersistentSession:
        if user_id not in self._sessions:
            self._sessions[user_id] = PersistentSession(self.db_path, session_id=user_id,
                                                        max_window=self.max_history)
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self._session(user_id)
        session.add_message(role, content)
        self._enforce_limit(session)

    def _enforce_limit(self, session: PersistentSession) -> None:
        excess = session.message_count() - self.max_history
        if excess > 0:
            session._conn.execute(
                """DELETE FROM messages WHERE id IN (
                       SELECT id FROM messages WHERE session_id=?
                       ORDER BY timestamp ASC, id ASC LIMIT ?)""",
                (session.session_id, excess),
            )
            session._conn.commit()

    def get_history(self, user_id: str) -> list[dict]:
        return self._session(user_id).get_recent_messages(self.max_history)

    def upsert_entity(self, user_id: str, name: str, entity_type: str, attributes: dict) -> None:
        self._session(user_id).upsert_entity(name, entity_type, attributes)

    def save_summary(self, user_id: str, summary: str) -> None:
        self._session(user_id).save_summary(summary)

    def export_session(self, user_id: str, path: Optional[str] = None) -> str:
        s = self._session(user_id)
        data = {
            "user_id": user_id,
            "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "message_count": s.message_count(),
            "messages": s.get_recent_messages(self.max_history),
            "entities": s.get_entities(),
            "summary": s.load_summary(),
        }
        text = json.dumps(data, indent=2, ensure_ascii=False)
        if path:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def close(self) -> None:
        for s in self._sessions.values():
            s.close()
        self._sessions.clear()


if __name__ == "__main__":
    DB = "multi_user_memory.db"
    manager = MemoryManager(DB, max_history=4)

    for i in range(1, 6):  # 10 pesan untuk andi → hanya 4 terakhir disimpan
        manager.add_message("andi", "user", f"Pertanyaan Andi ke-{i}")
        manager.add_message("andi", "assistant", f"Jawaban untuk pertanyaan ke-{i}")
    manager.add_message("sari", "user", "Halo, saya Sari dari Malang.")
    manager.add_message("sari", "assistant", "Halo Sari! Ada yang bisa dibantu?")
    manager.upsert_entity("sari", "Sari", "PERSON", {"city": "Malang"})
    manager.save_summary("sari", "Sari dari Malang baru memulai percakapan.")

    print("========== RIWAYAT ANDI (max 4) ==========")
    for m in manager.get_history("andi"):
        print(f"  [{m['role']}] {m['content']}")

    print("\n========== RIWAYAT SARI ==========")
    for m in manager.get_history("sari"):
        print(f"  [{m['role']}] {m['content']}")

    print("\n========== EXPORT SESSION SARI (JSON) ==========")
    print(manager.export_session("sari", path="export_sari.json"))
    print("\nFile export_sari.json tersimpan.")

    manager.close()
    Path(DB).unlink()
