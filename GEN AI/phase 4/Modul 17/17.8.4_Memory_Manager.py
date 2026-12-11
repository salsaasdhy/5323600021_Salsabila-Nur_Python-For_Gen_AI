# 17.8 Exercise 4: Multi-User MemoryManager
# - Routes to the correct PersistentSession by user_id
# - Enforces a maximum history size per user (deleting oldest messages when exceeded)
# - Supports export_session(user_id) -> JSON
# (Tanpa API key, menggunakan SQLite bawaan Python)
import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class PersistentSession:
    """SQLite-backed session store untuk satu user tertentu."""

    db_path: str
    session_id: str
    max_history: int = 10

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
                timestamp   REAL    NOT NULL
            );
            CREATE TABLE IF NOT EXISTS entities (
                session_id  TEXT NOT NULL,
                name        TEXT NOT NULL,
                type        TEXT NOT NULL,
                attributes  TEXT NOT NULL,
                updated_at  REAL NOT NULL,
                PRIMARY KEY (session_id, name)
            );
            CREATE INDEX IF NOT EXISTS idx_messages_session
                ON messages (session_id, id);
        """)
        self._conn.commit()

    def add_message(self, role: str, content: str) -> None:
        self._conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?,?,?,?)",
            (self.session_id, role, content, time.time()),
        )
        self._enforce_max_history()
        self._conn.commit()

    def _enforce_max_history(self) -> None:
        """Hapus pesan paling lama jika jumlah pesan user melebihi max_history."""
        count = self.message_count()
        if count > self.max_history:
            excess = count - self.max_history
            self._conn.execute(
                """DELETE FROM messages
                   WHERE id IN (
                       SELECT id FROM messages
                       WHERE session_id=?
                       ORDER BY id ASC
                       LIMIT ?
                   )""",
                (self.session_id, excess),
            )

    def get_all_messages(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT id, role, content, timestamp FROM messages WHERE session_id=? ORDER BY id ASC",
            (self.session_id,),
        ).fetchall()
        return [
            {"id": r[0], "role": r[1], "content": r[2], "timestamp": r[3]}
            for r in rows
        ]

    def message_count(self) -> int:
        return self._conn.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?",
            (self.session_id,),
        ).fetchone()[0]

    def upsert_entity(self, name: str, entity_type: str, attributes: dict) -> None:
        existing = self._conn.execute(
            "SELECT attributes FROM entities WHERE session_id=? AND name=?",
            (self.session_id, name),
        ).fetchone()
        merged = json.loads(existing[0]) if existing else {}
        merged.update(attributes)

        self._conn.execute(
            """INSERT OR REPLACE INTO entities
               (session_id, name, type, attributes, updated_at)
               VALUES (?,?,?,?,?)""",
            (self.session_id, name, entity_type, json.dumps(merged), time.time()),
        )
        self._conn.commit()

    def get_entities(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT name, type, attributes FROM entities WHERE session_id=?",
            (self.session_id,),
        ).fetchall()
        return [{"name": r[0], "type": r[1], "attributes": json.loads(r[2])} for r in rows]

    def close(self) -> None:
        self._conn.close()


class MemoryManager:
    """
    Multi-user memory router yang mengelola PersistentSession per user_id,
    membatasi kapasitas riwayat maksimum tiap user, dan mengekspor sesi ke JSON.
    """

    def __init__(self, db_path: str = "/tmp/multi_user_memory.db", max_history_per_user: int = 6):
        self.db_path = db_path
        self.max_history_per_user = max_history_per_user
        self._sessions: dict[str, PersistentSession] = {}

    def get_session(self, user_id: str) -> PersistentSession:
        """Route ke PersistentSession yang sesuai untuk user_id."""
        if user_id not in self._sessions:
            self._sessions[user_id] = PersistentSession(
                db_path=self.db_path,
                session_id=user_id,
                max_history=self.max_history_per_user,
            )
        return self._sessions[user_id]

    def add_message(self, user_id: str, role: str, content: str) -> None:
        session = self.get_session(user_id)
        session.add_message(role, content)

    def upsert_entity(self, user_id: str, name: str, entity_type: str, attributes: dict) -> None:
        session = self.get_session(user_id)
        session.upsert_entity(name, entity_type, attributes)

    def get_history(self, user_id: str) -> list[dict]:
        return self.get_session(user_id).get_all_messages()

    def export_session(self, user_id: str) -> str:
        """Ekspor seluruh data sesi milik user_id menjadi string JSON terformat."""
        session = self.get_session(user_id)
        payload = {
            "user_id": user_id,
            "max_history_limit": self.max_history_per_user,
            "total_messages": session.message_count(),
            "messages": session.get_all_messages(),
            "entities": session.get_entities(),
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def close_all(self) -> None:
        for s in self._sessions.values():
            s.close()
        self._sessions.clear()


if __name__ == "__main__":
    DB_PATH = "/tmp/multi_user_ex4.db"
    Path(DB_PATH).unlink(missing_ok=True)

    # Batas maksimum 4 pesan per user
    manager = MemoryManager(db_path=DB_PATH, max_history_per_user=4)

    # User 1: Alice mengirim 6 pesan (2 pesan tertua otomatis terhapus)
    alice_msgs = [
        ("user", "Msg 1: Hi, I am Alice."),
        ("assistant", "Msg 2: Hello Alice!"),
        ("user", "Msg 3: I work on NLP models."),
        ("assistant", "Msg 4: Nice, what framework?"),
        ("user", "Msg 5: Mostly PyTorch and HuggingFace."),
        ("assistant", "Msg 6: Great combination for NLP."),
    ]
    for role, text in alice_msgs:
        manager.add_message("user_alice", role, text)
    manager.upsert_entity("user_alice", "Alice", "PERSON", {"domain": "NLP", "tools": "PyTorch"})

    # User 2: Budi mengirim 2 pesan
    manager.add_message("user_budi", "user", "Halo, saya Budi dari Surabaya.")
    manager.add_message("user_budi", "assistant", "Halo Budi! Ada yang bisa dibantu?")
    manager.upsert_entity("user_budi", "Budi", "PERSON", {"city": "Surabaya"})

    print("=== Export Session: user_alice (Max 4 pesan tersimpan) ===")
    print(manager.export_session("user_alice"))

    print("\n=== Export Session: user_budi ===")
    print(manager.export_session("user_budi"))

    manager.close_all()
    Path(DB_PATH).unlink(missing_ok=True)
