import json
import sqlite3
import threading
from datetime import datetime
from typing import Any, Dict, Optional

from .config import TRAINING_ROOT

DB_PATH = TRAINING_ROOT / "studio_state.db"


class StateDB:
    """Lightweight SQLite store for persistent Obsidian scans, selections, and studio UI state."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS obsidian_scans (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    vault_path TEXT NOT NULL,
                    total_notes INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    scanned_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_obsidian_scan(self, scan_data: Dict[str, Any]) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        payload = dict(scan_data, scanned_at=now)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO obsidian_scans (id, vault_path, total_notes, payload_json, scanned_at)
                VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    vault_path = excluded.vault_path,
                    total_notes = excluded.total_notes,
                    payload_json = excluded.payload_json,
                    scanned_at = excluded.scanned_at
                """,
                (
                    scan_data.get("vault_path", ""),
                    int(scan_data.get("total_notes", 0)),
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
            conn.commit()

    def load_obsidian_scan(self) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT payload_json FROM obsidian_scans WHERE id = 1").fetchone()
            if not row:
                return None
            try:
                return json.loads(row["payload_json"])
            except Exception:
                return None

    def set_value(self, key: str, value: Any) -> None:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kv_state (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )
            conn.commit()

    def get_value(self, key: str, default: Any = None) -> Any:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT value_json FROM kv_state WHERE key = ?", (key,)).fetchone()
            if not row:
                return default
            try:
                return json.loads(row["value_json"])
            except Exception:
                return default

    def get_all_kv(self) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM kv_state").fetchall()
            out: Dict[str, Any] = {}
            for r in rows:
                try:
                    out[r["key"]] = json.loads(r["value_json"])
                except Exception:
                    continue
            return out


state_db = StateDB()
