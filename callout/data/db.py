"""SQLite persistence and event-bus logger for matches, commands, latencies, and errors."""

from __future__ import annotations

import json
from pathlib import Path
import queue
import sqlite3
import threading
import time
from typing import Any, Optional

from callout.core.bus import EventBus, Subscription
from callout.core.models import Event


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS matches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    ended_at REAL,
    deck_json TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS commands (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id INTEGER,
    plan_id TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    plan_json TEXT,
    confidence REAL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    FOREIGN KEY(match_id) REFERENCES matches(id)
);

CREATE TABLE IF NOT EXISTS stage_latencies (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plan_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    t_perf REAL NOT NULL,
    delta_ms REAL
);

CREATE TABLE IF NOT EXISTS errors (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    message TEXT NOT NULL,
    details TEXT,
    created_at REAL NOT NULL
);
"""


class Database:
    """Thread-safe SQLite wrapper for CallOut telemetry and match logs."""

    def __init__(self, db_path: str | Path = "callout_data.db") -> None:
        """Open (or create) the SQLite database and ensure schema exists."""
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    def start_match(
        self,
        deck: Optional[list[str]] = None,
        notes: str = "",
    ) -> int:
        """Insert a new match row and return its match_id."""
        deck_json = json.dumps(deck or [])
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO matches (started_at, deck_json, notes) VALUES (?, ?, ?)",
                (now, deck_json, notes),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def end_match(self, match_id: int) -> None:
        """Mark a match as ended."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                "UPDATE matches SET ended_at = ? WHERE id = ?",
                (now, match_id),
            )
            self._conn.commit()

    def log_command(
        self,
        plan_id: str,
        raw_text: str,
        plan_json: str = "",
        confidence: float = 0.0,
        status: str = "parsed",
        match_id: Optional[int] = None,
    ) -> int:
        """Record a parsed command/plan and return its row id."""
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO commands
                    (match_id, plan_id, raw_text, plan_json, confidence, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (match_id, plan_id, raw_text, plan_json, confidence, status, now),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def update_command_status(self, plan_id: str, status: str) -> None:
        """Update the status of a logged command by plan_id."""
        with self._lock:
            self._conn.execute(
                "UPDATE commands SET status = ? WHERE plan_id = ?",
                (status, plan_id),
            )
            self._conn.commit()

    def log_stage_latency(
        self,
        plan_id: str,
        stage: str,
        t_perf: float,
        delta_ms: Optional[float] = None,
    ) -> None:
        """Record a single pipeline stage timestamp and optional delta in ms."""
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO stage_latencies (plan_id, stage, t_perf, delta_ms)
                VALUES (?, ?, ?, ?)
                """,
                (plan_id, stage, t_perf, delta_ms),
            )
            self._conn.commit()

    def log_error(
        self,
        source: str,
        message: str,
        details: str = "",
    ) -> None:
        """Record an error event."""
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO errors (source, message, details, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (source, message, details, now),
            )
            self._conn.commit()

    def get_recent_commands(self, limit: int = 20) -> list[dict[str, Any]]:
        """Return the most recent logged commands."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM commands ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_stage_latencies(self, plan_id: str) -> list[dict[str, Any]]:
        """Return all stage latency rows for a given plan_id."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM stage_latencies WHERE plan_id = ? ORDER BY id ASC",
                (plan_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()


class DbEventLogger:
    """Background event-bus subscriber that persists telemetry to SQLite."""

    EVENT_TYPES: tuple[str, ...] = (
        "command.created",
        "command.status",
        "metric.stage",
        "error",
    )

    def __init__(
        self,
        bus: EventBus,
        db: Database,
        match_id: Optional[int] = None,
    ) -> None:
        """Subscribe to bus events and prepare background writer thread."""
        self._bus = bus
        self._db = db
        self.match_id = match_id
        self._sub: Subscription = bus.subscribe(self.EVENT_TYPES, maxsize=512)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background SQLite writer thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="DbEventLogger",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the writer thread to flush remaining events and stop."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        self._bus.unsubscribe(self._sub)

    def _run(self) -> None:
        """Drain events from the subscription queue until stopped and flushed."""
        while not self._stop_event.is_set() or not self._sub.queue.empty():
            try:
                event = self._sub.get(timeout=0.1)
            except queue.Empty:
                continue
            self._handle_event(event)

    def _handle_event(self, event: Event) -> None:
        """Persist a single bus event to the appropriate SQLite table."""
        p = event.payload
        if event.type == "command.created":
            self._db.log_command(
                plan_id=str(p.get("plan_id", "")),
                raw_text=str(p.get("raw_text", "")),
                plan_json=str(p.get("plan_json", "")),
                confidence=float(p.get("confidence", 0.0)),
                status=str(p.get("status", "parsed")),
                match_id=p.get("match_id", self.match_id),
            )
        elif event.type == "command.status":
            self._db.update_command_status(
                plan_id=str(p.get("plan_id", "")),
                status=str(p.get("status", "")),
            )
        elif event.type == "metric.stage":
            self._db.log_stage_latency(
                plan_id=str(p.get("plan_id", "")),
                stage=str(p.get("stage", "")),
                t_perf=float(p.get("t_perf", event.t)),
                delta_ms=p.get("delta_ms"),
            )
        elif event.type == "error":
            self._db.log_error(
                source=str(p.get("source", "unknown")),
                message=str(p.get("message", "")),
                details=str(p.get("details", "")),
            )
