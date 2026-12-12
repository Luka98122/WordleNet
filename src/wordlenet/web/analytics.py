"""SQLite-backed run analytics for the hosted WordleNet game.

One row per game ("run"): the word the visitor picked, every guess the model made
(with tile feedback), the outcome, a UTC timestamp, the visitor's IP and user agent,
and whether the visitor pressed "Play again" afterwards.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               TEXT PRIMARY KEY,
    created_at       TEXT NOT NULL,          -- UTC ISO-8601, e.g. 2026-12-12T13:05:44.120Z
    ip               TEXT,
    user_agent       TEXT,
    session_id       TEXT,                   -- random per-browser id (localStorage)
    secret           TEXT NOT NULL,          -- word the visitor picked
    guesses          TEXT NOT NULL,          -- JSON list of the model's guesses, in order
    tiles            TEXT NOT NULL,          -- JSON list of 5-tile feedback per guess (0 gray, 1 yellow, 2 green)
    won              INTEGER NOT NULL,
    num_turns        INTEGER NOT NULL,
    played_again     INTEGER NOT NULL DEFAULT 0,  -- visitor pressed "Play again" after this run
    played_again_at  TEXT,
    next_run_id      TEXT,                   -- run started via that "Play again" press
    previous_run_id  TEXT,                   -- run this one was started from (if any)
    replay_count     INTEGER NOT NULL DEFAULT 0   -- times the visitor re-watched this run's animation
);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at);
CREATE INDEX IF NOT EXISTS idx_runs_session ON runs(session_id);
"""

EXPORT_COLUMNS = (
    "id",
    "created_at",
    "ip",
    "user_agent",
    "session_id",
    "secret",
    "guesses",
    "tiles",
    "won",
    "num_turns",
    "played_again",
    "played_again_at",
    "next_run_id",
    "previous_run_id",
    "replay_count",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class AnalyticsStore:
    """Thread-safe append-mostly store of game runs."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    def record_run(
        self,
        *,
        secret: str,
        guesses: Sequence[str],
        tiles: Sequence[Sequence[int]],
        won: bool,
        ip: Optional[str],
        user_agent: Optional[str],
        session_id: Optional[str],
        previous_run_id: Optional[str] = None,
    ) -> str:
        """Insert a run. If `previous_run_id` belongs to the same session, mark it played_again."""
        run_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self._lock:
            linked_prev: Optional[str] = None
            if previous_run_id and session_id:
                row = self._conn.execute(
                    "SELECT id FROM runs WHERE id = ? AND session_id = ?",
                    (previous_run_id, session_id),
                ).fetchone()
                if row is not None:
                    linked_prev = previous_run_id
            self._conn.execute(
                """
                INSERT INTO runs (id, created_at, ip, user_agent, session_id, secret, guesses,
                                  tiles, won, num_turns, previous_run_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    now,
                    ip,
                    (user_agent or "")[:400],
                    session_id,
                    secret,
                    json.dumps(list(guesses)),
                    json.dumps([list(t) for t in tiles]),
                    1 if won else 0,
                    len(guesses),
                    linked_prev,
                ),
            )
            if linked_prev:
                self._conn.execute(
                    """
                    UPDATE runs SET played_again = 1,
                                    played_again_at = COALESCE(played_again_at, ?),
                                    next_run_id = COALESCE(next_run_id, ?)
                    WHERE id = ?
                    """,
                    (now, run_id, linked_prev),
                )
            self._conn.commit()
        return run_id

    def record_play_again(self, run_id: str, session_id: Optional[str]) -> bool:
        """The visitor pressed "Play again" after `run_id` (recorded at press time)."""
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE runs SET played_again = 1, played_again_at = COALESCE(played_again_at, ?)
                WHERE id = ? AND session_id IS ?
                """,
                (utc_now_iso(), run_id, session_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def record_replay(self, run_id: str, session_id: Optional[str]) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE runs SET replay_count = replay_count + 1 WHERE id = ? AND session_id IS ?",
                (run_id, session_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return dict(row) if row else None

    def recent_runs(self, limit: int = 200) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (int(limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT COUNT(*)                      AS runs,
                       COUNT(DISTINCT ip)            AS unique_ips,
                       COUNT(DISTINCT session_id)    AS unique_sessions,
                       COALESCE(SUM(won), 0)         AS wins,
                       COALESCE(SUM(played_again),0) AS played_again,
                       COALESCE(SUM(replay_count),0) AS replays,
                       AVG(CASE WHEN won = 1 THEN num_turns END) AS avg_turns_won
                FROM runs
                """
            ).fetchone()
            top = self._conn.execute(
                "SELECT secret, COUNT(*) AS n FROM runs GROUP BY secret ORDER BY n DESC, secret LIMIT 10"
            ).fetchall()
        d = dict(row)
        d["top_words"] = [dict(t) for t in top]
        return d

    def export_csv(self) -> str:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {', '.join(EXPORT_COLUMNS)} FROM runs ORDER BY created_at"
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(EXPORT_COLUMNS)
        for r in rows:
            writer.writerow([r[c] for c in EXPORT_COLUMNS])
        return buf.getvalue()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
