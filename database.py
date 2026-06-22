"""
CloudSync Support Agent — Analytics Database
SQLite-backed persistent store for conversations, sessions, and feedback.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from src.config import DB_PATH, setup_logging

logger = setup_logging()


class AnalyticsDB:
    """Thread-safe SQLite analytics store (connection-per-operation pattern)."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self._init_db()

    # ── Schema ─────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        try:
            with self._conn() as conn:
                conn.executescript("""
                    CREATE TABLE IF NOT EXISTS conversations (
                        id                 TEXT PRIMARY KEY,
                        session_id         TEXT,
                        timestamp          TEXT,
                        user_message       TEXT,
                        agent_response     TEXT,
                        persona            TEXT,
                        persona_confidence REAL,
                        sentiment          TEXT,
                        sentiment_score    REAL,
                        retrieval_score    REAL,
                        escalated          INTEGER,
                        turn_count         INTEGER
                    );
                    CREATE TABLE IF NOT EXISTS feedback (
                        id                  INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id     TEXT,
                        session_id          TEXT,
                        timestamp           TEXT,
                        rating              INTEGER,
                        helpful             INTEGER,
                        comment             TEXT
                    );
                    CREATE TABLE IF NOT EXISTS sessions (
                        id            TEXT PRIMARY KEY,
                        started_at    TEXT,
                        ended_at      TEXT,
                        total_turns   INTEGER,
                        escalated     INTEGER,
                        final_persona TEXT,
                        resolved      INTEGER
                    );
                    CREATE INDEX IF NOT EXISTS idx_conv_session ON conversations(session_id);
                    CREATE INDEX IF NOT EXISTS idx_conv_ts      ON conversations(timestamp);
                """)
            logger.info("Analytics DB initialised at %s", self.db_path)
        except Exception as exc:
            logger.error("DB init error: %s", exc)

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ── Writers ────────────────────────────────────────────────────────────

    def log_conversation(self, data: Dict[str, Any]) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO conversations
                       (id,session_id,timestamp,user_message,agent_response,
                        persona,persona_confidence,sentiment,sentiment_score,
                        retrieval_score,escalated,turn_count)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        data.get("id") or hashlib.md5(str(time.time()).encode()).hexdigest(),
                        data.get("session_id", ""),
                        data.get("timestamp", datetime.now().isoformat()),
                        str(data.get("user_message", ""))[:2000],
                        str(data.get("agent_response", ""))[:2000],
                        data.get("persona", ""),
                        float(data.get("persona_confidence", 0)),
                        data.get("sentiment", "neutral"),
                        float(data.get("sentiment_score", 0)),
                        float(data.get("retrieval_score", 0)),
                        int(bool(data.get("escalated", False))),
                        int(data.get("turn_count", 0)),
                    ),
                )
        except Exception as exc:
            logger.error("log_conversation error: %s", exc)

    def log_feedback(
        self,
        session_id: str,
        conv_id: str,
        rating: int,
        helpful: bool,
        comment: str = "",
    ) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT INTO feedback
                       (conversation_id,session_id,timestamp,rating,helpful,comment)
                       VALUES (?,?,?,?,?,?)""",
                    (conv_id, session_id, datetime.now().isoformat(),
                     int(rating), int(helpful), comment),
                )
        except Exception as exc:
            logger.error("log_feedback error: %s", exc)

    def log_session(self, session_id: str, data: Dict[str, Any]) -> None:
        try:
            with self._conn() as conn:
                conn.execute(
                    """INSERT OR REPLACE INTO sessions
                       (id,started_at,ended_at,total_turns,escalated,final_persona,resolved)
                       VALUES (?,?,?,?,?,?,?)""",
                    (
                        session_id,
                        data.get("started_at", datetime.now().isoformat()),
                        data.get("ended_at", datetime.now().isoformat()),
                        int(data.get("total_turns", 0)),
                        int(bool(data.get("escalated", False))),
                        data.get("final_persona", ""),
                        int(bool(data.get("resolved", False))),
                    ),
                )
        except Exception as exc:
            logger.error("log_session error: %s", exc)

    # ── Readers ────────────────────────────────────────────────────────────

    def get_analytics_summary(self) -> Dict[str, Any]:
        try:
            with self._conn() as conn:
                c = conn.cursor()

                c.execute("SELECT COUNT(*) FROM conversations")
                total_convs = c.fetchone()[0]

                c.execute("SELECT COUNT(DISTINCT session_id) FROM conversations")
                total_sessions = c.fetchone()[0]

                c.execute("SELECT persona, COUNT(*) FROM conversations GROUP BY persona ORDER BY COUNT(*) DESC")
                persona_dist = dict(c.fetchall())

                c.execute("SELECT AVG(persona_confidence) FROM conversations WHERE persona_confidence > 0")
                avg_conf = c.fetchone()[0] or 0.0

                c.execute("SELECT AVG(retrieval_score) FROM conversations WHERE retrieval_score > 0")
                avg_retrieval = c.fetchone()[0] or 0.0

                c.execute("SELECT SUM(escalated) FROM conversations")
                escalations = c.fetchone()[0] or 0

                c.execute("SELECT sentiment, COUNT(*) FROM conversations GROUP BY sentiment")
                sentiment_dist = dict(c.fetchall())

                c.execute("SELECT AVG(rating) FROM feedback WHERE rating > 0")
                avg_rating = c.fetchone()[0] or 0.0

                c.execute("SELECT COUNT(*) FROM feedback")
                total_feedback = c.fetchone()[0]

                c.execute("""
                    SELECT DATE(timestamp) AS day, COUNT(*) AS cnt
                    FROM conversations GROUP BY day ORDER BY day DESC LIMIT 7
                """)
                daily_volume: List[Dict[str, Any]] = [
                    {"date": row[0], "count": row[1]} for row in c.fetchall()
                ]

            return {
                "total_conversations":    total_convs,
                "total_sessions":         total_sessions,
                "persona_distribution":   persona_dist,
                "avg_persona_confidence": round(avg_conf * 100, 1),
                "avg_retrieval_score":    round(avg_retrieval * 100, 1),
                "total_escalations":      escalations,
                "escalation_rate":        round(escalations / max(total_convs, 1) * 100, 1),
                "sentiment_distribution": sentiment_dist,
                "avg_feedback_rating":    round(avg_rating, 2),
                "total_feedback":         total_feedback,
                "daily_volume":           daily_volume,
            }
        except Exception as exc:
            logger.error("get_analytics_summary error: %s", exc)
            return {}
