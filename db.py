import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

DB_PATH = "edgesort.db"


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                scores TEXT NOT NULL
            )"""
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                label TEXT NOT NULL,
                min_confidence REAL NOT NULL,
                action TEXT NOT NULL
            )"""
        )


def log_detection(label: str, confidence: float, scores_json: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO detections (ts, label, confidence, scores) VALUES (?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), label, confidence, scores_json),
        )


def recent_detections(limit: int = 50):
    with get_conn() as conn:
        cur = conn.execute(
            "SELECT ts, label, confidence FROM detections ORDER BY id DESC LIMIT ?", (limit,)
        )
        return cur.fetchall()


def add_rule(label: str, min_confidence: float, action: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO rules (label, min_confidence, action) VALUES (?, ?, ?)",
            (label, min_confidence, action),
        )


def list_rules():
    with get_conn() as conn:
        cur = conn.execute("SELECT id, label, min_confidence, action FROM rules")
        return cur.fetchall()


def delete_rule(rule_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM rules WHERE id = ?", (rule_id,))
