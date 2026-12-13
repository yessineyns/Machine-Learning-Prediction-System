"""Tiny SQLite store for the prediction history shown on the dashboard.

We use Python's built-in sqlite3 module: no server, no extra dependency.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    customer TEXT NOT NULL,
    churn_probability REAL NOT NULL,
    will_churn INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    model TEXT NOT NULL
)
"""


class PredictionStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, customer: dict, prediction: dict, model: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO predictions (created_at, customer, churn_probability, will_churn,"
                " risk_level, model) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    json.dumps(customer),
                    prediction["churn_probability"],
                    int(prediction["will_churn"]),
                    prediction["risk_level"],
                    model,
                ),
            )

    def recent(self, limit: int = 20) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {**dict(r), "customer": json.loads(r["customer"]), "will_churn": bool(r["will_churn"])}
            for r in rows
        ]
