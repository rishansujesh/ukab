"""Append-only forecasts and subsequent results for the local dashboard."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

Row = dict[str, Any]


class Ledger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with closing(self.connect()) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS forecasts (
                    id INTEGER PRIMARY KEY,
                    fight TEXT NOT NULL,
                    day TEXT NOT NULL,
                    issued_at TEXT NOT NULL,
                    market INTEGER NOT NULL,
                    payload TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS forecasts_by_fight ON forecasts(fight, id);
                CREATE TABLE IF NOT EXISTS results (
                    fight TEXT PRIMARY KEY,
                    winner TEXT,
                    detail TEXT NOT NULL
                );
            """)

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def save(self, forecast: Row) -> None:
        with closing(self.connect()) as db, db:
            db.execute(
                "INSERT INTO forecasts(fight,day,issued_at,market,payload) VALUES (?,?,?,?,?)",
                (
                    forecast["fight_id"],
                    forecast["day"],
                    forecast["issued_at"],
                    int(forecast["market_a"] is not None),
                    json.dumps(forecast, allow_nan=False),
                ),
            )

    def latest(self, fight_id: str) -> Row | None:
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT payload FROM forecasts WHERE fight=? ORDER BY id DESC LIMIT 1",
                (fight_id,),
            ).fetchone()
        return json.loads(row["payload"]) if row else None

    def unsettled_days(self) -> list[str]:
        with closing(self.connect()) as db:
            return [
                r["day"]
                for r in db.execute("""
                SELECT DISTINCT f.day FROM forecasts f
                LEFT JOIN results r ON r.fight=f.fight WHERE r.fight IS NULL ORDER BY f.day
            """)
            ]

    def settle(self, cards: list[Row]) -> None:
        outcomes = [
            (f["id"], f["winner"], f["detail"])
            for card in cards
            for f in card["fights"]
            if f["state"] in {"post", "canceled"}
        ]
        with closing(self.connect()) as db, db:
            db.executemany(
                """
                INSERT INTO results(fight,winner,detail)
                SELECT ?,?,? WHERE EXISTS(SELECT 1 FROM forecasts WHERE fight=?)
                ON CONFLICT(fight) DO UPDATE SET winner=excluded.winner,detail=excluded.detail
            """,
                [(*row, row[0]) for row in outcomes],
            )

    def feedback(self) -> Row:
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT f.fight,f.market,f.payload,r.winner
                FROM forecasts f JOIN results r ON f.fight=r.fight
                WHERE r.winner IS NOT NULL
                ORDER BY f.id
            """).fetchall()
        observations: dict[str, dict[str, Row]] = {"ukab": {}, "blend": {}}
        for row in rows:
            payload = json.loads(row["payload"])
            if not payload.get("verified_pre_fight") or row["winner"] not in {
                f["id"] for f in payload["fighters"]
            }:
                continue
            for method in observations:
                if method == "ukab" or row["market"]:
                    observations[method].setdefault(
                        row["fight"], score_forecast(payload, row["winner"], method)
                    )
        return {k: summarize(list(rows.values())) for k, rows in observations.items()}


def score_forecast(forecast: Row, winner: str, method: str) -> Row:
    p = forecast[f"{method}_a"]
    first, second = forecast["fighters"]
    if winner not in (first["id"], second["id"]):
        raise ValueError("Winner does not match the saved forecast.")
    picked = first if p >= 0.5 else second
    actual = p if winner == first["id"] else 1 - p
    return {
        "correct": picked["id"] == winner,
        "pick": picked["name"],
        "confidence": max(p, 1 - p),
        "winner_probability": actual,
        "brier": (1 - actual) ** 2,
        "log_loss": -math.log(max(actual, 1e-6)),
    }


def summarize(rows: list[Row]) -> Row:
    n = len(rows)
    return {
        "bouts": n,
        "correct": sum(r["correct"] for r in rows),
        "brier": sum(r["brier"] for r in rows) / n if n else None,
        "log_loss": sum(r["log_loss"] for r in rows) / n if n else None,
    }
