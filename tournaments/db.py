"""SQLite storage for tournaments: players (pinned agents), batches (one per run invocation), games and seats."""

from __future__ import annotations

import json
import os
import sqlite3
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB = os.path.join(ROOT, "tournaments", "results.sqlite")

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,     -- the canonical spec, e.g. 'mlp@iter012', 'heuristic', 'llm:gpt-4o-mini'
    kind        TEXT NOT NULL,            -- random | heuristic | value | llm
    config      TEXT NOT NULL,            -- JSON: everything needed to rebuild the agent (never an API key)
    weights_path TEXT,                    -- value players: the snapshot directory, relative to the repo root
    weights_sha TEXT,                     -- value players: sha256 over the snapshot's files
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS batches (
    name        TEXT PRIMARY KEY,
    started_at  TEXT NOT NULL,
    command     TEXT NOT NULL,
    code_version TEXT                     -- git commit (+ '-dirty' if the tree had uncommitted changes)
);
CREATE TABLE IF NOT EXISTS games (
    id          INTEGER PRIMARY KEY,
    batch       TEXT NOT NULL REFERENCES batches(name),
    seed        INTEGER NOT NULL,
    round_cap   INTEGER NOT NULL,
    status      TEXT NOT NULL,            -- done | failed
    error       TEXT,
    rounds      INTEGER,
    capped      INTEGER,                  -- 1 if the round cap ended it (rewards split by army share squared)
    seconds     REAL,
    finished_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS seats (
    game_id     INTEGER NOT NULL REFERENCES games(id),
    seat        INTEGER NOT NULL,         -- turn order, 0 moves first
    player_id   INTEGER NOT NULL REFERENCES players(id),
    reward      REAL,                     -- 1 win / 0 loss; at the cap 0.4 split by army share squared
    rank        INTEGER,                  -- 1 = best; ties share a rank
    eliminated_at INTEGER,                -- elimination order (0 = first out); NULL if alive at the end
    territories INTEGER,
    armies      INTEGER,
    stats       TEXT,                     -- JSON: the agent's own counters (LLM tokens/cost, positions scored, ...)
    PRIMARY KEY (game_id, seat)
);
CREATE INDEX IF NOT EXISTS seats_player ON seats(player_id);
"""


def connect(path: str = DEFAULT_DB) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    return con


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def upsert_player(con: sqlite3.Connection, p: dict) -> int:
    """Insert a resolved player (see players.resolve) or return the existing id. A name already bound to
    different weights or config is refused: one name, one agent."""
    row = con.execute("SELECT id, config, weights_sha FROM players WHERE name = ?", (p["name"],)).fetchone()
    config = json.dumps(p["config"], sort_keys=True)
    if row is not None:
        if row["weights_sha"] != p.get("weights_sha"):
            raise ValueError(f"player {p['name']!r} is already in the database with different weights "
                             f"({row['weights_sha'][:12] if row['weights_sha'] else None} vs "
                             f"{(p.get('weights_sha') or '')[:12]}); snapshot tags must not be reused")
        if row["config"] != config:
            raise ValueError(f"player {p['name']!r} is already in the database with a different config:\n"
                             f"  stored: {row['config']}\n  now:    {config}")
        return row["id"]
    cur = con.execute("INSERT INTO players (name, kind, config, weights_path, weights_sha, created_at) "
                      "VALUES (?, ?, ?, ?, ?, ?)",
                      (p["name"], p["kind"], config, p.get("weights_path"), p.get("weights_sha"), now()))
    con.commit()
    return cur.lastrowid


def add_batch(con: sqlite3.Connection, name: str, command: str, code_version: str | None):
    con.execute("INSERT OR IGNORE INTO batches (name, started_at, command, code_version) VALUES (?, ?, ?, ?)",
                (name, now(), command, code_version))
    con.commit()


def insert_game(con: sqlite3.Connection, batch: str, res: dict) -> int:
    """Store one finished (or failed) game and its seats in one transaction."""
    with con:
        cur = con.execute("INSERT INTO games (batch, seed, round_cap, status, error, rounds, capped, seconds, finished_at) "
                          "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                          (batch, res["seed"], res["round_cap"], "done" if res["ok"] else "failed", res.get("error"),
                           res.get("rounds"), int(res["capped"]) if "capped" in res else None, res.get("seconds"), now()))
        gid = cur.lastrowid
        for s in res["seats"]:
            con.execute("INSERT INTO seats (game_id, seat, player_id, reward, rank, eliminated_at, territories, armies, stats) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (gid, s["seat"], s["player_id"], s.get("reward"), s.get("rank"), s.get("eliminated_at"),
                         s.get("territories"), s.get("armies"), json.dumps(s.get("stats")) if s.get("stats") else None))
    return gid


def game_counts(con: sqlite3.Connection) -> dict:
    """player_id -> number of finished games it has played."""
    rows = con.execute("SELECT s.player_id, COUNT(*) AS n FROM seats s JOIN games g ON g.id = s.game_id "
                       "WHERE g.status = 'done' GROUP BY s.player_id").fetchall()
    return {r["player_id"]: r["n"] for r in rows}
