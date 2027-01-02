"""SQLite storage. One file (data/clipforge.db) is the source of truth for
sessions, moments, clips and posts, so the bot and the pipeline always agree.

Uses the standard-library sqlite3 module in WAL mode: several readers and one
writer at a time, which fits a single-process tool.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

# The tables of a new database. Columns added later are in `Database.__init__`.
#   sessions      every stream that was watched
#   moments       every hype peak, and how it ended
#   candidates    every possible moment, with the step that dropped it and why
#   clips         every finished clip, and what the owner decided
#   posts         one row per clip and platform: the posting queue
#   test_moments  the labeled test set (clipforge label, clipforge eval)
#   switches      settings changed while running, like auto-post and pause
#   events        errors and warnings, kept for looking back
#   llm_usage     what the AI cost per day, for the daily limit
SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, streamer TEXT, platform TEXT, handle TEXT,
    title TEXT, category TEXT, buffer_dir TEXT, status TEXT, started_at REAL, ended_at REAL);
CREATE TABLE IF NOT EXISTS moments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER, peak_ts REAL, hype_peak REAL,
    components_json TEXT, reason TEXT, status TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT, moment_id INTEGER, streamer TEXT, platform TEXT,
    handle TEXT, category TEXT, snapshot_path TEXT, start_s REAL, end_s REAL, layout TEXT,
    file_path TEXT, preview_path TEXT, transcript_json TEXT, score REAL, clip_type TEXT,
    title TEXT, title_options_json TEXT, hook_text TEXT, hashtags_json TEXT, reason TEXT,
    quality_flags_json TEXT, approval_status TEXT DEFAULT 'pending', approved_by TEXT,
    approved_at REAL, discord_message_id TEXT, timings_json TEXT, moment_ts REAL, created_at REAL, context_text TEXT,
    kind TEXT DEFAULT 'short', what_happens TEXT, reject_reason TEXT);
CREATE TABLE IF NOT EXISTS candidates (
    id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT, session_id INTEGER, moment_id INTEGER, clip_id INTEGER,
    streamer TEXT, platform TEXT, handle TEXT, category TEXT, stream_title TEXT, peak_ts REAL, hype_peak REAL,
    trigger_reason TEXT, components_json TEXT, threshold REAL, evidence_json TEXT, step TEXT, reason TEXT,
    verdict TEXT, score REAL, ratings_json TEXT, input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0, created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS test_moments (
    id INTEGER PRIMARY KEY AUTOINCREMENT, recording TEXT, channel TEXT, streamer TEXT, peak_ts REAL,
    origin TEXT, views INTEGER DEFAULT 0, split TEXT, preview_path TEXT, preview_peak_s REAL, show_order REAL,
    label TEXT, kind TEXT, reason TEXT, labeled_at REAL, created_at REAL, UNIQUE(recording, peak_ts));
CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, clip_id INTEGER, platform TEXT, status TEXT,
    url TEXT, error TEXT, created_at REAL, posted_at REAL);
CREATE TABLE IF NOT EXISTS switches (name TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, component TEXT, level TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS llm_usage (
    day TEXT PRIMARY KEY, input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0);
"""

# Columns that hold JSON. Reading a row also gives the decoded value under the name
# without "_json", so row["state"] is a dict and row["state_json"] is the text.
JSON_FIELDS = {"transcript_json", "title_options_json", "hashtags_json", "quality_flags_json",
               "timings_json", "components_json", "edit_json", "signals_json", "content_box_json", "look_json",
               "evidence_json", "ratings_json", "state_json", "job_json"}


class Database:
    """One connection to the database, shared by every thread. Each call takes the lock."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False plus our own lock: worker threads share one connection.
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.executescript(SCHEMA)
        # Add columns introduced after the first release to databases made before it.
        existing = {r[1] for r in self.conn.execute("PRAGMA table_info(clips)")}
        for column, ddl in (("context_text", "TEXT"), ("kind", "TEXT DEFAULT 'short'"),
                            ("what_happens", "TEXT"), ("reject_reason", "TEXT"), ("payoff_s", "REAL"),
                            ("edit_json", "TEXT"), ("signals_json", "TEXT"), ("content_box_json", "TEXT"),
                            ("framing", "TEXT"), ("decided_at", "REAL"), ("auto_post", "INTEGER DEFAULT 0"),
                            ("no_auto", "TEXT"), ("reject_note", "TEXT"), ("caption", "TEXT"), ("tiktok_caption", "TEXT"), ("look_json", "TEXT")):
            if column not in existing:
                self.conn.execute(f"ALTER TABLE clips ADD COLUMN {column} {ddl}")
        if "what_happens" not in {r[1] for r in self.conn.execute("PRAGMA table_info(test_moments)")}:
            self.conn.execute("ALTER TABLE test_moments ADD COLUMN what_happens TEXT")
        if "job_json" not in {r[1] for r in self.conn.execute("PRAGMA table_info(candidates)")}:
            self.conn.execute("ALTER TABLE candidates ADD COLUMN job_json TEXT")
        existing = {r[1] for r in self.conn.execute("PRAGMA table_info(posts)")}
        for column, ddl in (("auto", "INTEGER DEFAULT 0"), ("privacy", "TEXT"), ("tries", "INTEGER DEFAULT 0"),
                            ("next_try", "REAL"), ("state_json", "TEXT"), ("told", "INTEGER DEFAULT 1"),
                            ("updated_at", "REAL")):
            if column not in existing:
                self.conn.execute(f"ALTER TABLE posts ADD COLUMN {column} {ddl}")
        # The database itself refuses a second live post of one clip on one platform.
        # "unconfirmed" counts: it may be online.
        self.conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_live_post ON posts (clip_id, platform) "
                          "WHERE status IN ('queued', 'uploading', 'needs_login', 'processing', 'unconfirmed', 'posted')")
        self.conn.execute("DROP INDEX IF EXISTS one_post")      # the same rule from before those two states
        self.conn.commit()
        self.lock = threading.Lock()

    def insert(self, table: str, **fields) -> int:
        """Add a row and return its id. Lists and dicts in `*_json` columns are converted."""
        if table in ("moments", "clips", "posts", "candidates", "test_moments"):
            fields.setdefault("created_at", time.time())
        cols = ", ".join(fields)
        marks = ", ".join("?" for _ in fields)
        values = [json.dumps(v) if k in JSON_FIELDS and not isinstance(v, str) else v
                  for k, v in fields.items()]
        with self.lock:
            cur = self.conn.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", values)
            self.conn.commit()
            return int(cur.lastrowid)

    def update(self, table: str, row_id: int, **fields) -> None:
        """Change some columns of one row."""
        if table == "candidates":
            fields.setdefault("updated_at", time.time())
        sets = ", ".join(f"{k} = ?" for k in fields)
        values = [json.dumps(v) if k in JSON_FIELDS and not isinstance(v, str) else v
                  for k, v in fields.items()]
        with self.lock:
            self.conn.execute(f"UPDATE {table} SET {sets} WHERE id = ?", [*values, row_id])
            self.conn.commit()

    def write(self, *steps: tuple[str, tuple]) -> int:
        """Run several statements as one: all of them happen, or none. When the
        first one changes no row, the rest are skipped. Returns how many it changed."""
        with self.lock:
            try:
                changed = self.conn.execute(*steps[0]).rowcount
                for sql, params in steps[1:] if changed else ():
                    self.conn.execute(sql, params)
                self.conn.commit()
                return changed
            except Exception:
                self.conn.rollback()
                raise

    def switch(self, name: str, default: str = "") -> str:
        """A setting changed while running, kept across restarts."""
        rows = self.query("SELECT value FROM switches WHERE name = ?", (name,))
        return rows[0]["value"] if rows else default

    def set_switch(self, name: str, value: str) -> None:
        """Save a setting for `switch` to read."""
        self.write(("INSERT INTO switches (name, value) VALUES (?, ?) "
                    "ON CONFLICT(name) DO UPDATE SET value = excluded.value", (name, value)))

    def get(self, table: str, row_id: int) -> dict | None:
        """One row by its id, or None."""
        with self.lock:
            row = self.conn.execute(f"SELECT * FROM {table} WHERE id = ?", (row_id,)).fetchone()
        return self._decode(row)

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        """Any SELECT, as a list of dicts. Use `write` for changes."""
        with self.lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._decode(r) for r in rows]

    def event(self, component: str, level: str, message: str) -> None:
        """Keep an error or warning in the `events` table."""
        with self.lock:
            self.conn.execute("INSERT INTO events (ts, component, level, message) VALUES (?,?,?,?)",
                              (time.time(), component, level, message[:2000]))
            self.conn.commit()

    def add_llm_usage(self, input_tokens: int, output_tokens: int, cost_usd: float) -> None:
        """Add one AI call to today's total."""
        day = time.strftime("%Y-%m-%d")
        with self.lock:
            self.conn.execute(
                "INSERT INTO llm_usage (day, input_tokens, output_tokens, cost_usd) VALUES (?,?,?,?) "
                "ON CONFLICT(day) DO UPDATE SET input_tokens = input_tokens + excluded.input_tokens, "
                "output_tokens = output_tokens + excluded.output_tokens, "
                "cost_usd = cost_usd + excluded.cost_usd",
                (day, input_tokens, output_tokens, cost_usd))
            self.conn.commit()

    def llm_cost_today(self) -> float:
        """What the AI cost today, in dollars. Compared with the daily limit before each call."""
        rows = self.query("SELECT cost_usd FROM llm_usage WHERE day = ?", (time.strftime("%Y-%m-%d"),))
        return float(rows[0]["cost_usd"]) if rows else 0.0

    @staticmethod
    def _decode(row: sqlite3.Row | None) -> dict | None:
        """A row as a dict, with the JSON columns decoded next to their text."""
        if row is None:
            return None
        out = dict(row)
        for key in JSON_FIELDS & out.keys():
            if out[key]:
                try:
                    out[key[:-5]] = json.loads(out[key])
                except json.JSONDecodeError:
                    out[key[:-5]] = None
        return out
