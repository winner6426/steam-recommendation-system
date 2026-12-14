"""Append-only SQLite log of an online study: participants, rounds, shown games and ratings.

Participants are anonymous random tokens; no name, IP or Steam ID is stored. Which model drafted a
game is stored here and never sent to the page (the person rates blind).
"""

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

RATINGS = ("like", "played", "dislike")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS participants(
    id TEXT PRIMARY KEY, created TEXT NOT NULL, gamer_level TEXT);
CREATE TABLE IF NOT EXISTS rounds(
    id INTEGER PRIMARY KEY AUTOINCREMENT, participant TEXT NOT NULL REFERENCES participants(id),
    round_no INTEGER NOT NULL, created TEXT NOT NULL, games TEXT NOT NULL, tags TEXT NOT NULL,
    seed INTEGER NOT NULL, overlap INTEGER, rated TEXT, UNIQUE(participant, round_no));
CREATE TABLE IF NOT EXISTS shown(
    round_id INTEGER NOT NULL REFERENCES rounds(id), position INTEGER NOT NULL,
    app_id INTEGER NOT NULL, team TEXT NOT NULL, rank_a INTEGER, rank_b INTEGER, rating TEXT,
    PRIMARY KEY(round_id, position));
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StudyLog:
    """One SQLite file per study. Safe across the server's threads (one connection + a lock)."""

    def __init__(self, path, meta=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.con = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        if meta is not None:
            try:
                self._check_meta(meta)
            except Exception:
                self.con.close()
                raise

    def _check_meta(self, meta):
        """The first run fixes the study design; a later run with another design is refused."""
        with self.lock:
            stored = dict(self.con.execute("SELECT key, value FROM meta").fetchall())
            wanted = {k: json.dumps(v, sort_keys=True) for k, v in meta.items()}
            if not stored:
                self.con.executemany("INSERT INTO meta VALUES (?, ?)", wanted.items())
                return
            changed = sorted(k for k in wanted if stored.get(k) != wanted[k])
            if changed:
                raise ValueError(f"Study log {self.path} was started with another design "
                                 f"({', '.join(changed)}); use a new study name")

    def meta(self):
        with self.lock:
            return {k: json.loads(v) for k, v in self.con.execute("SELECT key, value FROM meta")}

    def close(self):
        self.con.close()

    def add_participant(self, participant, gamer_level=None):
        with self.lock:
            self.con.execute("INSERT INTO participants VALUES (?, ?, ?)", (participant, now(), gamer_level))

    def has_participant(self, participant):
        with self.lock:
            return self.con.execute("SELECT 1 FROM participants WHERE id = ?", (participant,)).fetchone() is not None

    def rounds_of(self, participant):
        """[(round_id, round_no, rated)] in order."""
        with self.lock:
            return self.con.execute("SELECT id, round_no, rated FROM rounds WHERE participant = ? "
                                    "ORDER BY round_no", (participant,)).fetchall()

    def shown_apps(self, participant):
        with self.lock:
            return {a for (a,) in self.con.execute(
                "SELECT s.app_id FROM shown s JOIN rounds r ON r.id = s.round_id WHERE r.participant = ?",
                (participant,))}

    def add_round(self, participant, round_no, games, tags, seed, shown, overlap=None):
        """shown: [(app_id, team, rank_a, rank_b)] in display order; overlap: games shared by the two
        arms' top k. Returns the round id."""
        with self.lock:
            self.con.execute("BEGIN")
            try:
                cursor = self.con.execute(
                    "INSERT INTO rounds(participant, round_no, created, games, tags, seed, overlap) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (participant, round_no, now(), json.dumps(games), json.dumps(tags, ensure_ascii=False),
                     seed, overlap))
                round_id = cursor.lastrowid
                self.con.executemany("INSERT INTO shown(round_id, position, app_id, team, rank_a, rank_b) "
                                     "VALUES (?,?,?,?,?,?)",
                                     [(round_id, p, *row) for p, row in enumerate(shown, start=1)])
                self.con.execute("COMMIT")
            except Exception:
                self.con.execute("ROLLBACK")
                raise
        return round_id

    def round_apps(self, round_id):
        with self.lock:
            return [a for (a,) in self.con.execute(
                "SELECT app_id FROM shown WHERE round_id = ? ORDER BY position", (round_id,))]

    def rate(self, round_id, ratings):
        """ratings: {app_id: rating}, one per shown game. A round is rated once."""
        with self.lock:
            self.con.execute("BEGIN")
            try:
                rated = self.con.execute("SELECT rated FROM rounds WHERE id = ?", (round_id,)).fetchone()
                if rated is None or rated[0] is not None:
                    raise ValueError("Vòng này không tồn tại hoặc đã được đánh giá")
                self.con.executemany("UPDATE shown SET rating = ? WHERE round_id = ? AND app_id = ?",
                                     [(r, round_id, a) for a, r in ratings.items()])
                self.con.execute("UPDATE rounds SET rated = ? WHERE id = ?", (now(), round_id))
                self.con.execute("COMMIT")
            except Exception:
                self.con.execute("ROLLBACK")
                raise

    def counts(self):
        with self.lock:
            people = self.con.execute("SELECT count(*) FROM participants").fetchone()[0]
            rounds = self.con.execute("SELECT count(*), count(rated) FROM rounds").fetchone()
        return {"participants": people, "rounds": rounds[0], "rated_rounds": rounds[1]}

    def overlaps(self):
        """Top-k overlap of the two arms for every rated round that recorded it."""
        with self.lock:
            return [o for (o,) in self.con.execute(
                "SELECT overlap FROM rounds WHERE rated IS NOT NULL AND overlap IS NOT NULL ORDER BY id")]

    def rows(self):
        """Every rated shown game: (participant, gamer_level, round_no, position, app_id, team, rank_a,
        rank_b, rating)."""
        with self.lock:
            return self.con.execute("""
                SELECT r.participant, p.gamer_level, r.round_no, s.position, s.app_id, s.team,
                       s.rank_a, s.rank_b, s.rating
                FROM shown s JOIN rounds r ON r.id = s.round_id JOIN participants p ON p.id = r.participant
                WHERE r.rated IS NOT NULL ORDER BY r.participant, r.round_no, s.position""").fetchall()
