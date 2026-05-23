import sqlite3
import uuid
from pathlib import Path
from typing import Optional

from src.config import DATA_DIR
from src.utils.logging_setup import get_logger

logger = get_logger(__name__, log_file=DATA_DIR / "logs" / "securemeet.log")

DB_PATH = DATA_DIR / "securemeet.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cursor = conn.cursor()

    cursor.executescript("""
        CREATE TABLE IF NOT EXISTS speaker_profiles (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL UNIQUE,
            role        TEXT,
            created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            embedding   BLOB
        );

        CREATE TABLE IF NOT EXISTS enrollment_utterances (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      INTEGER REFERENCES speaker_profiles(id) ON DELETE CASCADE,
            audio_path      TEXT NOT NULL,
            embedding       BLOB,
            recorded_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS admission_log (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id      INTEGER REFERENCES speaker_profiles(id),
            session_id      TEXT NOT NULL,
            audio_path      TEXT,
            anti_spoof_score REAL,
            anti_spoof_pass  BOOLEAN,
            verify_score     REAL,
            verify_pass      BOOLEAN,
            attempted_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS meetings (
            id              TEXT PRIMARY KEY,
            session_name    TEXT,
            mode            TEXT CHECK(mode IN ('pre_recorded', 'live_simulation')),
            audio_path      TEXT,
            status          TEXT CHECK(status IN ('pending', 'processing', 'completed', 'failed')),
            started_at      TIMESTAMP,
            completed_at    TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS attributed_transcript (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            meeting_id  TEXT REFERENCES meetings(id) ON DELETE CASCADE,
            speaker     TEXT,
            start_time  REAL,
            end_time    REAL,
            text        TEXT
        );
    """)

    conn.commit()
    conn.close()
    logger.info("Database initialized at %s", DB_PATH)


# ── Speaker Profiles ───────────────────────────────────────────────

def insert_speaker_profile(name: str, role: str, embedding: bytes) -> int:
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO speaker_profiles (name, role, embedding) VALUES (?, ?, ?)",
        (name, role, embedding)
    )
    conn.commit()
    profile_id = cursor.lastrowid
    conn.close()
    return profile_id


def get_all_speaker_profiles() -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, name, role, created_at, embedding FROM speaker_profiles"
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_speaker_profile(name: str) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute(
        "SELECT id, name, role, created_at, embedding FROM speaker_profiles WHERE name = ?",
        (name,)
    ).fetchone()
    conn.close()
    return dict(row) if row else None


def delete_speaker_profile(profile_id: int) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM admission_log WHERE profile_id = ?", (profile_id,))
    conn.execute("DELETE FROM enrollment_utterances WHERE profile_id = ?", (profile_id,))
    conn.execute("DELETE FROM speaker_profiles WHERE id = ?", (profile_id,))
    conn.commit()
    conn.close()


# ── Enrollment Utterances ──────────────────────────────────────────

def insert_enrollment_utterance(profile_id: int, audio_path: str, embedding: Optional[bytes] = None) -> int:
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO enrollment_utterances (profile_id, audio_path, embedding) VALUES (?, ?, ?)",
        (profile_id, audio_path, embedding)
    )
    conn.commit()
    utt_id = cursor.lastrowid
    conn.close()
    return utt_id


# ── Admission Log ──────────────────────────────────────────────────

def insert_admission_log(
    profile_id: Optional[int],
    session_id: str,
    audio_path: str,
    anti_spoof_score: float,
    anti_spoof_pass: bool,
    verify_score: Optional[float],
    verify_pass: Optional[bool],
) -> int:
    conn = get_connection()
    cursor = conn.execute(
        """INSERT INTO admission_log
           (profile_id, session_id, audio_path, anti_spoof_score, anti_spoof_pass, verify_score, verify_pass)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (profile_id, session_id, audio_path, anti_spoof_score, anti_spoof_pass, verify_score, verify_pass)
    )
    conn.commit()
    log_id = cursor.lastrowid
    conn.close()
    return log_id


# ── Meetings ───────────────────────────────────────────────────────

def create_meeting(session_name: str, mode: str, audio_path: str) -> str:
    meeting_id = str(uuid.uuid4())[:8]
    conn = get_connection()
    conn.execute(
        "INSERT INTO meetings (id, session_name, mode, audio_path, status, started_at) VALUES (?, ?, ?, ?, 'processing', CURRENT_TIMESTAMP)",
        (meeting_id, session_name, mode, audio_path)
    )
    conn.commit()
    conn.close()
    return meeting_id


def update_meeting_status(meeting_id: str, status: str) -> None:
    conn = get_connection()
    conn.execute(
        "UPDATE meetings SET status = ?, completed_at = CURRENT_TIMESTAMP WHERE id = ?",
        (status, meeting_id)
    )
    conn.commit()
    conn.close()


def get_all_meetings() -> list[dict]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM meetings ORDER BY started_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_meeting(meeting_id: str) -> Optional[dict]:
    conn = get_connection()
    row = conn.execute("SELECT * FROM meetings WHERE id = ?", (meeting_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


# ── Attributed Transcript ──────────────────────────────────────────

def insert_transcript_utterance(meeting_id: str, speaker: str, start_time: float, end_time: float, text: str) -> int:
    conn = get_connection()
    cursor = conn.execute(
        "INSERT INTO attributed_transcript (meeting_id, speaker, start_time, end_time, text) VALUES (?, ?, ?, ?, ?)",
        (meeting_id, speaker, start_time, end_time, text)
    )
    conn.commit()
    utt_id = cursor.lastrowid
    conn.close()
    return utt_id


def get_transcript_for_meeting(meeting_id: str) -> list[dict]:
    conn = get_connection()
    rows = conn.execute(
        "SELECT speaker, start_time, end_time, text FROM attributed_transcript WHERE meeting_id = ? ORDER BY start_time",
        (meeting_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]
