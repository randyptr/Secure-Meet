import shutil
from pathlib import Path

from src.config import DATA_DIR, CACHE_DIR, LOG_DIR
from src.db.database import get_connection
from src.utils.logging_setup import get_logger

logger = get_logger(__name__, log_file=LOG_DIR / "securemeet.log")


def reset_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.executescript("""
        DROP TABLE IF EXISTS attributed_transcript;
        DROP TABLE IF EXISTS meetings;
        DROP TABLE IF EXISTS admission_log;
        DROP TABLE IF EXISTS enrollment_utterances;
        DROP TABLE IF EXISTS speaker_profiles;
    """)
    conn.commit()
    conn.close()
    from src.db.database import init_db
    init_db()
    logger.info("Database reset: all tables dropped and recreated")


def clear_session():
    tables = ["meetings", "admission_log", "attributed_transcript"]
    conn = get_connection()
    cursor = conn.cursor()
    for table in tables:
        cursor.execute(f"DELETE FROM {table}")
    conn.commit()
    conn.close()
    logger.info("Session cleared: meeting, admission, and transcript data removed")
    logger.info("Speaker profiles and enrollment data preserved")


def clear_outputs():
    output_dirs = [
        DATA_DIR / "outputs" / "summaries",
        DATA_DIR / "outputs" / "personal_reports",
        DATA_DIR / "outputs" / "qa_logs",
    ]
    for d in output_dirs:
        if d.exists():
            shutil.rmtree(d)
            d.mkdir(parents=True, exist_ok=True)
    logger.info("Output directories cleared")


def full_reset():
    reset_db()
    clear_outputs()
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Full reset completed: DB, outputs, and cache cleared")
