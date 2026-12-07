"""SQLite 저장소.

프로그램을 다시 실행해도 화자/회의 정보가 유지되도록 모든 상태를 파일 DB에 둔다.
임베딩은 float32 numpy 배열을 bytes(BLOB)로 저장한다.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator

import numpy as np

import config

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS speakers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    memo        TEXT    NOT NULL DEFAULT '',
    created_at  TEXT    NOT NULL,
    updated_at  TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS speaker_samples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id  INTEGER NOT NULL REFERENCES speakers(id) ON DELETE CASCADE,
    embedding   BLOB    NOT NULL,
    dim         INTEGER NOT NULL,
    backend     TEXT    NOT NULL,
    wav_path    TEXT    NOT NULL,
    duration    REAL    NOT NULL,   -- 원본 길이(초)
    speech_sec  REAL    NOT NULL,   -- VAD로 측정한 실제 발화 길이(초)
    created_at  TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_speaker ON speaker_samples(speaker_id);

CREATE TABLE IF NOT EXISTS meetings (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    title           TEXT NOT NULL,
    started_at      TEXT NOT NULL,
    ended_at        TEXT,
    summary         TEXT,
    agenda_json     TEXT,
    decisions_json  TEXT,
    minutes_md      TEXT
);

CREATE TABLE IF NOT EXISTS segments (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id     INTEGER NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
    speaker_id     INTEGER REFERENCES speakers(id) ON DELETE SET NULL,
    speaker_label  TEXT    NOT NULL,
    start_sec      REAL    NOT NULL,
    end_sec        REAL    NOT NULL,
    text           TEXT    NOT NULL DEFAULT '',
    similarity     REAL
);
CREATE INDEX IF NOT EXISTS idx_segments_meeting ON segments(meeting_id, start_sec);
"""


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def get_connection(path: Path | None = None) -> Iterator[sqlite3.Connection]:
    """트랜잭션 단위 연결. 예외가 나면 롤백한다."""
    conn = _connect(path or config.DB_PATH)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    with get_connection(path) as conn:
        conn.executescript(SCHEMA)


def emb_to_blob(emb: np.ndarray) -> bytes:
    return np.asarray(emb, dtype=np.float32).tobytes()


def blob_to_emb(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()
