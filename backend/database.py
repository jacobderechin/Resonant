from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import AbstractContextManager, contextmanager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator


def utcnow() -> str:
    return datetime.now(UTC).isoformat()


FAVORITES_COLLECTION_ID = "favorites"
FAVORITES_COLLECTION_NAME = "Favorites"
FAVORITES_COLLECTION_DESCRIPTION = "Sounds saved with the heart button."


def ensure_favorites_collection(conn: sqlite3.Connection, now: str | None = None) -> None:
    now = now or utcnow()
    conn.execute(
        """
        INSERT OR IGNORE INTO collections(id,name,description,created_at,updated_at)
        VALUES(?,?,?,?,?)
        """,
        (
            FAVORITES_COLLECTION_ID,
            FAVORITES_COLLECTION_NAME,
            FAVORITES_COLLECTION_DESCRIPTION,
            now,
            now,
        ),
    )


SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS library_roots (
    id TEXT PRIMARY KEY,
    path TEXT NOT NULL UNIQUE COLLATE NOCASE,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'ready',
    file_count INTEGER NOT NULL DEFAULT 0,
    last_scan_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY,
    content_hash TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    extension TEXT NOT NULL,
    duration REAL,
    sample_rate INTEGER,
    channels INTEGER,
    bit_depth INTEGER,
    loudness REAL,
    peak REAL,
    spectral_centroid REAL,
    onset_density REAL,
    bpm REAL,
    bpm_confidence REAL,
    musical_key TEXT,
    key_confidence REAL,
    sound_type TEXT,
    instruments_json TEXT NOT NULL DEFAULT '[]',
    genres_json TEXT NOT NULL DEFAULT '[]',
    tags_json TEXT NOT NULL DEFAULT '[]',
    notes TEXT NOT NULL DEFAULT '',
    favorite INTEGER NOT NULL DEFAULT 0,
    manual_fields_json TEXT NOT NULL DEFAULT '[]',
    analysis_status TEXT NOT NULL DEFAULT 'pending',
    analysis_error TEXT,
    analysis_version TEXT,
    waveform_json TEXT NOT NULL DEFAULT '[]',
    embedding_version TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_samples_key ON samples(musical_key);
CREATE INDEX IF NOT EXISTS idx_samples_bpm ON samples(bpm);
CREATE INDEX IF NOT EXISTS idx_samples_updated ON samples(updated_at DESC, id);
CREATE INDEX IF NOT EXISTS idx_samples_favorites ON samples(updated_at, id) WHERE favorite=1;

CREATE TABLE IF NOT EXISTS file_locations (
    id TEXT PRIMARY KEY,
    sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    root_id TEXT NOT NULL REFERENCES library_roots(id) ON DELETE CASCADE,
    path TEXT NOT NULL UNIQUE COLLATE NOCASE,
    normalized_path TEXT NOT NULL UNIQUE,
    file_size INTEGER NOT NULL,
    modified_ns INTEGER NOT NULL,
    file_identity TEXT,
    content_hash TEXT,
    status TEXT NOT NULL DEFAULT 'online',
    last_seen_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_locations_sample ON file_locations(sample_id);
CREATE INDEX IF NOT EXISTS idx_locations_root ON file_locations(root_id);

CREATE TABLE IF NOT EXISTS analysis_revisions (
    id TEXT PRIMARY KEY,
    sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    model_version TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_revisions_sample ON analysis_revisions(sample_id);

CREATE TABLE IF NOT EXISTS embedding_segments (
    id TEXT PRIMARY KEY,
    sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    vector_id TEXT NOT NULL UNIQUE,
    start_seconds REAL NOT NULL,
    end_seconds REAL NOT NULL,
    kind TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_segments_sample ON embedding_segments(sample_id);
CREATE INDEX IF NOT EXISTS idx_segments_model ON embedding_segments(model_version);
CREATE INDEX IF NOT EXISTS idx_segments_coverage ON embedding_segments(model_version,kind,sample_id);

CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    root_id TEXT,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    message TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON jobs(created_at DESC);

CREATE TABLE IF NOT EXISTS collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS collection_samples (
    collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
    sample_id TEXT NOT NULL REFERENCES samples(id) ON DELETE CASCADE,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (collection_id, sample_id)
);
CREATE INDEX IF NOT EXISTS idx_collection_sample ON collection_samples(sample_id);
CREATE INDEX IF NOT EXISTS idx_collection_position ON collection_samples(collection_id, position);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS sample_search USING fts5(
    sample_id UNINDEXED,
    filename,
    manual_metadata,
    inferred_metadata,
    path_text,
    tokenize='unicode61 remove_diacritics 2'
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._observer_lock = threading.Lock()
        self._observer: sqlite3.Connection | None = None
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.path,
            timeout=30,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.create_function(
            "unicode_lower", 1,
            lambda value: value.lower() if isinstance(value, str) else value,
            deterministic=True,
        )
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        return conn

    def start_observing(self) -> None:
        with self._observer_lock:
            if self._observer is None:
                observer = self._connect()
                observer.execute("PRAGMA query_only=ON")
                self._observer = observer
                self._observer_id = uuid.uuid4().hex

    def stop_observing(self) -> None:
        with self._observer_lock:
            if self._observer is not None:
                self._observer.close()
                self._observer = None

    def change_token(self) -> str | None:
        with self._observer_lock:
            if self._observer is None:
                return None
            revision = self._observer.execute("PRAGMA data_version").fetchone()[0]
            return f"{self._observer_id}-{revision}"

    @contextmanager
    def connection(
        self, *, lock: AbstractContextManager | None = None,
    ) -> Iterator[sqlite3.Connection]:
        with lock if lock is not None else nullcontext():
            active = getattr(self._local, "connection", None)
            if active is not None:
                yield active
                return
            conn = self._connect()
            self._local.connection = conn
            callbacks: list[Callable[[], None]] = []
            self._local.after_commit = callbacks
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                self._local.connection = None
                self._local.after_commit = None
                conn.close()
        for callback in callbacks:
            callback()

    def after_commit(self, callback: Callable[[], None]) -> None:
        callbacks = getattr(self._local, "after_commit", None)
        if callbacks is None:
            raise RuntimeError("after_commit requires an active database connection")
        callbacks.append(callback)

    @contextmanager
    def read_snapshot(self) -> Iterator[sqlite3.Connection]:
        with self.connection() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            yield conn

    def initialize(self) -> None:
        with self.connection() as conn:
            conn.executescript(SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            location_columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(file_locations)")
            }
            if "file_identity" not in location_columns:
                conn.execute("ALTER TABLE file_locations ADD COLUMN file_identity TEXT")
            if "content_hash" not in location_columns:
                conn.execute("ALTER TABLE file_locations ADD COLUMN content_hash TEXT")
                conn.execute(
                    """
                    UPDATE file_locations SET content_hash=(
                        SELECT content_hash FROM samples WHERE id=file_locations.sample_id
                    )
                    """
                )
            if not conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='search_documents'"
            ).fetchone():
                conn.execute(
                    """CREATE TABLE search_documents (
                        docid INTEGER PRIMARY KEY,
                        sample_id TEXT NOT NULL UNIQUE REFERENCES samples(id) ON DELETE CASCADE
                    )"""
                )
                conn.execute(
                    """INSERT INTO search_documents(docid,sample_id)
                       SELECT MAX(f.rowid),f.sample_id FROM sample_search f
                       JOIN samples s ON s.id=f.sample_id GROUP BY f.sample_id"""
                )
                conn.execute(
                    "DELETE FROM sample_search WHERE rowid NOT IN (SELECT docid FROM search_documents)"
                )
                conn.execute(
                    """CREATE TRIGGER remove_search_document AFTER DELETE ON search_documents
                       BEGIN DELETE FROM sample_search WHERE rowid=OLD.docid; END"""
                )
            now = utcnow()
            ensure_favorites_collection(conn, now)
            missing_favorites = conn.execute(
                """
                SELECT id FROM samples
                WHERE favorite=1 AND id NOT IN (
                    SELECT sample_id FROM collection_samples WHERE collection_id=?
                )
                ORDER BY updated_at, id
                """,
                (FAVORITES_COLLECTION_ID,),
            ).fetchall()
            if missing_favorites:
                next_position = conn.execute(
                    """
                    SELECT COALESCE(MAX(position) + 1, 0)
                    FROM collection_samples WHERE collection_id=?
                    """,
                    (FAVORITES_COLLECTION_ID,),
                ).fetchone()[0]
                conn.executemany(
                    """
                    INSERT INTO collection_samples(collection_id,sample_id,position)
                    VALUES(?,?,?)
                    """,
                    [
                        (FAVORITES_COLLECTION_ID, row["id"], next_position + index)
                        for index, row in enumerate(missing_favorites)
                    ],
                )
                conn.execute(
                    "UPDATE collections SET updated_at=? WHERE id=?",
                    (now, FAVORITES_COLLECTION_ID),
                )
            conn.execute(
                """
                UPDATE jobs
                SET status='interrupted', message='Interrupted by application restart',
                    updated_at=?
                WHERE status IN ('queued', 'running')
                """,
                (utcnow(),),
            )
            conn.execute(
                """
                UPDATE jobs
                SET status='paused', message='Paused during application shutdown',
                    updated_at=?
                WHERE status='pausing'
                """,
                (utcnow(),),
            )

    def fetch_all(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> list[sqlite3.Row]:
        with self.connection() as conn:
            return list(conn.execute(sql, params).fetchall())

    def fetch_one(
        self, sql: str, params: tuple[Any, ...] = ()
    ) -> sqlite3.Row | None:
        with self.connection() as conn:
            return conn.execute(sql, params).fetchone()

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self.connection() as conn:
            cursor = conn.execute(sql, params)
            return cursor.rowcount

    def executemany(self, sql: str, params: list[tuple[Any, ...]]) -> int:
        if not params:
            return 0
        with self.connection() as conn:
            cursor = conn.executemany(sql, params)
            return cursor.rowcount

    def setting(self, key: str, default: Any = None) -> Any:
        row = self.fetch_one(
            "SELECT value_json FROM app_settings WHERE key=?", (key,)
        )
        return json.loads(row["value_json"]) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        self.execute(
            """
            INSERT INTO app_settings(key, value_json, updated_at)
            VALUES(?,?,?)
            ON CONFLICT(key) DO UPDATE SET
              value_json=excluded.value_json, updated_at=excluded.updated_at
            """,
            (key, json.dumps(value), utcnow()),
        )
