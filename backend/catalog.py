from __future__ import annotations

import filecmp
import json
import math
import os
import queue
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Callable

from .analysis_pool import AnalysisPool
from .audio import (
    AudioDecodeError,
    AudioFeatures,
    SUPPORTED_EXTENSIONS,
    acoustic_fingerprint,
    analyze_and_hash_audio,
    content_hash,
    decode_mono_48k,
    iter_audio_files,
    normalize_search_text,
)
from .config import DEFAULT_INGEST_CPU_WORKERS, system_cpu_counts
from .database import (
    FAVORITES_COLLECTION_ID,
    Database,
    ensure_favorites_collection,
    utcnow,
)
from .schemas import SamplePatch
from .vector_store import (
    ACOUSTIC_MODEL_VERSION,
    MODEL_VERSION,
    VECTOR_DIMENSIONS,
    Embedder,
    VectorStore,
)


CLAP_WINDOW_SECONDS = 10
CLAP_WINDOW_STRIDE_SECONDS = 5
CLAP_MAX_AUDIO_SECONDS = 120
CLAP_MAX_BATCH_WINDOWS = 128
CLAP_DECODED_BATCH_LIMIT_BYTES = 512 * 1024**2
DATABASE_WRITE_BATCH_SIZE = 32
_PERSISTENCE_BYTES = CLAP_DECODED_BATCH_LIMIT_BYTES // 4
_VECTOR_GROUP_WINDOWS = 96
_VECTOR_GROUP_MAX_WAIT_SECONDS = 1.5
_CONTROL_INTERVAL = 0.1
_MAX_CHANGED_PATHS = 512


def _clap_window_starts(duration: float) -> list[float]:
    if duration <= CLAP_WINDOW_SECONDS:
        return [0.0]
    final_start = min(duration, CLAP_MAX_AUDIO_SECONDS) - CLAP_WINDOW_SECONDS
    starts = [
        float(start)
        for start in range(
            0,
            int(final_start) + 1,
            CLAP_WINDOW_STRIDE_SECONDS,
        )
    ]
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def canonical_path(path: Path) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(path)))


def file_identity(stat: os.stat_result) -> str | None:
    return f"{stat.st_dev}:{stat.st_ino}" if stat.st_ino else None


def row_json(row, key: str) -> list[str]:
    try:
        value = json.loads(row[key] or "[]")
        return value if isinstance(value, list) else []
    except (json.JSONDecodeError, TypeError):
        return []


@dataclass
class WorkItem:
    job_id: str
    callback: Callable[[str], None]


@dataclass(frozen=True)
class EmbeddingUpgrade:
    sample_id: str
    content_hash: str
    duration: float


@dataclass(frozen=True)
class FileCandidate:
    path: Path
    normalized_path: str
    file_size: int
    modified_ns: int
    file_identity: str | None = None
    upgrade: EmbeddingUpgrade | None = field(default=None, compare=False)

    @classmethod
    def from_stat(cls, path: Path, stat: os.stat_result) -> FileCandidate:
        return cls(path, canonical_path(path), stat.st_size, stat.st_mtime_ns, file_identity(stat))


@dataclass(frozen=True)
class PreparedFile:
    candidate: FileCandidate
    content_hash: str
    features: AudioFeatures
    clap_audio: object | None = None
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class EmbeddingWork:
    sample_id: str
    path: Path
    features: AudioFeatures
    summary_text: str
    clap_audio: object | None = None
    is_new: bool = False
    acoustic_vector: list[float] | None = None
    source: FileCandidate | None = None


@dataclass(frozen=True)
class InferredEmbeddingBatch:
    works: list[EmbeddingWork]
    vector_rows: list[dict]
    segment_rows: list[tuple[object, ...]]
    created_at: str
    embedding_version: str
    timings: dict[str, float] = field(default_factory=dict)


def _decoded_audio_bytes(audio: object | None) -> int:
    decoded_bytes = int(getattr(audio, "nbytes", 0) or 0)
    if audio is not None and not decoded_bytes:
        try:
            decoded_bytes = len(audio) * 4
        except TypeError:
            pass
    return decoded_bytes


def _embedding_work_cost(work: EmbeddingWork) -> tuple[int, int]:
    windows = len(_clap_window_starts(work.features.duration or 0))
    return windows, _decoded_audio_bytes(work.clap_audio)


class JobRunner:
    def __init__(self, database: Database):
        self.database = database
        self.queue: queue.Queue[WorkItem] = queue.Queue()
        self._dispatch_lock = threading.Lock()
        self._discard: dict[str, Callable[[], None]] = {}
        self.subscribers: list[queue.Queue[dict]] = []
        self.thread = threading.Thread(
            target=self._run, name="sample-library-worker", daemon=True
        )
        self.thread.start()

    def submit(
        self, job_id: str, callback: Callable[[str], None],
        *, on_discard: Callable[[], None] | None = None,
    ) -> None:
        with self._dispatch_lock:
            if on_discard is not None:
                if self.cancelled(job_id):
                    on_discard()
                    return
                self._discard[job_id] = on_discard
            self.queue.put(WorkItem(job_id=job_id, callback=callback))

    def cancel(self, job_id: str) -> bool:
        cleanup = None
        with self._dispatch_lock, self.database.connection():
            row = self.database.fetch_one(
                "SELECT status, root_id FROM jobs WHERE id=?", (job_id,)
            )
            if not row:
                return False
            if self.database.execute(
                """UPDATE jobs SET status='cancelled',cancel_requested=1,
                   message='Cancelled. Indexed work was preserved.',updated_at=?
                   WHERE id=? AND status IN ('queued','paused')""",
                (utcnow(), job_id),
            ):
                if row["root_id"] and row["status"] == "paused":
                    self.database.execute(
                        "UPDATE library_roots SET status='ready' WHERE id=? AND status='paused'",
                        (row["root_id"],),
                    )
                cleanup = self._discard.pop(job_id, None)
            elif not self.database.execute(
                """UPDATE jobs SET cancel_requested=1,updated_at=?
                   WHERE id=? AND kind='scan' AND status IN ('running','pausing')""",
                (utcnow(), job_id),
            ):
                return False
        if cleanup:
            cleanup()
        self.publish(job_id)
        return True

    def create(
        self,
        kind: str,
        *,
        root_id: str | None = None,
        message: str = "Queued",
        payload: dict | None = None,
    ) -> str:
        job_id = str(uuid.uuid4())
        now = utcnow()
        self.database.execute(
            """
            INSERT INTO jobs(
                id,kind,root_id,status,progress,message,payload_json,
                cancel_requested,created_at,updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (
                job_id,
                kind,
                root_id,
                "queued",
                0,
                message,
                json.dumps(payload or {}),
                0,
                now,
                now,
            ),
        )
        self.publish(job_id)
        return job_id

    def update(
        self,
        job_id: str,
        *,
        status: str | None = None,
        progress: float | None = None,
        message: str | None = None,
        payload: dict | None = None,
    ) -> None:
        columns: list[str] = ["updated_at=?"]
        params: list[object] = [utcnow()]
        if status is not None:
            columns.append("status=?")
            params.append(status)
        if progress is not None:
            columns.append("progress=?")
            params.append(max(0, min(1, progress)))
        if message is not None:
            columns.append("message=?")
            params.append(message[:1000])
        if payload is not None:
            columns.append("payload_json=?")
            params.append(json.dumps(payload))
        params.append(job_id)
        self.database.execute(
            f"UPDATE jobs SET {', '.join(columns)} WHERE id=?", tuple(params)
        )
        self.publish(job_id)

    def cancelled(self, job_id: str) -> bool:
        row = self.database.fetch_one(
            "SELECT cancel_requested FROM jobs WHERE id=?", (job_id,)
        )
        return bool(row and row["cancel_requested"])

    def scan_control(self, job_id: str) -> tuple[bool, bool]:
        row = self.database.fetch_one(
            "SELECT cancel_requested,status FROM jobs WHERE id=?", (job_id,)
        )
        return (bool(row["cancel_requested"]), row["status"] == "pausing") if row else (False, False)

    def pause_requested(self, job_id: str) -> bool:
        row = self.database.fetch_one(
            "SELECT status FROM jobs WHERE id=?", (job_id,)
        )
        return bool(row and row["status"] == "pausing")

    def publish(self, job_id: str) -> None:
        row = self.database.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        if not row:
            return
        payload = dict(row)
        for subscriber in list(self.subscribers):
            try:
                subscriber.put_nowait(payload)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue[dict]:
        channel: queue.Queue[dict] = queue.Queue(maxsize=100)
        self.subscribers.append(channel)
        return channel

    def unsubscribe(self, channel: queue.Queue[dict]) -> None:
        if channel in self.subscribers:
            self.subscribers.remove(channel)

    def _run(self) -> None:
        while True:
            item = self.queue.get()
            try:
                with self._dispatch_lock:
                    claimed = self.database.execute(
                        """UPDATE jobs SET status='running',message='Starting',updated_at=?
                           WHERE id=? AND status='queued' AND cancel_requested=0""",
                        (utcnow(), item.job_id),
                    )
                    cleanup = self._discard.pop(item.job_id, None)
                if not claimed:
                    if cleanup:
                        cleanup()
                    continue
                self.publish(item.job_id)
                item.callback(item.job_id)
            except Exception as exc:
                self.update(
                    item.job_id,
                    status="failed",
                    message=f"{type(exc).__name__}: {exc}",
                    payload={"traceback": traceback.format_exc(limit=8)},
                )
            finally:
                self.queue.task_done()


class Catalog:
    def __init__(
        self,
        database: Database,
        vectors: VectorStore,
        embedder: Embedder,
        jobs: JobRunner,
        *,
        cpu_workers: int | None = None,
        clap_batch_size: int = 24,
    ):
        self.database = database
        self.vectors = vectors
        self.embedder = embedder
        self.jobs = jobs
        self._mutation_lock = threading.RLock()
        _, self.total_threads = system_cpu_counts()
        self.cpu_workers = min(
            self.total_threads,
            max(
                1,
                cpu_workers
                if cpu_workers is not None
                else DEFAULT_INGEST_CPU_WORKERS,
            ),
        )
        self.clap_batch_size = max(1, clap_batch_size)
        self.analysis_pool = AnalysisPool()
        self._embedding_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="clap-embedding",
        )
        self._storage_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="vector-storage",
        )

    def list_roots(self) -> list[dict]:
        rows = self.database.fetch_all(
            "SELECT * FROM library_roots ORDER BY created_at"
        )
        return [dict(row) for row in rows]

    def _current_embedding_versions(self) -> tuple[str, ...]:
        if self.embedder._load():
            return (MODEL_VERSION,)
        return (MODEL_VERSION, ACOUSTIC_MODEL_VERSION)

    def _vector_group_windows(self, *, first: bool) -> int:
        configured = max(24, min(CLAP_MAX_BATCH_WINDOWS, self.clap_batch_size))
        device = getattr(self.embedder, "device", "cpu")
        if device == "cuda":
            return min(48, configured) if first else max(_VECTOR_GROUP_WINDOWS, configured)
        if device == "cpu" and getattr(self.embedder, "fallback_reason", None):
            return 24
        return configured

    def add_root(self, raw_path: str) -> dict:
        try:
            path = Path(raw_path).expanduser().resolve()
            valid_directory = path.exists() and path.is_dir()
        except OSError as exc:
            raise ValueError(
                "The folder could not be accessed. Check the path and make sure the drive is connected."
            ) from exc
        if not valid_directory:
            raise ValueError("The selected library root does not exist or is not a folder")
        normalized = canonical_path(path)
        existing = self.database.fetch_one(
            "SELECT * FROM library_roots WHERE path=? COLLATE NOCASE",
            (normalized,),
        )
        if existing:
            return dict(existing)
        for registered in self.list_roots():
            registered_path = Path(registered["path"])
            new_path = Path(normalized)
            if new_path.is_relative_to(registered_path) or registered_path.is_relative_to(new_path):
                raise ValueError(
                    "This folder overlaps an existing library root. Choose one root for the folder tree."
                )
        root_id = str(uuid.uuid4())
        now = utcnow()
        self.database.execute(
            """
            INSERT INTO library_roots(
                id,path,name,status,file_count,last_scan_at,created_at
            ) VALUES(?,?,?,?,?,?,?)
            """,
            (root_id, normalized, path.name or normalized, "ready", 0, None, now),
        )
        return dict(
            self.database.fetch_one(
                "SELECT * FROM library_roots WHERE id=?", (root_id,)
            )
        )

    def delete_root(self, root_id: str) -> None:
        with self.database.connection(lock=self._mutation_lock) as conn:
            locations = self.database.fetch_all(
                "SELECT id,sample_id,path FROM file_locations WHERE root_id=?", (root_id,)
            )
            remaining_roots = sorted(
                (root for root in self.list_roots() if root["id"] != root_id),
                key=lambda root: len(root["path"]), reverse=True,
            )
            for location in locations:
                path = Path(canonical_path(Path(location["path"])))
                owner = next(
                    (root for root in remaining_roots if path.is_relative_to(Path(root["path"]))),
                    None,
                )
                if owner:
                    conn.execute(
                        "UPDATE file_locations SET root_id=? WHERE id=?",
                        (owner["id"], location["id"]),
                    )
            conn.execute("DELETE FROM library_roots WHERE id=?", (root_id,))
            orphan_ids = self._delete_orphan_samples()
            self._rebuild_search_documents(list({location["sample_id"] for location in locations} - set(orphan_ids)))

    def _delete_orphan_samples(self, sample_id: str | None = None) -> list[str]:
        sql = """SELECT id FROM samples WHERE NOT EXISTS(
            SELECT 1 FROM file_locations WHERE file_locations.sample_id=samples.id
        )"""
        params: tuple[object, ...] = ()
        if sample_id is not None:
            sql += " AND id=?"
            params = (sample_id,)
        orphan_ids = [row["id"] for row in self.database.fetch_all(sql, params)]
        self.vectors.delete_samples(orphan_ids)
        self.database.executemany(
            "DELETE FROM samples WHERE id=?", [(value,) for value in orphan_ids]
        )
        return orphan_ids

    def enqueue_embedding_upgrades(self) -> list[str]:
        stale = self.database.fetch_all(
            """SELECT DISTINCT l.root_id
               FROM samples s CROSS JOIN file_locations l ON l.sample_id=s.id
               WHERE l.status='online' AND s.analysis_status='ready'
                 AND s.embedding_version IS NOT ?
                 AND NOT EXISTS (
                   SELECT 1 FROM jobs j WHERE j.kind='scan' AND j.root_id=l.root_id
                     AND j.status IN ('queued','running','pausing','paused')
                 )""",
            (MODEL_VERSION,),
        )
        return [self.enqueue_scan(row["root_id"]) for row in stale]

    def enqueue_scan(self, root_id: str, *, changed_paths: tuple[Path, ...] | None = None) -> str:
        root = self.database.fetch_one(
            "SELECT * FROM library_roots WHERE id=?", (root_id,)
        )
        if not root:
            raise KeyError("Library root not found")
        job_id = self.jobs.create(
            "scan",
            root_id=root_id,
            message=f"Queued scan of {root['name']}",
        )
        self.jobs.submit(job_id, lambda current: self._scan(current, root_id, changed_paths))
        return job_id

    def resume_scan(self, job_id: str) -> None:
        job = self.database.fetch_one(
            "SELECT kind,root_id,status FROM jobs WHERE id=?", (job_id,)
        )
        if not job:
            raise KeyError("Job not found")
        if job["kind"] != "scan" or not job["root_id"]:
            raise ValueError("Only library scans can be resumed")
        if job["status"] != "paused":
            raise ValueError("Only paused scans can be resumed")
        if not self.database.fetch_one(
            "SELECT id FROM library_roots WHERE id=?", (job["root_id"],)
        ):
            raise KeyError("Library root not found")
        if not self.database.execute(
            """UPDATE jobs SET status='queued',message='Queued to resume',updated_at=?
               WHERE id=? AND status='paused' AND cancel_requested=0""",
            (utcnow(), job_id),
        ):
            raise ValueError("Only paused scans can be resumed")
        self.jobs.publish(job_id)
        self.jobs.submit(
            job_id,
            lambda current: self._scan(current, job["root_id"]),
        )

    def resume_interrupted_scans(self) -> list[str]:
        rows = self.database.fetch_all(
            """
            SELECT latest.root_id
            FROM jobs AS latest
            WHERE latest.kind='scan'
              AND latest.status='interrupted'
              AND latest.root_id IS NOT NULL
              AND latest.created_at=(
                SELECT MAX(candidate.created_at)
                FROM jobs AS candidate
                WHERE candidate.kind='scan'
                  AND candidate.root_id=latest.root_id
              )
            """
        )
        resumed: list[str] = []
        for row in rows:
            active = self.database.fetch_one(
                """
                SELECT 1 FROM jobs
                WHERE root_id=? AND kind='scan'
                  AND status IN ('queued','running','pausing','paused')
                LIMIT 1
                """,
                (row["root_id"],),
            )
            if not active:
                try:
                    resumed.append(self.enqueue_scan(row["root_id"]))
                except KeyError:
                    pass
        return resumed

    def _scan(self, job_id: str, root_id: str, changed_paths: tuple[Path, ...] | None = None) -> None:
        try:
            self._scan_root(job_id, root_id, changed_paths)
        except Exception:
            self.database.execute(
                "UPDATE library_roots SET status='failed' WHERE id=? AND status='scanning'",
                (root_id,),
            )
            raise

    @staticmethod
    def _changed_files(root: Path, paths: tuple[Path, ...] | None) -> list[Path] | None:
        if not paths or len(paths) > _MAX_CHANGED_PATHS:
            return None
        selected: dict[str, Path] = {}
        try:
            for path in paths:
                if (path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file()
                        or root not in path.parents or path.resolve(strict=True) != path):
                    return None
                for parent in (path, *path.parents):
                    if parent == root:
                        break
                    if parent.is_symlink() or getattr(parent.lstat(), "st_file_attributes", 0) & 0x400:
                        return None
                selected[canonical_path(path)] = path
        except (OSError, RuntimeError):
            return None
        return list(selected.values())

    def _scan_root(self, job_id: str, root_id: str, changed_paths: tuple[Path, ...] | None = None) -> None:
        started = time.monotonic()
        root_row = self.database.fetch_one(
            "SELECT * FROM library_roots WHERE id=?", (root_id,)
        )
        if not root_row:
            raise KeyError("Library root not found")
        root = Path(root_row["path"])
        discovery_errors = 0
        first_unreadable: Path | None = None

        def record_gap(path: Path) -> None:
            nonlocal discovery_errors, first_unreadable
            discovery_errors += 1
            if first_unreadable is None:
                first_unreadable = path

        try:
            root.stat()
        except (FileNotFoundError, NotADirectoryError):
            self.database.execute(
                "UPDATE library_roots SET status='offline' WHERE id=?", (root_id,)
            )
            self.database.execute(
                "UPDATE file_locations SET status='offline' WHERE root_id=?",
                (root_id,),
            )
            self.jobs.update(
                job_id,
                status="completed",
                progress=1,
                message="Root is currently offline; catalog records were retained",
            )
            return
        except OSError:
            record_gap(root)
        self.database.execute(
            "UPDATE library_roots SET status='scanning' WHERE id=?", (root_id,)
        )
        changed_files = None
        if not discovery_errors and root_row["status"] != "failed":
            changed_files = self._changed_files(root, changed_paths)
        partial = changed_files is not None
        if discovery_errors:
            files = []
        elif changed_files is None:
            files = list(iter_audio_files(root, on_error=record_gap))
        else:
            files = changed_files
        seen = {canonical_path(path) for path in files}
        total = max(1, len(files))
        errors = 0
        restriction = " AND locations.normalized_path IN (SELECT value FROM json_each(?))" if partial else ""
        existing_rows = self.database.fetch_all(
            """
            SELECT locations.id, locations.sample_id, locations.normalized_path, locations.file_size,
                   locations.content_hash AS location_hash, samples.content_hash,
                   locations.modified_ns, locations.file_identity, samples.analysis_status,
                   samples.embedding_version, samples.analysis_version, samples.duration,
                   samples.waveform_json='[]' AND coalesce(samples.duration,0)<=0 AS missing_audio
            FROM file_locations AS locations
            JOIN samples ON samples.id=locations.sample_id
            WHERE locations.root_id=?
            """ + restriction,
            (root_id, json.dumps(list(seen))) if partial else (root_id,),
        )
        existing = {row["normalized_path"]: row for row in existing_rows}
        ambiguous_stats: set[tuple[int, int]] = set()
        if any(row["file_identity"] is None for row in existing_rows):
            ambiguous_stats = {
                (row["file_size"], row["modified_ns"])
                for row in self.database.fetch_all(
                    """SELECT file_size,modified_ns FROM file_locations
                    WHERE root_id=? GROUP BY file_size,modified_ns
                    HAVING COUNT(file_identity)<COUNT(*) AND COUNT(DISTINCT sample_id)>1""",
                    (root_id,),
                )
            }
        current_versions = self._current_embedding_versions()
        candidates: list[FileCandidate] = []
        unchanged_updates: list[tuple[object, ...]] = []
        incomplete_hashes: set[str] = set()
        unreadable_signatures: set[tuple[int, int]] = set()
        now = utcnow()
        upgrades: set[str] = set()
        for path in files:
            try:
                stat = path.stat()
                candidate = FileCandidate.from_stat(path, stat)
                location = existing.get(candidate.normalized_path)
                if (
                    location
                    and location["file_size"] == stat.st_size
                    and location["modified_ns"] == stat.st_mtime_ns
                    and (
                        location["file_identity"] == candidate.file_identity
                        if location["file_identity"] is not None
                        else (stat.st_size, stat.st_mtime_ns) not in ambiguous_stats
                    )
                    and location["analysis_status"] == "ready"
                    and not location["missing_audio"]
                    and location["location_hash"] == location["content_hash"]
                    and not location["content_hash"].startswith("pcm:")
                ):
                    if location["embedding_version"] in current_versions:
                        unchanged_updates.append((now, candidate.file_identity, location["id"]))
                    elif (MODEL_VERSION in current_versions and location["file_identity"]
                          and location["content_hash"].startswith("pcm-v2:")
                          and location["analysis_version"] == AudioFeatures.analysis_version
                          and (location["duration"] or 0) > 0):
                        unchanged_updates.append((now, candidate.file_identity, location["id"]))
                        if location["sample_id"] not in upgrades:
                            upgrades.add(location["sample_id"])
                            candidates.append(replace(candidate, upgrade=EmbeddingUpgrade(
                                location["sample_id"], location["content_hash"], location["duration"]
                            )))
                    else:
                        candidates.append(candidate)
                else:
                    candidates.append(candidate)
            except OSError:
                record_gap(path)
        complete_listing = not partial and not discovery_errors
        deferred = 0
        if discovery_errors:
            safe = [
                item for item in candidates
                if item.upgrade or item.normalized_path not in existing
            ]
            deferred = len(candidates) - len(safe)
            candidates = safe
        self.database.executemany(
            """
            UPDATE file_locations SET status='online',last_seen_at=?,file_identity=?
            WHERE id=?
            """,
            unchanged_updates,
        )
        cached = len(unchanged_updates) - len(upgrades)
        completed = cached
        stage_seconds: dict[str, float] = {"discovery": time.monotonic() - started}
        persistence_bytes = 0
        persistence_deadline = math.inf
        pending_persistence: list[PreparedFile] = []
        replacements: list[PreparedFile] = []
        replacement_audio_bytes = 0
        pending_embeddings: list[EmbeddingWork] = []
        pending_sample_ids: set[str] = set()
        pending_embedding_windows = 0
        pending_decoded_bytes = 0
        embedding_deadline = math.inf
        inference_future: Future[tuple[InferredEmbeddingBatch, float]] | None = None
        storage_future: Future[float] | None = None
        inference_embeddings: list[EmbeddingWork] = []
        storage_embeddings: list[EmbeddingWork] = []
        inference_sample_ids: set[str] = set()
        storage_sample_ids: set[str] = set()
        last_published = 0.0
        next_control_check = 0.0
        first_group = True
        metadata_rows = min(DATABASE_WRITE_BATCH_SIZE, self._vector_group_windows(first=True))
        analysis_mode, analysis_workers = "pending", self.cpu_workers

        def publish_progress(force: bool = False) -> None:
            nonlocal last_published, analysis_mode, analysis_workers
            active = self.analysis_pool.active
            if active:
                analysis_mode, analysis_workers = active
            now = time.monotonic()
            if not force and now - last_published < 0.5:
                return
            last_published = now
            elapsed = max(0.001, time.monotonic() - started)
            processed_this_run = max(0, completed - cached)
            rate = processed_this_run / elapsed
            remaining = max(0, len(candidates) - processed_this_run)
            eta_seconds = int(remaining / rate) if rate else None
            eta_text = self._format_eta(eta_seconds)
            message = (
                f"Processed {completed:,} of {len(files):,} files"
                + (f" · {rate:.1f}/s" if processed_this_run else " · preparing")
                + (f" · ETA {eta_text}" if eta_text else "")
            )
            if complete_listing:
                self.database.execute(
                    "UPDATE library_roots SET file_count=? WHERE id=?",
                    (completed, root_id),
                )
            self.jobs.update(
                job_id,
                progress=completed / total,
                message=message,
                payload={
                    "processed": completed,
                    "processed_this_run": processed_this_run,
                    "cached": cached,
                    "incremental": partial,
                    "discovery_errors": discovery_errors,
                    "deferred": deferred,
                    "embedding_only": len(upgrades),
                    "elapsed_seconds": round(elapsed, 3),
                    "total": len(files),
                    "rate_per_second": round(rate, 2),
                    "eta_seconds": eta_seconds,
                    "stage_seconds": {
                        key: round(value, 3)
                        for key, value in stage_seconds.items()
                    },
                    "cpu_workers": analysis_workers,
                    "analysis_mode": analysis_mode,
                    "clap_batch_size": self.clap_batch_size,
                },
            )

        def add_pipeline_time(stage: str, seconds: float) -> None:
            stage_seconds[stage] = stage_seconds.get(stage, 0.0) + seconds
            stage_seconds["clap_and_vectors"] = stage_seconds.get(
                "clap_and_vectors", 0.0
            ) + seconds

        def run_inference(
            works: list[EmbeddingWork],
        ) -> tuple[InferredEmbeddingBatch, float]:
            started_at = time.monotonic()
            refresh_ids = [w.sample_id for w in works if w.source is not None]
            if refresh_ids:
                rows = self.database.fetch_all(
                    """SELECT sample_id,vector_json FROM vector_fallback
                       WHERE sample_id IN (SELECT value FROM json_each(?))
                         AND model_version=? AND kind='summary'""",
                    (json.dumps(refresh_ids), ACOUSTIC_MODEL_VERSION),
                )
                cached_vectors = {}
                for row in rows:
                    try:
                        values = json.loads(row["vector_json"])
                        if len(values) == VECTOR_DIMENSIONS and all(map(math.isfinite, values)):
                            cached_vectors[row["sample_id"]] = values
                    except (TypeError, ValueError):
                        continue
                works = [replace(w, acoustic_vector=cached_vectors.get(w.sample_id)) for w in works]
            batch = self._infer_embedding_batch(works)
            return batch, time.monotonic() - started_at

        def run_storage(batch: InferredEmbeddingBatch) -> float:
            started_at = time.monotonic()
            self._store_embedding_batch(batch)
            return time.monotonic() - started_at

        def finish_storage() -> None:
            nonlocal completed, errors, storage_future
            nonlocal storage_embeddings, storage_sample_ids
            if storage_future is None:
                return
            try:
                add_pipeline_time("vector_storage", storage_future.result())
            except Exception as exc:
                errors += len(storage_embeddings)
                self._mark_embedding_errors(storage_embeddings, exc)
            completed += len(storage_embeddings)
            storage_future = None
            storage_embeddings = []
            storage_sample_ids = set()

        def submit_storage(batch: InferredEmbeddingBatch) -> None:
            nonlocal storage_future, storage_embeddings, storage_sample_ids
            for key, seconds in batch.timings.items():
                stage_seconds[key] = stage_seconds.get(key, 0.0) + seconds
            finish_storage()
            storage_embeddings = list(batch.works)
            storage_sample_ids = {work.sample_id for work in batch.works}
            storage_future = self._storage_pool.submit(run_storage, batch)

        def finish_inference() -> None:
            nonlocal completed, errors, inference_future
            nonlocal inference_embeddings, inference_sample_ids
            if inference_future is None:
                return
            batch = None
            try:
                batch, seconds = inference_future.result()
                add_pipeline_time("embedding_worker", seconds)
            except Exception as exc:
                for work in inference_embeddings:
                    if len(inference_embeddings) == 1:
                        self._mark_embedding_errors([work], exc)
                        errors += 1
                        completed += 1
                        continue
                    try:
                        recovered, seconds = self._embedding_pool.submit(
                            run_inference, [work]
                        ).result()
                    except Exception as item_error:
                        self._mark_embedding_errors([work], item_error)
                        errors += 1
                        completed += 1
                    else:
                        add_pipeline_time("embedding_worker", seconds)
                        submit_storage(recovered)
            inference_future = None
            inference_embeddings = []
            inference_sample_ids = set()
            if batch is not None:
                submit_storage(batch)

        def flush_embeddings() -> None:
            nonlocal inference_future, inference_embeddings, inference_sample_ids
            nonlocal pending_embedding_windows, pending_decoded_bytes
            nonlocal embedding_deadline, first_group
            if not pending_embeddings:
                return
            finish_inference()
            inference_embeddings = list(pending_embeddings)
            inference_sample_ids = pending_sample_ids.copy()
            inference_future = self._embedding_pool.submit(
                run_inference, inference_embeddings
            )
            pending_embeddings.clear()
            pending_sample_ids.clear()
            pending_embedding_windows = pending_decoded_bytes = 0
            embedding_deadline = math.inf
            first_group = False

        def finish_pipeline() -> None:
            flush_embeddings()
            finish_inference()
            finish_storage()

        def queue_embedding(work: EmbeddingWork) -> None:
            nonlocal completed, pending_embedding_windows, pending_decoded_bytes
            nonlocal embedding_deadline
            if (
                work.sample_id in pending_sample_ids
                or work.sample_id in inference_sample_ids
                or work.sample_id in storage_sample_ids
            ):
                completed += 1
                return
            work_windows, work_decoded_bytes = _embedding_work_cost(work)
            group_windows = self._vector_group_windows(first=first_group)
            if pending_embeddings and (
                pending_embedding_windows + work_windows > group_windows
                or pending_decoded_bytes + work_decoded_bytes
                > _PERSISTENCE_BYTES
            ):
                flush_embeddings()
                group_windows = self._vector_group_windows(first=first_group)
            if not pending_embeddings:
                embedding_deadline = min(
                    persistence_deadline, time.monotonic() + _VECTOR_GROUP_MAX_WAIT_SECONDS
                )
            pending_embeddings.append(work)
            pending_sample_ids.add(work.sample_id)
            pending_embedding_windows += work_windows
            pending_decoded_bytes += work_decoded_bytes
            if (
                pending_embedding_windows >= group_windows
                or pending_decoded_bytes >= _PERSISTENCE_BYTES
            ):
                flush_embeddings()

        def flush_persistence(*, reassign_paths: bool = False) -> None:
            nonlocal completed, errors, persistence_bytes, persistence_deadline
            batch = replacements if reassign_paths else pending_persistence
            if not batch:
                return
            if reassign_paths and (incomplete_hashes or unreadable_signatures):
                for item in batch:
                    old = existing[item.candidate.normalized_path]
                    if (
                        item.content_hash in incomplete_hashes
                        or old["content_hash"] in incomplete_hashes
                        or (old["file_size"], old["modified_ns"]) in unreadable_signatures
                    ):
                        errors += len(batch)
                        completed += len(batch)
                        batch.clear()
                        return
            persist_started = time.monotonic()
            results = self._persist_prepared_batch(
                root_id, batch, reassign_paths=reassign_paths
            )
            stage_seconds["database"] = stage_seconds.get("database", 0.0) + (
                time.monotonic() - persist_started
            )
            for item, (work, error) in zip(batch, results):
                if error is not None:
                    incomplete_hashes.add(item.content_hash)
                    errors += 1
                    completed += 1
                elif work is not None:
                    queue_embedding(work)
                else:
                    completed += 1
            batch.clear()
            if not reassign_paths:
                persistence_bytes = 0
                persistence_deadline = math.inf

        def stop_requested(*, force: bool = False) -> bool:
            nonlocal next_control_check
            now = time.monotonic()
            if not force and now < next_control_check:
                return False
            next_control_check = now + _CONTROL_INTERVAL
            cancelled, paused = self.jobs.scan_control(job_id)
            if not cancelled and not paused:
                return False
            flush_persistence()
            finish_pipeline()
            publish_progress(force=True)
            if cancelled:
                self.jobs.update(
                    job_id,
                    status="cancelled",
                    progress=completed / total,
                    message="Scan cancelled; indexed work was preserved",
                )
                self.database.execute(
                    "UPDATE library_roots SET status='ready',file_count=? WHERE id=?",
                    (completed if complete_listing else root_row["file_count"], root_id),
                )
            else:
                self.database.execute(
                    """
                    UPDATE library_roots SET status='paused',file_count=?
                    WHERE id=?
                    """,
                    (completed if complete_listing else root_row["file_count"], root_id),
                )
                self.jobs.update(
                    job_id,
                    status="paused",
                    progress=completed / total,
                    message=f"Paused after {completed:,} of {len(files):,} files",
                )
            return True

        publish_progress(force=True)
        for result in self._prepare_candidates(candidates):
            if storage_future is not None and storage_future.done():
                finish_storage()
                publish_progress()
            if inference_future is not None and inference_future.done():
                finish_inference()
                publish_progress()
            if stop_requested():
                return
            if time.monotonic() >= min(persistence_deadline, embedding_deadline):
                flush_persistence()
                flush_embeddings()
            if result is None:
                continue
            candidate, prepared, error = result
            location = existing.get(candidate.normalized_path)
            if error or prepared is None:
                if location:
                    incomplete_hashes.add(location["content_hash"])
                    if isinstance(error, AudioDecodeError) and not candidate.upgrade:
                        self._invalidate_unreadable(location, error)
                unreadable_signatures.add((candidate.file_size, candidate.modified_ns))
                errors += 1
                completed += 1
                publish_progress()
                continue
            for stage, seconds in prepared.timings.items():
                stage_seconds[stage] = stage_seconds.get(stage, 0.0) + seconds
            if candidate.upgrade:
                queue_embedding(EmbeddingWork(
                    sample_id=candidate.upgrade.sample_id,
                    path=candidate.path, features=prepared.features,
                    summary_text="", clap_audio=prepared.clap_audio, source=candidate,
                ))
                publish_progress()
                continue
            if (
                location
                and location["content_hash"] != prepared.content_hash
                and not (location["location_hash"] or "").startswith("pcm:")
            ):
                size = _decoded_audio_bytes(prepared.clap_audio)
                if replacement_audio_bytes + size > _PERSISTENCE_BYTES:
                    prepared = replace(prepared, clap_audio=None)
                else:
                    replacement_audio_bytes += size
                replacements.append(prepared)
                publish_progress()
                continue
            size = _decoded_audio_bytes(prepared.clap_audio)
            if persistence_bytes + size > _PERSISTENCE_BYTES:
                flush_persistence()
            if not pending_persistence:
                persistence_deadline = time.monotonic() + _VECTOR_GROUP_MAX_WAIT_SECONDS
            pending_persistence.append(prepared)
            persistence_bytes += size
            if len(pending_persistence) >= metadata_rows:
                flush_persistence()
            publish_progress()
        flush_persistence()
        if stop_requested(force=True):
            return
        if partial and replacements:
            replacements.clear()
            finish_pipeline()
            if not stop_requested(force=True):
                self._scan_root(job_id, root_id)
            return
        replacements.sort(key=lambda item: item.candidate.normalized_path)
        flush_persistence(reassign_paths=True)
        finish_pipeline()
        if stop_requested(force=True):
            return
        publish_progress(force=True)
        missing_ids = [] if not complete_listing else [
            row["id"] for row in existing_rows if row["normalized_path"] not in seen
        ]
        if missing_ids:
            self.database.execute(
                """UPDATE file_locations SET status='missing'
                WHERE id IN (SELECT value FROM json_each(?))""",
                (json.dumps(missing_ids),),
            )
        file_count = len(files)
        if not complete_listing:
            file_count = self.database.fetch_one(
                "SELECT COUNT(*) FROM file_locations WHERE root_id=? AND status<>'missing'",
                (root_id,),
            )[0]
        if first_unreadable is not None:
            self.database.execute(
                "UPDATE library_roots SET status='failed', file_count=? WHERE id=?",
                (file_count, root_id),
            )
            self.jobs.update(
                job_id,
                status="failed",
                progress=completed / total,
                message=(
                    f"Scan incomplete. Could not inspect {first_unreadable.name}. "
                    "Existing paths were retained. Check folder access and rescan."
                ),
            )
            return
        now = utcnow()
        self.database.execute(
            """
            UPDATE library_roots SET
                status='ready', file_count=?, last_scan_at=?
            WHERE id=?
            """,
            (file_count, now, root_id),
        )
        self.jobs.update(
            job_id,
            status="completed",
            progress=1,
            message=(
                f"Processed {len(files):,} files with {errors} error{'s' if errors != 1 else ''}"
                if errors else f"Indexed {len(files):,} files"
            ),
        )

    @staticmethod
    def _format_eta(seconds: int | None) -> str | None:
        if seconds is None:
            return None
        if seconds < 60:
            return f"{seconds}s"
        if seconds < 3600:
            return f"{seconds // 60}m"
        hours, remainder = divmod(seconds, 3600)
        minutes = remainder // 60
        return f"{hours}h {minutes}m"

    @staticmethod
    def _prepare_candidate(candidate: FileCandidate) -> PreparedFile:
        if candidate.upgrade:
            started = time.monotonic()
            pcm = decode_mono_48k(candidate.path)
            if FileCandidate.from_stat(candidate.path, candidate.path.stat()) != candidate:
                raise OSError("File changed while preparing embeddings")
            return PreparedFile(
                candidate, candidate.upgrade.content_hash,
                AudioFeatures(duration=candidate.upgrade.duration), pcm,
                {"embedding_decode": time.monotonic() - started},
            )
        analyzed = analyze_and_hash_audio(candidate.path)
        current = FileCandidate.from_stat(candidate.path, candidate.path.stat())
        if current != candidate:
            raise OSError("File changed during analysis")
        return PreparedFile(
            candidate=candidate,
            content_hash=analyzed.content_hash,
            features=analyzed.features,
            clap_audio=analyzed.clap_audio,
            timings=analyzed.timings,
        )

    def _invalidate_unreadable(self, location, error: AudioDecodeError) -> None:
        sample_id = location["sample_id"]
        with self.database.connection(lock=self._mutation_lock) as conn:
            changed = conn.execute(
                """UPDATE file_locations SET status='changed',content_hash=NULL
                WHERE id=? AND sample_id=? AND (content_hash IS NOT NULL OR status<>'changed')""",
                (location["id"], sample_id),
            )
            if not changed.rowcount or conn.execute(
                "SELECT 1 FROM file_locations WHERE sample_id=? AND content_hash IS NOT NULL",
                (sample_id,),
            ).fetchone():
                return
            self.vectors.delete_samples([sample_id])
            conn.execute("DELETE FROM embedding_segments WHERE sample_id=?", (sample_id,))
            conn.execute("DELETE FROM search_documents WHERE sample_id=?", (sample_id,))
            conn.execute(
                """UPDATE samples SET analysis_status='failed',analysis_error=?,
                embedding_version=NULL,updated_at=? WHERE id=?""",
                (str(error), utcnow(), sample_id),
            )

    def _prepare_candidates(
        self,
        candidates: list[FileCandidate],
    ):
        if not candidates:
            return
        iterator = iter(candidates)
        pending: dict[Future[PreparedFile], FileCandidate] = {}
        fresh = sum(item.upgrade is None for item in candidates)
        with self.analysis_pool.executor(
            self.cpu_workers, fresh, getattr(self.embedder, "device", "cpu"),
        ) as (pool, workers):
            def refill() -> None:
                item = next(iterator, None)
                if item is not None:
                    pending[pool.submit(self._prepare_candidate, item)] = item

            try:
                for _ in range(min(workers * 2, 8, len(candidates))):
                    refill()
                while pending:
                    completed_futures, _ = wait(
                        pending, timeout=_CONTROL_INTERVAL, return_when=FIRST_COMPLETED
                    )
                    if not completed_futures:
                        yield None
                        continue
                    for future in completed_futures:
                        candidate = pending.pop(future)
                        refill()
                        try:
                            result = future.result()
                        except BrokenProcessPool:
                            raise
                        except Exception as exc:
                            yield candidate, None, exc
                        else:
                            yield candidate, result, None
            finally:
                for future in pending:
                    future.cancel()

    def _preserve_annotations(self, source, target_id: str) -> None:
        target = self.database.fetch_one("SELECT * FROM samples WHERE id=?", (target_id,))
        if target is None or source["id"] == target_id:
            return
        source_manual = set(row_json(source, "manual_fields_json"))
        target_manual = set(row_json(target, "manual_fields_json"))
        assignments: dict[str, object] = {}
        conflicts = []
        for column in ("bpm", "musical_key", "sound_type"):
            if column in source_manual and column not in target_manual:
                assignments[column] = source[column]
            elif column in source_manual and source[column] != target[column]:
                conflicts.append(f"Earlier catalog annotation: {column}={source[column]}")
        for field_name in ("instruments", "genres", "tags"):
            if field_name in source_manual:
                column = f"{field_name}_json"
                values = row_json(source, column)
                if field_name in target_manual:
                    values = list(dict.fromkeys([*row_json(target, column), *values]))
                assignments[column] = json.dumps(values)
        source_notes = source["notes"] or ""
        target_notes = target["notes"] or ""
        notes = [target_notes] if target_notes else []
        if source_notes and source_notes != target_notes:
            notes.append(source_notes)
        notes.extend(conflicts)
        if notes:
            assignments["notes"] = "\n\n".join(notes)
        assignments["favorite"] = int(bool(source["favorite"] or target["favorite"]))
        assignments["manual_fields_json"] = json.dumps(sorted(source_manual | target_manual))
        self.database.execute(
            f"UPDATE samples SET {', '.join(f'{column}=?' for column in assignments)} WHERE id=?",
            (*assignments.values(), target_id),
        )
        self.database.execute(
            """INSERT OR IGNORE INTO collection_samples(collection_id,sample_id,position)
            SELECT collection_id,?,position FROM collection_samples WHERE sample_id=?""",
            (target_id, source["id"]),
        )

    def _persist_prepared(
        self,
        root_id: str,
        prepared: PreparedFile,
        *,
        incoming_hashes: set[str] | None = None,
        index_metadata: bool = True,
    ) -> EmbeddingWork | None:
        candidate = prepared.candidate
        path = candidate.path
        sample = self.database.fetch_one(
            "SELECT * FROM samples WHERE content_hash=?",
            (prepared.content_hash,),
        )
        location = self.database.fetch_one(
            "SELECT id,sample_id,content_hash FROM file_locations WHERE normalized_path=?",
            (candidate.normalized_path,),
        )
        previous_sample = self.database.fetch_one(
            "SELECT * FROM samples WHERE id=?", (location["sample_id"],)
        ) if location else None
        legacy_source = None
        if (
            location
            and (location["content_hash"] or "").startswith("pcm:")
            and prepared.content_hash.startswith("pcm-v2:")
        ):
            legacy_source = previous_sample
            if not sample and legacy_source and legacy_source["content_hash"].startswith("pcm:"):
                self.database.execute(
                    """UPDATE samples SET content_hash=?,analysis_status='pending',
                    embedding_version=NULL WHERE id=?""",
                    (prepared.content_hash, legacy_source["id"]),
                )
                sample = self.database.fetch_one(
                    "SELECT * FROM samples WHERE id=?", (legacy_source["id"],)
                )
        now = utcnow()
        if not sample:
            sample_id = str(uuid.uuid4())
            self.database.execute(
                """
                INSERT INTO samples(
                    id,content_hash,name,extension,analysis_status,
                    created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?)
                """,
                (
                    sample_id,
                    prepared.content_hash,
                    path.stem,
                    path.suffix.lower(),
                    "analyzing",
                    now,
                    now,
                ),
            )
        else:
            sample_id = sample["id"]
        if legacy_source:
            self._preserve_annotations(legacy_source, sample_id)
        location_id = location["id"] if location else str(uuid.uuid4())
        self.database.execute(
            """
            INSERT INTO file_locations(
                id,sample_id,root_id,path,normalized_path,file_size,
                modified_ns,file_identity,status,last_seen_at,content_hash
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(normalized_path) DO UPDATE SET
                sample_id=excluded.sample_id,
                root_id=excluded.root_id,
                path=excluded.path,
                file_size=excluded.file_size,
                modified_ns=excluded.modified_ns,
                file_identity=excluded.file_identity,
                content_hash=excluded.content_hash,
                status='online',
                last_seen_at=excluded.last_seen_at
            """,
            (
                location_id,
                sample_id,
                root_id,
                str(path),
                candidate.normalized_path,
                candidate.file_size,
                candidate.modified_ns,
                candidate.file_identity,
                "online",
                now,
                prepared.content_hash,
            ),
        )
        if previous_sample and previous_sample["id"] != sample_id:
            remaining = self.database.fetch_one(
                "SELECT 1 FROM file_locations WHERE sample_id=? LIMIT 1",
                (previous_sample["id"],),
            )
            if remaining:
                self._rebuild_search_document(previous_sample["id"])
            elif not incoming_hashes or previous_sample["content_hash"] not in incoming_hashes:
                if not legacy_source:
                    self._preserve_annotations(previous_sample, sample_id)
                self._delete_orphan_samples(previous_sample["id"])
        if (
            sample
            and sample["analysis_status"] == "ready"
            and (sample["waveform_json"] != "[]" or (sample["duration"] or 0) > 0)
        ):
            current_versions = self._current_embedding_versions()
            if sample["embedding_version"] in current_versions:
                self._rebuild_search_document(sample_id)
                return None
            if (MODEL_VERSION in current_versions and prepared.content_hash.startswith("pcm-v2:")
                    and sample["analysis_version"] == AudioFeatures.analysis_version
                    and (sample["duration"] or 0) > 0):
                if index_metadata:
                    self._rebuild_search_document(sample_id)
                upgrade = EmbeddingUpgrade(sample_id, prepared.content_hash, sample["duration"])
                return EmbeddingWork(
                    sample_id=sample_id, path=path, features=AudioFeatures(duration=upgrade.duration),
                    summary_text="", clap_audio=prepared.clap_audio,
                    source=replace(candidate, upgrade=upgrade),
                )

        features = prepared.features
        current = self.database.fetch_one(
            "SELECT manual_fields_json FROM samples WHERE id=?",
            (sample_id,),
        )
        manual_fields = set(row_json(current, "manual_fields_json")) if current else set()
        assignments = {
            "duration": features.duration,
            "sample_rate": features.sample_rate,
            "channels": features.channels,
            "bit_depth": features.bit_depth,
            "loudness": features.loudness,
            "peak": features.peak,
            "spectral_centroid": features.spectral_centroid,
            "onset_density": features.onset_density,
            "bpm": features.bpm,
            "bpm_confidence": features.bpm_confidence,
            "musical_key": features.musical_key,
            "key_confidence": features.key_confidence,
            "sound_type": features.sound_type,
            "instruments_json": json.dumps(features.instruments),
            "genres_json": json.dumps(features.genres),
            "tags_json": json.dumps(features.tags),
            "waveform_json": json.dumps(features.waveform),
        }
        protected = {
            "bpm": "bpm",
            "musical_key": "musical_key",
            "sound_type": "sound_type",
            "instruments_json": "instruments",
            "genres_json": "genres",
            "tags_json": "tags",
        }
        for column, field_name in protected.items():
            if field_name in manual_fields:
                assignments.pop(column, None)
        columns = [f"{key}=?" for key in assignments]
        params = list(assignments.values())
        columns.extend(
            [
                "analysis_status='embedding'",
                "analysis_error=NULL",
                "analysis_version=?",
                "embedding_version=NULL",
                "updated_at=?",
            ]
        )
        params.extend([features.analysis_version, now, sample_id])
        self.database.execute(
            f"UPDATE samples SET {', '.join(columns)} WHERE id=?",
            tuple(params),
        )
        self.database.execute(
            """
            INSERT INTO analysis_revisions(
                id,sample_id,model_version,payload_json,created_at
            ) VALUES(?,?,?,?,?)
            """,
            (
                str(uuid.uuid4()),
                sample_id,
                features.analysis_version,
                json.dumps(features.as_dict()),
                now,
            ),
        )
        summary_text = " ".join(
            [
                path.stem,
                features.sound_type or "",
                *features.instruments,
                *features.genres,
                *features.tags,
            ]
        )
        if index_metadata:
            self._rebuild_search_document(sample_id)
        return EmbeddingWork(
            sample_id=sample_id,
            path=path,
            features=features,
            summary_text=summary_text,
            clap_audio=prepared.clap_audio,
            is_new=sample is None,
        )

    def _persist_prepared_batch(
        self,
        root_id: str,
        prepared_files: list[PreparedFile],
        *,
        reassign_paths: bool = False,
    ) -> list[tuple[EmbeddingWork | None, Exception | None]]:
        incoming_hashes = None
        if reassign_paths:
            incoming_hashes = {item.content_hash for item in prepared_files}
        try:
            with self.database.connection(lock=self._mutation_lock):
                works = [
                    self._persist_prepared(
                        root_id, prepared, incoming_hashes=incoming_hashes, index_metadata=False
                    )
                    for prepared in prepared_files
                ]
                self._rebuild_search_documents([work.sample_id for work in works if work])
                return [(work, None) for work in works]
        except Exception as exc:
            if reassign_paths:
                return [(None, exc) for _ in prepared_files]
            results: list[tuple[EmbeddingWork | None, Exception | None]] = []
            for prepared in prepared_files:
                try:
                    with self.database.connection(lock=self._mutation_lock):
                        work = self._persist_prepared(root_id, prepared)
                    results.append((work, None))
                except Exception as exc:
                    results.append((None, exc))
            return results

    def _infer_embedding_batch(
        self, works: list[EmbeddingWork]
    ) -> InferredEmbeddingBatch:
        clap_ready = self.embedder._load()
        embedding_version = MODEL_VERSION if clap_ready else ACOUSTIC_MODEL_VERSION
        timings = {"clap_inference": 0.0, "acoustic_fingerprint": 0.0}

        def fingerprint(work: EmbeddingWork) -> list[float]:
            vector = getattr(work, "acoustic_vector", None)
            if vector is None:
                started = time.perf_counter()
                vector = acoustic_fingerprint(work.path, pcm_48k=work.clap_audio)
                timings["acoustic_fingerprint"] += time.perf_counter() - started
            if len(vector) != VECTOR_DIMENSIONS or not all(map(math.isfinite, vector)):
                raise AudioDecodeError("Invalid acoustic fingerprint")
            return vector

        vectors_by_work: dict[int, list[tuple[float, float, list[float]]]] = {
            index: [] for index in range(len(works))
        }
        if clap_ready:
            requests: list[tuple[Path, float, float]] = []
            decoded_requests: list[object | None] = []
            request_meta: list[tuple[int, float, float]] = []
            for work_index, work in enumerate(works):
                duration = work.features.duration or 0
                starts = _clap_window_starts(duration)
                for start in starts:
                    requests.append((work.path, start, float(CLAP_WINDOW_SECONDS)))
                    if work.clap_audio is not None:
                        decoded_requests.append(
                            work.clap_audio[
                                int(start * 48000) : int(
                                    (start + CLAP_WINDOW_SECONDS) * 48000
                                )
                            ]
                        )
                    else:
                        decoded_requests.append(None)
                    request_meta.append(
                        (
                            work_index,
                            start,
                            min(duration, start + CLAP_WINDOW_SECONDS),
                        )
                    )
            all_vectors: list[list[float]] = []
            batch_size = self.clap_batch_size
            encode_arrays = getattr(self.embedder, "audio_arrays_batch", None)
            for offset in range(0, len(requests), batch_size):
                request_batch = requests[offset : offset + batch_size]
                decoded_batch = decoded_requests[offset : offset + batch_size]
                cached, missing = [], []
                for index, audio in enumerate(decoded_batch):
                    if audio is not None and encode_arrays is not None:
                        cached.append(index)
                    else:
                        missing.append(index)
                encoded: list[list[float]] = [[] for _ in request_batch]
                for use_arrays, indices in ((True, cached), (False, missing)):
                    if not indices:
                        continue
                    started = time.perf_counter()
                    if use_arrays:
                        vectors = encode_arrays([decoded_batch[i] for i in indices])
                    else:
                        vectors = self.embedder.audio_batch(
                            [request_batch[i] for i in indices],
                            decode_workers=min(self.cpu_workers, len(indices)),
                        )
                    timings["clap_inference"] += time.perf_counter() - started
                    if len(vectors) != len(indices) or any(
                        len(vector) != VECTOR_DIMENSIONS or not all(map(math.isfinite, vector))
                        for vector in vectors
                    ):
                        raise ValueError("CLAP returned incomplete or invalid audio embeddings")
                    for index, vector in zip(indices, vectors, strict=True):
                        encoded[index] = vector
                all_vectors.extend(encoded)
            for (work_index, start, end), vector in zip(request_meta, all_vectors, strict=True):
                vectors_by_work[work_index].append((start, end, vector))
        else:
            for work_index, work in enumerate(works):
                duration = work.features.duration or 0
                vectors_by_work[work_index].append(
                    (0, min(duration, 30), fingerprint(work))
                )

        vector_rows: list[dict] = []
        segment_rows: list[tuple[object, ...]] = []
        now = utcnow()
        for work_index, work in enumerate(works):
            clips = vectors_by_work[work_index]
            if not clips:
                clips = [
                    (
                        0,
                        work.features.duration or 0,
                        self.embedder.audio(work.path),
                    )
                ]
            summary_vector = [
                sum(clip[2][dimension] for clip in clips) / len(clips)
                for dimension in range(len(clips[0][2]))
            ]
            summary_id = f"{work.sample_id}:summary:{embedding_version}"
            vector_rows.append(
                {
                    "vector_id": summary_id,
                    "sample_id": work.sample_id,
                    "vector": summary_vector,
                    "start_seconds": 0,
                    "end_seconds": work.features.duration or 0,
                    "kind": "summary",
                    "model_version": embedding_version,
                }
            )
            segment_rows.append(
                (
                    str(uuid.uuid4()),
                    work.sample_id,
                    summary_id,
                    0,
                    work.features.duration or 0,
                    "summary",
                    embedding_version,
                    now,
                )
            )
            if clap_ready:
                fallback_id = f"{work.sample_id}:summary:{ACOUSTIC_MODEL_VERSION}"
                fallback_end = min(work.features.duration or 0, 30)
                vector_rows.append({
                    "vector_id": fallback_id,
                    "sample_id": work.sample_id,
                    "vector": fingerprint(work),
                    "start_seconds": 0,
                    "end_seconds": fallback_end,
                    "kind": "summary",
                    "model_version": ACOUSTIC_MODEL_VERSION,
                })
                segment_rows.append((
                    str(uuid.uuid4()), work.sample_id, fallback_id, 0,
                    fallback_end, "summary", ACOUSTIC_MODEL_VERSION, now,
                ))
            if clap_ready and (work.features.duration or 0) > CLAP_WINDOW_SECONDS:
                for segment_index, (start, end, vector) in enumerate(clips):
                    segment_id = (
                        f"{work.sample_id}:segment:{segment_index}:{MODEL_VERSION}"
                    )
                    vector_rows.append(
                        {
                            "vector_id": segment_id,
                            "sample_id": work.sample_id,
                            "vector": vector,
                            "start_seconds": start,
                            "end_seconds": end,
                            "kind": "segment",
                            "model_version": MODEL_VERSION,
                        }
                    )
                    segment_rows.append(
                        (
                            str(uuid.uuid4()),
                            work.sample_id,
                            segment_id,
                            start,
                            end,
                            "segment",
                            MODEL_VERSION,
                            now,
                        )
                    )

        return InferredEmbeddingBatch(
            works=[replace(work, clap_audio=None, acoustic_vector=None) for work in works],
            vector_rows=vector_rows,
            segment_rows=segment_rows,
            created_at=now,
            embedding_version=embedding_version,
            timings=timings,
        )

    def _store_embedding_batch(self, batch: InferredEmbeddingBatch) -> None:
        with self.database.connection(lock=self._mutation_lock) as conn:
            sample_ids = [work.sample_id for work in batch.works]
            if not sample_ids:
                return
            live_ids = {
                row["id"] for row in conn.execute(
                    "SELECT id FROM samples WHERE id IN (SELECT value FROM json_each(?))",
                    (json.dumps(sample_ids),),
                )
            }
            for work in batch.works:
                source = work.source
                if source is None:
                    continue
                assert source.upgrade is not None
                try:
                    current = FileCandidate.from_stat(source.path, source.path.stat())
                except OSError:
                    current = None
                if current != source or not conn.execute(
                    """SELECT 1 FROM file_locations l JOIN samples s ON l.sample_id=s.id
                       WHERE l.normalized_path=? AND l.sample_id=? AND l.status='online'
                         AND l.content_hash=? AND l.content_hash=s.content_hash""",
                    (source.normalized_path, work.sample_id, source.upgrade.content_hash),
                ).fetchone():
                    live_ids.discard(work.sample_id)
            works = [work for work in batch.works if work.sample_id in live_ids]
            if not works:
                return
            sample_ids = [work.sample_id for work in works]
            existing_sample_ids = [work.sample_id for work in works if not work.is_new]
            self.vectors.replace_samples(
                sample_ids,
                [row for row in batch.vector_rows if row["sample_id"] in live_ids],
                delete_sample_ids=existing_sample_ids,
            )
            if existing_sample_ids:
                conn.execute(
                    """
                    DELETE FROM embedding_segments
                    WHERE sample_id IN (SELECT value FROM json_each(?))
                    """,
                    (json.dumps(existing_sample_ids),),
                )
            conn.executemany(
                """
                INSERT INTO embedding_segments(
                    id,sample_id,vector_id,start_seconds,end_seconds,kind,
                    model_version,created_at
                ) VALUES(?,?,?,?,?,?,?,?)
                """,
                [row for row in batch.segment_rows if row[1] in live_ids],
            )
            conn.executemany(
                """
                UPDATE samples SET analysis_status='ready',analysis_error=NULL,
                    embedding_version=?,updated_at=?
                WHERE id=?
                """,
                [
                    (batch.embedding_version, batch.created_at, sample_id)
                    for sample_id in sample_ids
                ],
            )

    def _embed_batch(self, works: list[EmbeddingWork]) -> None:
        if works:
            self._store_embedding_batch(self._infer_embedding_batch(works))

    def _mark_embedding_errors(
        self,
        works: list[EmbeddingWork],
        error: Exception,
    ) -> None:
        message = f"{type(error).__name__}: {error}"[:1000]
        self.database.executemany(
            """
            UPDATE samples SET analysis_status=CASE WHEN ? THEN analysis_status ELSE 'failed' END,
                analysis_error=?,updated_at=?
            WHERE id=?
            """,
            [(work.source is not None, message, utcnow(), work.sample_id) for work in works],
        )

    def _ingest_file(self, root_id: str, path: Path) -> str:
        stat = path.stat()
        normalized = canonical_path(path)
        location = self.database.fetch_one(
            """
            SELECT locations.*, samples.analysis_status, samples.embedding_version,
                   samples.waveform_json='[]' AND coalesce(samples.duration,0)<=0 AS missing_audio,
                   samples.content_hash AS sample_hash
            FROM file_locations AS locations
            JOIN samples ON samples.id=locations.sample_id
            WHERE locations.normalized_path=?
            """,
            (normalized,),
        )
        if (
            location
            and location["file_size"] == stat.st_size
            and location["modified_ns"] == stat.st_mtime_ns
            and location["file_identity"] == file_identity(stat)
            and location["analysis_status"] == "ready"
            and not location["missing_audio"]
            and location["embedding_version"] in self._current_embedding_versions()
            and location["content_hash"] == location["sample_hash"]
            and not location["sample_hash"].startswith("pcm:")
        ):
            self.database.execute(
                """
                UPDATE file_locations SET status='online',last_seen_at=?
                WHERE id=?
                """,
                (utcnow(), location["id"]),
            )
            return location["sample_id"]
        try:
            prepared = self._prepare_candidate(FileCandidate.from_stat(path, stat))
        except AudioDecodeError as exc:
            if location:
                self._invalidate_unreadable(location, exc)
            raise
        with self.database.connection(lock=self._mutation_lock):
            work = self._persist_prepared(root_id, prepared)
        if work:
            try:
                self._embed_batch([work])
            except Exception as exc:
                self._mark_embedding_errors([work], exc)
                raise
            return work.sample_id
        sample = self.database.fetch_one(
            "SELECT id FROM samples WHERE content_hash=?",
            (prepared.content_hash,),
        )
        if not sample:
            raise RuntimeError("Prepared sample was not persisted")
        return sample["id"]

    def _verified_duplicate(self, location, identity: str) -> Path | None:
        existing_path = Path(location["path"])
        try:
            before = existing_path.stat()
            current_hash = content_hash(existing_path)
            after = existing_path.stat()
            unchanged = FileCandidate.from_stat(existing_path, before) == FileCandidate.from_stat(existing_path, after)
            if unchanged and current_hash == identity:
                return existing_path
            status = "changed"
        except (OSError, subprocess.SubprocessError):
            status = "missing" if not existing_path.is_file() else "changed"
        self.database.execute(
            "UPDATE file_locations SET status=?,content_hash=NULL WHERE id=?",
            (status, location["id"]),
        )
        return None

    def import_file(self, path: Path, import_root: Path) -> tuple[str, bool, Path]:
        stat = path.stat()
        exact_locations = self.database.fetch_all(
            """
            SELECT locations.id,locations.sample_id,locations.path,
                   samples.content_hash
            FROM file_locations AS locations
            JOIN samples ON samples.id=locations.sample_id
            WHERE locations.file_size=? AND locations.status='online'
              AND samples.analysis_status='ready'
              AND (samples.waveform_json<>'[]' OR samples.duration>0)
              AND samples.embedding_version IN (?,?)
            """,
            (stat.st_size, MODEL_VERSION, ACOUSTIC_MODEL_VERSION),
        )
        for location in exact_locations:
            existing_path = Path(location["path"])
            try:
                if existing_path.is_file() and filecmp.cmp(
                    path, existing_path, shallow=False
                ):
                    verified = self._verified_duplicate(location, location["content_hash"])
                    if verified:
                        return location["sample_id"], False, verified
            except OSError:
                pass
        prepared = self._prepare_candidate(FileCandidate.from_stat(path, stat))
        existing = self.database.fetch_one(
            "SELECT id FROM samples WHERE content_hash=?",
            (prepared.content_hash,),
        )
        if existing:
            locations = self.database.fetch_all(
                """SELECT id,path FROM file_locations
                WHERE sample_id=? AND status='online' AND content_hash=?""",
                (existing["id"], prepared.content_hash),
            )
            for location in locations:
                verified = self._verified_duplicate(location, prepared.content_hash)
                if verified:
                    return existing["id"], False, verified

        root = self.add_root(str(import_root))
        with self.database.connection(lock=self._mutation_lock):
            work = self._persist_prepared(root["id"], prepared)
        if work:
            try:
                self._embed_batch([work])
            except Exception as exc:
                self._mark_embedding_errors([work], exc)
        sample = self.database.fetch_one(
            "SELECT id FROM samples WHERE content_hash=?",
            (prepared.content_hash,),
        )
        if not sample:
            raise RuntimeError("Imported sample was not persisted")
        return sample["id"], existing is None, path

    def _rebuild_search_documents(self, sample_ids: list[str]) -> None:
        if not sample_ids:
            return
        ids = (json.dumps(sample_ids),)
        samples = self.database.fetch_all(
            "SELECT * FROM samples WHERE id IN (SELECT value FROM json_each(?))",
            ids,
        )
        if not samples:
            return
        paths_by_sample = {sample["id"]: [] for sample in samples}
        for row in self.database.fetch_all(
            """
            SELECT sample_id,path FROM file_locations
            WHERE sample_id IN (SELECT value FROM json_each(?))
            ORDER BY sample_id,path
            """,
            ids,
        ):
            paths_by_sample.setdefault(row["sample_id"], []).append(row["path"])
        documents = []
        for sample in samples:
            manual = " ".join(
                [
                    sample["notes"] or "",
                    " ".join(row_json(sample, "tags_json")),
                    " ".join(row_json(sample, "instruments_json")),
                    " ".join(row_json(sample, "genres_json")),
                    sample["sound_type"] or "",
                    sample["musical_key"] or "",
                    str(round(sample["bpm"])) if sample["bpm"] else "",
                ]
            )
            inferred = " ".join(
                [
                    sample["analysis_version"] or "",
                    sample["sound_type"] or "",
                    " ".join(row_json(sample, "instruments_json")),
                    " ".join(row_json(sample, "genres_json")),
                ]
            )
            documents.append(
                (
                    sample["id"],
                    normalize_search_text(sample["name"]),
                    manual,
                    inferred,
                    " ".join(
                        normalize_search_text(path)
                        for path in paths_by_sample[sample["id"]]
                    ),
                )
            )
        with self.database.connection() as conn:
            conn.executemany(
                """INSERT INTO search_documents(sample_id) VALUES(?)
                   ON CONFLICT(sample_id) DO NOTHING""",
                ((doc[0],) for doc in documents),
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO sample_search(
                    rowid,sample_id,filename,manual_metadata,inferred_metadata,path_text
                )
                SELECT docid,sample_id,?,?,?,? FROM search_documents WHERE sample_id=?
                """,
                ((filename, manual, inferred, paths, sid)
                 for sid, filename, manual, inferred, paths in documents),
            )

    def _rebuild_search_document(self, sample_id: str) -> None:
        self._rebuild_search_documents([sample_id])

    def get_sample(self, sample_id: str) -> dict | None:
        row = self.database.fetch_one("SELECT * FROM samples WHERE id=?", (sample_id,))
        if not row:
            return None
        return self.serialize_sample(row)

    def patch_sample(self, sample_id: str, patch: SamplePatch) -> dict:
        changes = patch.model_dump(exclude_unset=True)
        column_map = {
            "musical_key": "musical_key",
            "sound_type": "sound_type",
            "bpm": "bpm",
            "instruments": "instruments_json",
            "genres": "genres_json",
            "tags": "tags_json",
            "notes": "notes",
            "favorite": "favorite",
        }
        assignments = []
        params: list[object] = []
        for field_name, value in changes.items():
            column = column_map[field_name]
            assignments.append(f"{column}=?")
            if field_name in {"instruments", "genres", "tags"}:
                value = json.dumps(value or [])
            elif field_name == "notes" and value is None:
                value = ""
            elif field_name == "favorite":
                value = int(bool(value))
            params.append(value)
        with self.database.connection(lock=self._mutation_lock) as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM samples WHERE id=?", (sample_id,)).fetchone()
            if not row:
                raise KeyError("Sample not found")
            if not assignments:
                return self.serialize_sample(row)
            manual = set(row_json(row, "manual_fields_json")).union(changes)
            now = utcnow()
            assignments.extend(["manual_fields_json=?", "updated_at=?"])
            params.extend([json.dumps(sorted(manual)), now, sample_id])
            conn.execute(
                f"UPDATE samples SET {', '.join(assignments)} WHERE id=?", tuple(params)
            )
            if "favorite" in changes:
                ensure_favorites_collection(conn, now)
                if changes["favorite"]:
                    next_position = conn.execute(
                        """
                        SELECT COALESCE(MAX(position) + 1, 0)
                        FROM collection_samples WHERE collection_id=?
                        """,
                        (FAVORITES_COLLECTION_ID,),
                    ).fetchone()[0]
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO collection_samples(collection_id,sample_id,position)
                        VALUES(?,?,?)
                        """,
                        (FAVORITES_COLLECTION_ID, sample_id, next_position),
                    )
                else:
                    conn.execute(
                        "DELETE FROM collection_samples WHERE collection_id=? AND sample_id=?",
                        (FAVORITES_COLLECTION_ID, sample_id),
                    )
                conn.execute(
                    "UPDATE collections SET updated_at=? WHERE id=?",
                    (now, FAVORITES_COLLECTION_ID),
                )
            self._rebuild_search_document(sample_id)
            return self.get_sample(sample_id) or {}

    def _paths_for_samples(self, rows) -> dict[str, list[str]]:
        if not rows:
            return {}
        paths = {row["id"]: [] for row in rows}
        for location in self.database.fetch_all(
            """
            SELECT l.sample_id,l.path FROM file_locations l
            JOIN samples s ON s.id=l.sample_id
            WHERE l.sample_id IN (SELECT value FROM json_each(?))
            ORDER BY l.sample_id, CASE WHEN l.content_hash=s.content_hash THEN 0 ELSE 1 END,
                     CASE l.status WHEN 'online' THEN 0 ELSE 1 END, l.path
            """,
            (json.dumps(list(paths)),),
        ):
            paths[location["sample_id"]].append(location["path"])
        return paths

    def serialize_samples(self, rows) -> list[dict]:
        paths = self._paths_for_samples(rows)
        return [self.serialize_sample(row, paths[row["id"]]) for row in rows]

    def serialize_sample(self, row, all_paths: list[str] | None = None) -> dict:
        if all_paths is None:
            all_paths = self._paths_for_samples([row])[row["id"]]
        return {
            "id": row["id"],
            "name": row["name"],
            "path": all_paths[0] if all_paths else "",
            "all_paths": all_paths,
            "duration": row["duration"],
            "bpm": row["bpm"],
            "bpm_confidence": row["bpm_confidence"],
            "musical_key": row["musical_key"],
            "key_confidence": row["key_confidence"],
            "sound_type": row["sound_type"],
            "instruments": row_json(row, "instruments_json"),
            "genres": row_json(row, "genres_json"),
            "tags": row_json(row, "tags_json"),
            "favorite": bool(row["favorite"]),
            "notes": row["notes"] or "",
            "analysis_status": row["analysis_status"],
            "waveform": row_json(row, "waveform_json"),
            "sample_rate": row["sample_rate"],
            "channels": row["channels"],
            "bit_depth": row["bit_depth"],
            "loudness": row["loudness"],
            "peak": row["peak"],
            "spectral_centroid": row["spectral_centroid"],
            "onset_density": row["onset_density"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }


class WatchManager:
    def __init__(self, catalog: Catalog, database: Database, reconcile_minutes: int):
        self.catalog = catalog
        self.database = database
        self.reconcile_seconds = max(60, reconcile_minutes * 60)
        self._watched: set[str] = set()
        self._lock = threading.Lock()
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for row in self.database.fetch_all("SELECT id FROM library_roots"):
            self.ensure_root(row["id"])
        threading.Thread(
            target=self._reconcile_loop,
            name="sample-library-reconciler",
            daemon=True,
        ).start()

    def ensure_root(self, root_id: str) -> None:
        with self._lock:
            if root_id in self._watched:
                return
            self._watched.add(root_id)
        threading.Thread(
            target=self._watch_root,
            args=(root_id,),
            name=f"sample-library-watch-{root_id[:8]}",
            daemon=True,
        ).start()

    @staticmethod
    def _merge_changes(
        root: Path, changes: set[tuple[int, str]], pending: set[Path],
        recent_parents: dict[Path, float],
    ) -> bool:
        import stat
        from watchfiles import Change

        modified_dirs: set[Path] = set()
        now = time.monotonic()
        for parent, timestamp in list(recent_parents.items()):
            if now - timestamp > 5:
                del recent_parents[parent]
        for event, name in changes:
            path = Path(name)
            if (event not in (Change.added, Change.modified)
                    or ".." in path.parts or not path.is_relative_to(root)):
                return False
            try:
                info = path.lstat()
            except OSError:
                return False
            if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                return False
            if stat.S_ISDIR(info.st_mode) and event == Change.modified:
                modified_dirs.add(path)
            elif stat.S_ISREG(info.st_mode):
                recent_parents[path.parent] = now
                if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    pending.add(path)
            else:
                return False
            if max(len(pending), len(modified_dirs), len(recent_parents)) > _MAX_CHANGED_PATHS:
                return False
        return all(
            any(parent.is_relative_to(directory) for parent in recent_parents)
            for directory in modified_dirs
        )

    def _watch_root(self, root_id: str) -> None:
        try:
            from watchfiles import watch

            row = self.database.fetch_one(
                "SELECT path FROM library_roots WHERE id=?", (root_id,)
            )
            if not row or not Path(row["path"]).is_dir():
                return
            root = Path(row["path"])
            pending: set[Path] = set()
            recent_parents: dict[Path, float] = {}
            full_scan = False
            next_root_check = time.monotonic() + 60
            for changes in watch(
                root,
                recursive=True,
                watch_filter=None,
                debounce=1800,
                step=250,
                rust_timeout=1000,
                yield_on_timeout=True,
                raise_interrupt=False,
            ):
                if time.monotonic() >= next_root_check:
                    if not self.database.fetch_one(
                        "SELECT id FROM library_roots WHERE id=?", (root_id,)
                    ):
                        return
                    next_root_check = time.monotonic() + 60
                if changes and not full_scan and not self._merge_changes(
                    root, changes, pending, recent_parents
                ):
                    pending.clear()
                    recent_parents.clear()
                    full_scan = True
                if not full_scan and not pending:
                    continue
                active = self.database.fetch_one(
                    """
                    SELECT 1 FROM jobs
                    WHERE root_id=?
                      AND status IN ('queued','running','pausing','paused')
                    LIMIT 1
                    """,
                    (root_id,),
                )
                if active:
                    continue
                if full_scan:
                    self.catalog.enqueue_scan(root_id)
                else:
                    self.catalog.enqueue_scan(root_id, changed_paths=tuple(sorted(pending)))
                pending.clear()
                full_scan = False
        except (ImportError, KeyError, OSError, RuntimeError):
            return
        finally:
            with self._lock:
                self._watched.discard(root_id)

    def _reconcile_loop(self) -> None:
        while True:
            time.sleep(self.reconcile_seconds)
            self._reconcile_once()

    def _reconcile_once(self) -> None:
        active_scan = self.database.fetch_one(
            """
            SELECT 1 FROM jobs
            WHERE kind='scan' AND status IN ('queued','running','pausing')
            LIMIT 1
            """
        )
        if active_scan:
            return
        for row in self.database.fetch_all("SELECT id FROM library_roots"):
            if self._started:
                self.ensure_root(row["id"])
            active_root = self.database.fetch_one(
                """
                SELECT 1 FROM jobs
                WHERE root_id=?
                  AND status IN ('queued','running','pausing','paused')
                LIMIT 1
                """,
                (row["id"],),
            )
            if not active_root:
                try:
                    self.catalog.enqueue_scan(row["id"])
                except KeyError:
                    pass
