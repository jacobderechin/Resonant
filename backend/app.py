from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import mimetypes
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from .analysis_pool import recommended_workers
from .audio import browser_audio_path, content_hash
from .catalog import CLAP_MAX_BATCH_WINDOWS, Catalog, JobRunner, WatchManager, file_identity
from .config import get_settings, is_loopback_authority
from .database import FAVORITES_COLLECTION_ID, Database, utcnow
from .llm import MODEL_CANDIDATES, OllamaBackend
from .schemas import (
    ChatRequest,
    ChatResponse,
    CollectionCreate,
    CollectionFromSearchCreate,
    CollectionPatch,
    IngestionSettingsPatch,
    RootCreate,
    SearchPlan,
    SearchRequest,
    SearchResponse,
    SamplePatch,
    StemJobCreate,
)
from .search import SearchResultsChanged, SearchService, canonical_key
from .temporary_audio import clear_abandoned_audio, session_dir
from .upload_limit import MultipartBodyLimit
from .stems import StemService
from .stem_worker import dependencies_installed as stem_dependencies_installed
from .system import (
    choose_windows_folder,
    copy_windows_sample,
    dependency_status,
)
from .vector_store import (
    MODEL_VERSION,
    Embedder,
    VectorStore,
    clap_batch_size_for_profile,
    clap_vram_signature,
    estimated_clap_vram_mib,
)


settings = get_settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
settings.cache_dir.mkdir(parents=True, exist_ok=True)
database = Database(settings.database_path)
embedder = Embedder(settings.clap_model, "cpu")
clap_vram_device = None


def load_clap_vram_profile() -> dict | None:
    if clap_vram_device is None:
        return None
    profile = database.setting("clap_vram_profile")
    if isinstance(profile, dict) and all(
        profile.get(key) == value for key, value in clap_vram_device.items()
    ) and isinstance(profile.get("base_mib"), (int, float)) and isinstance(
        profile.get("per_clip_mib"), (int, float)
    ) and profile["base_mib"] >= 0 and profile["per_clip_mib"] > 0:
        return profile
    if not embedder.cached:
        return None
    profile = embedder.benchmark_vram()
    if profile is not None:
        database.set_setting("clap_vram_profile", profile)
    return profile


_AUTO_CLAP_WINDOWS = 48
recommended_cpu_workers = recommended_workers("cpu")
clap_vram_profile = None
clap_max_batch_size = 24
unprofiled_clap_batch_size = settings.clap_batch_size
vectors = VectorStore(settings.vector_dir, database, defer_lance=True)
jobs = JobRunner(database)
catalog = Catalog(
    database, vectors, embedder, jobs,
    cpu_workers=database.setting("ingest_cpu_workers", settings.ingest_cpu_workers),
    clap_batch_size=min(clap_max_batch_size, database.setting("clap_batch_size", settings.clap_batch_size)),
)
watchers = WatchManager(catalog, database, settings.reconcile_minutes)
search_service = SearchService(database, catalog, vectors, embedder)
ollama = OllamaBackend(settings.ollama_url, settings.ollama_model)
stems = StemService(
    settings.cache_dir,
    jobs,
    search_service,
    ollama,
    device=embedder.device,
)

SemanticView = Literal["timbre", "envelope", "space", "source", "role"]
SEMANTIC_MAP_SAMPLE_LIMIT = 500
SEMANTIC_VIEWS = {
    "timbre": {
        "label": "Timbre",
        "x": {"negative": "Dark", "positive": "Bright"},
        "y": {"negative": "Smooth", "positive": "Aggressive"},
    },
    "envelope": {
        "label": "Envelope",
        "x": {"negative": "Percussive", "positive": "Sustained"},
        "y": {"negative": "Sparse", "positive": "Busy"},
    },
    "space": {
        "label": "Space",
        "x": {"negative": "Dry", "positive": "Reverberant"},
        "y": {"negative": "Intimate", "positive": "Spacious"},
    },
    "source": {
        "label": "Source",
        "x": {"negative": "Acoustic", "positive": "Synthetic"},
        "y": {"negative": "Clean", "positive": "Distorted"},
    },
    "role": {
        "label": "Musical role",
        "x": {"negative": "Low register", "positive": "High register"},
        "y": {"negative": "Background", "positive": "Foreground"},
    },
}

COLLECTION_SAMPLE_LIMIT = 1000
AUDIO_EXTENSIONS = {".wav", ".wave", ".aif", ".aiff", ".flac", ".mp3", ".m4a", ".aac", ".ogg"}
MAX_AUDIO_UPLOAD_BYTES = 1024 * 1024 * 1024


def http_origin(host: str, port: int) -> str:
    bracketed = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return f"http://{bracketed}:{port}"


ALLOWED_BROWSER_ORIGINS = {
    "http://127.0.0.1:3000",
    "http://localhost:3000",
    "http://[::1]:3000",
    *{http_origin(host, settings.port) for host in ("127.0.0.1", "localhost", "::1")},
    http_origin(settings.host, settings.port),
}

app = FastAPI(
    title="Resonant Sample Library API",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
app.add_middleware(MultipartBodyLimit, max_bytes=MAX_AUDIO_UPLOAD_BYTES + 1024 * 1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=sorted(ALLOWED_BROWSER_ORIGINS),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["*"],
)


@app.middleware("http")
async def reject_untrusted_browser_origins(request: Request, call_next):
    hosts = request.headers.getlist("host")
    if len(hosts) != 1 or not is_loopback_authority(hosts[0]):
        return JSONResponse(status_code=400, content={"detail": "Host must be a loopback address or localhost"})
    origin = request.headers.get("origin")
    if origin and origin not in ALLOWED_BROWSER_ORIGINS:
        return JSONResponse(status_code=403, content={"detail": "Browser origin is not allowed"})
    return await call_next(request)


_log = logging.getLogger("uvicorn.error")
_model_state: tuple[str, str | None] = ("loading", None)
_startup_thread: threading.Thread | None = None
_stopping = threading.Event()


def _log_startup(stage: str) -> None:
    epoch = os.environ.get("RESONANT_STARTUP_EPOCH_MS", "")
    if epoch.isascii() and epoch.isdecimal() and len(epoch) <= 15:
        _log.info("Startup %s at %d ms", stage, time.time_ns() // 1_000_000 - int(epoch))


def _configure_ingestion() -> None:
    global recommended_cpu_workers, clap_vram_device, clap_vram_profile
    global clap_max_batch_size, unprofiled_clap_batch_size
    clap_vram_device = clap_vram_signature(embedder.model_id, embedder.device)
    profile = load_clap_vram_profile()
    recommended = recommended_workers(embedder.device)
    workers = settings.ingest_cpu_workers if "INGEST_CPU_WORKERS" in os.environ else recommended
    workers = database.setting("ingest_cpu_workers", workers)
    fallback = 1 if clap_vram_device else settings.clap_batch_size
    batch = database.setting("clap_batch_size")
    if batch is None:
        batch = settings.clap_batch_size if "CLAP_BATCH_SIZE" in os.environ else min(
            _AUTO_CLAP_WINDOWS, clap_batch_size_for_profile(profile, 0.5, fallback),
        )
    limit = 24 if embedder.device == "cpu" else min(
        CLAP_MAX_BATCH_WINDOWS, clap_batch_size_for_profile(profile, 0.75, max(fallback, batch)),
    )
    with _ingestion_lock:
        recommended_cpu_workers = recommended
        clap_vram_profile = profile
        unprofiled_clap_batch_size = fallback
        clap_max_batch_size = limit
        catalog.cpu_workers = max(1, min(catalog.total_threads, workers))
        catalog.clap_batch_size = max(1, min(limit, batch))
        stems.device = embedder.device


def _prepare_models() -> None:
    global _model_state
    try:
        embedder.select_device(settings.ml_device)
        _log_startup("device_selected")
        if _stopping.is_set():
            return
        if not embedder._load():
            detail = embedder.error or "The pinned model is missing or incomplete."
            raise RuntimeError(
                f"Resonant requires CLAP. {detail} Run .\\scripts\\setup-desktop.ps1 and restart."
            )
        _log_startup("clap_loaded")
        if _stopping.is_set():
            return
        _configure_ingestion()
        _log_startup("ingestion_configured")
        for start in (vectors.start_recovery, watchers.start, catalog.resume_interrupted_scans,
                      catalog.enqueue_embedding_upgrades, vectors.start_maintenance):
            if _stopping.is_set():
                return
            start()
        if not _stopping.is_set():
            _model_state = ("ready", None)
            _log_startup("model_ready")
    except Exception as exc:
        _model_state = ("error", str(exc) or "Model initialization failed. See the API log.")
        _log.exception("Model startup failed")


@app.on_event("startup")
def start_background_services() -> None:
    global _startup_thread, _model_state
    if _startup_thread is not None:
        return
    _model_state = ("loading", None)
    clear_abandoned_audio(settings.cache_dir)
    database.start_observing()
    _startup_thread = threading.Thread(target=_prepare_models, name="clap-startup", daemon=True)
    _startup_thread.start()
    _log_startup("library_ready")


@app.on_event("shutdown")
def close_catalog_observer() -> None:
    _stopping.set()
    if _startup_thread is not None:
        _startup_thread.join()
    vectors.stop_maintenance()
    catalog.analysis_pool.close()
    database.stop_observing()
    vectors.wait_for_recovery()


async def _require_clap() -> None:
    status, error = _model_state
    if status != "ready":
        raise HTTPException(
            503, error or "CLAP is still loading. Try again in a moment.",
            headers={"Retry-After": "1"} if status == "loading" else None,
        )


_requires_clap = [Depends(_require_clap)]


def get_job(job_id: str) -> dict:
    row = database.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
    if not row:
        raise HTTPException(404, "Job not found")
    return _serialize_job(row)


def _serialize_job(row: sqlite3.Row) -> dict:
    payload = dict(row)
    payload["payload"] = json.loads(payload.pop("payload_json") or "{}")
    payload["cancel_requested"] = bool(payload["cancel_requested"])
    return payload


def sample_path(sample_id: str) -> Path:
    locations = database.fetch_all(
        """
        SELECT locations.*, roots.path AS root_path FROM file_locations AS locations
        JOIN samples ON samples.id=locations.sample_id
        JOIN library_roots AS roots ON roots.id=locations.root_id
        WHERE locations.sample_id=? AND locations.status='online'
          AND locations.content_hash=samples.content_hash
        ORDER BY locations.path
        """,
        (sample_id,),
    )
    for location in locations:
        path = Path(location["path"])
        try:
            if not path.is_file():
                status = "missing"
            elif Path(location["root_path"]) not in path.parents or path.resolve(strict=True) != path:
                status = "changed"
            else:
                with path.open("rb"):
                    current = path.stat()
                    if (
                        current.st_size == location["file_size"]
                        and current.st_mtime_ns == location["modified_ns"]
                        and (not location["file_identity"] or file_identity(current) == location["file_identity"])
                    ):
                        return path
                status = "changed"
        except (FileNotFoundError, NotADirectoryError):
            status = "missing"
        except (OSError, RuntimeError):
            status = "offline"
        database.execute(
            """UPDATE file_locations SET status=?, content_hash=NULL
               WHERE id=? AND sample_id=? AND status='online' AND last_seen_at=?""",
            (status, location["id"], sample_id, location["last_seen_at"]),
        )
    raise HTTPException(404, "No verified copy is available. Reconnect the library folder and rescan it.")


def validate_cached_or_registered(path: Path) -> Path:
    path = path.expanduser().resolve()
    roots = [
        Path(row["path"]).resolve()
        for row in database.fetch_all("SELECT path FROM library_roots")
    ]
    allowed = [settings.cache_dir.resolve(), *roots]
    if not path.exists() or not any(path == root or root in path.parents for root in allowed):
        raise HTTPException(400, "Path must be inside a registered root or app cache")
    return path


@app.get("/api/health")
def health(quick: bool = False) -> dict:
    change_token = database.change_token()
    sample_count, root_count = database.fetch_one(
        "SELECT (SELECT COUNT(*) FROM samples), (SELECT COUNT(*) FROM library_roots)"
    )
    status, error = _model_state
    components = dependency_status(
        vectors, embedder, ollama, model_status=status, model_error=error, quick=quick,
    )
    components["demucs"]["cached"] = stems.cached
    analysis = catalog.analysis_pool.active
    components["ingestion"] = {
        "available": status == "ready",
        "cpu_workers": catalog.cpu_workers,
        "max_cpu_workers": catalog.total_threads,
        "active_workers": analysis[1] if analysis else None,
        "analysis_mode": analysis[0] if analysis else None,
        "recommended_cpu_workers": min(
            recommended_cpu_workers, 2 if embedder.device == "cpu" else catalog.total_threads,
        ),
        "recommended_clap_batch_size": (
            min(24, clap_max_batch_size) if status != "ready" or embedder.device == "cpu" else min(
                _AUTO_CLAP_WINDOWS, clap_max_batch_size,
                clap_batch_size_for_profile(clap_vram_profile, 0.5, unprofiled_clap_batch_size),
            )
        ),
        "clap_batch_size": catalog.clap_batch_size,
        "max_clap_batch_size": clap_max_batch_size,
        "clap_vram_estimated_mib": estimated_clap_vram_mib(
            clap_vram_profile, catalog.clap_batch_size
        ),
        "vram_total_mib": (
            clap_vram_device["total_mib"] if clap_vram_device else None
        ),
        "clap_benchmark": (
            "ready"
            if clap_vram_profile
            else "pending"
            if clap_vram_device and not embedder.available
            else "unavailable"
        ),
        "pipeline": "parallel-cpu-batched-" + embedder.device,
        "effective_batch_size": min(
            catalog.clap_batch_size,
            24 if embedder.device == "cpu" else embedder.batch_limit or catalog.clap_batch_size,
        ),
    }
    return {
        "status": "ok",
        "app": settings.app_name,
        "samples": sample_count,
        "roots": root_count,
        "catalog_revision": change_token,
        "components": components,
    }


def _instance_headers() -> dict[str, str]:
    token = os.environ.get("RESONANT_LAUNCH_TOKEN")
    headers = {"Cache-Control": "no-store"}
    if token:
        headers["X-Resonant-Instance"] = token
    return headers


@app.get("/api/instance")
def instance_identity():
    return JSONResponse({"service": "resonant-api", "protocol": 1}, headers=_instance_headers())


_ingestion_lock = threading.Lock()


@app.patch("/api/settings/ingestion", dependencies=_requires_clap)
def patch_ingestion_settings(payload: IngestionSettingsPatch) -> dict:
    with _ingestion_lock:
        if payload.cpu_workers is not None and payload.cpu_workers > catalog.total_threads:
            raise HTTPException(
                400,
                f"cpu_workers cannot exceed this system's {catalog.total_threads} threads",
            )
        if payload.clap_batch_size is not None and payload.clap_batch_size > clap_max_batch_size:
            raise HTTPException(
                400,
                f"clap_batch_size cannot exceed this system's measured limit of {clap_max_batch_size}",
            )
        with database.connection():
            if payload.cpu_workers is not None:
                database.set_setting("ingest_cpu_workers", payload.cpu_workers)
            if payload.clap_batch_size is not None:
                database.set_setting("clap_batch_size", payload.clap_batch_size)
        if payload.cpu_workers is not None:
            catalog.cpu_workers = payload.cpu_workers
        if payload.clap_batch_size is not None:
            catalog.clap_batch_size = payload.clap_batch_size
        return {
            "cpu_workers": catalog.cpu_workers,
            "max_cpu_workers": catalog.total_threads,
            "clap_batch_size": catalog.clap_batch_size,
            "max_clap_batch_size": clap_max_batch_size,
        }


@app.get("/api/roots")
def list_roots() -> list[dict]:
    return catalog.list_roots()


@app.post("/api/roots", status_code=201, dependencies=_requires_clap)
def add_root(payload: RootCreate) -> dict:
    try:
        root = catalog.add_root(payload.path)
        watchers.ensure_root(root["id"])
        return root
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/dialogs/folder")
async def folder_dialog() -> dict:
    if os.name != "nt":
        raise HTTPException(501, "Native folder selection is only available on Windows")
    try:
        selected = await asyncio.to_thread(choose_windows_folder)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise HTTPException(500, f"Could not open folder picker: {exc}") from exc
    return {"path": selected or None}


@app.delete("/api/roots/{root_id}", status_code=204, dependencies=_requires_clap)
def delete_root(root_id: str):
    catalog.delete_root(root_id)


@app.post("/api/roots/{root_id}/scan", status_code=202, dependencies=_requires_clap)
def scan_root(root_id: str) -> dict:
    try:
        job_id = catalog.enqueue_scan(root_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return get_job(job_id)


@app.get("/api/jobs")
def list_jobs(limit: int = 50, include_active: bool = False) -> list[dict]:
    limit = max(1, min(200, limit))
    sql = "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?"
    if include_active:
        sql = """
            WITH recent AS (SELECT id FROM jobs ORDER BY created_at DESC LIMIT ?)
            SELECT * FROM jobs WHERE id IN (SELECT id FROM recent)
                OR status IN ('queued','running','pausing','paused')
            ORDER BY created_at DESC
        """
    rows = database.fetch_all(sql, (limit,))
    return [_serialize_job(row) for row in rows]


@app.get("/api/jobs/{job_id}")
def job_detail(job_id: str) -> dict:
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/cancel", status_code=202)
def cancel_job(job_id: str) -> dict:
    if not jobs.cancel(job_id):
        get_job(job_id)
        raise HTTPException(409, "Only queued jobs and active or paused scans can be cancelled")
    return get_job(job_id)


@app.post("/api/jobs/{job_id}/pause", status_code=202)
def pause_job(job_id: str) -> dict:
    with database.connection():
        row = database.fetch_one(
            "SELECT kind,status,root_id FROM jobs WHERE id=?", (job_id,)
        )
        if not row:
            raise HTTPException(404, "Job not found")
        if row["kind"] != "scan":
            raise HTTPException(409, "Only library scans can be paused")
        if row["status"] in {"paused", "pausing"}:
            return get_job(job_id)
        if not database.execute(
            """UPDATE jobs SET
               status=CASE status WHEN 'queued' THEN 'paused' ELSE 'pausing' END,
               message=CASE status WHEN 'queued' THEN 'Paused before starting'
                   ELSE 'Pausing after the current batch' END, updated_at=?
               WHERE id=? AND status IN ('queued','running') AND cancel_requested=0""",
            (utcnow(), job_id),
        ):
            raise HTTPException(409, "Job cannot be paused in its current state")
        result = get_job(job_id)
        if result["status"] == "paused" and row["root_id"]:
            database.execute(
                "UPDATE library_roots SET status='paused' WHERE id=?",
                (row["root_id"],),
            )
    jobs.publish(job_id)
    return result


@app.post("/api/jobs/{job_id}/resume", status_code=202, dependencies=_requires_clap)
def resume_job(job_id: str) -> dict:
    try:
        catalog.resume_scan(job_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return get_job(job_id)


@app.get("/api/events")
async def events(request: Request):
    channel = jobs.subscribe()

    async def generate():
        try:
            yield "event: ready\ndata: {}\n\n"
            while not await request.is_disconnected():
                try:
                    event = await asyncio.to_thread(channel.get, True, 15)
                    yield f"event: job\ndata: {json.dumps(event)}\n\n"
                except Exception:
                    yield ": keepalive\n\n"
        finally:
            jobs.unsubscribe(channel)

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/api/samples")
@database.read_snapshot()
def list_samples(
    limit: int = 100,
    offset: int = 0,
    key: str | None = Query(default=None, max_length=8),
    bpm_min: float | None = Query(default=None, ge=20, le=400),
    bpm_max: float | None = Query(default=None, ge=20, le=400),
    bpm_bin: int | None = Query(default=None, ge=20, le=400, multiple_of=5),
    seed: int | None = Query(default=None, ge=0, le=2147483647),
) -> dict:
    limit = max(1, min(250, limit))
    offset = max(0, offset)
    if bpm_min is not None and bpm_max is not None and bpm_min > bpm_max:
        raise HTTPException(400, "bpm_min cannot exceed bpm_max")
    filters = []
    params: list[object] = []
    if key := key.strip() if key else None:
        pitch = canonical_key(key)
        if pitch:
            spellings = [
                row["musical_key"] for row in database.fetch_all(
                    "SELECT DISTINCT musical_key FROM samples WHERE musical_key IS NOT NULL"
                )
                if canonical_key(row["musical_key"]) == pitch
            ]
            filters.append("musical_key IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(spellings))
        else:
            filters.append("musical_key=?")
            params.append(key)
    if bpm_bin is not None:
        ranges = []
        for scale in (0.5, 1, 2):
            ranges.append("(bpm>=? AND bpm<?)")
            params.extend(((bpm_bin - 2.5) * scale, (bpm_bin + 2.5) * scale))
        filters.append("bpm BETWEEN 20 AND 400 AND (" + " OR ".join(ranges) + ")")
    if bpm_min is not None:
        filters.append("bpm>=?")
        params.append(bpm_min)
    if bpm_max is not None:
        filters.append("bpm<=?")
        params.append(bpm_max)
    where = f" WHERE {' AND '.join(filters)}" if filters else ""
    order = "updated_at DESC, id"
    order_params: list[object] = []
    if seed is not None:
        order = "(((((rowid | ?) - (rowid & ?)) * 1103515245) + 12345) & 2147483647), id"
        order_params = [seed, seed]
    rows = database.fetch_all(
        f"SELECT * FROM samples{where} ORDER BY {order} LIMIT ? OFFSET ?",
        (*params, *order_params, limit, offset),
    )
    total = database.fetch_one(
        f"SELECT COUNT(*) AS count FROM samples{where}", tuple(params)
    )["count"]
    return {
        "items": catalog.serialize_samples(rows),
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@app.get("/api/samples/{sample_id}")
def get_sample(sample_id: str) -> dict:
    sample = catalog.get_sample(sample_id)
    if not sample:
        raise HTTPException(404, "Sample not found")
    return sample


@app.patch("/api/samples/{sample_id}")
def patch_sample(sample_id: str, payload: SamplePatch) -> dict:
    try:
        return catalog.patch_sample(sample_id, payload)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/samples/{sample_id}/audio")
def sample_audio(sample_id: str):
    try:
        path = browser_audio_path(
            sample_path(sample_id), settings.cache_dir, sample_id
        )
        current = path.stat()
    except OSError as exc:
        raise HTTPException(404, "The audio file is unavailable. Reconnect the library folder and rescan it.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return FileResponse(
        path,
        stat_result=current,
        media_type=mimetypes.guess_type(path.name)[0] or "audio/wav",
        filename=path.name,
        content_disposition_type="inline",
    )


@app.get("/api/samples/{sample_id}/drag-path")
def sample_drag_path(sample_id: str):
    return JSONResponse({"path": str(sample_path(sample_id))}, headers=_instance_headers())


@app.post("/api/samples/{sample_id}/reveal")
def reveal_sample(sample_id: str) -> dict:
    path = sample_path(sample_id)
    if os.name != "nt":
        raise HTTPException(501, "Explorer integration is only available on Windows")
    subprocess.Popen(["explorer.exe", f"/select,{path}"])
    return {"ok": True}


@app.post("/api/samples/{sample_id}/copy")
def copy_sample(sample_id: str) -> dict:
    path = sample_path(sample_id)
    if os.name != "nt":
        raise HTTPException(501, "File clipboard integration is only available on Windows")
    try:
        copy_windows_sample(path)
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        raise HTTPException(500, f"Could not copy file: {exc}") from exc
    return {"ok": True, "path": str(path)}


def run_search(plan: SearchPlan) -> SearchResponse:
    try:
        return search_service.search(plan)
    except SearchResultsChanged as exc:
        raise HTTPException(409, str(exc)) from exc
    except (OSError, subprocess.SubprocessError) as exc:
        raise HTTPException(400, "The reference audio could not be read") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/search", response_model=SearchResponse, dependencies=_requires_clap)
def search(payload: SearchRequest) -> SearchResponse:
    return run_search(SearchPlan(**payload.model_dump(exclude={"explain"})))


@app.post("/api/chat", response_model=ChatResponse, dependencies=_requires_clap)
def chat(payload: ChatRequest) -> ChatResponse:
    try:
        plan, llm_used = ollama.plan(payload.message, payload.current_filters)
    except ValueError as exc:
        raise HTTPException(422, "The search request is invalid or too long") from exc
    response = run_search(plan)
    result_dicts = [item.model_dump() for item in response.results]
    answer = ollama.explain(payload.message, result_dicts) if llm_used else None
    if not answer:
        if result_dicts:
            names = ", ".join(item["name"] for item in result_dicts[:4])
            answer = f"I found {len(result_dicts)} matching samples. The strongest matches are {names}."
        else:
            answer = "I couldn't find a matching sample with the current filters."
    proposal = None
    if re.search(r"\b(save|collection|crate|playlist)\b", payload.message, re.I) and result_dicts:
        proposal = {
            "name": "Search results",
            "sample_ids": [item["id"] for item in result_dicts[:20]],
            "requires_confirmation": True,
        }
    return ChatResponse(
        answer=answer,
        plan=response.plan,
        results=response.results,
        total_candidates=response.total_candidates,
        llm_used=llm_used,
        collection_proposal=proposal,
    )


@app.get("/api/collections")
@database.read_snapshot()
def list_collections() -> list[dict]:
    rows = database.fetch_all(
        """
        SELECT * FROM collections
        ORDER BY CASE WHEN id=? THEN 0 ELSE 1 END, updated_at DESC
        """,
        (FAVORITES_COLLECTION_ID,),
    )
    ids_by_collection = {row["id"]: [] for row in rows}
    for membership in database.fetch_all(
        "SELECT collection_id,sample_id FROM collection_samples ORDER BY collection_id,position"
    ):
        ids_by_collection[membership["collection_id"]].append(membership["sample_id"])
    result = []
    for row in rows:
        sample_ids = ids_by_collection[row["id"]]
        result.append({**dict(row), "sample_ids": sample_ids, "sample_count": len(sample_ids)})
    return result


@database.read_snapshot()
def collection_detail(collection_id: str, limit: int = 24, offset: int = 0) -> dict:
    row = database.fetch_one("SELECT * FROM collections WHERE id=?", (collection_id,))
    if not row:
        raise HTTPException(404, "Collection not found")
    sample_rows = database.fetch_all(
        """
        SELECT samples.* FROM collection_samples
        JOIN samples ON samples.id = collection_samples.sample_id
        WHERE collection_samples.collection_id=?
        ORDER BY collection_samples.position
        LIMIT ? OFFSET ?
        """,
        (collection_id, max(1, min(200, limit)), max(0, offset)),
    )
    sample_ids = [
        item["sample_id"]
        for item in database.fetch_all(
            "SELECT sample_id FROM collection_samples WHERE collection_id=? ORDER BY position",
            (collection_id,),
        )
    ]
    return {
        **dict(row),
        "sample_ids": sample_ids,
        "sample_count": len(sample_ids),
        "items": catalog.serialize_samples(sample_rows),
    }


def insert_collection(name: str, description: str, sample_ids: list[str]) -> dict:
    name = name.strip()
    if not name:
        raise HTTPException(422, "Collection name cannot be blank")
    collection_id = str(uuid.uuid4())
    now = utcnow()
    sample_ids = list(dict.fromkeys(sample_ids))
    try:
        with database.connection() as conn:
            conn.execute(
                "INSERT INTO collections(id,name,description,created_at,updated_at) VALUES(?,?,?,?,?)",
                (collection_id, name, description.strip(), now, now),
            )
            conn.executemany(
                "INSERT INTO collection_samples(collection_id,sample_id,position) VALUES(?,?,?)",
                [
                    (collection_id, sample_id, position)
                    for position, sample_id in enumerate(sample_ids)
                ],
            )
    except sqlite3.IntegrityError as exc:
        raise HTTPException(400, "One or more samples no longer exist") from exc
    return {
        "id": collection_id,
        "name": name,
        "description": description.strip(),
        "sample_ids": sample_ids,
        "sample_count": len(sample_ids),
        "created_at": now,
        "updated_at": now,
    }


@app.post("/api/collections", status_code=201)
def create_collection(payload: CollectionCreate) -> dict:
    if not payload.confirmed:
        raise HTTPException(409, "Collection creation requires explicit confirmation")
    return insert_collection(payload.name, payload.description, payload.sample_ids)


@app.post("/api/collections/from-search", status_code=201, dependencies=_requires_clap)
def create_collection_from_search(payload: CollectionFromSearchCreate) -> dict:
    if not payload.confirmed:
        raise HTTPException(409, "Collection creation requires explicit confirmation")
    plan = payload.plan.model_copy(
        update={"limit": COLLECTION_SAMPLE_LIMIT, "offset": 0}, deep=True
    )
    response = run_search(plan)
    if not response.results:
        raise HTTPException(409, "Search no longer has any results")
    collection = insert_collection(
        payload.name,
        payload.description,
        [sample.id for sample in response.results],
    )
    return {
        **collection,
        "source_total": response.total_candidates,
        "truncated": response.total_candidates > len(response.results),
    }


@app.get("/api/collections/{collection_id}")
def get_collection(collection_id: str, limit: int = 24, offset: int = 0) -> dict:
    return collection_detail(collection_id, limit, offset)


@app.patch("/api/collections/{collection_id}")
def patch_collection(collection_id: str, payload: CollectionPatch) -> dict:
    if collection_id == FAVORITES_COLLECTION_ID:
        raise HTTPException(409, "The Favorites collection cannot be changed")
    current = collection_detail(collection_id, 1, 0)
    if payload.name is None and payload.description is None:
        raise HTTPException(400, "No collection changes were provided")
    name = payload.name.strip() if payload.name is not None else current["name"]
    if not name:
        raise HTTPException(422, "Collection name cannot be blank")
    description = (
        payload.description.strip()
        if payload.description is not None
        else current["description"]
    )
    database.execute(
        "UPDATE collections SET name=?,description=?,updated_at=? WHERE id=?",
        (name, description, utcnow(), collection_id),
    )
    return collection_detail(collection_id, 1, 0)


@app.delete("/api/collections/{collection_id}", status_code=204)
def delete_collection(collection_id: str):
    if collection_id == FAVORITES_COLLECTION_ID:
        raise HTTPException(409, "The Favorites collection cannot be deleted")
    if not database.execute("DELETE FROM collections WHERE id=?", (collection_id,)):
        raise HTTPException(404, "Collection not found")


async def save_audio_upload(
    file: UploadFile,
    directory: Path,
    filename: str | None = None,
) -> tuple[Path, int]:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in AUDIO_EXTENSIONS:
        raise HTTPException(400, "Unsupported audio format")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (filename or f"{uuid.uuid4().hex}{suffix}")
    size = 0
    try:
        with target.open("wb") as handle:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_AUDIO_UPLOAD_BYTES:
                    raise HTTPException(413, "Audio upload exceeds the 1 GB local limit")
                handle.write(chunk)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return target, size


def _reference_request(path: Path, request: SearchRequest | CollectionFromSearchCreate):
    plan = request.plan if isinstance(request, CollectionFromSearchCreate) else request
    if plan.audio_path is not None:
        raise HTTPException(422, "A reference upload cannot also specify a local audio path")
    try:
        digest = content_hash(path)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise HTTPException(400, "Unable to read the reference audio") from exc
    existing = database.fetch_one("SELECT id FROM samples WHERE content_hash=?", (digest,))
    plan.audio_path = str(path)
    plan.exclude_sample_id = existing["id"] if existing else None
    if isinstance(request, CollectionFromSearchCreate):
        return create_collection_from_search(request)
    response = search(request)
    response.plan.audio_path = None
    return response


async def _with_reference(file: UploadFile, payload: str, *, collection: bool):
    try:
        request = (CollectionFromSearchCreate if collection else SearchRequest).model_validate_json(payload)
    except ValidationError as exc:
        raise HTTPException(422, "Invalid reference search parameters") from exc
    if collection and (not request.confirmed or not request.plan.result_version):
        raise HTTPException(409, "Review the current reference results and confirm the collection")
    path, _ = await save_audio_upload(file, session_dir(settings.cache_dir))
    try:
        return await run_in_threadpool(_reference_request, path, request)
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/search/reference", response_model=SearchResponse, dependencies=_requires_clap)
async def reference_search(file: UploadFile = File(...), payload: str = Form(...)):
    return await _with_reference(file, payload, collection=False)


@app.post("/api/collections/from-reference", status_code=201, dependencies=_requires_clap)
async def save_reference_search(file: UploadFile = File(...), payload: str = Form(...)):
    return await _with_reference(file, payload, collection=True)


@app.post("/api/uploads/audio", status_code=201)
async def upload_audio(file: UploadFile = File(...)) -> dict:
    target, size = await save_audio_upload(file, session_dir(settings.cache_dir))
    return {"path": str(target), "name": file.filename, "size": size}


@app.post("/api/samples/import", status_code=201, dependencies=_requires_clap)
async def import_sample(file: UploadFile = File(...)) -> dict:
    import_root = settings.cache_dir / "imports"
    upload_dir = import_root / str(uuid.uuid4())
    filename = Path(file.filename or "sample").name
    target, size = await save_audio_upload(file, upload_dir, filename)
    try:
        sample_id, added, query_path = await asyncio.to_thread(
            catalog.import_file, target, import_root
        )
    except Exception as exc:
        target.unlink(missing_ok=True)
        upload_dir.rmdir()
        raise HTTPException(400, f"Could not import audio: {exc}") from exc
    if query_path != target:
        target.unlink(missing_ok=True)
        upload_dir.rmdir()
    return {
        "path": str(query_path),
        "name": file.filename,
        "size": size,
        "sample_id": sample_id,
        "added": added,
    }


def _require_stem_model() -> None:
    if not stem_dependencies_installed():
        raise HTTPException(409, "Demucs dependencies are missing. Repeat the Python installation in README.md.")
    if not stems.cached:
        raise HTTPException(
            409, "HTDemucs weights are missing or damaged. Rerun desktop setup. See README.md for repair steps."
        )


@app.post("/api/stems/upload", status_code=202, dependencies=_requires_clap)
async def upload_stem_job(
    file: UploadFile = File(...),
    start_seconds: float = Form(0, ge=0, le=7200),
    mode: Literal["similar", "contrastive"] = Form("similar"),
    query_text: str | None = Form(None, max_length=500),
) -> dict:
    _require_stem_model()
    path, _ = await save_audio_upload(file, session_dir(settings.cache_dir))
    try:
        job_id = stems.enqueue(path, query_text, mode, start_seconds, temporary=True)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return get_job(job_id)


@app.post("/api/stems", status_code=202, dependencies=_requires_clap)
def create_stem_job(payload: StemJobCreate) -> dict:
    path = validate_cached_or_registered(Path(payload.path))
    _require_stem_model()
    job_id = stems.enqueue(path, payload.query_text, payload.mode, payload.start_seconds)
    return get_job(job_id)


@app.get("/api/models")
def models() -> dict:
    status, error = _model_state
    components = dependency_status(vectors, embedder, ollama, model_status=status, model_error=error)
    components["demucs"]["cached"] = stems.cached
    return components


@app.post("/api/models/clap/download", status_code=202, dependencies=_requires_clap)
def download_clap() -> dict:
    if importlib.util.find_spec("transformers") is None:
        raise HTTPException(
            503,
            "CLAP dependencies are not installed. Install requirements.txt; see README.md.",
        )
    job_id = jobs.create(
        "model-download",
        message="Queued pinned CLAP weights",
        payload={"model": MODEL_VERSION},
    )

    def run(current_job: str) -> None:
        global clap_max_batch_size, clap_vram_profile
        jobs.update(
            current_job,
            progress=0.1,
            message="Downloading pinned CLAP weights from Hugging Face",
            payload={"model": MODEL_VERSION},
        )
        embedder.download()
        jobs.update(
            current_job,
            progress=0.8,
            message="Checking CLAP batch settings",
            payload={"model": MODEL_VERSION},
        )
        profile = load_clap_vram_profile()
        with _ingestion_lock:
            use_default = database.setting("clap_batch_size") is None and "CLAP_BATCH_SIZE" not in os.environ
            if profile is not None:
                clap_vram_profile = profile
                clap_max_batch_size = min(CLAP_MAX_BATCH_WINDOWS, clap_batch_size_for_profile(profile, 0.75))
                catalog.clap_batch_size = (
                    min(_AUTO_CLAP_WINDOWS, clap_batch_size_for_profile(profile, 0.5)) if use_default
                    else min(clap_max_batch_size, catalog.clap_batch_size)
                )
        upgrades = catalog.enqueue_embedding_upgrades()
        jobs.update(
            current_job,
            status="completed",
            progress=1,
            message="CLAP is ready. Updating missing embeddings." if upgrades else "CLAP is up to date.",
            payload={"model": MODEL_VERSION},
        )

    jobs.submit(job_id, run)
    return get_job(job_id)


@app.post("/api/models/{model_id:path}/pull", status_code=202)
def pull_model(model_id: str) -> dict:
    allowed = {item["id"] for item in MODEL_CANDIDATES}
    if model_id not in allowed:
        raise HTTPException(400, "Model is not in the approved local candidate list")
    if not ollama._reachable():
        raise HTTPException(503, "Ollama is not running")
    job_id = jobs.create(
        "model-download",
        message=f"Queued {model_id}",
        payload={"model": model_id},
    )

    def run(current_job: str) -> None:
        def progress(value: float | None, status: str) -> None:
            jobs.update(
                current_job,
                progress=value if value is not None else 0.05,
                message=status,
                payload={"model": model_id},
            )

        ollama.pull(model_id, progress)
        jobs.update(
            current_job,
            status="completed",
            progress=1,
            message=f"{model_id} is ready",
            payload={"model": model_id},
        )

    jobs.submit(job_id, run)
    return get_job(job_id)


@app.get("/api/facets")
@database.read_snapshot()
def facets() -> dict:
    keys = database.fetch_all(
        """
        SELECT musical_key AS value, COUNT(*) AS count
        FROM samples WHERE musical_key IS NOT NULL
        GROUP BY musical_key ORDER BY count DESC
        """
    )
    key_counts: dict[str, int] = {}
    for row in keys:
        key = canonical_key(row["value"])
        if key:
            key_counts[key] = key_counts.get(key, 0) + row["count"]
    bpms = database.fetch_all(
        """
        WITH tempos(scale) AS (VALUES (0.5), (1.0), (2.0))
        SELECT CAST(ROUND(bpm * scale / 5.0) * 5 AS INTEGER) AS value,
               SUM(scale=1.0) AS count, COUNT(*) AS match_count
        FROM samples CROSS JOIN tempos WHERE bpm BETWEEN 20 AND 400
        GROUP BY value HAVING SUM(scale=1.0)>0 ORDER BY value
        """
    )
    types = database.fetch_all(
        """
        SELECT sound_type AS value, COUNT(*) AS count
        FROM samples WHERE sound_type IS NOT NULL
        GROUP BY sound_type ORDER BY count DESC
        """
    )
    return {
        "keys": [
            {"value": key, "count": count}
            for key, count in sorted(key_counts.items(), key=lambda item: (-item[1], item[0]))
        ],
        "bpms": [dict(row) for row in bpms],
        "sound_types": [dict(row) for row in types],
    }


DEFAULT_TAXONOMY = {
    "sound_types": [
        "kick", "snare", "clap", "closed hat", "open hat", "cymbal",
        "percussion", "bass", "vocal", "piano", "guitar", "strings",
        "brass", "woodwind", "synth", "synth lead", "synth pad", "fx", "ambience",
    ],
    "genres": [
        "hip hop", "trap", "house", "techno", "drum and bass", "garage",
        "dubstep", "pop", "rock", "jazz", "soul", "funk", "cinematic", "ambient",
    ],
}


@app.get("/api/taxonomy")
def get_taxonomy() -> dict:
    return database.setting("taxonomy", DEFAULT_TAXONOMY)


@app.patch("/api/taxonomy")
def patch_taxonomy(payload: dict) -> dict:
    allowed = {"sound_types", "genres"}
    if set(payload) - allowed:
        raise HTTPException(400, "Only sound_types and genres may be edited")
    current = database.setting("taxonomy", DEFAULT_TAXONOMY)
    for key, values in payload.items():
        if not isinstance(values, list) or len(values) > 200:
            raise HTTPException(400, f"{key} must be a list of at most 200 labels")
        cleaned = sorted(
            {
                str(value).strip().lower()
                for value in values
                if str(value).strip() and len(str(value).strip()) <= 80
            }
        )
        current[key] = cleaned
    database.set_setting("taxonomy", current)
    return current


def semantic_directions(view: SemanticView) -> tuple[list[float], list[float]]:
    axes = SEMANTIC_VIEWS[view]
    return vectors.semantic_directions(view, axes, embedder)


@lru_cache(maxsize=25)
def _cached_embedding_map(view: SemanticView, sample_set: int, revision: int, model_version: str) -> dict:
    x_direction, y_direction = semantic_directions(view)
    points = vectors.map_points(
        x_direction,
        y_direction,
        SEMANTIC_MAP_SAMPLE_LIMIT,
    )
    return {
        "points": points,
        "projection": "clap-semantic-axes-v1",
        "view": view,
        "sample_set": sample_set,
        "label": SEMANTIC_VIEWS[view]["label"],
        "axes": {
            "x": SEMANTIC_VIEWS[view]["x"],
            "y": SEMANTIC_VIEWS[view]["y"],
        },
        "model_version": model_version,
        "available": True,
    }


def cached_embedding_map(view: SemanticView, sample_set: int) -> dict:
    if not embedder._load():
        return {
            "points": [],
            "projection": "clap-semantic-axes-v1",
            "view": view,
            "sample_set": sample_set,
            "label": SEMANTIC_VIEWS[view]["label"],
            "axes": {"x": SEMANTIC_VIEWS[view]["x"], "y": SEMANTIC_VIEWS[view]["y"]},
            "model_version": MODEL_VERSION,
            "available": False,
        }
    return _cached_embedding_map(view, sample_set, vectors.revision, MODEL_VERSION)


@app.get("/api/map", dependencies=_requires_clap)
def embedding_map(
    view: SemanticView = Query(default="timbre"),
    sample_set: int = Query(default=0, ge=0),
) -> dict:
    return cached_embedding_map(view, sample_set)


