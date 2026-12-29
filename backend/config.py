from __future__ import annotations

import os
from dataclasses import dataclass
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

import psutil


DEFAULT_INGEST_CPU_WORKERS = 2


def _is_loopback_host(host: str) -> bool:
    try:
        return host.lower() == "localhost" or ip_address(host).is_loopback
    except ValueError:
        return False


def is_loopback_authority(authority: str) -> bool:
    if not authority or any(char.isspace() or char in "/\\@?#%," for char in authority):
        return False
    try:
        parsed = urlsplit(f"//{authority}")
        port = parsed.port
        hostname = parsed.hostname
    except ValueError:
        return False
    if not hostname or parsed.path or parsed.query or parsed.fragment:
        return False
    if authority.endswith(":") or (port is not None and not 1 <= port <= 65535):
        return False
    return _is_loopback_host(hostname)


def _local_http_url(name: str, value: str) -> str:
    try:
        parsed = urlsplit(value)
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid loopback HTTP URL") from exc
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or not _is_loopback_host(parsed.hostname)
        or port is None
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(f"{name} must be a loopback HTTP URL with an explicit port")
    return value.rstrip("/")


def system_cpu_counts() -> tuple[int, int]:
    threads = max(1, os.cpu_count() or 1)
    physical_cores = min(threads, max(1, psutil.cpu_count(logical=False) or threads))
    return physical_cores, threads


@dataclass(frozen=True)
class Settings:
    app_name: str
    data_dir: Path
    database_path: Path
    vector_dir: Path
    cache_dir: Path
    host: str
    port: int
    ollama_url: str
    ollama_model: str
    clap_model: str
    reconcile_minutes: int
    ingest_cpu_workers: int
    clap_batch_size: int
    ml_device: str = "auto"


def get_settings() -> Settings:
    workspace = Path(__file__).resolve().parents[1]
    data_dir = Path(os.environ.get("SAMPLE_LIBRARY_DATA", workspace / ".data")).expanduser().resolve()
    host = os.environ.get("SAMPLE_LIBRARY_HOST", "127.0.0.1").strip()
    if not _is_loopback_host(host):
        raise ValueError("SAMPLE_LIBRARY_HOST must be localhost or a loopback IP address")
    ml_device = os.environ.get("ML_DEVICE", "auto").strip().lower()
    if ml_device not in {"auto", "cuda", "xpu", "cpu"}:
        raise ValueError("ML_DEVICE must be auto, cuda, xpu, or cpu")
    return Settings(
        app_name="Resonant",
        data_dir=data_dir,
        database_path=data_dir / "catalog.sqlite3",
        vector_dir=data_dir / "vectors",
        cache_dir=data_dir / "cache",
        host=host,
        port=int(os.environ.get("SAMPLE_LIBRARY_PORT", "8765")),
        ollama_url=_local_http_url(
            "OLLAMA_URL",
            os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
        ),
        ollama_model=os.environ.get("OLLAMA_MODEL", "phi4-mini:3.8b"),
        clap_model=os.environ.get(
            "CLAP_MODEL", "laion/clap-htsat-unfused"
        ),
        reconcile_minutes=int(os.environ.get("RECONCILE_MINUTES", "30")),
        ingest_cpu_workers=int(
            os.environ.get(
                "INGEST_CPU_WORKERS",
                str(DEFAULT_INGEST_CPU_WORKERS),
            )
        ),
        clap_batch_size=int(os.environ.get("CLAP_BATCH_SIZE", "24")),
        ml_device=ml_device,
    )
