from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

from .clap_files import REVISION as CLAP_REVISION
from .llm import MODEL_CANDIDATES, OllamaBackend
from .stem_worker import dependencies_installed as stem_dependencies_installed
from .vector_store import Embedder, VectorStore, torch_device_details


def _run_windows_script(script: str, *arguments: str, timeout: int) -> str:
    result = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-STA",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(Path(__file__).with_name(script)),
            *arguments,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8-sig",
        errors="replace",
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"{script} failed")
    return result.stdout


def choose_windows_folder() -> str:
    foreground = ctypes.windll.user32.GetForegroundWindow
    foreground.restype = ctypes.c_void_p
    owner = foreground() or 0
    return _run_windows_script(
        "folder_picker.ps1", "-OwnerHandle", str(owner), timeout=600
    )


def copy_windows_sample(path: Path) -> None:
    _run_windows_script("copy_sample.ps1", "-SamplePath", str(path), timeout=10)


def dependency_status(
    vectors: VectorStore, embedder: Embedder, ollama: OllamaBackend, *,
    model_status: str = "ready", model_error: str | None = None, quick: bool = False,
) -> dict:
    ready = model_status == "ready"
    accelerator = {"available": False, "backend": "cpu", "device": None}
    if ready:
        try:
            accelerator = torch_device_details(embedder.device)
        except Exception:
            pass
    accelerator["fallback_reason"] = embedder.fallback_reason if ready else None
    clap_cached = ready and embedder.cached
    ollama_status = (
        {"available": False, "models": [], "checked": False} if quick else ollama.health()
    )
    installed = set(ollama_status["models"])
    installed_details = {
        (item.get("name") or item.get("model")): item
        for item in ollama_status.get("details", [])
    }
    models = []
    for item in MODEL_CANDIDATES:
        model_id = item["id"]
        present = any(
            name == model_id or name.startswith(f"{model_id}:") for name in installed
        )
        models.append(
            {
                **item,
                "kind": "llm",
                "status": "unchecked" if quick else "ready" if present else "not installed",
                "installed": present,
                "active": model_id == ollama.default_model,
                "revision": next(
                    (
                        installed_details[name].get("digest") or name
                        for name in installed
                        if (
                            name == model_id or name.startswith(f"{model_id}:")
                        )
                    ),
                    None,
                ),
            }
        )
    return {
        "ffmpeg": {
            "available": bool(shutil.which("ffmpeg")),
            "path": shutil.which("ffmpeg"),
        },
        "ffprobe": {
            "available": bool(shutil.which("ffprobe")),
            "path": shutil.which("ffprobe"),
        },
        "accelerator": accelerator,
        "ollama": ollama_status,
        "lancedb": {
            "available": vectors.backend == "lancedb",
            "backend": vectors.backend,
            "recovering": getattr(vectors, "recovering", False),
            "error": vectors.error,
        },
        "clap": {
            "status": model_status,
            "available": clap_cached and not embedder.error,
            "model": embedder.model_id,
            "cached": clap_cached,
            "loaded": ready and embedder.available,
            "error": embedder.error if ready else model_error,
            "source": "https://huggingface.co/laion/clap-htsat-unfused",
            "license": "Apache-2.0",
            "revision": CLAP_REVISION,
            "dimensions": 512,
        },
        "demucs": {
            "available": stem_dependencies_installed(),
            "model": "htdemucs",
            "license": "MIT package; review weight terms before redistribution",
        },
        "models": models,
    }
