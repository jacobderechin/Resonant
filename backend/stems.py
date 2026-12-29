from __future__ import annotations

import tempfile
import shutil
import subprocess
import sys
from pathlib import Path

from .audio import _LOCAL_INPUT_OPTIONS, _ffmpeg_path
from .catalog import JobRunner
from .temporary_audio import session_dir
from .stem_process import run_stem_command
from .stem_worker import CLIP_BYTES, RATE, WEIGHT_SIZE, weights_path
from .llm import OllamaBackend
from .schemas import SearchPlan
from .search import SearchService


STEM_SOUND_TYPES = {
    "vocals": ("vocal",),
    "drums": (
        "kick",
        "snare",
        "clap",
        "closed hat",
        "open hat",
        "hat",
        "cymbal",
        "percussion",
    ),
    "bass": ("bass",),
}


class StemService:
    def __init__(
        self,
        cache_dir: Path,
        jobs: JobRunner,
        search: SearchService,
        ollama: OllamaBackend,
        device: str = "cpu",
    ):
        self.cache_dir = cache_dir
        self.weights = weights_path(cache_dir.parent)
        self.jobs = jobs
        self.search = search
        self.ollama = ollama
        self.device = device

    @property
    def cached(self) -> bool:
        try:
            return (not self.weights.is_symlink() and self.weights.is_file()
                    and self.weights.stat().st_size == WEIGHT_SIZE)
        except OSError:
            return False

    def enqueue(
        self,
        path: Path,
        query_text: str | None = None,
        mode: str = "similar",
        start_seconds: float = 0,
        *,
        temporary: bool = False,
    ) -> str:
        job_id = self.jobs.create(
            "stems",
            message="Queued stem analysis",
            payload={"query_text": query_text, "mode": mode, "start_seconds": start_seconds},
        )

        def run(current: str) -> None:
            try:
                if self.jobs.cancelled(current):
                    self.jobs.update(current, status="cancelled", message="Stem analysis cancelled")
                    return
                self._run(current, path, query_text, mode, start_seconds)
            finally:
                if temporary:
                    path.unlink(missing_ok=True)

        if temporary:
            self.jobs.submit(job_id, run, on_discard=lambda: path.unlink(missing_ok=True))
        else:
            self.jobs.submit(job_id, run)
        return job_id

    @staticmethod
    def _clip(path: Path, start_seconds: float) -> bytes:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required for stem separation")
        process = run_stem_command([
            ffmpeg, "-nostdin", "-v", "error", *_LOCAL_INPUT_OPTIONS,
            "-ss", str(start_seconds), "-i", _ffmpeg_path(path), "-map", "0:a:0",
            "-t", "10", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "pipe:1",
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90)
        if (process.returncode or not process.stdout or len(process.stdout) > CLIP_BYTES
                or len(process.stdout) % 8):
            raise ValueError("No decodable audio in the selected stem window")
        return process.stdout

    def _separate(self, path: Path, start_seconds: float, target: Path) -> None:
        raw = self._clip(path, start_seconds)
        self.ollama.unload()
        device = getattr(getattr(self.search, "embedder", None), "device", self.device)
        command = [
            sys.executable, "-I", "-B", str(Path(__file__).with_name("stem_worker.py")),
            "--device", device, "--weights", str(self.weights), "--output", str(target),
        ]
        process = run_stem_command(
            command, input=raw, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600,
        )
        if process.returncode != 0:
            detail = process.stderr.decode("utf-8", errors="replace").strip().splitlines()
            message = detail[-1][:320] if detail else "Worker stopped"
            raise RuntimeError(f"Stem separation failed. {message}")

    def _run(
        self,
        job_id: str,
        path: Path,
        query_text: str | None,
        mode: str = "similar",
        start_seconds: float = 0,
    ) -> None:
        scratch = session_dir(self.cache_dir)
        self.jobs.update(job_id, progress=0.05, message="Preparing the selected stem window")
        with tempfile.TemporaryDirectory(prefix="stems-", dir=scratch) as directory:
            target = Path(directory)
            self._separate(path, start_seconds, target)
            expected = {name: target / f"{name}.wav" for name in ("vocals", "drums", "bass", "other")}
            if not all(file.is_file() for file in expected.values()):
                raise RuntimeError("The stem worker returned incomplete results")
            self._match(job_id, expected, query_text, mode, start_seconds)

    def _match(self, job_id: str, expected: dict[str, Path], query_text: str | None,
               mode: str, start_seconds: float) -> None:
        results: dict[str, list[dict]] = {}
        degraded: dict[str, list[str]] = {}
        stem_names = list(expected)
        for index, name in enumerate(stem_names):
            stem_path = expected[name]
            plan = SearchPlan(
                audio_path=str(stem_path),
                audio_start_seconds=0,
                query_text=query_text,
                mode=mode,
                filters={"sound_types": list(STEM_SOUND_TYPES.get(name, ()))},
                limit=20,
            )
            if name == "drums":
                plan.ranking.key = 0
                plan.ranking.bpm = 0.18
            response = self.search.search(plan)
            results[name] = [item.model_dump() for item in response.results]
            if getattr(response, "degraded", None):
                degraded[name] = list(response.degraded)
            self.jobs.update(
                job_id,
                progress=0.72 + (index + 1) * 0.07,
                message=f"Matched the {name} stem",
                payload={
                    "query_text": query_text,
                    "mode": mode,
                    "start_seconds": start_seconds,
                    "results": results,
                    **({"degraded": degraded} if degraded else {}),
                },
            )
        self.jobs.update(
            job_id,
            status="completed",
            progress=1,
            message="Stem matching complete",
            payload={
                "query_text": query_text,
                "mode": mode,
                "start_seconds": start_seconds,
                "results": results,
                **({"degraded": degraded} if degraded else {}),
            },
        )
