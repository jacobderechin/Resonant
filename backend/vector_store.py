from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Iterable

from .audio import acoustic_fingerprint, normalize_search_text
from .database import Database, utcnow
from .clap_files import REVISION as MODEL_REVISION, cached_snapshot, download_snapshot, verify_snapshot


VECTOR_DIMENSIONS = 512
_IDLE_SECONDS = 60
_COMPACT_FRAGMENTS = 128
_MAX_ACCELERATOR_BATCH = 256
_CPU_RECOVERY_BATCH = 24
MODEL_VERSION = f"laion-clap-htsat-unfused@{MODEL_REVISION[:7]}:audio-v2"
LEGACY_ACOUSTIC_MODEL_VERSION = "acoustic-fingerprint@1"
ACOUSTIC_MODEL_VERSION = "acoustic-fingerprint@2"


def detect_torch_device(requested: str = "auto", torch_module=None) -> str:
    requested = requested.strip().lower()
    if requested not in {"auto", "cuda", "xpu", "cpu"}:
        raise ValueError("ML_DEVICE must be auto, cuda, xpu, or cpu")
    if requested == "cpu":
        return "cpu"
    if torch_module is None:
        import torch as torch_module
    for backend in (("cuda", "xpu") if requested == "auto" else (requested,)):
        try:
            api = getattr(torch_module, backend, None)
            if api is not None and api.is_available():
                return backend
        except (RuntimeError, OSError, AssertionError):
            continue
    return "cpu"


def torch_device_details(device: str, torch_module=None) -> dict:
    if torch_module is None:
        import torch as torch_module

    device = detect_torch_device(device, torch_module)
    if device == "cpu":
        return {"available": False, "backend": "cpu", "device": None}
    api = getattr(torch_module, device)
    backend = (
        "rocm"
        if device == "cuda" and getattr(getattr(torch_module, "version", None), "hip", None)
        else device
    )
    return {
        "available": True,
        "backend": backend,
        "device": api.get_device_name(api.current_device()),
    }


def _accelerator_api(torch_module, device):
    return (
        getattr(torch_module, device.type, None)
        if device.type in {"cuda", "xpu"}
        else None
    )


def clap_vram_signature(model_id: str, device: str = "auto") -> dict | None:
    if device == "cpu":
        return None
    try:
        import torch

        selected = detect_torch_device(device, torch)
        if selected == "cpu":
            return None
        api = getattr(torch, selected)
        device_index = api.current_device()
        _, total_memory = api.mem_get_info(device_index)
        details = torch_device_details(selected, torch)
        return {
            "benchmark": 2,
            "model": f"{model_id}@{MODEL_REVISION}",
            "backend": details["backend"],
            "device": details["device"],
            "total_mib": round(total_memory / 1024**2),
            "torch": torch.__version__,
        }
    except Exception:
        return None


def clap_batch_size_for_profile(
    profile: dict | None,
    fraction: float,
    fallback: int = 24,
) -> int:
    if profile is None:
        return fallback
    try:
        memory = profile["total_mib"]
        backend = profile.get("backend")
        if backend in {"cuda", "rocm", "xpu"}:
            import torch

            api = torch.xpu if backend == "xpu" else torch.cuda
            index = api.current_device()
            free, _ = api.mem_get_info(index)
            memory = min(memory, (free + api.memory_reserved(index)) / 1024**2)
        batch_size = int(
            (memory * fraction - profile["base_mib"])
            / profile["per_clip_mib"]
        )
        rounded = batch_size if batch_size < 8 else batch_size - batch_size % 8
        return max(1, min(_MAX_ACCELERATOR_BATCH, rounded))
    except (AttributeError, RuntimeError, OSError, AssertionError, ImportError):
        return 1
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return fallback


def estimated_clap_vram_mib(profile: dict | None, batch_size: int) -> int | None:
    if profile is None:
        return None
    try:
        return round(profile["base_mib"] + profile["per_clip_mib"] * batch_size)
    except (KeyError, TypeError, ValueError):
        return None


def _normalize(vector: Iterable[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values)) or 1
    return [value / norm for value in values]


def _clap_embeddings(output):
    return getattr(output, "pooler_output", output)


def _optimize_clap_processor(processor) -> None:
    from transformers import ClapFeatureExtractor

    extractor = getattr(processor, "feature_extractor", None)
    if (
        type(extractor) is not ClapFeatureExtractor
        or extractor.truncation != "rand_trunc"
        or extractor.padding != "repeatpad"
        or extractor.sampling_rate != 48000
        or extractor.nb_max_samples != 480000
        or extractor.feature_size != 64
        or extractor.frequency_min != 50
        or extractor.frequency_max != 14000
        or extractor.fft_window_size != 1024
        or extractor.hop_length != 480
    ):
        return
    try:
        import numpy as np
        from scipy.fft import rfft
        from scipy.sparse import csr_matrix
        from transformers.audio_utils import power_to_db, window_function
    except ImportError:
        return

    width = extractor.fft_window_size
    window = window_function(width, "hann")
    coefficients = extractor.mel_filters_slaney
    stop = np.flatnonzero(np.any(coefficients, axis=1))[-1] + 1
    filters = csr_matrix(coefficients[:stop].T)

    class BatchedClapFeatures(ClapFeatureExtractor):
        def __call__(self, raw_speech, *args, **kwargs):
            extract = super().__call__
            if (args or not isinstance(raw_speech, list) or len(raw_speech) < 8
                    or kwargs.get("return_tensors") != "pt"
                    or kwargs.get("truncation") not in (None, "rand_trunc")
                    or kwargs.get("max_length") is not None
                    or any(not isinstance(a, np.ndarray) or a.ndim != 1
                           or len(a) > self.nb_max_samples for a in raw_speech)):
                return extract(raw_speech, *args, **kwargs)
            workers = min(4, (os.cpu_count() or 1) // 2, len(raw_speech) // 4)
            if workers < 2:
                return extract(raw_speech, **kwargs)
            import torch

            size = math.ceil(len(raw_speech) / workers)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clap-mel") as pool:
                pending = [pool.submit(extract, raw_speech[i:i + size], **kwargs)
                           for i in range(0, len(raw_speech), size)]
                chunks = [result.result() for result in pending]
            result = chunks[0]
            for key in result:
                result[key] = torch.cat([part[key] for part in chunks], dim=0)
            return result

        def _np_extract_fbank_features(self, waveform, mel_filters=None):
            if mel_filters is not self.mel_filters_slaney or waveform.ndim != 1:
                return super()._np_extract_fbank_features(waveform, mel_filters)
            padded = np.pad(waveform.astype(np.float64, copy=False), width // 2, mode="reflect")
            frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::self.hop_length]
            mel = np.empty((filters.shape[0], len(frames)))
            for start in range(0, len(frames), 128):
                block = frames[start:start + 128] * window
                bins = rfft(block, axis=1, workers=1)[:, :stop].astype(np.complex64)
                power = np.abs(bins.T, dtype=np.float64, order="C")
                power *= power
                mel[:, start:start + 128] = filters @ power
            return power_to_db(np.maximum(mel, 1e-10)).astype(np.float32).T

    processor.feature_extractor = BatchedClapFeatures.from_dict(extractor.to_dict())


class Embedder:
    def __init__(self, model_id: str, device: str = "auto"):
        self.model_id = model_id
        self.select_device(device)
        self.batch_limit: int | None = None
        self._model = None
        self._processor = None
        self._torch = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self.error: str | None = None

    def select_device(self, device: str) -> None:
        self.device = detect_torch_device(device)
        self.fallback_reason: str | None = None
        if self.device == "cpu" and device.strip().lower() in {"cuda", "xpu"}:
            self.fallback_reason = f"{device.upper()} unavailable. Using CPU."

    @property
    def available(self) -> bool:
        return self._model is not None

    @property
    def cached(self) -> bool:
        if self.available:
            return True
        try:
            return cached_snapshot(self.model_id) is not None
        except Exception:
            return False

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if self.error:
            return False
        with self._lock:
            if self._model is not None:
                return True
            try:
                directory = cached_snapshot(self.model_id)
                if directory is None:
                    return False
                verify_snapshot(directory)
                import torch
                from transformers import ClapModel, ClapProcessor

                processor = ClapProcessor.from_pretrained(
                    directory,
                    local_files_only=True,
                )
                _optimize_clap_processor(processor)
                model = self._load_weights(ClapModel, directory)
                if self.device != "cpu":
                    try:
                        model = model.to(self.device)
                    except (RuntimeError, OSError, AssertionError):
                        model = None
                        self._use_cpu("initialization")
                if model is None:
                    verify_snapshot(directory)
                    model = self._load_weights(ClapModel, directory)
                self._processor = processor
                self._torch = torch
                self._model = model
                return True
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                return False

    @staticmethod
    def _load_weights(model_type, directory):
        return model_type.from_pretrained(
            directory, use_safetensors=False, weights_only=True, local_files_only=True,
        ).eval()

    def _use_cpu(self, stage: str) -> None:
        self.fallback_reason = f"{self.device.upper()} {stage} failed. Using CPU."
        self.device = "cpu"
        self.batch_limit = None

    def download(self) -> None:
        download_snapshot(self.model_id)
        self.error = None
        if not self._load():
            raise RuntimeError(self.error or "The CLAP model could not be loaded")

    def benchmark_vram(self) -> dict | None:
        if not self._load() or self._torch is None:
            return None
        with self._inference_lock:
            return self._benchmark_vram_locked()

    def _benchmark_vram_locked(self) -> dict | None:
        assert self._model is not None
        assert self._processor is not None
        device = next(self._model.parameters()).device
        accelerator = _accelerator_api(self._torch, device)
        if accelerator is None:
            return None

        audio = self._torch.zeros(480_000).numpy()
        def peak_for(batch_size: int) -> float | None:
            inputs = None
            vectors = None
            try:
                accelerator.empty_cache()
                accelerator.reset_peak_memory_stats(device)
                inputs = self._processor(
                    audio=[audio] * batch_size,
                    sampling_rate=48_000,
                    return_tensors="pt",
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}
                with self._torch.inference_mode():
                    vectors = self._model.get_audio_features(**inputs)
                accelerator.synchronize(device)
                return (
                    accelerator.max_memory_reserved(device) / 1024**2
                )
            except Exception:
                return None
            finally:
                del vectors, inputs
                self._empty_accelerator_cache()

        first_peak = peak_for(1)
        if first_peak is None:
            return None
        probe_batch_size = 8
        probe_peak = peak_for(probe_batch_size)
        while probe_peak is None and probe_batch_size > 2:
            probe_batch_size //= 2
            probe_peak = peak_for(probe_batch_size)
        if probe_peak is None:
            return None
        per_clip_mib = (probe_peak - first_peak) / (
            probe_batch_size - 1
        )
        if per_clip_mib <= 0:
            return None
        signature = clap_vram_signature(self.model_id, self.device)
        if signature is None:
            return None
        return {
            **signature,
            "base_mib": round(max(0, first_peak - per_clip_mib), 1),
            "per_clip_mib": round(per_clip_mib, 1),
            "measurements": {
                "1": round(first_peak, 1),
                str(probe_batch_size): round(probe_peak, 1),
            },
        }

    def _empty_accelerator_cache(self) -> None:
        api = getattr(self._torch, self.device, None)
        if self.device != "cpu" and api is not None:
            try:
                api.empty_cache()
            except (AttributeError, RuntimeError, OSError, AssertionError):
                pass

    def _cpu_after_failure(self) -> None:
        try:
            self._model = self._model.to("cpu")
        except (RuntimeError, OSError, AssertionError):
            directory = cached_snapshot(self.model_id)
            if directory is None:
                raise RuntimeError("CLAP is missing from the local cache")
            verify_snapshot(directory)
            self._model = self._load_weights(type(self._model), directory)
        self._empty_accelerator_cache()
        self._use_cpu("inference")

    def _forward(self, inputs, text: bool):
        with self._torch.inference_mode():
            tensors = {key: value.to(self.device) for key, value in inputs.items()}
            forward = self._model.get_text_features if text else self._model.get_audio_features
            return _clap_embeddings(forward(**tensors)).detach().cpu().tolist()

    def _infer(self, inputs, count: int, *, text: bool = False):
        with self._inference_lock:
            try:
                return self._forward(inputs, text)
            except (RuntimeError, OSError, AssertionError) as exc:
                if self.device == "cpu":
                    raise
                exhausted = isinstance(exc, getattr(self._torch, "OutOfMemoryError", ())) or (
                    "out of memory" in str(exc).lower()
                )
            if exhausted and count > 1:
                self.batch_limit = min(self.batch_limit or count, count // 2)
                self._empty_accelerator_cache()
                return None
            self._cpu_after_failure()
            if count > _CPU_RECOVERY_BATCH:
                return None
            return self._forward(inputs, text)

    def text(self, text: str) -> list[float]:
        if self._load():
            inputs = self._processor(text=[text], return_tensors="pt", padding=True)
            return _normalize(self._infer(inputs, 1, text=True)[0])
        return self._hash_text(text)

    def audio(
        self,
        path: Path,
        start_seconds: float = 0,
        duration: float = 10,
    ) -> list[float]:
        if self._load():
            try:
                import librosa
                import numpy as np

                audio, _ = librosa.load(
                    path, sr=48000, mono=True, offset=start_seconds, duration=duration,
                )
                if not np.isfinite(audio).all():
                    raise ValueError("Invalid reference samples")
                if not len(audio) or np.max(np.abs(audio)) <= 1e-7:
                    return [0.0] * VECTOR_DIMENSIONS
                return self.audio_arrays_batch([audio])[0]
            except Exception as exc:
                raise ValueError("CLAP could not encode this audio. Try another file or restart the model.") from exc
        return acoustic_fingerprint(path)

    def audio_batch(
        self,
        requests: list[tuple[Path, float, float]],
        *,
        decode_workers: int = 4,
    ) -> list[list[float]]:
        if not requests:
            return []
        if not self._load():
            raise ValueError(self.error or "CLAP is unavailable")

        assert self._model is not None
        assert self._processor is not None
        assert self._torch is not None

        def decode(request: tuple[Path, float, float]):
            path, start_seconds, duration = request
            try:
                import librosa

                audio, _ = librosa.load(
                    path,
                    sr=48000,
                    mono=True,
                    offset=start_seconds,
                    duration=duration,
                )
                return audio if len(audio) else None
            except Exception:
                return None

        worker_count = min(max(1, decode_workers), len(requests))
        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="clap-decode",
        ) as pool:
            decoded = list(pool.map(decode, requests))

        if any(clip is None for clip in decoded):
            raise ValueError("CLAP could not decode one or more audio clips")
        return self.audio_arrays_batch(decoded)

    def audio_arrays_batch(self, audios: list[object]) -> list[list[float]]:
        if not audios:
            return []
        if not self._load():
            raise RuntimeError(self.error or "CLAP is unavailable")

        results: list[list[float]] = []
        while len(results) < len(audios):
            start = len(results)
            limit = self.batch_limit or _MAX_ACCELERATOR_BATCH
            if self.device == "cpu" and self.fallback_reason:
                limit = _CPU_RECOVERY_BATCH
            clips = audios[start:start + limit]
            inputs = self._processor(audio=clips, sampling_rate=48000, return_tensors="pt")
            vectors = self._infer(inputs, len(clips))
            if vectors is None:
                continue
            if len(vectors) != len(clips):
                raise ValueError("CLAP returned an incomplete batch")
            results.extend(_normalize(row) for row in vectors)
        return results

    @staticmethod
    def _hash_text(text: str) -> list[float]:
        vector = [0.0] * VECTOR_DIMENSIONS
        tokens = normalize_search_text(text).split()
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=16).digest()
            for offset in range(0, len(digest), 2):
                index = int.from_bytes(digest[offset : offset + 2], "little") % VECTOR_DIMENSIONS
                sign = 1 if digest[offset] & 1 else -1
                vector[index] += sign
        return _normalize(vector)


class VectorStore:
    _TABLE_NAME = "sample_embeddings"
    _CACHE_KEY = "lance_index_state"

    def __init__(self, path: Path, database: Database, *, defer_lance: bool = False):
        self.path = path
        self.database = database
        self._table = None
        self._state: dict | None = None
        self._lock = threading.Lock()
        self._recovery: threading.Thread | None = None
        self._maintenance: threading.Thread | None = None
        self._stop_maintenance = threading.Event()
        self._last_activity = time.monotonic()
        self._checked_revision: int | None = None
        self.backend = "sqlite-fallback"
        self.error: str | None = None
        with self.database.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_fallback (
                    vector_id TEXT PRIMARY KEY,
                    sample_id TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    start_seconds REAL NOT NULL,
                    end_seconds REAL NOT NULL,
                    kind TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    vector_f64 BLOB
                )
                """
            )
            if not any(row["name"] == "vector_f64" for row in conn.execute("PRAGMA table_info(vector_fallback)")):
                conn.execute("ALTER TABLE vector_fallback ADD COLUMN vector_f64 BLOB")
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS invalidate_vector_cache
                AFTER UPDATE OF vector_json ON vector_fallback
                WHEN NEW.vector_f64 IS NOT NULL AND NEW.vector_f64 IS OLD.vector_f64
                    AND NEW.vector_json IS NOT OLD.vector_json
                BEGIN
                    UPDATE vector_fallback SET vector_f64=NULL WHERE vector_id=NEW.vector_id;
                END
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vector_fallback_sample ON vector_fallback(sample_id)"
            )
        self.delete_samples([
            row["sample_id"] for row in self.database.fetch_all(
                """SELECT DISTINCT sample_id FROM vector_fallback
                WHERE sample_id NOT IN (SELECT id FROM samples)"""
            )
        ])
        if not defer_lance:
            self._connect_lance()

    @property
    def recovering(self) -> bool:
        return self._recovery is not None and self._recovery.is_alive()

    def start_recovery(self) -> None:
        if self._recovery is not None:
            return
        started = threading.Event()

        def recover() -> None:
            with self._lock:
                started.set()
                self._connect_lance()

        self._recovery = threading.Thread(target=recover, name="lance-recovery", daemon=True)
        self._recovery.start()
        started.wait()

    def wait_for_recovery(self) -> None:
        if self._recovery is not None:
            self._recovery.join()

    def start_maintenance(self) -> None:
        if self._maintenance is not None:
            return
        self._stop_maintenance.clear()

        def maintain() -> None:
            while not self._stop_maintenance.wait(_IDLE_SECONDS):
                try:
                    self._maintain_if_idle()
                except Exception:
                    logging.exception("Could not inspect the vector index for maintenance")

        self._maintenance = threading.Thread(target=maintain, name="lance-maintenance", daemon=True)
        self._maintenance.start()

    def stop_maintenance(self) -> None:
        self._stop_maintenance.set()
        if self._maintenance is not None:
            self._maintenance.join()
            self._maintenance = None

    def _maintain_if_idle(self) -> bool:
        if self.recovering or not self._lock.acquire(blocking=False):
            return False
        try:
            state = self._state
            if (
                self.backend != "lancedb" or not state
                or state["revision"] == self._checked_revision
                or time.monotonic() - self._last_activity < _IDLE_SECONDS
                or self._stop_maintenance.is_set()
            ):
                return False
            revision = state["revision"]
            if self.revision != revision or self.database.fetch_one(
                "SELECT 1 FROM jobs WHERE status IN ('queued','running','pausing') LIMIT 1"
            ):
                return False
            self._checked_revision = revision
            stats = self._table.stats()
            if stats["fragment_stats"]["num_small_fragments"] < _COMPACT_FRAGMENTS:
                return False
            estimate = max(stats["total_bytes"], state["rows"] * (4 * VECTOR_DIMENSIONS + 512))
            if shutil.disk_usage(self.path).free < 2 * estimate + 512 * 1024**2:
                return False
            if self._table_state(revision) != state:
                self._use_sqlite(RuntimeError("Vector index changed before compaction"))
                return False
            if self._stop_maintenance.is_set() or self.revision != revision:
                return False
            return self._compact(state)
        finally:
            self._lock.release()

    def _compact(self, state: dict) -> bool:
        revision = state["revision"]
        try:
            self._table.optimize(cleanup_older_than=timedelta(days=14), delete_unverified=False)
            self._checkpoint(revision, previous=state)
        except Exception as exc:
            try:
                unchanged = self._table_state(revision) == state
            except Exception:
                unchanged = False
            if not unchanged:
                self._use_sqlite(exc)
            logging.warning("Vector index maintenance failed", exc_info=True)
            return False
        return True

    @property
    def revision(self) -> int:
        return int(self.database.setting("vector_index_revision", 0))

    def _record_change(self, deletes: list[str], rows: list[dict]) -> None:
        self.database.execute(
            """INSERT INTO app_settings(key,value_json,updated_at) VALUES(?,?,?)
            ON CONFLICT(key) DO UPDATE SET
                value_json=CAST(CAST(app_settings.value_json AS INTEGER)+1 AS TEXT),
                updated_at=excluded.updated_at""",
            ("vector_index_revision", "1", utcnow()),
        )
        if self.recovering or self.backend == "lancedb":
            revision = self.revision
            self.database.after_commit(lambda: self._publish(revision, deletes, rows))

    def _use_sqlite(self, exc: Exception) -> None:
        self.error = f"{type(exc).__name__}: {exc}"
        self.backend = "sqlite-fallback"
        self._table = None
        self._state = None

    def _table_state(self, revision: int) -> dict:
        metadata = self._table.schema.metadata or {}
        return {
            "revision": revision,
            "table_id": metadata.get(b"resonant_index_id", b"").decode("ascii"),
            "version": self._table.version,
            "rows": self._table.count_rows(),
        }

    def _checkpoint(self, revision: int, *, previous: dict | None = None) -> None:
        state = self._table_state(revision)
        if not state["table_id"]:
            raise RuntimeError("Missing LanceDB cache identity")
        if previous is not None and (
            state["table_id"] != previous["table_id"] or state["rows"] != previous["rows"]
        ):
            raise RuntimeError("Vector index identity or row count changed during compaction")
        with self.database.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if self.revision == revision:
                if state["rows"] != conn.execute("SELECT count(*) FROM vector_fallback").fetchone()[0]:
                    raise RuntimeError("Incomplete LanceDB cache update")
                self.database.set_setting(self._CACHE_KEY, state)
        self._state = state

    def _rebuild_lance(self) -> None:
        import uuid
        import pyarrow as pa

        with self.database.connection() as conn:
            conn.execute("BEGIN")
            revision = self.revision
            first = conn.execute("SELECT json_array_length(vector_json) FROM vector_fallback LIMIT 1").fetchone()
            if first is None and self._table is None:
                self._state = None
                return
            schema = pa.schema(
                [
                    ("vector_id", pa.string()), ("sample_id", pa.string()),
                    ("vector", pa.list_(pa.float32(), first[0] if first else VECTOR_DIMENSIONS)),
                    ("start_seconds", pa.float64()), ("end_seconds", pa.float64()),
                    ("kind", pa.string()), ("model_version", pa.string()),
                ],
                metadata={b"resonant_index_id": uuid.uuid4().hex.encode("ascii")},
            )

            def batches():
                cursor = conn.execute(
                    """SELECT vector_id,sample_id,vector_json,start_seconds,end_seconds,
                              kind,model_version FROM vector_fallback"""
                )
                while chunk := cursor.fetchmany(256):
                    records = []
                    for row in chunk:
                        record = dict(row)
                        record["vector"] = json.loads(record.pop("vector_json"))
                        records.append(record)
                    yield pa.RecordBatch.from_pylist(records, schema=schema)

            reader = pa.RecordBatchReader.from_batches(schema, batches()) if first else None
            self._table = self._lance_db.create_table(
                self._TABLE_NAME, data=reader, schema=schema, mode="overwrite"
            )
        self._checkpoint(revision)

    def _connect_lance(self) -> None:
        try:
            import lancedb

            self.path.mkdir(parents=True, exist_ok=True)
            self._lance_db = lancedb.connect(str(self.path), read_consistency_interval=timedelta(0))
            try:
                self._table = self._lance_db.open_table(self._TABLE_NAME)
            except (ValueError, FileNotFoundError):
                self._table = None
            if self._table is not None:
                state = self.database.setting(self._CACHE_KEY)
                if (
                    isinstance(state, dict)
                    and state.get("table_id")
                    and state == self._table_state(self.revision)
                    and state["rows"] == self.database.fetch_one("SELECT count(*) FROM vector_fallback")[0]
                ):
                    self._state = state
            if self._state is None:
                self._rebuild_lance()
            self.backend = "lancedb"
        except Exception as exc:
            self._use_sqlite(exc)

    def _publish(self, revision: int, deletes: list[str], rows: list[dict]) -> None:
        with self._lock:
            if self.backend != "lancedb":
                return
            try:
                if self._state and revision <= self._state["revision"]:
                    return
                if self._table is None or (self._state and (
                    revision != self._state["revision"] + 1
                    or self._table.version != self._state["version"]
                )):
                    self._rebuild_lance()
                    return
                for predicate in deletes:
                    self._table.delete(predicate)
                if rows:
                    self._table.add(rows)
                self._checkpoint(revision)
            except Exception as exc:
                self._use_sqlite(exc)
            finally:
                self._last_activity = time.monotonic()

    @staticmethod
    def _delete_predicates(sample_ids: list[str]) -> list[str]:
        predicates = []
        for offset in range(0, len(sample_ids), 200):
            batch = sample_ids[offset : offset + 200]
            literals = ",".join("'" + value.replace("'", "''") + "'" for value in batch)
            predicates.append(f"sample_id IN ({literals})")
        return predicates

    @staticmethod
    def _pack_vector(vector: list[float]) -> bytes:
        import struct

        return struct.pack(f"<{len(vector)}d", *vector)

    def upsert(
        self,
        *,
        vector_id: str,
        sample_id: str,
        vector: list[float],
        start_seconds: float,
        end_seconds: float,
        kind: str,
        model_version: str = MODEL_VERSION,
    ) -> None:
        vector = _normalize(vector)
        row = {
            "vector_id": vector_id,
            "sample_id": sample_id,
            "vector": vector,
            "start_seconds": float(start_seconds),
            "end_seconds": float(end_seconds),
            "kind": kind,
            "model_version": model_version,
        }
        with self.database.connection() as conn:
            conn.execute(
                """
                INSERT INTO vector_fallback(
                    vector_id,sample_id,vector_json,start_seconds,end_seconds,
                    kind,model_version,updated_at,vector_f64
                ) VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(vector_id) DO UPDATE SET
                    sample_id=excluded.sample_id,
                    vector_json=excluded.vector_json,
                    vector_f64=excluded.vector_f64,
                    start_seconds=excluded.start_seconds,
                    end_seconds=excluded.end_seconds,
                    kind=excluded.kind,
                    model_version=excluded.model_version,
                    updated_at=excluded.updated_at
                """,
                (
                    vector_id,
                    sample_id,
                    json.dumps(vector),
                    start_seconds,
                    end_seconds,
                    kind,
                    model_version,
                    utcnow(),
                    self._pack_vector(vector),
                ),
            )
            escaped_id = vector_id.replace("'", "''")
            self._record_change([f"vector_id = '{escaped_id}'"], [row])

    def replace_samples(
        self,
        sample_ids: list[str],
        rows: list[dict],
        *,
        model_version: str = MODEL_VERSION,
        delete_sample_ids: list[str] | None = None,
    ) -> None:
        if not sample_ids:
            return
        delete_sample_ids = sample_ids if delete_sample_ids is None else delete_sample_ids
        normalized_rows = [
            {
                **row,
                "vector": _normalize(row["vector"]),
                "start_seconds": float(row["start_seconds"]),
                "end_seconds": float(row["end_seconds"]),
                "model_version": row.get("model_version", model_version),
            }
            for row in rows
        ]
        now = utcnow()
        with self.database.connection() as conn:
            if delete_sample_ids:
                conn.execute(
                    "DELETE FROM vector_fallback WHERE sample_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(delete_sample_ids),),
                )
            conn.executemany(
                """
                INSERT INTO vector_fallback(
                    vector_id,sample_id,vector_json,start_seconds,end_seconds,
                    kind,model_version,updated_at,vector_f64
                ) VALUES(?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        row["vector_id"],
                        row["sample_id"],
                        json.dumps(row["vector"]),
                        row["start_seconds"],
                        row["end_seconds"],
                        row["kind"],
                        row["model_version"],
                        now,
                        self._pack_vector(row["vector"]),
                    )
                    for row in normalized_rows
                ],
            )
            self._record_change(self._delete_predicates(delete_sample_ids), normalized_rows)

    def delete_samples(self, sample_ids: list[str]) -> None:
        if sample_ids:
            self.replace_samples(sample_ids, [])

    def search(
        self,
        vector: list[float],
        limit: int = 500,
        kinds: tuple[str, ...] = ("summary", "segment"),
        sample_ids: list[str] | None = None,
        model_version: str = MODEL_VERSION,
    ) -> list[dict]:
        if sample_ids == [] or limit <= 0:
            return []
        self._last_activity = time.monotonic()
        vector = _normalize(vector)
        if self.backend == "lancedb" and self._lock.acquire(blocking=False):
            try:
                if self._state and self._state["revision"] == self.revision:
                    if self._table.version != self._state["version"]:
                        raise RuntimeError("LanceDB cache changed outside the catalog")
                    query = self._table.search(vector).metric("cosine").select(
                        ["vector_id", "sample_id", "start_seconds", "end_seconds", "kind", "model_version"]
                    )
                    version_literal = model_version.replace("'", "''")
                    clauses = [f"model_version = '{version_literal}'"]
                    for column, values in (("kind", kinds), ("sample_id", sample_ids)):
                        if values:
                            literals = ",".join("'" + value.replace("'", "''") + "'" for value in values)
                            clauses.append(f"{column} IN ({literals})")
                    rows = query.where(" AND ".join(clauses), prefilter=True).limit(limit).to_list()
                    if self._table.version == self._state["version"] and self.revision == self._state["revision"]:
                        return [{**row, "score": 1.0 - float(row["_distance"])} for row in rows]
            except Exception as exc:
                self._use_sqlite(exc)
            finally:
                self._lock.release()
        import heapq
        import numpy as np
        from pydantic import TypeAdapter

        placeholders = ",".join("?" for _ in kinds)
        query_vector = np.asarray(vector, dtype="<f8")
        sql = """
            SELECT vector_id,sample_id,start_seconds,end_seconds,kind,model_version,
                   CASE WHEN typeof(vector_f64)='blob' AND length(vector_f64)=?
                        THEN vector_f64 ELSE CAST(vector_json AS TEXT) END AS payload
            FROM vector_fallback WHERE model_version=?
        """
        params: tuple = (query_vector.nbytes, model_version)
        if kinds:
            sql += f" AND kind IN ({placeholders})"
            params += tuple(kinds)
        if sample_ids is not None:
            sql += " AND sample_id IN (SELECT value FROM json_each(?))"
            params += (json.dumps(sample_ids),)

        def scores(cursor):
            decoder = TypeAdapter(list[float])
            while rows := cursor.fetchmany(256):
                chunks = []
                for row in rows:
                    payload = row["payload"]
                    if isinstance(payload, str):
                        candidate = decoder.validate_json(payload)
                        if len(candidate) != len(vector):
                            candidate = candidate[:len(vector)]
                            candidate.extend([0.0] * (len(vector) - len(candidate)))
                        payload = self._pack_vector(candidate)
                    chunks.append(payload)
                matrix = np.frombuffer(b"".join(chunks), dtype="<f8").reshape(len(rows), len(vector))
                batch_scores = np.einsum("ij,j->i", matrix, query_vector)
                for row, score in zip(rows, batch_scores):
                    yield {
                        "vector_id": row["vector_id"],
                        "sample_id": row["sample_id"],
                        "start_seconds": row["start_seconds"],
                        "end_seconds": row["end_seconds"],
                        "kind": row["kind"],
                        "model_version": row["model_version"],
                        "score": float(score),
                    }

        with self.database.connection() as conn:
            return heapq.nsmallest(
                limit, scores(conn.execute(sql, params)),
                key=lambda item: (-item["score"], item["sample_id"], item["vector_id"]),
            )

    def summary_vector(
        self, sample_id: str, model_version: str = MODEL_VERSION
    ) -> list[float] | None:
        row = self.database.fetch_one(
            """
            SELECT vector_json FROM vector_fallback
            WHERE sample_id=? AND kind='summary' AND model_version=?
            LIMIT 1
            """,
            (sample_id, model_version),
        )
        return json.loads(row["vector_json"]) if row else None

    def semantic_directions(
        self,
        view: str,
        axes: dict[str, dict[str, str]],
        embedder: Embedder,
    ) -> tuple[list[float], list[float]]:
        if not embedder._load():
            raise ValueError("CLAP is required for semantic map directions")
        cache_key = f"semantic-directions:{MODEL_VERSION}:{view}"
        cached = self.database.setting(cache_key)
        if (
            isinstance(cached, dict)
            and len(cached.get("x", [])) == VECTOR_DIMENSIONS
            and len(cached.get("y", [])) == VECTOR_DIMENSIONS
        ):
            return cached["x"], cached["y"]

        def direction(axis: dict[str, str]) -> list[float]:
            negative = embedder.text(f"a {axis['negative'].lower()} sound")
            positive = embedder.text(f"a {axis['positive'].lower()} sound")
            return [right - left for left, right in zip(negative, positive)]

        x_direction = direction(axes["x"])
        y_direction = direction(axes["y"])
        if embedder.available:
            self.database.set_setting(cache_key, {"x": x_direction, "y": y_direction})
        return x_direction, y_direction

    def map_points(
        self,
        x_direction: list[float],
        y_direction: list[float],
        limit: int = 200,
    ) -> list[dict]:
        rows = self.database.fetch_all(
            """
            WITH labeled AS (
                SELECT vf.vector_id, vf.sample_id, s.name, s.sound_type,
                       s.musical_key,
                       ROW_NUMBER() OVER (
                           PARTITION BY s.sound_type
                           ORDER BY RANDOM()
                       ) AS type_rank
                FROM vector_fallback vf
                JOIN samples s ON s.id = vf.sample_id
                WHERE vf.kind = 'summary'
                  AND vf.model_version = ?
                  AND s.sound_type IS NOT NULL
            ),
            chosen AS (
                SELECT * FROM labeled
                ORDER BY type_rank, RANDOM()
                LIMIT ?
            )
            SELECT chosen.sample_id, vf.vector_json, chosen.name,
                   chosen.sound_type, chosen.musical_key
            FROM chosen
            JOIN vector_fallback vf ON vf.vector_id = chosen.vector_id
            ORDER BY RANDOM()
            """,
            (MODEL_VERSION, limit),
        )
        projected: list[dict] = []
        for row in rows:
            vector = json.loads(row["vector_json"])
            projected.append(
                {
                    "sample_id": row["sample_id"],
                    "name": row["name"],
                    "sound_type": row["sound_type"],
                    "musical_key": row["musical_key"],
                    "raw_x": sum(a * b for a, b in zip(vector, x_direction)),
                    "raw_y": sum(a * b for a, b in zip(vector, y_direction)),
                }
            )
        if not projected:
            return []

        def scaled(values: list[float]) -> list[float]:
            ordered = sorted(values)
            low = ordered[int((len(ordered) - 1) * 0.02)]
            high = ordered[int((len(ordered) - 1) * 0.98)]
            if high == low:
                return [0.0] * len(values)
            return [
                max(-1.0, min(1.0, 2 * (value - low) / (high - low) - 1))
                for value in values
            ]

        x_scores = scaled([point["raw_x"] for point in projected])
        y_scores = scaled([point["raw_y"] for point in projected])
        for point, x_score, y_score in zip(projected, x_scores, y_scores):
            point.pop("raw_x")
            point.pop("raw_y")
            point["x_score"] = round(x_score, 4)
            point["y_score"] = round(y_score, 4)
            point["x"] = round(0.5 + 0.46 * x_score, 4)
            point["y"] = round(0.5 - 0.46 * y_score, 4)
        return projected
