from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import os
import time
import wave

import pytest

from backend import analysis_pool as ap
from backend.catalog import Catalog, FileCandidate, JobRunner
from backend.database import Database
from backend.vector_store import VectorStore


@pytest.fixture
def pool(monkeypatch):
    monkeypatch.setattr(ap, "system_cpu_counts", lambda: (8, 16))
    monkeypatch.setattr(ap.psutil, "virtual_memory", lambda: SimpleNamespace(available=16 * 1024**3))
    instance = ap.AnalysisPool()
    try:
        yield instance
    finally:
        instance.close()


def test_memory_cpu_device_and_manual_limits(pool, monkeypatch):
    assert ap.recommended_workers("cuda") == 4
    assert ap.recommended_workers("cpu") == 2
    for requested, count, expected in [(1, 999, 1), (4, 0, 2), (2, 511, 2)]:
        with pool.executor(requested, count, "cuda") as (ex, size):
            assert size == expected and pool.active == ("thread", expected)
            assert ex.submit(os.getpid).result() == os.getpid()
    monkeypatch.setattr(ap.psutil, "virtual_memory", lambda: SimpleNamespace(available=2 * 1024**3))
    assert ap.recommended_workers("cuda") == 1
    with pool.executor(4, 10000, "cuda") as (ex, _):
        assert ex.submit(os.getpid).result() == os.getpid()
    assert pool.active is None


def test_setup_failure_uses_threads(pool):
    with patch.object(ap._Workers, "start", side_effect=OSError("cannot create job")):
        with pool.executor(4, 999, "cuda") as (ex, size):
            assert size == 2
            assert ex.submit(os.getpid).result() == os.getpid()


def test_real_spawn_reuse_release_and_idle_retirement(pool, monkeypatch):
    monkeypatch.setattr(ap, "_IDLE_SECONDS", .5)
    with pool.executor(2, 1000, "cpu") as (one, _):
        assert pool.active == ("process", 2)
        assert one.submit(os.getpid).result(timeout=15) != os.getpid()
        assert one.submit(os.getenv, "OPENBLAS_NUM_THREADS").result(timeout=15) == "1"
    with pool.executor(2, 1000, "cpu") as (two, _):
        assert one is two
    deadline = time.monotonic() + 5
    while pool._workers is not None and time.monotonic() < deadline:
        time.sleep(.05)
    assert pool._workers is None
    pool.close()
    with pytest.raises(RuntimeError, match="stopped"):
        with pool.executor(2, 1000, "cpu"):
            pytest.fail("closed pool started new work")


def test_broken_worker_fails_scan_without_replaying_decoder(pool):
    with pytest.raises(RuntimeError, match="Retry the scan") as failure:
        with pool.executor(2, 1000, "cpu") as (ex, _):
            assert pool.active == ("process", 2)
            if not isinstance(ex, ap.ProcessPoolExecutor):
                pytest.fail("worker not isolated")
            ex.submit(os._exit, 1).result(timeout=20)
    assert isinstance(failure.value.__cause__, BrokenProcessPool)
    assert pool._workers is None
    with pool.executor(2, 1000, "cpu") as (fresh, _):
        assert fresh.submit(os.getpid).result(timeout=15) != os.getpid()


def write_clip(path: Path, frames: int):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10" * frames)


@pytest.mark.parametrize("action", ["paused", "cancelled"])
def test_process_scan_stops_and_reuses_only_committed_files(pool, tmp_path, monkeypatch, action):
    monkeypatch.setattr(ap, "MIN_PROCESS_FILES", 3)
    root = tmp_path / "clips"
    root.mkdir()
    for i in range(72):
        write_clip(root / f"{i}.wav", 4400 + i)
    db = Database(tmp_path / "db.sqlite3")
    with patch.object(VectorStore, "_connect_lance"), patch.object(JobRunner, "_run"):
        vectors = VectorStore(tmp_path / "vectors", db)
        jobs = JobRunner(db)
    embedder = Mock(device="cpu")
    embedder._load.return_value = True
    embedder.audio_arrays_batch.side_effect = lambda clips: [[1.] + [0.] * 511 for _ in clips]
    lib = Catalog(db, vectors, embedder, jobs, cpu_workers=2)
    lib.analysis_pool = pool
    rid = lib.add_root(str(root))["id"]
    job = jobs.create("scan", root_id=rid)

    def stop_after_commit(_):
        if db.fetch_one("select count(*) from samples")[0]:
            return action == "cancelled", action == "paused"
        return False, False

    try:
        with patch("backend.catalog._CONTROL_INTERVAL", 0), patch.object(
            jobs, "scan_control", side_effect=stop_after_commit,
        ):
            lib._scan(job, rid)
        row = db.fetch_one("select status,payload_json from jobs where id=?", (job,))
        assert row[0] == action
        assert json.loads(row[1])["analysis_mode"] == "process"
        ready = db.fetch_one("select count(*) from samples where analysis_status='ready'")[0]
        assert 0 < ready < 72
        if action == "paused":
            lib.resume_scan(job)
        else:
            job = jobs.create("scan", root_id=rid)
        lib._scan(job, rid)
        row = db.fetch_one("select status,payload_json from jobs where id=?", (job,))
        assert row[0] == "completed"
        assert json.loads(row[1])["cached"] == ready
        assert db.fetch_one("select count(*) from samples where analysis_status='ready'")[0] == 72
        assert db.fetch_one("select count(*) from analysis_revisions")[0] == 72

        file = root / "0.wav"
        old = FileCandidate.from_stat(file, file.stat())
        write_clip(file, 8600)
        with pool.executor(2, 1000, "cpu") as (ex, _):
            with pytest.raises(OSError, match="changed"):
                ex.submit(Catalog._prepare_candidate, old).result(timeout=20)
    finally:
        lib._embedding_pool.shutdown()
        lib._storage_pool.shutdown()
