from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import importlib.util
from pathlib import Path
from threading import Event
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from backend.database import Database, utcnow
from backend.vector_store import MODEL_VERSION, VectorStore


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_LIBRARY_DATA", str(tmp_path / "catalog"))
    monkeypatch.setenv("ML_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "models"))
    spec = importlib.util.find_spec("backend.app")
    service = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(service)
    service._model_state = ("ready", None)
    client = TestClient(service.app, base_url="http://127.0.0.1:8765")
    try:
        yield service, client
    finally:
        service.jobs.queue.join()
        service.vectors.wait_for_recovery()
        client.close()


def test_resume_survives_restart_and_long_history(api, tmp_path):
    service, client = api
    root_id = service.catalog.add_root(str(tmp_path))["id"]
    paused = service.jobs.create("scan", root_id=root_id)
    assert client.post(f"/api/jobs/{paused}/pause").json()["status"] == "paused"
    for index in range(30):
        done = service.jobs.create("scan")
        service.jobs.update(done, status="completed", message=f"Completed {index}")
    Database(service.database.path)
    assert len(client.get("/api/jobs?limit=25").json()) == 25
    jobs = client.get("/api/jobs?limit=25&include_active=true").json()
    assert len(jobs) == 26
    assert [job["id"] for job in jobs if job["status"] == "paused"] == [paused]
    with patch.object(service.catalog, "_scan") as scan:
        assert client.post(f"/api/jobs/{paused}/resume").status_code == 202
        service.jobs.queue.join()
        scan.assert_called_once_with(paused, root_id)


def test_drag_resolves_verified_copy_and_rejects_stale_paths(api, tmp_path, monkeypatch):
    service, client = api
    token = "a" * 32
    monkeypatch.setenv("RESONANT_LAUNCH_TOKEN", token)
    folder = tmp_path / "linked"
    folder.mkdir()
    root_id = service.catalog.add_root(str(folder))["id"]
    db = service.database
    now = utcnow()
    db.execute("INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at) "
               "VALUES('sample','hash','clip','.wav',?,?)", (now, now))
    first, second = folder / "a.wav", folder / "b.wav"
    for path in (first, second):
        path.write_bytes(b"fixture")
        stat = path.stat()
        db.execute(
            """INSERT INTO file_locations(id,sample_id,root_id,path,normalized_path,
               file_size,modified_ns,content_hash,status,last_seen_at)
               VALUES(?,'sample',?,?,?,?,?,'hash','online',?)""",
            (path.name, root_id, str(path), str(path), stat.st_size, stat.st_mtime_ns, now),
        )
    first.write_bytes(b"replaced file")
    response = client.get("/api/samples/sample/drag-path")
    assert response.status_code == 200
    assert Path(response.json()["path"]) == second
    assert response.headers["X-Resonant-Instance"] == token
    assert response.headers["Cache-Control"] == "no-store"
    second.unlink()
    assert client.get("/api/samples/sample/drag-path").status_code == 404
    assert client.get("/api/samples/unknown/drag-path").status_code == 404


def test_library_available_while_clap_loads(api, tmp_path):
    service, client = api
    entered, release = Event(), Event()
    service.database.set_setting("ingest_cpu_workers", 1)
    service.database.set_setting("clap_batch_size", 96)

    def load():
        entered.set()
        assert release.wait(10)
        service.embedder._model = object()
        return True

    with (
        patch.object(service.embedder, "_load", side_effect=load) as loader,
        patch.object(service.vectors, "_connect_lance"),
        patch.object(service.watchers, "start") as watch,
        patch.object(service.watchers, "ensure_root") as add,
        patch.object(service.catalog, "resume_interrupted_scans") as resume,
        patch.object(service.catalog, "enqueue_embedding_upgrades") as upgrade,
        patch.object(service.ollama, "health", return_value={"available": False, "models": []}) as probe,
        patch("backend.system.torch_device_details", return_value={}) as details,
        patch("backend.vector_store.cached_snapshot") as cached,
        patch.object(service, "clap_vram_signature", return_value=None),
    ):
        try:
            service.start_background_services()
            assert entered.wait(5)
            service.start_background_services()
            assert client.get("/api/instance").status_code == 200
            health = client.get("/api/health?quick=true").json()
            assert health["catalog_revision"]
            assert health["components"]["clap"]["status"] == "loading"
            assert not health["components"]["ingestion"]["available"]
            assert not health["components"]["ollama"]["checked"]
            probe.assert_not_called()
            assert client.get("/api/models").json()["clap"]["status"] == "loading"
            probe.assert_called_once()
            details.assert_not_called()
            cached.assert_not_called()
            assert client.get("/api/samples").json()["total"] == 0
            assert client.get("/api/collections").status_code == 200
            for method, path in (
                ("post", "search"), ("post", "search/reference"), ("post", "chat"),
                ("get", "map"), ("post", "samples/import"), ("post", "stems"),
                ("post", "stems/upload"), ("post", "collections/from-search"),
                ("post", "collections/from-reference"), ("post", "models/clap/download"),
                ("post", "roots"), ("post", "roots/r/scan"), ("delete", "roots/r"),
                ("post", "jobs/j/resume"), ("patch", "settings/ingestion"),
            ):
                response = client.request(method, f"/api/{path}")
                assert response.status_code == 503, path
                assert response.headers["retry-after"] == "1"
            assert client.post("/api/roots", json={"path": str(tmp_path)}).status_code == 503
            assert client.post("/api/samples/import", files={"file": ("clip.wav", b"test")}).status_code == 503
            assert not (service.settings.cache_dir / "imports").exists()
            assert client.get("/api/jobs").json() == []
            assert client.get("/api/roots").json() == []
            for action in (watch, add, resume, upgrade):
                action.assert_not_called()
            release.set()
            service._startup_thread.join(5)
            components = client.get("/api/health?quick=true").json()["components"]
            assert components["clap"]["status"] == "ready" and components["clap"]["loaded"]
            assert components["ingestion"]["cpu_workers"] == 1
            assert components["ingestion"]["clap_batch_size"] == 24
            assert service.database.setting("clap_batch_size") == 96
            assert client.patch("/api/settings/ingestion", json={"cpu_workers": 1}).status_code == 200
            for action in (loader, watch, resume, upgrade):
                action.assert_called_once()
        finally:
            release.set()
            service.close_catalog_observer()


def test_closing_during_model_load_does_not_start_background_jobs(api):
    service, _ = api
    entered, release = Event(), Event()

    def load():
        entered.set()
        assert release.wait(10)
        return True

    with (
        patch.object(service.embedder, "_load", side_effect=load),
        patch.object(service.vectors, "start_recovery") as mirror,
        patch.object(service.watchers, "start") as watch,
        patch.object(service.catalog, "resume_interrupted_scans") as resume,
        patch.object(service.catalog, "enqueue_embedding_upgrades") as upgrade,
        patch.object(service.vectors, "start_maintenance") as maintain,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        service.start_background_services()
        assert entered.wait(5)
        closing = pool.submit(service.close_catalog_observer)
        try:
            assert service._stopping.wait(5)
        finally:
            release.set()
        closing.result(timeout=5)
        assert not service._startup_thread.is_alive()
        assert service.database.change_token() is None
        for action in (mirror, watch, resume, upgrade, maintain):
            action.assert_not_called()


def test_startup_is_ready_during_mirror_recovery(api):
    service, client = api
    entered, release = Event(), Event()

    def block():
        entered.set()
        release.wait(10)

    with (
        patch.object(service.embedder, "_load", return_value=True),
        patch.object(service.watchers, "start"),
        patch.object(service.vectors, "_connect_lance", side_effect=block),
    ):
        try:
            service.start_background_services()
            assert entered.wait(5) and service.vectors.recovering
            assert client.get("/api/instance").status_code == 200
            assert client.get("/api/samples").json()["total"] == 0
        finally:
            release.set()
            service.close_catalog_observer()
    assert not service.vectors.recovering


def test_concurrent_commit_survives_recovery_snapshot(tmp_path):
    import lancedb

    db = Database(tmp_path / "db.sqlite")
    now = utcnow()
    db.executemany("INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at) "
                   "VALUES(?,?,?,'.wav',?,?)", [(s, s, s, now, now) for s in ("a", "b")])
    store = VectorStore(tmp_path / "vectors", db, defer_lance=True)
    lance = lancedb.connect("memory://", read_consistency_interval=timedelta(0))
    entered, release, committed = Event(), Event(), Event()
    create = lance.create_table
    publish = store._publish

    def write(name):
        store.upsert(vector_id=name, sample_id=name, vector=[1., 0.], kind="summary",
                     start_seconds=0, end_seconds=1, model_version=MODEL_VERSION)

    def slow_create(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return create(*args, **kwargs)

    def published(*args, **kwargs):
        committed.set()
        return publish(*args, **kwargs)

    write("a")
    with (
        patch("lancedb.connect", return_value=lance),
        patch.object(lance, "create_table", side_effect=slow_create),
        patch.object(store, "_publish", side_effect=published),
        ThreadPoolExecutor(max_workers=1) as writer,
    ):
        try:
            store.start_recovery()
            assert entered.wait(5)
            future = writer.submit(write, "b")
            assert committed.wait(5)
            assert {row["sample_id"] for row in store.search([1., 0.])} == {"a", "b"}
        finally:
            release.set()
            store.wait_for_recovery()
        future.result(5)
    assert store.backend == "lancedb", store.error
    assert store._table.count_rows() == 2
    assert store._state["revision"] == store.revision
