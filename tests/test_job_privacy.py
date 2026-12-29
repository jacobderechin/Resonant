import importlib.util
import os
import shutil
import threading
import wave
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.temporary_audio import clear_abandoned_audio, session_dir
from backend.stems import CLIP_BYTES, RATE, StemService
from backend.vector_store import VectorStore


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="The release requires FFmpeg")
def test_separation_input_is_bounded_before_demucs(tmp_path):
    path = tmp_path / "silent fixture.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, RATE, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(RATE * 4 * 13))
    assert len(StemService._clip(path, 1)) == CLIP_BYTES
    assert len(StemService._clip(path, 11.5)) == RATE * 8 * 1.5
    with pytest.raises(ValueError, match="No decodable audio"):
        StemService._clip(path, 20)


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_LIBRARY_DATA", str(tmp_path))
    monkeypatch.setenv("ML_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "models"))
    with patch.object(VectorStore, "_connect_lance"):
        spec = importlib.util.find_spec("backend.app")
        service = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(service)
    service._model_state = ("ready", None)
    client = TestClient(service.app, base_url="http://127.0.0.1:8765")
    try:
        yield service, client
    finally:
        service.jobs.queue.join()
        client.close()


def test_missing_required_model_prevents_starting_background_jobs(api):
    app, client = api
    with (
        patch.object(app.embedder, "_load", return_value=False),
        patch.object(app.vectors, "_connect_lance"),
        patch.object(app.watchers, "start") as watch,
        patch.object(app.catalog, "resume_interrupted_scans") as resume,
        patch.object(app.catalog, "enqueue_embedding_upgrades") as upgrade,
    ):
        try:
            app.start_background_services()
            app._startup_thread.join(5)
            status = client.get("/api/health?quick=true").json()["components"]["clap"]
            assert status["status"] == "error" and not status["loaded"]
            assert "requires CLAP" in status["error"] and "setup-desktop" in status["error"]
            assert client.get("/api/samples").status_code == 200
            response = client.post("/api/search", json={"query": "test"})
            assert response.status_code == 503 and "retry-after" not in response.headers
        finally:
            app.close_catalog_observer()
        watch.assert_not_called()
        resume.assert_not_called()
        upgrade.assert_not_called()


def upload(client, **extra):
    return client.post(
        "/api/stems/upload", files={"file": ("private.wav", b"fixture", "audio/wav")},
        data={"start_seconds": "31.5", **extra},
    )


def test_missing_model_cannot_be_downloaded_by_stem_requests(api):
    app, client = api
    scratch = session_dir(app.settings.cache_dir)
    original = app.settings.cache_dir / "clip.wav"
    original.write_bytes(b"fixture")
    for response in (
        upload(client),
        upload(client, allow_model_download="true"),
        client.post("/api/stems", json={"path": str(original)}),
    ):
        assert response.status_code == 409
        assert "setup" in response.json()["detail"]
    assert client.post("/api/stems", json={
        "path": str(original), "allow_model_download": True,
    }).status_code == 422
    assert "allow_model_download" not in client.get("/api/openapi.json").text
    assert not list(scratch.iterdir())
    assert app.database.fetch_one("SELECT COUNT(*) FROM jobs")[0] == 0
    assert not app.stems.weights.exists()


@pytest.fixture
def stems_ready(api, monkeypatch):
    app, client = api
    monkeypatch.setattr(StemService, "cached", property(lambda self: True))
    return app, client


def test_missing_package_prevents_upload_even_with_cached_model(stems_ready):
    app, client = stems_ready
    with patch.object(app, "stem_dependencies_installed", return_value=False):
        response = upload(client)
    assert response.status_code == 409
    assert "Python installation" in response.json()["detail"]
    assert not list(session_dir(app.settings.cache_dir).iterdir())


def test_stem_cancellation_before_dispatch(stems_ready):
    app, client = stems_ready
    started = threading.Event()
    release = threading.Event()

    def hold(current):
        started.set()
        assert release.wait(15)
        app.jobs.update(current, status="completed")

    running = app.jobs.create("model-download")
    app.jobs.submit(running, hold)
    scratch = session_dir(app.settings.cache_dir)
    with patch.object(app.embedder, "download") as fetch, patch.object(app.stems, "_run") as run:
        try:
            assert started.wait(5)
            assert client.post(f"/api/jobs/{running}/cancel").status_code == 409
            assert not app.jobs.cancelled(running)
            stem = upload(client).json()["id"]
            assert len(list(scratch.iterdir())) == 1
            model = client.post("/api/models/clap/download").json()["id"]
            for job in (stem, model):
                result = client.post(f"/api/jobs/{job}/cancel")
                assert result.status_code == 202
                assert result.json()["status"] == "cancelled"
            assert not list(scratch.iterdir())
        finally:
            release.set()
            app.jobs.queue.join()
        fetch.assert_not_called()
        run.assert_not_called()


@pytest.mark.parametrize("fail", [True, False])
def test_stem_upload_cleanup_and_original_preservation(stems_ready, fail):
    app, client = stems_ready
    scratch = session_dir(app.settings.cache_dir)
    seen = []

    def separate(path, start, target):
        assert path.read_bytes() == b"fixture"
        assert start == 31.5
        seen.append(path)
        for name in ("vocals", "drums", "bass", "other"):
            (target / (name + ".wav")).write_bytes(b"stem")
            if fail:
                raise ValueError("separation failed")

    with (
        patch.object(app.stems, "_separate", side_effect=separate),
        patch.object(app.stems.search, "search") as search,
    ):
        search.return_value.results = []
        response = upload(client)
        assert response.status_code == 202
        job = response.json()["id"]
        app.jobs.queue.join()
        status = app.get_job(job)
        assert status["status"] == ("failed" if fail else "completed")
        assert not list(scratch.iterdir())
        assert "private.wav" not in str(status)
        assert app.database.fetch_one("SELECT COUNT(*) FROM samples")[0] == 0
        original = app.settings.cache_dir / "original.wav"
        original.write_bytes(b"fixture")
        response = client.post("/api/stems", json={"path": str(original), "start_seconds": 31.5})
        assert response.status_code == 202
        app.jobs.queue.join()
        assert len(seen) == 2 and seen[1] == original
        assert original.read_bytes() == b"fixture"
        assert not list(scratch.iterdir())


def test_crash_recovery_only_cleans_owned_files_from_dead_sessions(tmp_path):
    live = session_dir(tmp_path)
    name = "a" * 32 + ".wav"
    (live / name).touch()
    stale = live.parent / ("98765-" + "b" * 32)
    stems = stale / "stems-abcd"
    stems.mkdir(parents=True)
    (stale / name).touch()
    (stale / "00000000-0000-0000-0000-000000000000.aiff").touch()
    (stems / "bass.wav").touch()
    other = live.parent / "other"
    other.mkdir()
    (other / name).touch()
    with patch("backend.temporary_audio.psutil.pid_exists", side_effect=lambda pid: pid == os.getpid()):
        clear_abandoned_audio(tmp_path)
    assert not stale.exists()
    assert (live / name).exists()
    assert (other / name).exists()


def test_ingestion_recommendations_respect_devices_and_preserve_existing_preferences(api):
    app, client = api
    with (
        patch.object(app, "dependency_status", return_value={"demucs": {}}),
        patch.object(app.catalog, "total_threads", 16),
        patch.object(app, "recommended_cpu_workers", 4),
        patch.object(app, "clap_max_batch_size", 128),
        patch.object(app, "clap_batch_size_for_profile", return_value=96),
        patch.object(app.embedder, "device", "cuda"),
    ):
        url = "/api/settings/ingestion"
        assert client.patch(url, json={"cpu_workers": 2, "clap_batch_size": 96}).status_code == 200
        cfg = app.health()["components"]["ingestion"]
        assert (cfg["recommended_cpu_workers"], cfg["recommended_clap_batch_size"]) == (4, 48)
        assert (cfg["cpu_workers"], cfg["clap_batch_size"]) == (2, 96)
        with patch.object(app.embedder, "device", "cpu"):
            cfg = app.health()["components"]["ingestion"]
            assert (cfg["recommended_cpu_workers"], cfg["recommended_clap_batch_size"]) == (2, 24)
        assert app.database.setting("clap_batch_size") == 96


def test_invalid_ingestion_settings_and_write_failure_are_atomic(api):
    app, client = api
    url = "/api/settings/ingestion"
    with patch.object(app.catalog, "total_threads", 2), patch.object(app, "clap_max_batch_size", 3):
        assert client.patch(url, json={"cpu_workers": 2, "clap_batch_size": 2}).status_code == 200
        assert client.patch(url, json={"cpu_workers": 1, "clap_batch_size": 4}).status_code == 400

        def check():
            assert (app.catalog.cpu_workers, app.catalog.clap_batch_size) == (2, 2)
            assert app.database.setting("ingest_cpu_workers") == 2
            assert app.database.setting("clap_batch_size") == 2

        check()
        save = app.database.set_setting

        def fail_second(key, value):
            if key == "clap_batch_size":
                raise OSError("write error")
            save(key, value)

        with patch.object(app.database, "set_setting", side_effect=fail_second), pytest.raises(OSError):
            app.patch_ingestion_settings(app.IngestionSettingsPatch(cpu_workers=1, clap_batch_size=1))
        check()
