from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch

import lancedb
import pytest

from backend import vector_store as vs
from backend.database import Database, utcnow


def append(store, name):
    store.replace_samples([name], [dict(
        vector_id=name, sample_id=name, vector=[1., float(ord(name) - ord("a"))],
        start_seconds=0, end_seconds=1, kind="summary", model_version=vs.MODEL_VERSION,
    )], delete_sample_ids=[])


@pytest.fixture
def store(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.sqlite3")
    now = utcnow()
    db.executemany(
        "INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at) VALUES(?,?,?,'.wav',?,?)",
        [(s, s, s, now, now) for s in "abcdef"],
    )
    lance = lancedb.connect("memory://", read_consistency_interval=timedelta(0))
    monkeypatch.setattr(lancedb, "connect", lambda *a, **kw: lance)
    monkeypatch.setattr(vs, "_COMPACT_FRAGMENTS", 4)
    result = vs.VectorStore(tmp_path / "vectors", db)
    for name in "abcd":
        append(result, name)
    result._last_activity -= 120
    return result


def test_compaction_preserves_vectors_and_checkpoints_new_version(store):
    before = store._state.copy()
    table = store._table
    assert table.stats()["fragment_stats"]["num_fragments"] == 4
    with patch.object(table, "optimize", wraps=table.optimize) as optimize:
        assert store._maintain_if_idle()
        optimize.assert_called_once_with(cleanup_older_than=timedelta(days=14), delete_unverified=False)
        assert not store._maintain_if_idle()
    assert table.stats()["fragment_stats"]["num_fragments"] == 1
    assert table.version > before["version"]
    assert store.database.setting(store._CACHE_KEY) == {**before, "version": table.version}
    with patch.object(vs.VectorStore, "_rebuild_lance", side_effect=AssertionError("unexpected rebuild")):
        reopened = vs.VectorStore(store.path, store.database)
    assert reopened.backend == "lancedb", reopened.error
    assert [r["sample_id"] for r in reopened.search([1., 0.])] == list("abcd")
    append(reopened, "e")
    assert reopened._state["revision"] == before["revision"] + 1
    assert reopened._table.count_rows() == 5


def test_skip_recent_activity_jobs_busy_index_and_low_disk(store):
    now = utcnow()
    with store._lock:
        assert not store._maintain_if_idle()
    store.search([1., 0.])
    assert not store._maintain_if_idle()
    store._last_activity -= 120
    store.database.execute(
        """INSERT INTO jobs(id,kind,status,progress,message,payload_json,cancel_requested,created_at,updated_at)
           VALUES('j','scan','running',0,'','{}',0,?,?)""", (now, now)
    )
    assert not store._maintain_if_idle()
    store.database.execute("UPDATE jobs SET status='completed' WHERE id='j'")
    with patch.object(vs.shutil, "disk_usage", return_value=SimpleNamespace(free=1)) as space:
        assert not store._maintain_if_idle()
        space.assert_called_once_with(store.path)
    assert store._table.version == 4
    append(store, "e")
    store._last_activity -= 120
    with patch.object(vs, "_COMPACT_FRAGMENTS", 128):
        assert not store._maintain_if_idle()
    assert store._table.version == 5


def test_concurrent_sqlite_commit_waits_for_compaction_and_catches_up(store):
    entered, release, committed = Event(), Event(), Event()
    optimize, publish = store._table.optimize, store._publish

    def hold(**kwargs):
        entered.set()
        assert release.wait(10)
        optimize(**kwargs)

    def mirror(*args):
        committed.set()
        publish(*args)

    with (
        patch.object(store._table, "optimize", side_effect=hold),
        patch.object(store, "_publish", side_effect=mirror),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        task = pool.submit(store._maintain_if_idle)
        try:
            assert entered.wait(5)
            writer = pool.submit(append, store, "e")
            assert committed.wait(5)
            assert not writer.done()
            assert {r["sample_id"] for r in store.search([1., 0.])} == set("abcde")
        finally:
            release.set()
        assert task.result(timeout=5)
        writer.result(timeout=5)
    assert store.backend == "lancedb", store.error
    assert store.database.setting(store._CACHE_KEY) == store._table_state(store.revision)
    assert store._state["rows"] == 5


def test_compaction_failure_before_write_keeps_healthy_index(store):
    with patch.object(store._table, "optimize", side_effect=OSError("disk full")) as optimize:
        assert not store._maintain_if_idle()
        assert not store._maintain_if_idle()
        optimize.assert_called_once()
    assert store.backend == "lancedb"
    assert store._state == store._table_state(store.revision)


@pytest.mark.parametrize("error", [False, True])
def test_partial_maintenance_never_checkpoints_damaged_index(store, error):
    before = store._state.copy()

    def partial(**kwargs):
        store._table.delete("sample_id='a'")
        if error:
            raise OSError("interrupted")

    with patch.object(store._table, "optimize", side_effect=partial):
        assert not store._maintain_if_idle()
    assert store.backend == "sqlite-fallback"
    assert store.database.setting(store._CACHE_KEY) == before
    assert {r["sample_id"] for r in store.search([1., 0.])} == set("abcd")
    reopened = vs.VectorStore(store.path, store.database)
    assert reopened.backend == "lancedb" and reopened._table.count_rows() == 4


def test_background_maintenance_starts_once_and_stops(store, monkeypatch):
    checked = Event()
    monkeypatch.setattr(vs, "_IDLE_SECONDS", .01)
    with patch.object(store, "_maintain_if_idle", side_effect=checked.set):
        store.start_maintenance()
        try:
            thread = store._maintenance
            store.start_maintenance()
            assert checked.wait(5) and store._maintenance is thread
        finally:
            store.stop_maintenance()
        assert not thread.is_alive()
