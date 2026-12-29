from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from threading import Event, Lock
from unittest.mock import Mock, patch

import lancedb
import pytest

from backend.audio import AudioFeatures
from backend.catalog import Catalog, FileCandidate, PreparedFile
from backend.database import Database
from backend.schemas import SamplePatch
from backend.vector_store import VECTOR_DIMENSIONS, VectorStore


def test_commit_holds_lock_but_synchronous_publication_allows_another_writer(tmp_path):
    db = Database(tmp_path / "catalog.sqlite3")
    lock = Lock()
    publishing, release = Event(), Event()
    statements = []
    published = []

    def publish():
        assert not lock.locked()
        assert db.setting("version") == 1
        publishing.set()
        assert release.wait(10)
        published.append(1)

    def write():
        with db.connection(lock=lock) as outer:
            outer.set_trace_callback(lambda sql: statements.append((sql, lock.locked())))
            with db.connection() as nested:
                assert nested is outer
                db.set_setting("version", 1)
                db.after_commit(publish)
            assert not publishing.is_set()
            db.after_commit(lambda: published.append(2))

    def concurrent_write():
        with db.connection(lock=lock):
            assert db.setting("version") == 1
            db.set_setting("version", 2)

    with ThreadPoolExecutor(max_workers=2) as pool:
        writer = pool.submit(write)
        try:
            assert publishing.wait(5)
            assert ("COMMIT", True) in statements
            pool.submit(concurrent_write).result(timeout=5)
            assert not writer.done()
        finally:
            release.set()
        writer.result(timeout=5)
    assert published == [1, 2]
    assert db.setting("version") == 2


def test_rollback_releases_lock_and_discards_nested_publication(tmp_path):
    db = Database(tmp_path / "catalog.sqlite3")
    lock = Lock()
    publish = Mock()
    with pytest.raises(RuntimeError, match="abort"):
        with db.connection(lock=lock):
            with db.connection():
                db.set_setting("version", 1)
                db.after_commit(publish)
            raise RuntimeError("abort")
    assert not lock.locked()
    assert db.setting("version") is None
    with db.connection(lock=lock):
        db.set_setting("version", 2)
    publish.assert_not_called()


def test_blocked_lance_append_allows_edits_and_does_not_resurrect_deleted_root(tmp_path):
    db = Database(tmp_path / "catalog.sqlite3")
    lance = lancedb.connect("memory://", read_consistency_interval=timedelta(0))
    with patch("lancedb.connect", return_value=lance):
        store = VectorStore(tmp_path / "vectors", db)
    vector = [1.0] + [0.0] * (VECTOR_DIMENSIONS - 1)
    embedder = Mock()
    embedder._load.return_value = True
    embedder.audio_batch.return_value = [vector]
    catalog = Catalog(db, store, embedder, None, cpu_workers=1)

    def prepare(name):
        folder = tmp_path / name
        folder.mkdir()
        root_id = catalog.add_root(str(folder))["id"]
        path = folder / "clip.wav"
        path.touch()
        prepared = PreparedFile(
            FileCandidate.from_stat(path, path.stat()), name, AudioFeatures(duration=0.25)
        )
        work = catalog._persist_prepared(root_id, prepared)
        return root_id, replace(work, acoustic_vector=vector)

    def results():
        return {row["sample_id"] for row in store.search(vector)}

    _, keep = prepare("keep")
    root_id, remove = prepare("remove")
    catalog._embed_batch([keep])
    assert store.backend == "lancedb", store.error
    appended, deletion_committed, release = Event(), Event(), Event()
    add, publish = store._table.add, store._publish

    def blocked_add(rows):
        result = add(rows)
        appended.set()
        assert release.wait(15)
        return result

    def observe_publish(revision, deletes, rows):
        if deletes:
            deletion_committed.set()
        return publish(revision, deletes, rows)

    with (
        patch.object(store._table, "add", side_effect=blocked_add),
        patch.object(store, "_publish", side_effect=observe_publish),
        ThreadPoolExecutor(max_workers=3) as pool,
    ):
        ingest = pool.submit(catalog._embed_batch, [remove])
        try:
            assert appended.wait(5)
            assert results() == {keep.sample_id, remove.sample_id}
            edit = pool.submit(catalog.patch_sample, keep.sample_id, SamplePatch(notes="edited"))
            assert edit.result(timeout=5)["notes"] == "edited"
            deletion = pool.submit(catalog.delete_root, root_id)
            assert deletion_committed.wait(5)
            assert catalog.get_sample(remove.sample_id) is None
            assert results() == {keep.sample_id}
            assert not ingest.done() and not deletion.done()
        finally:
            release.set()
        ingest.result(timeout=5)
        deletion.result(timeout=5)
    assert store.backend == "lancedb", store.error
    assert store._state == db.setting(store._CACHE_KEY) == store._table_state(store.revision)
    assert store._table.count_rows() == 2
    assert results() == {keep.sample_id}
    assert catalog.get_sample(keep.sample_id)["notes"] == "edited"
