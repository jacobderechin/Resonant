import importlib.util
import sqlite3
from unittest.mock import patch

import pytest

from backend.catalog import Catalog
from backend.database import Database, SCHEMA, utcnow
from backend.vector_store import VectorStore


def insert_samples(conn, count):
    now = utcnow()
    conn.executemany(
        """INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at)
           VALUES(?,?,?,'.wav',?,?)""",
        [(str(i), f"hash-{i}", f"tone {i}", now, now) for i in range(count)],
    )


def test_document_migration_preserves_valid_rows_and_removes_duplicates(tmp_path):
    path = tmp_path / "legacy.db"
    legacy = sqlite3.connect(path)
    try:
        legacy.executescript(SCHEMA)
        insert_samples(legacy, 2)
        legacy.executemany(
            "INSERT INTO sample_search(rowid,sample_id,filename) VALUES(?,?,?)",
            [(11, "0", "stale"), (15, "0", "latest"), (23, "gone", "orphan")],
        )
        legacy.commit()
    finally:
        legacy.close()
    db = Database(path)
    catalog = Catalog(db, None, None, None)

    def docs():
        return [tuple(row) for row in db.fetch_all(
            "SELECT rowid,sample_id,filename FROM sample_search ORDER BY rowid"
        )]

    assert docs() == [(15, "0", "latest")]
    catalog._rebuild_search_documents(["0", "1"])
    assert docs() == [(15, "0", "tone 0"), (16, "1", "tone 1")]
    assert not db.fetch_all("SELECT 1 FROM sample_search WHERE sample_search MATCH 'latest'")
    assert len(db.fetch_all("SELECT 1 FROM sample_search WHERE sample_search MATCH 'tone'")) == 2
    with pytest.raises(RuntimeError):
        with db.connection() as conn:
            conn.execute("UPDATE samples SET name='rollback' WHERE id='0'")
            catalog._rebuild_search_documents(["0"])
            conn.execute("DELETE FROM samples WHERE id='1'")
            raise RuntimeError("rollback")
    db = Database(path)
    assert docs() == [(15, "0", "tone 0"), (16, "1", "tone 1")]
    db.execute("DELETE FROM samples WHERE id='0'")
    assert docs() == [(16, "1", "tone 1")]
    assert not db.fetch_all("PRAGMA foreign_key_check")


def test_document_edit_avoids_a_full_scan(tmp_path):
    db = Database(tmp_path / "fixture.db")
    catalog = Catalog(db, None, None, None)
    with db.connection() as conn:
        insert_samples(conn, 3000)
        catalog._rebuild_search_documents([str(i) for i in range(3000)])
    with db.connection() as conn:
        conn.set_progress_handler(lambda: 1, 20_000)
        try:
            conn.execute("UPDATE samples SET name='replacement' WHERE id='7'")
            catalog._rebuild_search_documents(["7"])
        finally:
            conn.set_progress_handler(None, 0)
    assert db.fetch_one("SELECT COUNT(*) FROM sample_search")[0] == 3000
    assert db.fetch_one("SELECT sample_id FROM sample_search WHERE sample_search MATCH 'replacement'")[0] == "7"


def test_observer_changes_only_after_commit_and_resets_after_restart(tmp_path):
    db = Database(tmp_path / "fixture.db")
    assert db.change_token() is None
    db.start_observing()
    try:
        before = db.change_token()
        with pytest.raises(RuntimeError):
            with db.connection() as conn:
                insert_samples(conn, 1)
                raise RuntimeError("rollback")
        assert db.change_token() == before
        with db.connection() as conn:
            insert_samples(conn, 1)
            assert db.change_token() == before
        after = db.change_token()
        assert after != before
        assert db.fetch_one("SELECT count(*) FROM samples")[0] == 1
        assert db.change_token() == after
        db.execute("UPDATE samples SET notes='metadata only' WHERE id='0'")
        edited = db.change_token()
        assert edited != after
        db.stop_observing()
        db.start_observing()
        assert db.change_token() != edited
    finally:
        db.stop_observing()
    assert db.change_token() is None


def test_api_pages_use_one_connection_and_keep_path_ordering(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_LIBRARY_DATA", str(tmp_path))
    monkeypatch.setenv("ML_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "models"))
    with patch.object(VectorStore, "_connect_lance"):
        spec = importlib.util.find_spec("backend.app")
        api = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(api)
    db = api.database
    now = utcnow()
    with db.connection() as conn:
        insert_samples(conn, 100)
        conn.execute("INSERT INTO library_roots(id,path,name,created_at) VALUES('r','p','n',?)", (now,))
        conn.executemany(
            """INSERT INTO file_locations(id,sample_id,root_id,path,normalized_path,
               file_size,modified_ns,content_hash,status,last_seen_at)
               VALUES(?,'0','r',?,?,100,200,?,?,?)""",
            [(name, name, name, digest, status, now) for name, digest, status in [
                ("b", "other", "online"), ("c", "hash-0", "offline"),
                ("e", "hash-0", "online"), ("d", "hash-0", "online"),
            ]],
        )
        conn.executemany(
            "INSERT INTO collection_samples VALUES('favorites',?,?)",
            [(str(i), 100 - i) for i in range(100)],
        )
    for i in range(4):
        api.jobs.create("scan", payload={"position": i})

    def call_once(fn, *args, **kwargs):
        with patch.object(db, "_connect", wraps=db._connect) as connect:
            result = fn(*args, **kwargs)
        assert connect.call_count == 1
        return result

    with patch.object(db, "fetch_all", wraps=db.fetch_all) as fetch:
        page = call_once(api.list_samples, key=None, bpm_min=None, bpm_max=None, bpm_bin=None, seed=None)
        assert fetch.call_count == 2
    assert len(page["items"]) == page["total"] == 100
    assert page["items"][0]["all_paths"] == ["d", "e", "c", "b"]
    assert page["items"][1]["all_paths"] == []
    assert page["items"][0] == api.catalog.get_sample("0")
    assert call_once(api.list_collections)[0]["sample_ids"] == [str(i) for i in reversed(range(100))]
    detail = call_once(api.collection_detail, "favorites", limit=100)
    assert detail["items"][-1] == page["items"][0]
    jobs = call_once(api.list_jobs)
    assert len(jobs) == 4
    assert jobs == [api.get_job(item["id"]) for item in jobs]
    call_once(api.facets)
