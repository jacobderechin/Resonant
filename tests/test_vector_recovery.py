from __future__ import annotations

import sqlite3
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from backend.database import Database, utcnow
from backend.vector_store import ACOUSTIC_MODEL_VERSION, MODEL_VERSION, VectorStore


def vector(sample_id, x=1, *, version=MODEL_VERSION, key=None):
    return dict(
        vector_id=key or f"{sample_id}:{version}",
        sample_id=sample_id,
        vector=[float(x), 0.0],
        start_seconds=0.0,
        end_seconds=1.0,
        kind="summary",
        model_version=version,
    )


class VectorRecoveryTest(unittest.TestCase):
    def setUp(self):
        import lancedb

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.db = Database(self.path / "catalog.sqlite3")
        now = utcnow()
        self.db.executemany(
            """INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at)
               VALUES(?,?,?,?,?,?)""",
            [(name, name, name, ".wav", now, now) for name in ("a", "b", "c")],
        )
        self.lance = lancedb.connect("memory://", read_consistency_interval=timedelta(0))

    def open_store(self):
        with patch("lancedb.connect", return_value=self.lance):
            return VectorStore(self.path / "vectors", self.db)

    def results(self, store, version=MODEL_VERSION):
        rows = store.search([1.0, 0.0], model_version=version)
        self.assertEqual(len({row["vector_id"] for row in rows}), len(rows))
        self.assertTrue(all("vector" not in row for row in rows))
        return {row["sample_id"]: row["score"] for row in rows}

    def test_fallback_rows_survive_lance_recovery_and_new_ingestion(self):
        with patch("lancedb.connect", side_effect=OSError("unavailable")):
            offline = VectorStore(self.path / "vectors", self.db)
        self.assertEqual(offline.backend, "sqlite-fallback")
        offline.replace_samples(["a"], [vector("a"), vector("a", -1, version=ACOUSTIC_MODEL_VERSION)])
        store = self.open_store()
        self.assertEqual(store.backend, "lancedb", store.error)
        store.upsert(**vector("b", -1))
        self.assertEqual(self.results(store), {"a": 1, "b": -1})
        self.assertEqual(self.results(store, ACOUSTIC_MODEL_VERSION), {"a": -1})
        with patch.object(self.lance, "create_table", side_effect=AssertionError("unexpected rebuild")):
            restarted = self.open_store()
        self.assertEqual(restarted.backend, "lancedb", restarted.error)
        self.assertEqual(restarted.revision, store.revision)
        self.assertEqual(self.results(restarted), {"a": 1, "b": -1})

    def test_partial_and_equal_count_stale_tables_rebuild_from_sqlite(self):
        store = self.open_store()
        store.replace_samples(["a", "b"], [vector("a"), vector("b", -1)])
        revision = store.revision
        store._table.delete("sample_id='a'")
        self.assertEqual(self.results(store), {"a": 1, "b": -1})
        recovered = self.open_store()
        self.assertEqual(recovered.backend, "lancedb", recovered.error)
        self.assertEqual(recovered._table.count_rows(), 2)
        recovered._table.update(where="sample_id='a'", values={"sample_id": "c"})
        self.assertEqual(recovered._table.count_rows(), 2)
        repaired = self.open_store()
        self.assertEqual(repaired.backend, "lancedb", repaired.error)
        self.assertEqual(self.results(repaired), {"a": 1, "b": -1})
        self.assertEqual(repaired.revision, revision)

    def test_missing_table_and_rebuild_failure_are_recoverable(self):
        import lancedb

        store = self.open_store()
        store.upsert(**vector("a"))
        self.lance = lancedb.connect("memory://", read_consistency_interval=timedelta(0))
        with patch.object(self.lance, "create_table", side_effect=OSError("read only")):
            failing = self.open_store()
        self.assertEqual(failing.backend, "sqlite-fallback")
        self.assertIn("read only", failing.error)
        self.assertEqual(self.results(failing), {"a": 1})
        failing.upsert(**vector("c"))
        restored = self.open_store()
        self.assertEqual(restored.backend, "lancedb", restored.error)
        self.assertEqual(self.results(restored), {"a": 1, "c": 1})

    def test_outer_rollback_never_modifies_the_live_index(self):
        store = self.open_store()
        store.upsert(**vector("a"))
        old_revision, old_version = store.revision, store._table.version
        with self.assertRaisesRegex(RuntimeError, "abort catalog write"):
            with self.db.connection():
                store.delete_samples(["a"])
                store.upsert(**vector("b"))
                self.assertEqual(self.results(store), {"b": 1})
                self.assertEqual(store._table.version, old_version)
                raise RuntimeError("abort catalog write")
        self.assertEqual(store._table.version, old_version)
        self.assertEqual(store.revision, old_revision)
        self.assertEqual(self.results(store), {"a": 1})
        self.assertEqual(self.results(self.open_store()), {"a": 1})

    def test_partial_lance_write_does_not_roll_back_metadata_or_vectors(self):
        store = self.open_store()
        store.upsert(**vector("a"))
        with patch.object(store._table, "add", side_effect=OSError("disk full")):
            with self.db.connection() as conn:
                store.replace_samples(["a"], [vector("a", -1)])
                conn.execute("UPDATE samples SET notes='committed' WHERE id='a'")
        self.assertEqual(store.backend, "sqlite-fallback")
        self.assertIn("disk full", store.error)
        self.assertEqual(self.db.fetch_one("SELECT notes FROM samples WHERE id='a'")[0], "committed")
        self.assertEqual(self.results(store), {"a": -1})
        store.upsert(**vector("b"))
        restarted = self.open_store()
        self.assertEqual(restarted.backend, "lancedb", restarted.error)
        self.assertEqual(self.results(restarted), {"a": -1, "b": 1})

    def test_interruption_after_sqlite_commit_and_out_of_order_callbacks(self):
        store = self.open_store()
        store.upsert(**vector("a"))
        with patch.object(store, "_publish"):
            store.upsert(**vector("a", -1))
        self.assertEqual(self.results(store), {"a": -1})
        store = self.open_store()
        self.assertEqual(self.results(store), {"a": -1})
        callbacks = []
        with patch.object(self.db, "after_commit", side_effect=callbacks.append):
            store.upsert(**vector("b"))
            store.delete_samples(["a"])
        for callback in reversed(callbacks):
            callback()
        self.assertEqual(self.results(store), {"b": 1})
        self.assertEqual(store.backend, "lancedb", store.error)
        self.assertEqual(store._table.count_rows(), 1)

    def test_large_rebuild_and_delete_use_bounded_batches_and_parameters(self):
        with patch("lancedb.connect", side_effect=OSError("unavailable")):
            offline = VectorStore(self.path / "vectors", self.db)
        rows = [vector("a", key=f"segment-{i}") for i in range(513)]
        offline.replace_samples(["a"], rows)
        store = self.open_store()
        self.assertEqual(store.backend, "lancedb", store.error)
        self.assertEqual(store._table.count_rows(), 513)
        with self.db.connection() as conn:
            conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 10)
            store.delete_samples(["a", *map(str, range(250))])
        self.assertEqual(store._table.count_rows(), 0)
        self.assertEqual(self.results(store), {})
        self.assertIsNone(self.db.fetch_one("SELECT 1 FROM vector_fallback"))
