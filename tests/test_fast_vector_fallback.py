import json
import math
import random
from unittest.mock import patch

import pytest

from backend.database import Database, utcnow
from backend.vector_store import MODEL_VERSION, VectorStore


def record(key, values, *, sample_id=None, kind="summary", model=MODEL_VERSION):
    return dict(
        vector_id=key, sample_id=sample_id or key, vector=values,
        kind=kind, model_version=model, start_seconds=0, end_seconds=1,
    )


def open_store(db):
    with patch.object(VectorStore, "_connect_lance"):
        return VectorStore(db.path.parent / "vectors", db)


def test_legacy_vector_rows_can_mix_with_packed_rows(tmp_path):
    db = Database(tmp_path / "catalog.db")
    now = utcnow()
    db.execute(
        """INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at)
           VALUES('old','hash','tone','.wav',?,?)""",
        (now, now),
    )
    db.execute(
        """CREATE TABLE vector_fallback (
           vector_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL, vector_json TEXT NOT NULL,
           start_seconds REAL NOT NULL, end_seconds REAL NOT NULL, kind TEXT NOT NULL,
           model_version TEXT NOT NULL, updated_at TEXT NOT NULL)"""
    )
    db.execute(
        """INSERT INTO vector_fallback VALUES('old','old','[0, 1]',0,1,'summary',?,?)""",
        (MODEL_VERSION, now),
    )
    store = open_store(db)
    assert db.fetch_one("SELECT vector_f64 FROM vector_fallback")[0] is None
    store.upsert(**record("new", [-1, 0]))
    assert store.summary_vector("new") == [-1, 0]
    assert [hit["score"] for hit in store.search([1, 0])] == [0, -1]
    store.upsert(**record("new", [1, 0]))
    assert db.fetch_one("SELECT length(vector_f64) FROM vector_fallback WHERE vector_id='new'")[0] == 16
    assert [hit["score"] for hit in store.search([1, 0])] == [1, 0]
    db.execute("UPDATE vector_fallback SET vector_json='[0,-1]' WHERE vector_id='new'")
    assert db.fetch_one("SELECT vector_f64 FROM vector_fallback WHERE vector_id='new'")[0] is None
    assert [hit["score"] for hit in store.search([0, 1])] == [1, -1]
    store.upsert(**record("new", [1, 0]))
    db.execute("UPDATE vector_fallback SET vector_f64=x'01' WHERE vector_id='new'")
    assert [hit["score"] for hit in store.search([1, 0])] == [1, 0]


def test_busy_mirror_scores_batches_against_json_and_preserves_filters(tmp_path):
    db = Database(tmp_path / "catalog.db")
    store = open_store(db)
    rng = random.Random(51)
    query = [rng.gauss(0, 1) for _ in range(512)]
    rows = [record(str(i), [rng.gauss(0, 1) for _ in range(512)]) for i in range(520)]
    rows.extend([
        record("short", [-1]),
        record("long", query + [0.1]),
        record("alternate", query, model="another"),
        record("other", query, kind="custom"),
        record("clip", query, kind="segment"),
    ])
    store.replace_samples([row["sample_id"] for row in rows], rows)
    unit_query = [v / math.sqrt(sum(x*x for x in query)) for v in query]
    expected = []
    for row in db.fetch_all(
        "SELECT * FROM vector_fallback WHERE model_version=? AND kind IN ('summary','segment')",
        (MODEL_VERSION,),
    ):
        score = sum(x*y for x, y in zip(unit_query, json.loads(row["vector_json"])))
        expected.append((row["vector_id"], score))
    expected.sort(key=lambda pair: (-pair[1], pair[0]))
    store.backend = "lancedb"
    with store._lock:
        hits = store.search(query)
        assert [hit["vector_id"] for hit in hits] == [key for key, _ in expected[:500]]
        assert [hit["score"] for hit in hits] == pytest.approx([s for _, s in expected[:500]], abs=1e-13)
        assert all("payload" not in row and "vector" not in row for row in hits)
        assert store.search(query, sample_ids=[]) == []
        assert store.search(query, limit=0) == []
        assert store.search(query, sample_ids=["other"], kinds=())[0]["vector_id"] == "other"
        assert store.search(query, kinds=("segment",))[0]["vector_id"] == "clip"
        assert store.search(query, model_version="another")[0]["vector_id"] == "alternate"
        assert store.search(query, sample_ids=["short"])[0]["score"] == pytest.approx(-unit_query[0])


def test_tied_scores_across_batches_use_sample_id_then_vector_id(tmp_path):
    store = open_store(Database(tmp_path / "catalog.db"))
    rows = [
        record(f"v{i:03}", [0.5, 0.5], sample_id=f"s{i % 10}")
        for i in reversed(range(310))
    ]
    store.replace_samples([f"s{i}" for i in range(10)], rows)
    with patch.object(VectorStore, "_pack_vector", side_effect=AssertionError("unexpected JSON decode")):
        hits = store.search([1, 2], limit=5)
    assert [hit["vector_id"] for hit in hits] == ["v000", "v010", "v020", "v030", "v040"]
