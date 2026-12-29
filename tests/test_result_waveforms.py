import json
from types import SimpleNamespace

from backend.catalog import Catalog
from backend.database import Database
from backend.schemas import SearchPlan
from backend.search import SearchService


def test_search_keeps_each_samples_own_peaks_and_skips_malformed_previews(tmp_path):
    db = Database(tmp_path / "catalog.sqlite3")
    catalog = Catalog.__new__(Catalog)
    catalog.database = db
    service = SearchService(db, catalog, SimpleNamespace(), SimpleNamespace(_load=lambda: False))
    previews = {
        "early": [1.0] + [0.0] * 159,
        "late": [0.0] * 159 + [0.75],
        "quiet": [0.0, 0.0],
        "missing": [],
    }
    stored = {key: json.dumps(peaks) for key, peaks in previews.items()}
    stored.update({
        "malformed": "[",
        "bad_peak": "[0.25, null, 0.75]",
        "out_of_range": "[2]",
        "non_finite": "[NaN]",
        "boolean": "[true]",
    })
    now = "2026-01-01T00:00:00+00:00"
    db.executemany(
        """INSERT INTO samples(id,content_hash,name,extension,waveform_json,created_at,updated_at)
           VALUES(?,?,?,?,?,?,?)""",
        [(key, "hash-" + key, "fixture " + key, ".wav", data, now, now) for key, data in stored.items()],
    )
    catalog._rebuild_search_documents(list(stored))
    result = service.search(SearchPlan(query_text="fixture"))
    payload = json.loads(result.model_dump_json())
    assert {row["id"]: row["waveform"] for row in payload["results"]} == {
        key: previews.get(key, []) for key in stored
    }
