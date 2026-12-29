from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf

from backend.audio import acoustic_fingerprint
from backend.catalog import Catalog, canonical_path, file_identity
from backend.database import Database, utcnow
from backend.schemas import SearchPlan
from backend.search import SearchService
from backend.vector_store import (
    ACOUSTIC_MODEL_VERSION, LEGACY_ACOUSTIC_MODEL_VERSION, MODEL_VERSION,
    Embedder, VectorStore,
)


@pytest.fixture
def search(tmp_path):
    db = Database(tmp_path / "db.sqlite3")
    with patch.object(VectorStore, "_connect_lance"):
        vectors = VectorStore(tmp_path / "vectors", db)
    model = Embedder("test", "cpu")
    model._load = Mock(return_value=True)
    model.audio_arrays_batch = Mock(return_value=[[1.0, 0.0]])
    model.text = Mock(return_value=[1.0, 0.0])
    catalog = Catalog(db, vectors, model, None)
    path = tmp_path / "cache" / "reference.wav"
    path.parent.mkdir()
    try:
        yield SearchService(db, catalog, vectors, model), path
    finally:
        catalog._embedding_pool.shutdown()
        catalog._storage_pool.shutdown()


def add_sample(service, name, version=MODEL_VERSION, *, favorite=False, vector=None):
    db = service.database
    now = utcnow()
    db.execute(
        """INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at,
           favorite,embedding_version,analysis_status) VALUES(?,?,?,?,?,?,?,?,?)""",
        (name, name, name, ".wav", now, now, int(favorite), version, "ready" if version else "pending"),
    )
    if version:
        db.execute("INSERT INTO embedding_segments VALUES(?,?,?,?,?,?,?,?)",
                   (name, name, name, 0, 1, "summary", version, now))
        service.vectors.upsert(vector_id=name, sample_id=name, vector=vector or [1.0, 0.0],
                               start_seconds=0, end_seconds=1, kind="summary", model_version=version)


@pytest.mark.parametrize("mode", ["similar", "contrastive"])
@pytest.mark.parametrize("level", [0.0, 1e-9])
def test_silent_stem_with_prompt_has_no_audio_or_filename_matches(search, mode, level):
    service, path = search
    add_sample(service, "warm")
    service.catalog._rebuild_search_document("warm")
    sf.write(path, np.full((4800, 2), level), 48000, subtype="FLOAT")
    with patch.object(service.vectors, "search", side_effect=AssertionError("no search for silence")):
        result = service.search(SearchPlan(audio_path=str(path), query_text="warm", mode=mode))
    assert not result.results and not result.total_candidates
    assert "no usable signal" in " ".join(result.degraded)
    service.embedder.audio_arrays_batch.assert_not_called()


def test_silence_check_covers_only_selected_interval_and_keeps_quiet_transients(search):
    service, path = search
    add_sample(service, "sound")
    signal = np.zeros(12 * 48000, dtype=np.float32)
    signal[128] = 1e-5
    sf.write(path, signal, 48000, subtype="FLOAT")
    assert not service.search(SearchPlan(audio_path=str(path), audio_start_seconds=1)).results
    service.embedder.audio_arrays_batch.assert_not_called()
    assert service.search(SearchPlan(audio_path=str(path))).total_candidates == 1
    service.embedder.audio_arrays_batch.assert_called_once()


@pytest.mark.parametrize("duration,peak", [(1, 0.0), (1, None), (12, 0.5)])
def test_cached_silent_or_whole_file_summary_cannot_supply_nonzero_direction(search, duration, peak):
    service, path = search
    add_sample(service, "stored")
    signal = np.zeros(duration * 48000)
    if duration > 10:
        signal[-128] = 0.5
    sf.write(path, signal, 48000)
    root = service.catalog.add_root(str(path.parent))
    stat = path.stat()
    service.database.execute("UPDATE samples SET duration=?,peak=?", (duration, peak))
    service.database.execute(
        """INSERT INTO file_locations(id,sample_id,root_id,path,normalized_path,file_size,
            modified_ns,file_identity,content_hash,status,last_seen_at)
            VALUES('loc','stored',?,?,?,?,?,?, 'stored','online',?)""",
        (root["id"], str(path), canonical_path(path), stat.st_size, stat.st_mtime_ns,
         file_identity(stat), utcnow()),
    )
    result = service.search(SearchPlan(audio_path=str(path)))
    assert not result.results
    assert "no usable signal" in " ".join(result.degraded)
    service.embedder.audio_arrays_batch.assert_not_called()


@pytest.mark.parametrize("mode", ["similar", "contrastive"])
def test_partial_clap_coverage_counts_samples_and_respects_filters(search, mode):
    service, path = search
    add_sample(service, "ready", favorite=True)
    add_sample(service, "legacy", ACOUSTIC_MODEL_VERSION, favorite=True)
    add_sample(service, "pending", None)
    service.database.execute("INSERT INTO embedding_segments VALUES(?,?,?,?,?,?,?,?)",
                             ("clip", "ready", "clip", 0, 1, "segment", MODEL_VERSION, utcnow()))
    sf.write(path, np.full(2400, 0.5), 48000)
    for query in ({"query_text": "texture"}, {"audio_path": str(path)}):
        for filters, count in (({}, 3), ({"favorites_only": True}, 2)):
            result = service.search(SearchPlan(**query, mode=mode, filters=filters))
            assert [row.id for row in result.results] == ["ready"]
            assert f"CLAP covers 1 of {count}" in " ".join(result.degraded)
    assert not service.search(SearchPlan()).degraded
    service.database.execute("DELETE FROM samples WHERE id <> 'ready'")
    assert not service.search(SearchPlan(query_text="texture")).degraded


def test_acoustic_only_filtered_selection_remains_searchable_during_clap_upgrade(search):
    service, path = search
    sf.write(path, np.random.default_rng(15).normal(0, 0.05, 48000), 48000)
    add_sample(service, "ready")
    add_sample(service, "old", LEGACY_ACOUSTIC_MODEL_VERSION, favorite=True)
    add_sample(service, "new", ACOUSTIC_MODEL_VERSION, favorite=True, vector=acoustic_fingerprint(path))
    plan = SearchPlan(audio_path=str(path), filters={"favorites_only": True})
    with patch("backend.search.legacy_acoustic_fingerprint", return_value=[1.0, 0.0]):
        result = service.search(plan)
    assert {row.id for row in result.results} == {"old", "new"}
    assert "Using acoustic similarity" in " ".join(result.degraded)
    for request in (
        plan.model_copy(update={"audio_start_seconds": 0.1}),
        SearchPlan(query_text="texture", filters=plan.filters),
    ):
        result = service.search(request)
        assert not result.results
        assert "CLAP covers 0 of 2" in " ".join(result.degraded)


def test_silent_reference_cannot_fall_back_to_a_previous_acoustic_index(search):
    service, path = search
    add_sample(service, "old", ACOUSTIC_MODEL_VERSION)
    sf.write(path, np.zeros(48000), 48000)
    with patch("backend.search.acoustic_fingerprint", side_effect=AssertionError("silent direction")):
        assert not service.search(SearchPlan(audio_path=str(path))).results
