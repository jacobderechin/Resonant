import json
import time
from unittest.mock import Mock, patch

import pytest

from backend import catalog
from backend.audio import AudioFeatures
from backend.database import Database
from backend.vector_store import ACOUSTIC_MODEL_VERSION, MODEL_VERSION, VectorStore


class FakePCM:
    nbytes = 4

    def __init__(self, marker):
        self.marker = marker

    def __getitem__(self, window):
        return self.marker


@pytest.fixture
def scan(tmp_path, monkeypatch):
    folder = tmp_path / "audio"
    folder.mkdir()
    db = Database(tmp_path / "catalog.sqlite3")
    with patch.object(VectorStore, "_connect_lance"), patch.object(catalog.JobRunner, "_run"):
        vectors = VectorStore(tmp_path / "vectors", db)
        jobs = catalog.JobRunner(db)
    model = Mock(spec=["device", "_load", "audio_arrays_batch"])
    model._load.return_value = True
    library = catalog.Catalog(db, vectors, model, jobs, cpu_workers=1)
    root = library.add_root(str(folder))["id"]
    monkeypatch.setattr(catalog, "acoustic_fingerprint", lambda *a, **kw: [1.0] * 512)
    clock = Mock(wraps=time)
    clock.monotonic.return_value = 100.0
    monkeypatch.setattr(catalog, "time", clock)

    def run(
        ids, *, device="cuda", limit=48, duration=0.25, bad=None,
        stop=None, gap_after=None, fallback_after=None,
    ):
        model.device = device
        library.clap_batch_size = limit
        for i in range(len(ids)):
            (folder / f"{i:04}.wav").touch()
        job = jobs.create("scan", root_id=root)

        def prepare(candidates):
            for item in sorted(candidates, key=lambda c: c.path.name):
                index = int(item.path.stem)
                if index == gap_after:
                    clock.monotonic.return_value += 10
                    yield None
                if index == fallback_after:
                    model.device = "cpu"
                    model.fallback_reason = "CUDA unavailable"
                marker = ids[index]
                prepared = catalog.PreparedFile(
                    item, str(marker), AudioFeatures(duration=duration), clap_audio=FakePCM(marker)
                )
                yield item, prepared, None
            if stop == "paused":
                jobs.update(job, status="pausing")
            if stop == "cancelled":
                db.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (job,))

        def encode(clips):
            if bad is not None and bad in clips:
                raise ValueError("invalid clip")
            rows = []
            for marker in clips:
                row = [0.0] * 512
                row[marker] = 1.0
                rows.append(row)
            return rows

        model.audio_arrays_batch.side_effect = encode
        with (
            patch.object(library, "_prepare_candidates", prepare),
            patch.object(library, "_store_embedding_batch", wraps=library._store_embedding_batch) as store,
        ):
            library._scan(job, root)
        result = db.fetch_one("SELECT status,payload_json FROM jobs WHERE id=?", (job,))
        assert result["status"] == (stop or "completed")
        assert json.loads(result["payload_json"])["processed"] == len(ids)
        assert db.fetch_one("SELECT COUNT(*) FROM file_locations")[0] == len(ids)
        ready = set(ids) - {bad}
        rows = db.fetch_all(
            """SELECT s.content_hash FROM vector_fallback v JOIN samples s ON s.id=v.sample_id
               WHERE s.analysis_status='ready' AND v.model_version=? AND v.kind='summary'
               AND json_extract(v.vector_json, '$[' || s.content_hash || ']')=1""",
            (MODEL_VERSION,),
        )
        assert {int(row[0]) for row in rows} == ready
        if duration == 16:
            assert db.fetch_one(
                "SELECT COUNT(*) FROM vector_fallback WHERE kind='segment'"
            )[0] == 3 * len(ready)
        assert db.fetch_one(
            "SELECT COUNT(*) FROM vector_fallback WHERE model_version=?", (ACOUSTIC_MODEL_VERSION,)
        )[0] == len(ready)
        if bad is not None:
            failed, = db.fetch_all("SELECT * FROM samples WHERE analysis_status='failed'")
            assert failed["content_hash"] == str(bad) and "invalid clip" in failed["analysis_error"]
        calls = [len(call.args[0]) for call in model.audio_arrays_batch.call_args_list]
        writes = [len(call.args[0].works) for call in store.call_args_list]
        assert max(calls) <= limit
        assert sum(writes) == len(ready)
        return calls, writes

    try:
        yield run
    finally:
        library._embedding_pool.shutdown()
        library._storage_pool.shutdown()
        library.analysis_pool.close()


def test_cuda_combines_writes_after_first_group_without_increasing_inference(scan):
    calls, writes = scan(range(241))
    assert calls == [48, 48, 48, 48, 48, 1]
    assert writes == [48, 96, 96, 1]


def test_cpu_keeps_existing_groups_and_respects_device_limit(scan):
    calls, writes = scan(range(73), device="cpu", limit=8)
    assert calls == [8] * 9 + [1]
    assert writes == [24, 24, 24, 1]


def test_fallback_mid_scan_rechecks_device_before_filling_next_group(scan):
    calls, writes = scan(range(99), fallback_after=64)
    assert calls == writes == [48, 24, 24, 3]


def test_long_clips_count_windows_instead_of_files(scan):
    calls, writes = scan(range(49), duration=16)
    assert calls == [48, 48, 48, 3]
    assert writes == [16, 32, 1]


@pytest.mark.parametrize("stop", ["paused", "cancelled"])
def test_scan_control_flushes_partial_combined_group_and_deduplicates(scan, stop):
    ids = [*range(48), 47, *range(48, 101), 48]
    calls, writes = scan(ids, stop=stop)
    assert calls == [48, 48, 5]
    assert writes == [48, 53]


def test_sub_batch_failure_isolated_without_losing_good_clips(scan):
    scan(range(34), limit=8, bad=32)


def test_small_scan_drains_without_waiting_for_a_full_group(scan):
    assert scan(range(5)) == ([5], [5])


def test_decoded_audio_budget_can_force_smaller_groups(scan, monkeypatch):
    monkeypatch.setattr(catalog, "_PERSISTENCE_BYTES", 4 * 7)
    assert scan(range(15)) == ([7, 7, 1], [7, 7, 1])


def test_slow_preparation_triggers_early_publication(scan):
    assert scan(range(12), gap_after=9) == ([9, 3], [9, 3])
