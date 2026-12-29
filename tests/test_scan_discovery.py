import json
import wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from backend import audio
from backend.catalog import Catalog, JobRunner
from backend.database import Database
from backend.schemas import SamplePatch
from backend.vector_store import VectorStore


def write_audio(path, frames):
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\x00\x10" * frames)


@pytest.fixture
def library(tmp_path):
    root = tmp_path / "library"
    (root / "nested").mkdir(parents=True)
    db = Database(tmp_path / "db.sqlite")
    with patch.object(VectorStore, "_connect_lance"), patch.object(JobRunner, "_run"):
        vectors = VectorStore(tmp_path / "vectors", db)
        jobs = JobRunner(db)
    model = Mock(spec=["_load", "audio_arrays_batch"])
    model._load.return_value = True
    model.audio_arrays_batch.side_effect = lambda clips: [[1.0] + [0.0] * 511 for _ in clips]
    catalog = Catalog(db, vectors, model, jobs, cpu_workers=1)
    root_id = catalog.add_root(str(root))["id"]

    def scan(paths=None):
        job = jobs.create("scan", root_id=root_id)
        catalog._scan(job, root_id, paths)
        return db.fetch_one("SELECT * FROM jobs WHERE id=?", (job,))

    try:
        yield root, catalog, db, scan
    finally:
        catalog._embedding_pool.shutdown()
        catalog._storage_pool.shutdown()


@contextmanager
def deny_access(path, failure):
    original_scandir = audio._scandir
    original_stat = Path.stat

    @contextmanager
    def scandir(directory):
        if failure == "directory" and directory == path.parent:
            raise PermissionError("folder unavailable")
        with original_scandir(directory) as entries:
            def iterate():
                for entry in entries:
                    if Path(entry.path) == path:
                        if failure == "iteration":
                            raise OSError("connection lost")
                        if failure == "entry":
                            entry = Mock(wraps=entry, path=entry.path)
                            entry.stat.side_effect = PermissionError("entry unavailable")
                    yield entry
            yield iterate()

    def read_stat(target, *args, **kwargs):
        if failure == "stat" and target == path:
            raise PermissionError("metadata unavailable")
        return original_stat(target, *args, **kwargs)

    with patch.object(audio, "_scandir", scandir), patch.object(Path, "stat", read_stat):
        yield


@pytest.mark.parametrize("failure", ["directory", "entry", "iteration", "stat"])
def test_incomplete_walk_preserves_both_sides_of_swap_and_accepts_new_files(library, failure):
    root, catalog, db, scan = library
    a, b = root / "a.wav", root / "nested" / "b.wav"
    removed = root / "gone.wav"
    for i, path in enumerate((a, b, removed)):
        write_audio(path, 6000 + 700 * i)
    assert scan()["status"] == "completed"
    last_scan = catalog.list_roots()[0]["last_scan_at"]

    def locations():
        return {Path(row["path"]): row for row in db.fetch_all("SELECT * FROM file_locations")}

    before = locations()
    for path in (a, b):
        catalog.patch_sample(before[path]["sample_id"], SamplePatch(notes=path.stem, favorite=path == b))
    samples = db.fetch_all("SELECT * FROM samples ORDER BY id")
    memberships = db.fetch_all("SELECT * FROM collection_samples")
    other = root / "new.wav"
    write_audio(other, 10000)
    removed.unlink()
    pending = a.with_suffix(".pending")
    a.rename(pending)
    b.rename(a)
    pending.rename(b)

    with deny_access(b, failure):
        result = scan()
    assert result["status"] == "failed" and "incomplete" in result["message"]
    progress = json.loads(result["payload_json"])
    assert progress["discovery_errors"] == 1 and progress["deferred"] == 1
    folder, = catalog.list_roots()
    assert folder["status"] == "failed" and folder["last_scan_at"] == last_scan
    current = locations()
    assert current[other]["status"] == "online" and folder["file_count"] == 4
    for path in before:
        assert current[path] == before[path]
    assert db.fetch_all("SELECT * FROM samples WHERE name<>'new' ORDER BY id") == samples
    assert db.fetch_all("SELECT * FROM collection_samples") == memberships

    job = scan((other,))
    assert job["status"] == "completed"
    assert not json.loads(job["payload_json"])["incremental"]
    restored = locations()
    assert restored[removed]["status"] == "missing"
    folder, = catalog.list_roots()
    assert folder["status"] == "ready" and folder["file_count"] == 3
    for old, new in ((a, b), (b, a)):
        sample_id = restored[new]["sample_id"]
        assert sample_id == before[old]["sample_id"]
        assert catalog.get_sample(sample_id)["notes"] == old.stem
    assert db.fetch_all("SELECT * FROM collection_samples") == memberships


def test_inaccessible_root_does_not_mark_files_missing_or_offline(library):
    root, _, db, scan = library
    write_audio(root / "a.wav", 6000)
    assert scan()["status"] == "completed"
    before = db.fetch_all("SELECT * FROM file_locations")
    with deny_access(root, "stat"):
        result = scan()
    assert result["status"] == "failed"
    assert db.fetch_all("SELECT * FROM file_locations") == before
    assert scan()["status"] == "completed"
