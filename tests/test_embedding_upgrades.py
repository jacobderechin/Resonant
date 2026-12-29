import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from backend.audio import acoustic_fingerprint, analyze_and_hash_audio, decode_mono_48k
from backend.catalog import Catalog, JobRunner
from backend.database import Database
from backend.schemas import SamplePatch
from backend.vector_store import ACOUSTIC_MODEL_VERSION, MODEL_VERSION, VectorStore


def write_wav(path: Path, frames: int = 6000) -> None:
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x00\x10" * frames)


def encode(clips):
    return [[1.0] + [0.0] * 511 for _ in clips]


class TestEmbeddingUpgrades(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.path = base / "library" / "original.wav"
        self.path.parent.mkdir()
        write_wav(self.path)
        self.db = Database(base / "catalog.sqlite3")
        with patch.object(VectorStore, "_connect_lance"):
            self.vectors = VectorStore(base / "vectors", self.db)
        with patch.object(JobRunner, "_run"):
            self.jobs = JobRunner(self.db)
        self.embedder = Mock(spec=["_load", "audio_batch", "audio_arrays_batch"])
        self.embedder._load.return_value = False
        self.embedder.audio_arrays_batch.side_effect = encode
        self.catalog = Catalog(self.db, self.vectors, self.embedder, self.jobs, cpu_workers=1)
        self.addCleanup(self.catalog._embedding_pool.shutdown)
        self.addCleanup(self.catalog._storage_pool.shutdown)
        self.root_id = self.catalog.add_root(str(self.path.parent))["id"]

    def scan(self, changed_paths=None):
        job_id = self.jobs.create("scan", root_id=self.root_id)
        self.catalog._scan(job_id, self.root_id, changed_paths)
        job = self.db.fetch_one("SELECT * FROM jobs WHERE id=?", (job_id,))
        self.assertEqual(job["status"], "completed")
        return json.loads(job["payload_json"])

    def index_acoustic(self):
        self.scan()
        sample, = self.db.fetch_all("SELECT * FROM samples")
        self.assertEqual(sample["embedding_version"], ACOUSTIC_MODEL_VERSION)
        self.sample_id = sample["id"]
        self.acoustic = self.vectors.summary_vector(self.sample_id, ACOUSTIC_MODEL_VERSION)
        self.assertIsNotNone(self.acoustic)
        self.catalog.patch_sample(
            self.sample_id, SamplePatch(bpm=116, tags=["keep"], notes="manual", favorite=True)
        )
        self.before = self.sample()
        self.revisions = self.db.fetch_all("SELECT * FROM analysis_revisions")
        self.segments = self.db.fetch_all("SELECT * FROM embedding_segments")
        self.embedder._load.return_value = True

    def sample(self):
        return self.db.fetch_one("SELECT * FROM samples WHERE id=?", (self.sample_id,))

    def assert_acoustic_retained(self):
        self.assertEqual(self.sample()["analysis_status"], "ready")
        self.assertEqual(self.sample()["embedding_version"], ACOUSTIC_MODEL_VERSION)
        self.assertEqual(self.db.fetch_all("SELECT * FROM embedding_segments"), self.segments)
        self.assertEqual(self.db.fetch_all("SELECT * FROM analysis_revisions"), self.revisions)
        self.assertEqual(self.vectors.summary_vector(self.sample_id, ACOUSTIC_MODEL_VERSION), self.acoustic)
        self.assertIsNone(self.vectors.summary_vector(self.sample_id, MODEL_VERSION))

    def test_duplicate_locations_promote_once_without_reanalysis(self):
        write_wav(self.path.with_name("copy.wav"))
        self.index_acoustic()
        with patch.object(self.catalog, "enqueue_scan", return_value="scan") as enqueue:
            self.assertEqual(self.catalog.enqueue_embedding_upgrades(), ["scan"])
            enqueue.assert_called_once_with(self.root_id)
        with (
            patch("backend.catalog.decode_mono_48k", wraps=decode_mono_48k) as decode,
            patch("backend.catalog.analyze_and_hash_audio") as analyze,
            patch("backend.catalog.content_hash") as hash_audio,
            patch("backend.catalog.acoustic_fingerprint") as fingerprint,
        ):
            progress = self.scan()
            self.assertEqual(progress["embedding_only"], 1)
            self.assertEqual(self.scan()["cached"], 2)
        decode.assert_called_once()
        analyze.assert_not_called()
        hash_audio.assert_not_called()
        fingerprint.assert_not_called()
        self.embedder.audio_batch.assert_not_called()
        self.embedder.audio_arrays_batch.assert_called_once()
        clips, = self.embedder.audio_arrays_batch.call_args.args
        self.assertEqual([len(clip) for clip in clips], [6000])
        after = self.sample()
        self.assertEqual(after["embedding_version"], MODEL_VERSION)
        for key in ("bpm", "tags_json", "notes", "favorite", "manual_fields_json", "content_hash"):
            self.assertEqual(after[key], self.before[key], key)
        self.assertEqual(self.db.fetch_all("SELECT * FROM analysis_revisions"), self.revisions)
        self.assertEqual(self.vectors.summary_vector(self.sample_id, MODEL_VERSION), encode(clips)[0])
        self.assertEqual(self.vectors.summary_vector(self.sample_id, ACOUSTIC_MODEL_VERSION), self.acoustic)
        self.assertEqual(self.catalog.enqueue_embedding_upgrades(), [])

    def test_pending_scan_already_covers_stale_root(self):
        self.index_acoustic()
        self.jobs.create("scan", root_id=self.root_id)
        with patch.object(self.catalog, "enqueue_scan") as enqueue:
            self.assertEqual(self.catalog.enqueue_embedding_upgrades(), [])
        enqueue.assert_not_called()

    def test_targeted_add_and_touch_leave_unrelated_files_alone_and_delete_reconciles(self):
        self.embedder._load.return_value = True
        self.scan()
        original = self.db.fetch_one("SELECT * FROM file_locations")
        extra = self.path.with_name("extra.wav")
        with patch("backend.catalog.iter_audio_files", side_effect=AssertionError("unexpected walk")):
            for _ in range(2):
                write_wav(extra, 7200)
                payload = self.scan((extra, extra))
                self.assertTrue(payload["incremental"])
                self.assertEqual(payload["total"], 1)
                self.assertEqual(self.db.fetch_one("SELECT file_count FROM library_roots")[0], 2)
                self.assertEqual(self.db.fetch_one("SELECT * FROM file_locations WHERE id=?",
                                                   (original["id"],)), original)
        extra.unlink()
        self.assertFalse(self.scan((extra,))["incremental"])
        self.assertEqual(self.db.fetch_one("SELECT file_count FROM library_roots")[0], 1)
        self.assertEqual(self.db.fetch_one("SELECT status FROM file_locations WHERE path=?",
                                           (str(extra),))[0], "missing")

    def test_watcher_receives_only_one_side_of_a_swap(self):
        self.embedder._load.return_value = True
        other = self.path.with_name("other.wav")
        write_wav(other, 7200)
        self.scan()
        rows = self.db.fetch_all("SELECT path,sample_id FROM file_locations")
        before = {Path(r["path"]): r["sample_id"] for r in rows}
        for path, sample_id in before.items():
            self.catalog.patch_sample(sample_id, SamplePatch(notes=path.name))
        write_wav(self.path, 7200)
        write_wav(other, 6000)
        self.assertFalse(self.scan((self.path,))["incremental"])
        for old, new in ((self.path, other), (other, self.path)):
            row = self.db.fetch_one(
                "SELECT sample_id,notes FROM file_locations l JOIN samples s ON s.id=l.sample_id WHERE path=?",
                (str(new),),
            )
            self.assertEqual(tuple(row), (before[old], old.name))

    def test_single_window_device_keeps_bulk_persistence(self):
        self.embedder._load.return_value = True
        self.catalog.clap_batch_size = 1
        for i in range(24):
            write_wav(self.path.with_name(f"additional{i}.wav"), 8500 + i)
        with patch.object(self.catalog, "_store_embedding_batch",
                          wraps=self.catalog._store_embedding_batch) as store:
            payload = self.scan()
        self.assertEqual(self.embedder.audio_arrays_batch.call_count, 25)
        self.assertEqual([len(c.args[0].works) for c in store.call_args_list], [24, 1])
        self.assertEqual(payload["processed"], 25)
        self.assertIn("clap_inference", payload["stage_seconds"])
        self.assertIn("acoustic_fingerprint", payload["stage_seconds"])

    def test_outdated_analysis_requires_full_refresh(self):
        self.index_acoustic()
        self.db.execute("UPDATE samples SET analysis_version='old' WHERE id=?", (self.sample_id,))
        with patch("backend.catalog.analyze_and_hash_audio", wraps=analyze_and_hash_audio) as analyze:
            self.assertEqual(self.scan()["embedding_only"], 0)
        analyze.assert_called_once_with(self.path)
        self.assertEqual(self.sample()["analysis_version"], self.before["analysis_version"])
        self.assertEqual(self.sample()["embedding_version"], MODEL_VERSION)
        self.assertEqual(self.sample()["bpm"], self.before["bpm"])
        self.assertEqual(len(self.db.fetch_all("SELECT * FROM analysis_revisions")), len(self.revisions) + 1)

    def test_failed_inference_keeps_old_index_searchable_and_retryable(self):
        self.index_acoustic()
        write_wav(self.path.with_name("new-copy.wav"))
        self.embedder.audio_arrays_batch.side_effect = RuntimeError("inference failed")
        self.scan()
        self.assertEqual(self.db.fetch_one("SELECT COUNT(*) FROM file_locations")[0], 2)
        self.assert_acoustic_retained()
        self.assertIn("inference failed", self.sample()["analysis_error"])
        self.embedder.audio_arrays_batch.side_effect = encode
        self.assertEqual(self.scan()["embedding_only"], 1)
        self.assertIsNone(self.sample()["analysis_error"])
        self.assertEqual(self.sample()["embedding_version"], MODEL_VERSION)

    def test_source_change_during_inference_discards_stale_result(self):
        self.index_acoustic()

        def change_source(clips):
            write_wav(self.path, frames=7200)
            return encode(clips)

        self.embedder.audio_arrays_batch.side_effect = change_source
        self.scan()
        self.embedder.audio_arrays_batch.assert_called_once()
        self.assert_acoustic_retained()
        self.embedder.audio_arrays_batch.side_effect = encode
        with patch("backend.catalog.analyze_and_hash_audio", wraps=analyze_and_hash_audio) as analyze:
            self.assertEqual(self.scan()["embedding_only"], 0)
        analyze.assert_called_once_with(self.path)
        current = self.db.fetch_one("SELECT * FROM file_locations WHERE status='online'")
        self.assertNotEqual(current["content_hash"], self.before["content_hash"])
        self.assertIsNotNone(self.vectors.summary_vector(current["sample_id"], MODEL_VERSION))

    def test_invalid_acoustic_cache_is_repaired_from_decoded_audio(self):
        self.index_acoustic()
        self.db.execute("UPDATE vector_fallback SET vector_json='[]' WHERE sample_id=?", (self.sample_id,))
        with patch("backend.catalog.acoustic_fingerprint", wraps=acoustic_fingerprint) as fingerprint:
            self.assertEqual(self.scan()["embedding_only"], 1)
        fingerprint.assert_called_once()
        self.assertIsNotNone(fingerprint.call_args.kwargs["pcm_48k"])
        self.assertEqual(self.vectors.summary_vector(self.sample_id, ACOUSTIC_MODEL_VERSION), self.acoustic)
        self.assertEqual(self.sample()["embedding_version"], MODEL_VERSION)
