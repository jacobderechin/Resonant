from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import struct
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from backend.audio import AudioFeatures, acoustic_fingerprint, content_hash
from backend.catalog import Catalog, FileCandidate, PreparedFile, canonical_path
from backend.database import Database, FAVORITES_COLLECTION_ID, utcnow
from backend.schemas import SamplePatch
from backend.vector_store import ACOUSTIC_MODEL_VERSION, MODEL_VERSION, VectorStore


class LocalEmbedder:
    def _load(self):
        return False

    def text(self, text):
        return [1.0] + [0.0] * 511


class CatalogIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.audio_root = self.path / "audio"
        self.audio_root.mkdir()
        self.database = Database(self.path / "catalog.sqlite3")
        with patch.object(VectorStore, "_connect_lance"):
            self.vectors = VectorStore(self.path / "vectors", self.database)
        self.catalog = Catalog(
            self.database, self.vectors, LocalEmbedder(), None, cpu_workers=1
        )
        self.addCleanup(self.catalog._embedding_pool.shutdown)
        self.addCleanup(self.catalog._storage_pool.shutdown)

    def write_fixture(self, path, identity, rate=8000, channels=1):
        with wave.open(str(path), "wb") as output:
            output.setnchannels(channels)
            output.setsampwidth(2)
            output.setframerate(rate)
            output.writeframes(struct.pack("<h", sum(identity.encode())) * channels * (80 + len(identity)))

    def prepared(self, path, identity, rate=8000, channels=1):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            self.write_fixture(path, identity, rate, channels)
        stat = path.stat()
        return PreparedFile(
            FileCandidate.from_stat(path, stat),
            identity,
            AudioFeatures(duration=0.1, sample_rate=rate, channels=channels),
        )

    def ingest_prepared(self, root, prepared):
        work = self.catalog._persist_prepared(root["id"], prepared)
        if work:
            self.catalog._embed_batch([work])
            return work.sample_id
        return self.database.fetch_one(
            "SELECT id FROM samples WHERE content_hash=?", (prepared.content_hash,)
        )["id"]

    def scan_in_order(self, root, prepared, *, stop=None, unreadable=None):
        jobs = Mock()
        jobs.scan_control.return_value = (False, False)
        self.catalog.jobs = jobs
        self.catalog.clap_batch_size = 1

        def ordered(candidates):
            by_path = {candidate.normalized_path: candidate for candidate in candidates}
            self.assertEqual(set(by_path), {item.candidate.normalized_path for item in prepared})
            for item in prepared:
                candidate = by_path[item.candidate.normalized_path]
                if candidate.path == unreadable:
                    yield candidate, None, PermissionError("File in use")
                else:
                    yield candidate, item, None
            jobs.scan_control.return_value = (stop == "cancelled", stop == "paused")

        with patch.object(self.catalog, "_prepare_candidates", side_effect=ordered):
            self.catalog._scan("test-scan", root["id"])
        self.assertEqual(jobs.update.call_args.kwargs["status"], stop or "completed")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for decoded identity")
    def test_pcm_identity_distinguishes_sample_rate_and_channel_count(self):
        identities = []
        pcm = struct.pack("<h", 1000) * 800
        for rate, channels in ((8000, 1), (16000, 1), (8000, 2)):
            path = self.audio_root / f"{rate}-{channels}.wav"
            with wave.open(str(path), "wb") as output:
                output.setnchannels(channels)
                output.setsampwidth(2)
                output.setframerate(rate)
                output.writeframes(pcm)
            identities.append(content_hash(path))
        self.assertEqual(len(set(identities)), 3)
        self.assertTrue(all(identity.startswith("pcm-v2:") for identity in identities))

    def test_legacy_hash_migration_splits_formats_without_losing_annotations(self):
        root = self.catalog.add_root(str(self.audio_root))
        first = self.prepared(self.audio_root / "first.wav", "pcm:shared")
        second = self.prepared(self.audio_root / "second.wav", "pcm:shared", rate=16000)
        original_id = self.ingest_prepared(root, first)
        self.assertEqual(self.ingest_prepared(root, second), original_id)
        self.catalog.patch_sample(
            original_id, SamplePatch(bpm=123, notes="Keep this", tags=["favorite texture"], favorite=True)
        )
        now = utcnow()
        self.database.execute(
            "INSERT INTO collections(id,name,created_at,updated_at) VALUES(?,?,?,?)",
            ("album", "Album", now, now),
        )
        self.database.execute(
            "INSERT INTO collection_samples VALUES(?,?,?)", ("album", original_id, 3)
        )
        self.database.execute("ALTER TABLE file_locations DROP COLUMN content_hash")
        Database(self.database.path)
        migrated = self.database.fetch_all("SELECT content_hash FROM file_locations")
        self.assertEqual([row["content_hash"] for row in migrated], ["pcm:shared"] * 2)
        upgraded_first = self.prepared(first.candidate.path, "pcm-v2:8000:1:shared")
        with patch.object(self.catalog, "_prepare_candidate", return_value=upgraded_first) as prepare:
            first_id = self.catalog._ingest_file(root["id"], first.candidate.path)
            prepare.assert_called_once()
        self.assertEqual(first_id, original_id)
        Database(self.database.path)
        upgraded_second = self.prepared(second.candidate.path, "pcm-v2:16000:1:shared", rate=16000)
        with patch.object(self.catalog, "_prepare_candidate", return_value=upgraded_second) as prepare:
            second_id = self.catalog._ingest_file(root["id"], second.candidate.path)
            prepare.assert_called_once()
        self.assertNotEqual(first_id, second_id)
        for sample_id in (first_id, second_id):
            sample = self.catalog.get_sample(sample_id)
            self.assertEqual(sample["bpm"], 123)
            self.assertEqual(sample["notes"], "Keep this")
            self.assertEqual(sample["tags"], ["favorite texture"])
            self.assertTrue(sample["favorite"])
            memberships = self.database.fetch_all(
                "SELECT collection_id FROM collection_samples WHERE sample_id=?", (sample_id,)
            )
            self.assertEqual({row["collection_id"] for row in memberships}, {"album", FAVORITES_COLLECTION_ID})
        with patch.object(self.catalog, "_prepare_candidate", side_effect=AssertionError("already upgraded")):
            self.assertEqual(self.catalog._ingest_file(root["id"], first.candidate.path), first_id)
            self.assertEqual(self.catalog._ingest_file(root["id"], second.candidate.path), second_id)

    def test_true_legacy_duplicates_keep_one_sample_and_original_id(self):
        root = self.catalog.add_root(str(self.audio_root))
        old = [self.prepared(self.audio_root / f"{index}.wav", "pcm:equal") for index in range(2)]
        original_id = self.ingest_prepared(root, old[0])
        self.ingest_prepared(root, old[1])
        for item in old:
            upgraded = self.prepared(item.candidate.path, "pcm-v2:8000:1:equal")
            self.assertEqual(self.ingest_prepared(root, upgraded), original_id)
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM samples")["n"], 1)

    def test_legacy_merge_keeps_annotations_when_new_identity_already_exists(self):
        root = self.catalog.add_root(str(self.audio_root))
        old_path = self.audio_root / "old.wav"
        original_id = self.ingest_prepared(root, self.prepared(old_path, "pcm:same"))
        new_id = self.ingest_prepared(
            root, self.prepared(self.audio_root / "new.wav", "pcm-v2:8000:1:same")
        )
        self.catalog.patch_sample(original_id, SamplePatch(bpm=100, notes="Old notes", tags=["old"], favorite=True))
        self.catalog.patch_sample(new_id, SamplePatch(bpm=120, notes="New notes", tags=["new"]))
        self.assertEqual(
            self.ingest_prepared(root, self.prepared(old_path, "pcm-v2:8000:1:same")), new_id
        )
        sample = self.catalog.get_sample(new_id)
        self.assertTrue(sample["favorite"])
        self.assertEqual(set(sample["tags"]), {"old", "new"})
        self.assertIn("Old notes", sample["notes"])
        self.assertIn("New notes", sample["notes"])
        self.assertIn("bpm=100", sample["notes"])
        self.assertEqual(sample["bpm"], 120)
        self.assertIsNone(self.catalog.get_sample(original_id))
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM samples")["n"], 1)
        for table in ("sample_search", "vector_fallback", "embedding_segments"):
            self.assertIsNone(
                self.database.fetch_one(f"SELECT 1 FROM {table} WHERE sample_id=?", (original_id,))
            )

    def test_import_does_not_reuse_an_unmigrated_location_of_another_format(self):
        root = self.catalog.add_root(str(self.audio_root))
        first = self.prepared(self.audio_root / "a.wav", "pcm:equal")
        second = self.prepared(self.audio_root / "z.wav", "pcm:equal", rate=16000)
        self.ingest_prepared(root, first)
        self.ingest_prepared(root, second)
        migrated = self.prepared(second.candidate.path, "pcm-v2:16000:1:equal", rate=16000)
        sample_id = self.ingest_prepared(root, migrated)
        imports = self.path / "imports"
        imports.mkdir()
        incoming = self.prepared(imports / "incoming.wav", migrated.content_hash, rate=16000)
        incoming.candidate.path.write_bytes(b"different container, same decoded audio")
        with (
            patch.object(self.catalog, "_prepare_candidate", return_value=incoming),
            patch("backend.catalog.content_hash", return_value=migrated.content_hash) as verify_hash,
        ):
            returned_id, added, source = self.catalog.import_file(incoming.candidate.path, imports)
        verify_hash.assert_called_once_with(second.candidate.path)
        self.assertEqual(returned_id, sample_id)
        self.assertFalse(added)
        self.assertEqual(source, second.candidate.path)

    def test_overlapping_new_roots_are_rejected_in_both_orders(self):
        child = self.audio_root / "nested"
        child.mkdir()
        root = self.catalog.add_root(str(self.audio_root))
        self.assertEqual(self.catalog.add_root(str(self.audio_root))["id"], root["id"])
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.catalog.add_root(str(child))
        self.catalog.delete_root(root["id"])
        self.catalog.add_root(str(child))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            self.catalog.add_root(str(self.audio_root))

    def test_removing_legacy_overlap_preserves_covered_sample_annotations(self):
        parent = self.catalog.add_root(str(self.audio_root))
        child_path = self.audio_root / "nested"
        child_path.mkdir()
        self.database.execute(
            "INSERT INTO library_roots(id,path,name,created_at) VALUES(?,?,?,?)",
            ("legacy-child", canonical_path(child_path), "Nested", utcnow()),
        )
        sample_id = self.ingest_prepared(
            {"id": "legacy-child"}, self.prepared(child_path / "sample.wav", "pcm-v2:8000:1:sample")
        )
        self.catalog.patch_sample(sample_id, SamplePatch(notes="Keep my edit", favorite=True))
        self.catalog.delete_root("legacy-child")
        sample = self.catalog.get_sample(sample_id)
        self.assertEqual(sample["notes"], "Keep my edit")
        self.assertTrue(sample["favorite"])
        self.assertEqual(
            self.database.fetch_one("SELECT root_id FROM file_locations WHERE sample_id=?", (sample_id,))["root_id"],
            parent["id"],
        )

    def test_root_removal_cleans_all_indexes_but_retains_other_locations(self):
        first_root = self.catalog.add_root(str(self.audio_root))
        elsewhere = self.path / "elsewhere"
        elsewhere.mkdir()
        second_root = self.catalog.add_root(str(elsewhere))
        shared_id = self.ingest_prepared(first_root, self.prepared(self.audio_root / "shared.wav", "shared"))
        self.ingest_prepared(second_root, self.prepared(elsewhere / "shared.wav", "shared"))
        deleted_id = self.ingest_prepared(first_root, self.prepared(self.audio_root / "unique.wav", "unique"))
        table = Mock()
        self.vectors.backend = "lancedb"
        self.vectors._table = table
        self.catalog.delete_root(first_root["id"])
        self.assertIsNone(self.catalog.get_sample(deleted_id))
        self.assertIsNotNone(self.catalog.get_sample(shared_id))
        for table_name in ("sample_search", "vector_fallback", "embedding_segments"):
            self.assertIsNone(self.database.fetch_one(f"SELECT 1 FROM {table_name} WHERE sample_id=?", (deleted_id,)))
            self.assertIsNotNone(self.database.fetch_one(f"SELECT 1 FROM {table_name} WHERE sample_id=?", (shared_id,)))
        table.delete.assert_called_once()
        self.assertIn(deleted_id, table.delete.call_args.args[0])
        self.assertNotIn(shared_id, table.delete.call_args.args[0])
        remaining_document = self.database.fetch_one("SELECT path_text FROM sample_search WHERE sample_id=?", (shared_id,))
        self.assertNotIn("audio shared", remaining_document["path_text"])

    def test_startup_removes_orphaned_legacy_indexes(self):
        root = self.catalog.add_root(str(self.audio_root))
        sample_id = self.ingest_prepared(root, self.prepared(self.audio_root / "gone.wav", "gone"))
        self.database.execute("DELETE FROM samples WHERE id=?", (sample_id,))
        Database(self.database.path)
        with patch.object(VectorStore, "_connect_lance"):
            VectorStore(self.path / "vectors", self.database)
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM sample_search")["n"], 0)
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM vector_fallback")["n"], 0)

    def test_vector_filter_uses_one_parameter_for_large_libraries(self):
        root = self.catalog.add_root(str(self.audio_root))
        sample_id = self.ingest_prepared(root, self.prepared(self.audio_root / "hit.wav", "hit"))
        connect = self.database._connect

        def limited_connection():
            connection = connect()
            connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 10)
            return connection

        with patch.object(self.database, "_connect", side_effect=limited_connection):
            result = self.vectors.search(
                [1.0] + [0.0] * 511, sample_ids=[sample_id, *[str(index) for index in range(100)]],
                model_version=ACOUSTIC_MODEL_VERSION,
            )
        self.assertEqual([row["sample_id"] for row in result], [sample_id])

    def test_lancedb_cleanup_removes_all_versions_and_preserves_live_samples(self):
        root = self.catalog.add_root(str(self.audio_root))
        deleted_id = self.ingest_prepared(root, self.prepared(self.audio_root / "removed.wav", "removed"))
        retained_id = self.ingest_prepared(root, self.prepared(self.audio_root / "retained.wav", "retained"))
        vectors = VectorStore(self.path / "real-lance", self.database)
        if vectors.backend != "lancedb":
            self.skipTest("LanceDB is unavailable")
        for sample_id, version in ((deleted_id, "old"), (deleted_id, MODEL_VERSION), (retained_id, MODEL_VERSION)):
            vectors.upsert(
                vector_id=f"{sample_id}:{version}", sample_id=sample_id,
                vector=[1.0] + [0.0] * 511, start_seconds=0, end_seconds=1,
                kind="summary", model_version=version,
            )
        vectors.delete_samples([deleted_id])
        results = vectors.search([1.0] + [0.0] * 511)
        self.assertEqual({row["sample_id"] for row in results}, {retained_id})
        self.assertIsNone(
            self.database.fetch_one("SELECT 1 FROM vector_fallback WHERE sample_id=?", (deleted_id,))
        )

    def test_inflight_embedding_does_not_recreate_vectors_after_root_removal(self):
        root = self.catalog.add_root(str(self.audio_root))
        prepared = self.prepared(self.audio_root / "inflight.wav", "inflight")
        work = self.catalog._persist_prepared(root["id"], prepared)
        batch = self.catalog._infer_embedding_batch([work])
        table = Mock()
        self.vectors.backend = "lancedb"
        self.vectors._table = table
        self.catalog.delete_root(root["id"])
        table.reset_mock()
        self.catalog._store_embedding_batch(batch)
        table.add.assert_not_called()
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM vector_fallback")["n"], 0)
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM embedding_segments")["n"], 0)

    def write_tone(self, path, frequency=110, *, active_half=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(8000)
            samples = [
                int(12000 * math.sin(index * frequency * math.tau / 8000))
                if active_half is None or (index < 4000) == (active_half == 0) else 0
                for index in range(8000)
            ]
            output.writeframes(struct.pack("<8000h", *samples))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for decoded identity")
    def test_import_retains_original_when_indexed_copy_was_overwritten(self):
        root = self.catalog.add_root(str(self.audio_root))
        stored = self.audio_root / "stored.wav"
        imports = self.path / "imports"
        imports.mkdir()
        incoming = imports / "original.wav"
        self.write_tone(stored)
        original_hash = content_hash(stored)
        original_id = self.ingest_prepared(root, self.prepared(stored, original_hash))
        incoming.write_bytes(stored.read_bytes())
        original_stat = stored.stat()
        self.write_tone(stored, 440)
        os.utime(stored, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        prepared = self.prepared(incoming, original_hash)
        with patch.object(self.catalog, "_prepare_candidate", return_value=prepared):
            sample_id, added, returned = self.catalog.import_file(incoming, imports)
        self.assertEqual(sample_id, original_id)
        self.assertFalse(added)
        self.assertEqual(returned, incoming)
        self.assertTrue(incoming.exists())
        self.assertNotEqual(content_hash(stored), content_hash(incoming))
        invalidated = self.database.fetch_one(
            "SELECT status,content_hash FROM file_locations WHERE normalized_path=?", (canonical_path(stored),)
        )
        self.assertEqual(invalidated["status"], "changed")
        self.assertIsNone(invalidated["content_hash"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for decoded identity")
    def test_byte_equal_upload_does_not_reuse_a_stale_catalog_identity(self):
        root = self.catalog.add_root(str(self.audio_root))
        stored = self.audio_root / "stored.wav"
        self.write_tone(stored)
        old_id = self.ingest_prepared(root, self.prepared(stored, content_hash(stored)))
        self.write_tone(stored, 440)
        imports = self.path / "imports"
        imports.mkdir()
        incoming = imports / "changed.wav"
        incoming.write_bytes(stored.read_bytes())
        prepared = self.prepared(incoming, content_hash(incoming))
        with patch.object(self.catalog, "_prepare_candidate", return_value=prepared):
            sample_id, added, returned = self.catalog.import_file(incoming, imports)
        self.assertTrue(added)
        self.assertNotEqual(sample_id, old_id)
        self.assertEqual(returned, incoming)

    def test_last_edited_copy_transfers_annotations_and_removes_old_indexes(self):
        root = self.catalog.add_root(str(self.audio_root))
        source = self.audio_root / "editable.wav"
        old_id = self.ingest_prepared(root, self.prepared(source, "pcm-v2:8000:1:before"))
        self.catalog.patch_sample(old_id, SamplePatch(bpm=123, notes="My edit", tags=["custom"], favorite=True))
        now = utcnow()
        self.database.execute(
            "INSERT INTO collections(id,name,created_at,updated_at) VALUES(?,?,?,?)", ("album", "Album", now, now)
        )
        self.database.execute("INSERT INTO collection_samples VALUES(?,?,?)", ("album", old_id, 3))
        new_id = self.ingest_prepared(root, self.prepared(source, "pcm-v2:8000:1:after"))
        self.assertNotEqual(new_id, old_id)
        self.assertIsNone(self.catalog.get_sample(old_id))
        sample = self.catalog.get_sample(new_id)
        self.assertEqual((sample["bpm"], sample["notes"], sample["tags"], sample["favorite"]), (123, "My edit", ["custom"], True))
        self.assertEqual(self.database.fetch_one("SELECT COUNT(*) n FROM samples")["n"], 1)
        memberships = self.database.fetch_all("SELECT collection_id FROM collection_samples WHERE sample_id=?", (new_id,))
        self.assertEqual({row["collection_id"] for row in memberships}, {"album", FAVORITES_COLLECTION_ID})
        for table in ("sample_search", "vector_fallback", "embedding_segments"):
            self.assertIsNone(self.database.fetch_one(f"SELECT 1 FROM {table} WHERE sample_id=?", (old_id,)))

    def test_editing_one_of_multiple_copies_keeps_original_annotations(self):
        root = self.catalog.add_root(str(self.audio_root))
        edited = self.audio_root / "edited.wav"
        remaining = self.audio_root / "remaining.wav"
        old_id = self.ingest_prepared(root, self.prepared(edited, "original"))
        self.ingest_prepared(root, self.prepared(remaining, "original"))
        self.catalog.patch_sample(old_id, SamplePatch(notes="Original sound", favorite=True))
        new_id = self.ingest_prepared(root, self.prepared(edited, "changed"))
        self.assertEqual(self.catalog.get_sample(old_id)["all_paths"], [str(remaining)])
        self.assertEqual(self.catalog.get_sample(old_id)["notes"], "Original sound")
        self.assertEqual(self.catalog.get_sample(new_id)["notes"], "")
        old_document = self.database.fetch_one("SELECT path_text FROM sample_search WHERE sample_id=?", (old_id,))
        self.assertNotIn("edited", old_document["path_text"])

    def test_swap_across_batches_keeps_each_sounds_id_and_annotations(self):
        root = self.catalog.add_root(str(self.audio_root))
        a, b = self.audio_root / "first.wav", self.audio_root / "second.wav"
        first = self.ingest_prepared(root, self.prepared(a, "alpha"))
        second = self.ingest_prepared(root, self.prepared(b, "beta"))
        self.catalog.patch_sample(first, SamplePatch(notes="Alpha edit", bpm=102, favorite=True))
        self.catalog.patch_sample(second, SamplePatch(notes="Beta edit", bpm=124))
        for index, (alpha, beta) in enumerate(((b, a), (a, b))):
            alpha.write_bytes(b"alpha" * (index + 1))
            beta.write_bytes(b"beta" * (index + 1))
            self.scan_in_order(root, [self.prepared(beta, "beta"), self.prepared(alpha, "alpha")])
            for sample_id, path, notes, bpm, favorite in (
                (first, alpha, "Alpha edit", 102, True),
                (second, beta, "Beta edit", 124, False),
            ):
                sample = self.catalog.get_sample(sample_id)
                self.assertEqual(sample["all_paths"], [str(path)])
                self.assertEqual((sample["notes"], sample["bpm"], sample["favorite"]), (notes, bpm, favorite))
                document = self.database.fetch_one("SELECT path_text FROM sample_search WHERE sample_id=?", (sample_id,))
                self.assertIn(path.stem, document["path_text"])
            memberships = self.database.fetch_all("SELECT sample_id FROM collection_samples")
            self.assertEqual([row["sample_id"] for row in memberships], [first])
            self.assertEqual(self.database.fetch_one("SELECT count(*) FROM samples")[0], 2)

    def test_same_size_and_timestamp_swap_across_upgrade_and_next_scan(self):
        root = self.catalog.add_root(str(self.audio_root))
        a, b, other = (self.audio_root / f"{name}.wav" for name in ("a", "b", "other"))
        stamp = 1_700_000_000_000_000_000
        for path, frequency in ((a, 110), (b, 440), (other, 880)):
            self.write_tone(path, frequency)
            modified = stamp + (10_000_000_000 if path == other else 0)
            os.utime(path, ns=(modified, modified))
        self.assertEqual((a.stat().st_size, a.stat().st_mtime_ns), (b.stat().st_size, b.stat().st_mtime_ns))
        first, second, third = (self.catalog._ingest_file(root["id"], path) for path in (a, b, other))
        self.catalog.patch_sample(first, SamplePatch(notes="First sound", favorite=True))
        self.catalog.patch_sample(second, SamplePatch(notes="Second sound", bpm=130))

        self.database.execute("ALTER TABLE file_locations DROP COLUMN file_identity")
        Database(self.database.path)
        self.catalog.jobs = Mock()
        self.catalog.jobs.scan_control.return_value = (False, False)
        for expected_a, expected_b in ((b, a), (a, b)):
            temporary = self.audio_root / "swap.tmp"
            a.rename(temporary)
            b.rename(a)
            temporary.rename(b)
            with patch.object(self.catalog, "_prepare_candidate", wraps=self.catalog._prepare_candidate) as prepare:
                self.catalog._scan("swap", root["id"])
            self.assertCountEqual([call.args[0].path for call in prepare.call_args_list], [a, b])
            self.assertEqual(Path(self.catalog.get_sample(first)["path"]), expected_a)
            self.assertEqual(Path(self.catalog.get_sample(second)["path"]), expected_b)
            self.assertEqual(Path(self.catalog.get_sample(third)["path"]), other)
            self.assertEqual(self.catalog.get_sample(first)["notes"], "First sound")
            self.assertTrue(self.catalog.get_sample(first)["favorite"])
            self.assertEqual(self.catalog.get_sample(second)["notes"], "Second sound")
            self.assertEqual(self.catalog.get_sample(second)["bpm"], 130)
            if all(path.stat().st_ino for path in (a, b, other)):
                self.assertEqual(self.database.fetch_one("SELECT count(file_identity) FROM file_locations")[0], 3)
                with patch.object(self.catalog, "_prepare_candidate") as cached:
                    self.catalog._scan("unchanged", root["id"])
                    cached.assert_not_called()

    def test_three_way_rename_keeps_vectors_and_ordered_collection(self):
        root = self.catalog.add_root(str(self.audio_root))
        a, b, c = (self.audio_root / f"{name}.wav" for name in ("a", "b", "c"))
        entries = [(a, "alpha"), (b, "beta"), (c, "gamma")]
        ids = [self.ingest_prepared(root, self.prepared(path, identity)) for path, identity in entries]
        now = utcnow()
        self.database.execute(
            "INSERT INTO collections(id,name,created_at,updated_at) VALUES(?,?,?,?)",
            ("set", "Live set", now, now),
        )
        self.database.executemany(
            "INSERT INTO collection_samples VALUES(?,?,?)",
            [("set", sample_id, i) for i, sample_id in enumerate(ids)],
        )
        revision = self.vectors.revision
        destination = [(c, "beta"), (a, "gamma"), (b, "alpha")]
        for path, identity in destination:
            path.write_bytes(identity.encode())
        self.scan_in_order(root, [self.prepared(path, identity) for path, identity in destination])
        members = self.database.fetch_all(
            """SELECT cs.sample_id, f.path, s.content_hash FROM collection_samples cs
               JOIN samples s ON s.id=cs.sample_id
               JOIN file_locations f ON f.sample_id=s.id
               WHERE cs.collection_id='set' ORDER BY cs.position"""
        )
        self.assertEqual([tuple(row) for row in members], [
            (ids[0], str(b), "alpha"), (ids[1], str(c), "beta"), (ids[2], str(a), "gamma")
        ])
        self.assertEqual(self.vectors.revision, revision)

    def test_unreadable_half_of_swap_defers_reassignment_but_indexes_new_files(self):
        root = self.catalog.add_root(str(self.audio_root))
        a, b = self.audio_root / "a.wav", self.audio_root / "b.wav"
        first = self.ingest_prepared(root, self.prepared(a, "alpha"))
        second = self.ingest_prepared(root, self.prepared(b, "beta"))
        self.catalog.patch_sample(first, SamplePatch(notes="Preserve me"))
        a.write_bytes(b"beta")
        b.write_bytes(b"alpha")
        changed = [self.prepared(a, "beta"), self.prepared(b, "alpha")]
        new = self.prepared(self.audio_root / "new.wav", "new")
        self.scan_in_order(root, [*changed, new], unreadable=b)
        self.assertEqual(self.catalog.get_sample(first)["all_paths"], [str(a)])
        self.assertEqual(self.catalog.get_sample(second)["all_paths"], [str(b)])
        self.assertIsNotNone(self.database.fetch_one("SELECT 1 FROM samples WHERE content_hash='new'"))
        self.scan_in_order(root, changed)
        self.assertEqual(self.catalog.get_sample(first)["all_paths"], [str(b)])
        self.assertEqual(self.catalog.get_sample(first)["notes"], "Preserve me")
        self.assertEqual(self.catalog.get_sample(second)["notes"], "")

    def test_scan_replacement_waits_for_rename_to_a_new_path(self):
        root = self.catalog.add_root(str(self.audio_root))
        source, moved = self.audio_root / "source.wav", self.audio_root / "moved.wav"
        old = self.ingest_prepared(root, self.prepared(source, "original"))
        self.catalog.patch_sample(old, SamplePatch(notes="Follow the sound", favorite=True))
        source.rename(moved)
        self.write_fixture(source, "new")
        self.scan_in_order(root, [self.prepared(source, "new"), self.prepared(moved, "original")])
        self.assertEqual(self.catalog.get_sample(old)["all_paths"], [str(moved)])
        self.assertEqual(self.catalog.get_sample(old)["notes"], "Follow the sound")
        new = self.database.fetch_one("SELECT notes,favorite FROM samples WHERE content_hash='new'")
        self.assertEqual(tuple(new), ("", 0))

    def test_cancelled_and_paused_swaps_keep_last_complete_mapping(self):
        root = self.catalog.add_root(str(self.audio_root))
        a, b = self.audio_root / "a.wav", self.audio_root / "b.wav"
        first = self.ingest_prepared(root, self.prepared(a, "alpha"))
        second = self.ingest_prepared(root, self.prepared(b, "beta"))
        self.catalog.patch_sample(first, SamplePatch(notes="Alpha edit"))
        a.write_bytes(b"beta")
        b.write_bytes(b"alpha")
        changed = [self.prepared(a, "beta"), self.prepared(b, "alpha")]
        for stop in ("cancelled", "paused"):
            self.scan_in_order(root, changed, stop=stop)
            self.assertEqual(self.catalog.get_sample(first)["all_paths"], [str(a)])
            self.assertEqual(self.catalog.get_sample(second)["all_paths"], [str(b)])
        self.scan_in_order(root, changed)
        self.assertEqual(self.catalog.get_sample(first)["all_paths"], [str(b)])
        self.assertEqual(self.catalog.get_sample(first)["notes"], "Alpha edit")
        self.assertEqual(self.catalog.get_sample(second)["all_paths"], [str(a)])

    def test_scan_transfers_only_last_copy_and_respects_offline_duplicates(self):
        root = self.catalog.add_root(str(self.audio_root))
        external = self.path / "external"
        external.mkdir()
        other = self.catalog.add_root(str(external))
        a, b = self.audio_root / "a.wav", self.audio_root / "b.wav"
        first = self.ingest_prepared(root, self.prepared(a, "alpha"))
        second = self.ingest_prepared(root, self.prepared(b, "beta"))
        self.ingest_prepared(other, self.prepared(external / "copy.wav", "beta"))
        self.database.execute("UPDATE file_locations SET status='offline' WHERE root_id=?", (other["id"],))
        self.catalog.patch_sample(first, SamplePatch(notes="Transfer", favorite=True))
        self.catalog.patch_sample(second, SamplePatch(notes="Keep offline", favorite=True))
        self.write_fixture(a, "new alpha")
        self.write_fixture(b, "new beta")
        self.scan_in_order(root, [self.prepared(b, "new-beta"), self.prepared(a, "new-alpha")])
        self.assertIsNone(self.catalog.get_sample(first))
        self.assertEqual(self.catalog.get_sample(second)["notes"], "Keep offline")
        rows = self.database.fetch_all("SELECT content_hash, notes, favorite FROM samples ORDER BY content_hash")
        self.assertEqual([tuple(row) for row in rows], [
            ("beta", "Keep offline", 1), ("new-alpha", "Transfer", 1), ("new-beta", "", 0)
        ])

    def test_mid_swap_write_failure_rolls_back_both_paths(self):
        root = self.catalog.add_root(str(self.audio_root))
        a, b = self.audio_root / "a.wav", self.audio_root / "b.wav"
        first = self.ingest_prepared(root, self.prepared(a, "alpha"))
        second = self.ingest_prepared(root, self.prepared(b, "beta"))
        a.write_bytes(b"beta")
        b.write_bytes(b"alpha")
        changed = [self.prepared(a, "beta"), self.prepared(b, "alpha")]
        self.database.execute(
            """CREATE TRIGGER fail_second_move BEFORE UPDATE ON file_locations
               WHEN NEW.content_hash='alpha'
               BEGIN SELECT RAISE(ABORT, 'write failed'); END"""
        )
        self.scan_in_order(root, changed)
        self.assertIn("2 errors", self.catalog.jobs.update.call_args.kwargs["message"])
        self.assertEqual(self.catalog.get_sample(first)["all_paths"], [str(a)])
        self.assertEqual(self.catalog.get_sample(second)["all_paths"], [str(b)])
        self.database.execute("DROP TRIGGER fail_second_move")
        self.scan_in_order(root, changed)
        self.assertEqual(self.catalog.get_sample(first)["all_paths"], [str(b)])
        self.assertEqual(self.catalog.get_sample(second)["all_paths"], [str(a)])

    def test_concurrent_patches_protect_both_fields_on_reanalysis(self):
        root = self.catalog.add_root(str(self.audio_root))
        item = self.prepared(self.audio_root / "edited.wav", "one")
        sample_id = self.ingest_prepared(root, item)
        entered, release = threading.Event(), threading.Event()

        class SlowPatch(SamplePatch):
            def model_dump(self, **kwargs):
                entered.set()
                if not release.wait(5):
                    raise AssertionError("Timed out waiting for the other edit")
                return super().model_dump(**kwargs)

        with ThreadPoolExecutor(max_workers=1) as pool:
            edit = pool.submit(self.catalog.patch_sample, sample_id, SlowPatch(tags=["custom"]))
            try:
                self.assertTrue(entered.wait(5))
                self.catalog.patch_sample(sample_id, SamplePatch(bpm=99))
            finally:
                release.set()
            edit.result()
        row = self.database.fetch_one("SELECT manual_fields_json FROM samples WHERE id=?", (sample_id,))
        self.assertEqual(json.loads(row["manual_fields_json"]), ["bpm", "tags"])
        self.database.execute("UPDATE samples SET embedding_version=NULL WHERE id=?", (sample_id,))
        self.ingest_prepared(root, item)
        sample = self.catalog.get_sample(sample_id)
        self.assertEqual((sample["bpm"], sample["tags"]), (99, ["custom"]))

    def test_patch_rolls_back_with_search_index_and_null_clears_notes(self):
        root = self.catalog.add_root(str(self.audio_root))
        sample_id = self.ingest_prepared(root, self.prepared(self.audio_root / "hit.wav", "one"))
        self.catalog.patch_sample(sample_id, SamplePatch(notes="Original"))
        with (
            patch.object(self.catalog, "_rebuild_search_document", side_effect=RuntimeError("index failed")),
            self.assertRaisesRegex(RuntimeError, "index failed"),
        ):
            self.catalog.patch_sample(sample_id, SamplePatch(notes="Other", favorite=True))
        sample = self.catalog.get_sample(sample_id)
        self.assertEqual((sample["notes"], sample["favorite"]), ("Original", False))
        self.assertIsNone(self.database.fetch_one("SELECT 1 FROM collection_samples"))
        cleared = self.catalog.patch_sample(sample_id, SamplePatch(notes=None))
        self.assertEqual(cleared["notes"], "")
        self.assertIsNone(self.database.fetch_one("SELECT 1 FROM sample_search WHERE sample_search MATCH 'Original'"))

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for audio fingerprints")
    def test_acoustic_index_distinguishes_sounds_with_the_same_filename(self):
        root = self.catalog.add_root(str(self.audio_root))
        paths = [self.audio_root / str(index) / "texture.wav" for index in range(2)]
        ids = []
        for index, path in enumerate(paths):
            self.write_tone(path, active_half=index)
            ids.append(self.ingest_prepared(root, self.prepared(path, content_hash(path))))
        query = acoustic_fingerprint(paths[0])
        results = self.vectors.search(query, model_version=ACOUSTIC_MODEL_VERSION)
        self.assertEqual(results[0]["sample_id"], ids[0])
        self.assertAlmostEqual(results[0]["score"], 1.0, places=5)
        self.assertLess(results[1]["score"], 0.1)
        self.assertEqual(self.vectors.search(query), [])

    def test_legacy_mixed_vectors_are_reindexed_without_changing_annotations(self):
        root = self.catalog.add_root(str(self.audio_root))
        prepared = self.prepared(self.audio_root / "legacy.wav", "legacy-audio")
        sample_id = self.ingest_prepared(root, prepared)
        self.catalog.patch_sample(sample_id, SamplePatch(notes="Retain this"))
        legacy_version = "laion-clap-htsat-unfused@8fa0f1c"
        self.vectors.delete_samples([sample_id])
        self.vectors.upsert(
            vector_id="legacy-text-hash", sample_id=sample_id, vector=[1.0] + [0.0] * 511,
            start_seconds=0, end_seconds=1, kind="summary", model_version=legacy_version,
        )
        self.database.execute("UPDATE samples SET embedding_version=? WHERE id=?", (legacy_version, sample_id))
        self.assertEqual(self.vectors.search([1.0] + [0.0] * 511), [])
        with patch.object(self.catalog, "_prepare_candidate", return_value=prepared) as prepare:
            self.assertEqual(self.catalog._ingest_file(root["id"], prepared.candidate.path), sample_id)
        prepare.assert_called_once()
        row = self.database.fetch_one("SELECT embedding_version,notes FROM samples WHERE id=?", (sample_id,))
        self.assertEqual((row["embedding_version"], row["notes"]), (ACOUSTIC_MODEL_VERSION, "Retain this"))
        self.assertIsNone(self.database.fetch_one("SELECT 1 FROM vector_fallback WHERE model_version=?", (legacy_version,)))

    def test_vector_revision_commits_with_index_changes_and_survives_restart(self):
        root = self.catalog.add_root(str(self.audio_root))
        before = self.vectors.revision
        sample_id = self.ingest_prepared(root, self.prepared(self.audio_root / "revision.wav", "revision"))
        committed = self.vectors.revision
        self.assertGreater(committed, before)
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            with self.database.connection():
                self.vectors.upsert(
                    vector_id="rolled-back", sample_id=sample_id, vector=[1.0] + [0.0] * 511,
                    start_seconds=0, end_seconds=1, kind="summary",
                )
                raise RuntimeError("rollback")
        self.assertEqual(self.vectors.revision, committed)
        with patch.object(VectorStore, "_connect_lance"):
            restarted = VectorStore(self.path / "vectors", self.database)
        self.assertEqual(restarted.revision, committed)
        self.catalog.delete_root(root["id"])
        self.assertGreater(self.vectors.revision, committed)


if __name__ == "__main__":
    unittest.main()
