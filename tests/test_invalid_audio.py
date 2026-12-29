from __future__ import annotations

import hashlib
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from backend import audio
from backend.audio import AudioDecodeError, acoustic_fingerprint, analyze_and_hash_audio
from backend.catalog import Catalog
from backend.database import Database, utcnow
from backend.schemas import SamplePatch, SearchPlan
from backend.search import SearchService
from backend.vector_store import ACOUSTIC_MODEL_VERSION, MODEL_VERSION, VectorStore


class TestDecoderBounds(unittest.TestCase):
    def test_stalled_hash_process_is_killed_and_reaped_in_both_paths(self):
        processes = []
        popen = subprocess.Popen

        def stall(command, **kwargs):
            protocol = command.index("-protocol_whitelist")
            self.assertLess(protocol, command.index("-i"))
            self.assertEqual(command[protocol + 1], "file")
            child = popen(
                [sys.executable, "-I", "-c", "import time; time.sleep(10)"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                **kwargs,
            )
            processes.append(child)
            return child

        with (
            patch.object(audio, "_HASH_TIMEOUT_SECONDS", 0.25),
            patch.object(audio, "_analyze_with_soundfile", return_value=None),
            patch.object(audio, "_basic_metadata", return_value=(1, 48000, 1, 16)),
            patch.object(audio.shutil, "which", return_value="ffmpeg"),
            patch.object(audio.subprocess, "Popen", side_effect=stall),
        ):
            for operation in (audio.content_hash, audio.analyze_and_hash_audio):
                with self.subTest(operation=operation.__name__):
                    started = time.monotonic()
                    with self.assertRaises(subprocess.TimeoutExpired):
                        operation(Path("stalled.wav"))
                    self.assertLess(time.monotonic() - started, 5)
                    child = processes[-1]
                    self.assertIsNotNone(child.returncode)
                    self.assertTrue(child.stdout.closed)
        self.assertEqual(len(processes), 2)

    def test_preview_limit_does_not_truncate_the_content_hash(self):
        popen = subprocess.Popen

        def stream(command, **kwargs):
            return popen(
                [sys.executable, "-I", "-c", "import sys; sys.stdout.buffer.write(b'abc'*1000000)"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                **kwargs,
            )

        with (
            patch.object(audio, "_MAX_PREVIEW_BYTES", 60),
            patch.object(audio.subprocess, "Popen", side_effect=stream),
        ):
            digest, prefix = audio._hash_pcm("ffmpeg", Path("valid.wav"), 1, 60)
            full_digest, overflow = audio._hash_pcm("ffmpeg", Path("valid.wav"), 1, 600)
        self.assertEqual(digest, hashlib.sha256(b"abc" * 1_000_000).hexdigest())
        self.assertEqual(full_digest, digest)
        self.assertEqual(prefix, b"abc" * 20)
        self.assertFalse(overflow)


class TestScanRecovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.audio = self.base / "library"
        self.audio.mkdir()
        self.db = Database(self.base / "catalog.sqlite3")
        with patch.object(VectorStore, "_connect_lance"):
            self.vectors = VectorStore(self.base / "vectors", self.db)
        self.jobs = Mock()
        self.jobs.scan_control.return_value = (False, False)
        self.embedder = Mock(spec=["_load", "audio_batch"])
        self.embedder._load.return_value = False
        self.catalog = Catalog(self.db, self.vectors, self.embedder, self.jobs, cpu_workers=1)
        self.addCleanup(self.catalog._embedding_pool.shutdown)
        self.addCleanup(self.catalog._storage_pool.shutdown)
        self.root = self.catalog.add_root(str(self.audio))["id"]

    def write_wav(self, name, frames=480):
        path = self.audio / name
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(48000)
            wav.writeframes(b"\x00\x00" * frames)
        return path

    def scan(self):
        self.catalog._scan("job", self.root)

    def keyword_ids(self, keyword):
        search = SearchService(self.db, self.catalog, self.vectors, self.embedder)
        with patch.object(self.embedder, "_load", return_value=False):
            return [sample.id for sample in search.search(SearchPlan(query_text=keyword)).results]

    def test_empty_and_unreadable_files_have_no_fingerprint_or_metadata(self):
        empty = self.write_wav("empty.wav", frames=0)
        broken = self.audio / "broken.wav"
        broken.write_bytes(b"not an audio stream")
        for path in (empty, broken):
            for operation in (acoustic_fingerprint, analyze_and_hash_audio):
                with self.subTest(file=path.name, operation=operation.__name__):
                    with self.assertRaises(AudioDecodeError):
                        operation(path)
        with self.assertRaises(AudioDecodeError):
            self.catalog.import_file(broken, self.audio)
        self.assertEqual(self.db.fetch_all("SELECT id FROM samples"), [])

    def test_corrupt_file_does_not_change_real_neighbors_in_either_index(self):
        self.write_wav("valid.wav")
        (self.audio / "broken.wav").write_bytes(b"not audio")
        self.embedder.audio_batch.return_value = [[1.0] + [0.0] * 511]
        for clap, version in ((False, ACOUSTIC_MODEL_VERSION), (True, MODEL_VERSION)):
            with self.subTest(clap=clap):
                self.embedder._load.return_value = clap
                self.scan()
                rows = self.db.fetch_all("SELECT * FROM samples")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["name"], "valid")
                self.assertEqual(rows[0]["analysis_status"], "ready")
                self.assertEqual(rows[0]["embedding_version"], version)
                self.assertEqual(self.keyword_ids("valid"), [rows[0]["id"]])
                self.assertIn("1 error", self.jobs.update.call_args.kwargs["message"])
        self.embedder.audio_batch.assert_called_once()

    def test_encoder_failure_isolated_to_one_file_and_metadata_survives(self):
        self.write_wav("first.wav")
        self.write_wav("second.wav", frames=960)
        self.embedder._load.return_value = True

        def encode(requests, **kwargs):
            if any(path.stem == "second" for path, _, _ in requests):
                raise ValueError("Cannot encode second")
            return [[1.0] + [0.0] * 511 for _ in requests]

        self.embedder.audio_batch.side_effect = encode
        self.scan()
        first, second = self.db.fetch_all("SELECT * FROM samples ORDER BY name")
        self.assertEqual(first["analysis_status"], "ready")
        self.assertEqual(second["analysis_status"], "failed")
        self.assertIn("Cannot encode second", second["analysis_error"])
        self.assertEqual(self.keyword_ids("first"), [first["id"]])
        self.assertEqual(self.keyword_ids("second"), [second["id"]])
        self.assertEqual(
            [row["sample_id"] for row in self.db.fetch_all("SELECT DISTINCT sample_id FROM vector_fallback")],
            [first["id"]],
        )
        self.assertEqual(self.embedder.audio_batch.call_count, 3)

    def test_partial_batch_never_assigns_a_vector_to_the_wrong_sample(self):
        self.write_wav("first.wav")
        self.write_wav("second.wav", frames=960)
        self.embedder._load.return_value = True

        def encode(requests, **kwargs):
            path = requests[-1][0]
            return [[1.0 if path.stem == "first" else -1.0] + [0.0] * 511]

        self.embedder.audio_batch.side_effect = encode
        self.scan()
        rows = self.db.fetch_all("SELECT id FROM samples ORDER BY name")
        self.assertEqual([self.vectors.summary_vector(row["id"])[0] for row in rows], [1.0, -1.0])

    def test_failed_storage_keeps_keywords_searchable(self):
        self.write_wav("neighbor.wav")
        with patch.object(self.vectors, "replace_samples", side_effect=RuntimeError("storage unavailable")):
            self.scan()
        row = self.db.fetch_one("SELECT * FROM samples")
        self.assertEqual(row["analysis_status"], "failed")
        self.assertEqual(self.keyword_ids("neighbor"), [row["id"]])

    def test_corrupt_replacement_is_rechecked_without_losing_edits(self):
        source = self.write_wav("recoverable.wav")
        self.scan()
        sample_id = self.db.fetch_one("SELECT id FROM samples")["id"]
        self.catalog.patch_sample(sample_id, SamplePatch(notes="keep this"))
        source.write_bytes(b"not audio")
        self.scan()
        self.assertEqual(self.catalog.get_sample(sample_id)["analysis_status"], "failed")
        self.assertEqual(self.db.fetch_all("SELECT vector_id FROM vector_fallback"), [])
        self.assertEqual(self.db.fetch_all("SELECT sample_id FROM sample_search"), [])
        self.write_wav(source.name)
        self.scan()
        sample = self.catalog.get_sample(sample_id)
        self.assertEqual(sample["notes"], "keep this")
        self.assertEqual(sample["analysis_status"], "ready")
        self.assertEqual(self.keyword_ids("recoverable"), [sample_id])

    def test_old_ready_record_without_audio_frames_is_checked_even_when_stats_match(self):
        source = self.write_wav("old.wav")
        self.scan()
        source.write_bytes(b"bad file")
        stat = source.stat()
        self.db.execute("UPDATE samples SET duration=NULL,waveform_json='[]'")
        self.db.execute(
            "UPDATE file_locations SET file_size=?,modified_ns=?",
            (stat.st_size, stat.st_mtime_ns),
        )
        self.scan()
        self.assertEqual(self.db.fetch_one("SELECT analysis_status FROM samples")[0], "failed")
        self.assertEqual(self.db.fetch_all("SELECT vector_id FROM vector_fallback"), [])

    def test_bad_copy_does_not_invalidate_a_healthy_duplicate(self):
        damaged = self.write_wav("damaged.wav")
        healthy = self.write_wav("healthy.wav")
        self.scan()
        damaged.write_bytes(b"bad file")
        self.scan()
        row = self.db.fetch_one("SELECT id,analysis_status FROM samples")
        self.assertEqual(row["analysis_status"], "ready")
        self.assertEqual(Path(self.catalog.get_sample(row["id"])["path"]), healthy)
        self.assertEqual(len(self.db.fetch_all("SELECT vector_id FROM vector_fallback")), 1)

    def test_scan_failure_clears_scanning_state_and_can_retry(self):
        with patch("backend.catalog.iter_audio_files", side_effect=RuntimeError("scan interrupted")):
            with self.assertRaisesRegex(RuntimeError, "scan interrupted"):
                self.scan()
        self.assertEqual(self.catalog.list_roots()[0]["status"], "failed")
        self.scan()
        self.assertEqual(self.catalog.list_roots()[0]["status"], "ready")

    def test_missing_locations_and_shared_document_rebuild_use_bounded_parameters(self):
        other = self.base / "other"
        other.mkdir()
        other_root = self.catalog.add_root(str(other))["id"]
        now = utcnow()
        ids = [str(index) for index in range(41)]
        self.db.executemany(
            """INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at)
            VALUES(?,?,?,'.wav',?,?)""",
            [(key, key, key, now, now) for key in ids],
        )
        for owner, path in ((self.root, self.audio), (other_root, other)):
            self.db.executemany(
                """INSERT INTO file_locations(id, sample_id,root_id,path,normalized_path,
                   file_size,modified_ns,last_seen_at) VALUES(?,?,?,?,?,0,0,?)""",
                [(f"{owner}-{key}", key, owner, str(path / f"{key}.wav"),
                  str(path / f"{key}.wav"), now) for key in ids],
            )
        connect = self.db._connect

        def limited_connection():
            conn = connect()
            conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 40)
            return conn

        with patch.object(self.db, "_connect", side_effect=limited_connection):
            self.scan()
            self.assertEqual(len(self.db.fetch_all("SELECT id FROM file_locations WHERE status='missing'")), 41)
            self.catalog.delete_root(self.root)
        rows = self.db.fetch_all("SELECT path_text FROM sample_search")
        self.assertEqual(len(rows), 41)
        self.assertTrue(all("other" in row["path_text"] for row in rows))
