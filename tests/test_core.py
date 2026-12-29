from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import unittest
import wave
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import ValidationError

from backend.audio import (
    AudioFeatures,
    analyze_and_hash_audio,
    browser_audio_path,
    content_hash,
    iter_audio_files,
    normalize_search_text,
)
from backend.catalog import (
    Catalog,
    FileCandidate,
    JobRunner,
    PreparedFile,
    WatchManager,
    _clap_window_starts,
)
from backend.database import FAVORITES_COLLECTION_ID, Database
from backend.config import get_settings, system_cpu_counts
from backend.llm import MODEL_CANDIDATES, OllamaBackend
from backend.schemas import SearchFilters, SearchPlan, SamplePatch
from backend.search import (
    SearchService,
    apply_explicit_text_filters,
    bpm_compatibility,
    fts_query,
    key_compatibility,
    match_score,
)
from backend.system import choose_windows_folder
from backend.stems import StemService
from backend.vector_store import (
    ACOUSTIC_MODEL_VERSION,
    MODEL_VERSION,
    Embedder,
    VectorStore,
    clap_batch_size_for_profile,
    detect_torch_device,
    estimated_clap_vram_mib,
)


def write_tone(path: Path, frequency: float = 110, seconds: float = 0.25) -> None:
    sample_rate = 8_000
    frames = int(sample_rate * seconds)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        for index in range(frames):
            value = int(math.sin(index * frequency * math.tau / sample_rate) * 12_000)
            output.writeframesraw(struct.pack("<h", value))


class AudioUtilitiesTest(unittest.TestCase):
    def test_clap_uses_transformers_5_audio_api_and_pooled_embeddings(self):
        class FakeTensor:
            def __init__(self, values):
                self.values = values

            def to(self, _device):
                return self

            def __iter__(self):
                return (FakeTensor(values) for values in self.values)

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class FakeModel:
            def parameters(self):
                return iter([SimpleNamespace(device="cpu")])

            def get_audio_features(self, **_inputs):
                return SimpleNamespace(
                    pooler_output=FakeTensor([[3.0, 4.0]])
                )

        received = {}

        def processor(**inputs):
            received.update(inputs)
            return {"input_features": FakeTensor([])}

        embedder = Embedder("test-model")
        embedder._model = FakeModel()
        embedder._processor = processor
        embedder._torch = SimpleNamespace(inference_mode=nullcontext)

        self.assertEqual(embedder.audio_arrays_batch([object()]), [[0.6, 0.8]])
        self.assertIn("audio", received)
        self.assertNotIn("audios", received)

    @unittest.skipUnless(os.name == "nt", "Windows folder picker")
    @patch("backend.system.ctypes.windll.user32.GetForegroundWindow", return_value=123)
    @patch("backend.system.subprocess.run")
    def test_windows_folder_picker_returns_selected_path(
        self, run, get_foreground_window
    ):
        run.return_value = subprocess.CompletedProcess([], 0, "D:\\Samples", "")
        self.assertEqual(choose_windows_folder(), "D:\\Samples")
        get_foreground_window.assert_called_once_with()
        self.assertEqual(run.call_args.args[0][-2:], ["-OwnerHandle", "123"])

    def test_clap_windows_are_full_length_and_tail_anchored(self):
        self.assertEqual(_clap_window_starts(10), [0.0])
        self.assertEqual(_clap_window_starts(12), [0.0, 2])
        self.assertEqual(_clap_window_starts(20), [0.0, 5.0, 10.0])
        self.assertEqual(_clap_window_starts(21), [0.0, 5.0, 10.0, 11])
        self.assertEqual(_clap_window_starts(130)[-1], 110)

    def test_filename_normalization_preserves_music_tokens(self):
        self.assertEqual(
            normalize_search_text("TR808_Kick-Cm_128BPM.wav"),
            "tr808 kick cm 128bpm wav",
        )

    def test_recursive_scan_filters_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            nested = root / "pack" / "drums"
            nested.mkdir(parents=True)
            write_tone(nested / "kick.wav")
            (nested / "notes.txt").write_text("not audio", encoding="utf-8")
            self.assertEqual(
                [path.name for path in iter_audio_files(root)],
                ["kick.wav"],
            )

    def test_single_decode_analysis_matches_versioned_pcm_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tone.wav"
            write_tone(path, seconds=1)
            with patch(
                "backend.audio._basic_metadata",
                side_effect=AssertionError("PCM WAV should not launch ffprobe"),
            ):
                analyzed = analyze_and_hash_audio(path)
            self.assertEqual(analyzed.content_hash, content_hash(path))
            self.assertTrue(analyzed.content_hash.startswith("pcm-v2:8000:1:"))
            self.assertIsNotNone(analyzed.clap_audio)
            self.assertAlmostEqual(len(analyzed.clap_audio) / 48000, 1, places=1)
            self.assertIn("decode_hash", analyzed.timings)

    def test_soundfile_unsupported_subtype_falls_back_to_ffmpeg(self):
        with tempfile.TemporaryDirectory() as directory:
            import numpy as np
            import soundfile as sf
            from backend import audio as audio_module

            path = Path(directory) / "float.wav"
            sf.write(path, np.zeros(8_000, dtype=np.float32), 8_000, subtype="FLOAT")
            with patch(
                "backend.audio._basic_metadata",
                wraps=audio_module._basic_metadata,
            ) as metadata:
                analyzed = analyze_and_hash_audio(path)
            metadata.assert_called_once_with(path)
            self.assertEqual(analyzed.content_hash, content_hash(path))
            self.assertIsNotNone(analyzed.clap_audio)

    def test_aiff_playback_uses_cached_browser_safe_wav(self):
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("FFmpeg is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav = root / "source.wav"
            aiff = root / "source.aiff"
            write_tone(wav)
            subprocess.run(
                [ffmpeg, "-v", "error", "-y", "-i", wav, aiff],
                check=True,
            )
            preview = browser_audio_path(aiff, root / "cache", "sample-id")
            self.assertEqual(preview.suffix, ".wav")
            with wave.open(str(preview), "rb") as decoded:
                self.assertEqual(decoded.getsampwidth(), 2)
            self.assertEqual(
                browser_audio_path(aiff, root / "cache", "sample-id"),
                preview,
            )


class RankingTest(unittest.TestCase):
    @patch("backend.config.psutil.cpu_count", return_value=8)
    @patch("backend.config.os.cpu_count", return_value=16)
    def test_ingestion_defaults_to_two_cpu_workers(
        self, _os_count, psutil_count
    ):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(system_cpu_counts(), (8, 16))
            self.assertEqual(get_settings().ingest_cpu_workers, 2)
            psutil_count.return_value = 1
            self.assertEqual(get_settings().ingest_cpu_workers, 2)

    def test_api_host_must_be_a_loopback_ip(self):
        for host in ("127.0.0.1", "127.0.0.2", "::1", "localhost"):
            with self.subTest(host=host), patch.dict(
                os.environ, {"SAMPLE_LIBRARY_HOST": host}, clear=True
            ):
                self.assertEqual(get_settings().host, host)
        for host in ("0.0.0.0", "192.168.1.10", "example.com"):
            with self.subTest(host=host), patch.dict(
                os.environ, {"SAMPLE_LIBRARY_HOST": host}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "loopback IP address"):
                    get_settings()

    def test_ollama_url_must_remain_local(self):
        for url in ("http://127.0.0.1:11434", "http://localhost:11434", "http://[::1]:11434"):
            with self.subTest(url=url), patch.dict(
                os.environ, {"OLLAMA_URL": url}, clear=True
            ):
                self.assertEqual(get_settings().ollama_url, url)
        for url in (
            "https://127.0.0.1:11434",
            "http://192.168.1.10:11434",
            "http://example.com:11434",
            "http://127.0.0.1",
        ):
            with self.subTest(url=url), patch.dict(
                os.environ, {"OLLAMA_URL": url}, clear=True
            ):
                with self.assertRaisesRegex(ValueError, "loopback HTTP URL"):
                    get_settings()

    def test_ml_device_auto_prefers_cuda_then_xpu_then_cpu(self):
        cuda = SimpleNamespace(is_available=lambda: True)
        xpu = SimpleNamespace(is_available=lambda: True)
        torch = SimpleNamespace(cuda=cuda, xpu=xpu)
        self.assertEqual(detect_torch_device("auto", torch), "cuda")

        cuda.is_available = lambda: False
        self.assertEqual(detect_torch_device("auto", torch), "xpu")

        xpu.is_available = lambda: False
        self.assertEqual(detect_torch_device("auto", torch), "cpu")
        self.assertEqual(detect_torch_device("xpu", torch), "cpu")

    def test_ml_device_rejects_unknown_backend(self):
        with patch.dict(os.environ, {"ML_DEVICE": "directml"}, clear=True):
            with self.assertRaisesRegex(ValueError, "auto, cuda, xpu, or cpu"):
                get_settings()

    def test_clap_batch_rounds_down_to_fit_half_of_vram(self):
        profile = {
            "total_mib": 8_192,
            "base_mib": 448,
            "per_clip_mib": 16,
        }
        batch_size = clap_batch_size_for_profile(profile, 0.5)
        self.assertEqual(batch_size, 224)
        self.assertAlmostEqual(
            estimated_clap_vram_mib(profile, batch_size) / profile["total_mib"],
            0.5,
            delta=0.01,
        )

    def test_phi4_mini_is_the_default_local_llm(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_settings().ollama_model, "phi4-mini:3.8b")
        self.assertEqual(
            [candidate["id"] for candidate in MODEL_CANDIDATES],
            ["phi4-mini:3.8b"],
        )

    def test_half_time_bpm_is_compatible(self):
        self.assertGreater(bpm_compatibility(140, 70), 0.95)

    def test_relative_keys_are_compatible(self):
        self.assertGreater(key_compatibility("C", "Am"), 0.9)
        self.assertEqual(key_compatibility("C", "C"), 1)

    def test_keyword_query_ignores_filler_words_and_allows_partial_matches(self):
        self.assertEqual(
            fts_query("a dreamy piano in Am with texture"),
            '"dreamy"* OR "piano"* OR "am"* OR "texture"*',
        )

    def test_match_score_is_bounded_and_uses_only_applied_signals(self):
        plan = SearchPlan(query_text="kick")
        semantic_only = match_score(
            plan,
            {"vector_rank": 1, "bm25_rank": None},
            semantic_score=0.65,
            keyword_score=0,
            bpm_score=0,
            key_score=0,
            keyword_applied=False,
            target_bpm=None,
        )
        exact_keyword = match_score(
            plan,
            {"vector_rank": 1, "bm25_rank": 142},
            semantic_score=0.65,
            keyword_score=1,
            bpm_score=0,
            key_score=0,
            keyword_applied=True,
            target_bpm=None,
        )

        self.assertAlmostEqual(semantic_only, 0.65)
        self.assertAlmostEqual(exact_keyword, (0.6 * 0.65 + 0.25) / 0.85)
        self.assertLessEqual(exact_keyword, 1)

    def test_search_plan_rejects_unknown_fields(self):
        with self.assertRaises(ValidationError):
            SearchPlan.model_validate({"query_text": "kick", "sql": "DROP TABLE"})

    def test_stem_search_forwards_contrastive_mode_to_every_stem(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            source = cache / "song.wav"
            source.write_bytes(b"audio")
            def separate(path, start, target):
                self.assertEqual((path, start), (source, 37.5))
                for name in ("vocals", "drums", "bass", "other"):
                    (target / f"{name}.wav").write_bytes(b"stem")

            class RecordingJobs:
                def __init__(self):
                    self.updates = []

                def update(self, *args, **kwargs):
                    self.updates.append((args, kwargs))

            class RecordingSearch:
                def __init__(self):
                    self.plans = []

                def search(self, plan):
                    self.plans.append(plan)
                    return SimpleNamespace(results=[])

            jobs = RecordingJobs()
            search = RecordingSearch()
            service = StemService(cache, jobs, search, SimpleNamespace())
            with patch.object(service, "_separate", side_effect=separate):
                service._run("job", source, None, "contrastive", 37.5)

            self.assertEqual([plan.mode for plan in search.plans], ["contrastive"] * 4)
            self.assertEqual(
                [plan.audio_start_seconds for plan in search.plans],
                [0] * 4,
            )
            self.assertEqual(search.plans[0].filters.sound_types, ["vocal"])
            self.assertEqual(
                search.plans[1].filters.sound_types,
                [
                    "kick",
                    "snare",
                    "clap",
                    "closed hat",
                    "open hat",
                    "hat",
                    "cymbal",
                    "percussion",
                ],
            )
            self.assertEqual(search.plans[2].filters.sound_types, ["bass"])
            self.assertEqual(search.plans[3].filters.sound_types, [])
            self.assertEqual(jobs.updates[-1][1]["payload"]["mode"], "contrastive")
            self.assertEqual(jobs.updates[-1][1]["payload"]["start_seconds"], 37.5)

    def test_stem_separation_uses_the_selected_torch_device(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            source = cache / "song.wav"
            source.write_bytes(b"audio")
            jobs = SimpleNamespace(update=lambda *args, **kwargs: None)
            search = SimpleNamespace(
                search=lambda plan: SimpleNamespace(results=[])
            )
            service = StemService(
                cache,
                jobs,
                search,
                SimpleNamespace(unload=lambda: None),
                device="xpu",
            )
            with (
                patch.object(service, "_clip", return_value=bytes(16)),
                patch(
                    "backend.stems.run_stem_command",
                    return_value=subprocess.CompletedProcess([], 0, "", ""),
                ) as run,
            ):
                service._separate(source, 0, cache)

            command = run.call_args.args[0]
            self.assertNotIn("--allow-download", command)
            self.assertEqual(command[command.index("--device") + 1], "xpu")

    def test_explicit_sound_type_filter_beats_query_inference(self):
        filters = apply_explicit_text_filters(
            "warm bass",
            SearchFilters(sound_types=["vocal"]),
        )

        self.assertEqual(filters.sound_types, ["vocal"])

    def test_qwen_planning_disables_thinking_and_validates_plain_json(self):
        class RecordingOllama(OllamaBackend):
            def __init__(self):
                super().__init__("http://unused", "qwen3.5:4b")
                self.payload = None

            def health(self):
                return {"models": ["qwen3.5:4b"]}

            def _request(self, method, path, payload=None, timeout=8):
                self.payload = payload
                plan = SearchPlan(query_text="warm analog bass")
                return {"message": {"content": plan.model_dump_json()}}

        backend = RecordingOllama()
        plan, used = backend.plan("warm analog bass", SearchPlan().filters)

        self.assertTrue(used)
        self.assertEqual(plan.query_text, "warm analog bass")
        self.assertFalse(backend.payload["think"])
        self.assertEqual(backend.payload["format"], "json")
        self.assertNotIn('"$defs"', backend.payload["messages"][0]["content"])

    def test_qwen_explanations_disable_thinking(self):
        class RecordingOllama(OllamaBackend):
            def __init__(self):
                super().__init__("http://unused", "qwen3.5:4b")
                self.payload = None

            def health(self):
                return {"models": ["qwen3.5:4b"]}

            def _request(self, method, path, payload=None, timeout=8):
                self.payload = payload
                return {"message": {"content": "Kick_808.wav is the closest match."}}

        backend = RecordingOllama()
        answer = backend.explain("find an 808 kick", [{"name": "Kick_808.wav"}])

        self.assertEqual(answer, "Kick_808.wav is the closest match.")
        self.assertFalse(backend.payload["think"])

    def test_fallback_plan_requires_bpm_units_and_keeps_edge_ranges_valid(self):
        bare = OllamaBackend.fallback_plan("find 120 snares", SearchFilters())
        edge = OllamaBackend.fallback_plan("find 20 BPM kicks", SearchFilters())

        self.assertIsNone(bare.filters.bpm_min)
        self.assertEqual(edge.filters.bpm_min, 20)
        self.assertEqual(edge.filters.bpm_max, 25)

    def test_explicit_key_phrases_choose_exact_or_compatible(self):
        exact = OllamaBackend.fallback_plan("dreamy piano in Am", SearchFilters())
        compatible = OllamaBackend.fallback_plan(
            "dreamy piano compatible with Am", SearchFilters()
        )

        self.assertEqual((exact.filters.key, exact.filters.key_mode), ("Am", "exact"))
        self.assertEqual(
            (compatible.filters.key, compatible.filters.key_mode),
            ("Am", "compatible"),
        )

    def test_qwen_cannot_weaken_explicit_exact_key_intent(self):
        class CompatibleOllama(OllamaBackend):
            def __init__(self):
                super().__init__("http://unused", "qwen3.5:4b")

            def health(self):
                return {"models": ["qwen3.5:4b"]}

            def _request(self, method, path, payload=None, timeout=8):
                plan = SearchPlan(
                    query_text="dreamy piano",
                    filters=SearchFilters(key="Am", key_mode="compatible"),
                )
                return {"message": {"content": plan.model_dump_json()}}

        plan, used = CompatibleOllama().plan("dreamy piano in Am", SearchFilters())

        self.assertTrue(used)
        self.assertEqual((plan.filters.key, plan.filters.key_mode), ("Am", "exact"))


class CatalogSearchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.audio_root = self.root / "samples"
        self.audio_root.mkdir()
        self.database = Database(self.root / "catalog.sqlite3")
        self.embedder = Embedder("unavailable-local-test-model")
        self.vectors = VectorStore(self.root / "vectors", self.database)
        self.jobs = JobRunner(self.database)
        self.catalog = Catalog(
            self.database, self.vectors, self.embedder, self.jobs
        )
        self.search = SearchService(
            self.database, self.catalog, self.vectors, self.embedder
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_add_root_reports_inaccessible_paths_as_validation_errors(self):
        with patch("backend.catalog.Path.resolve", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(ValueError, "could not be accessed"):
                self.catalog.add_root(r"Z:\unavailable")

    def test_prepared_metadata_writes_share_one_transaction(self):
        root = self.catalog.add_root(str(self.audio_root))
        prepared = []
        for index in range(3):
            path = self.audio_root / f"batched_{index}.wav"
            write_tone(path)
            stat = path.stat()
            prepared.append(
                PreparedFile(
                    candidate=FileCandidate(
                        path=path,
                        normalized_path=str(path.resolve()).lower(),
                        file_size=stat.st_size,
                        modified_ns=stat.st_mtime_ns,
                    ),
                    content_hash=f"batch-{index}",
                    features=AudioFeatures(duration=0.25),
                )
            )

        with patch.object(
            self.database, "_connect", wraps=self.database._connect
        ) as connect:
            results = self.catalog._persist_prepared_batch(root["id"], prepared)

        self.assertEqual(connect.call_count, 1)
        self.assertTrue(all(error is None for _, error in results))
        sample_ids = [work.sample_id for work, _ in results]
        with patch.object(
            self.database, "fetch_all", wraps=self.database.fetch_all
        ) as fetch_all:
            self.catalog._rebuild_search_documents(sample_ids)
        self.assertEqual(fetch_all.call_count, 2)
        self.assertEqual(
            self.database.fetch_one(
                "SELECT COUNT(*) AS count FROM sample_search"
            )["count"],
            3,
        )

    def test_favorite_updates_the_default_collection(self):
        favorite_collection = self.database.fetch_one(
            "SELECT name FROM collections WHERE id=?", (FAVORITES_COLLECTION_ID,)
        )
        self.assertEqual(favorite_collection["name"], "Favorites")

        root = self.catalog.add_root(str(self.audio_root))
        path = self.audio_root / "favorite.wav"
        write_tone(path)
        sample_id = self.catalog._ingest_file(root["id"], path)

        updated = self.catalog.patch_sample(sample_id, SamplePatch(favorite=True))
        self.assertTrue(updated["favorite"])
        self.assertEqual(
            self.database.fetch_one(
                """
                SELECT COUNT(*) AS count FROM collection_samples
                WHERE collection_id=? AND sample_id=?
                """,
                (FAVORITES_COLLECTION_ID, sample_id),
            )["count"],
            1,
        )

        updated = self.catalog.patch_sample(sample_id, SamplePatch(favorite=False))
        self.assertFalse(updated["favorite"])
        self.assertEqual(
            self.database.fetch_one(
                """
                SELECT COUNT(*) AS count FROM collection_samples
                WHERE collection_id=? AND sample_id=?
                """,
                (FAVORITES_COLLECTION_ID, sample_id),
            )["count"],
            0,
        )

    def test_new_samples_skip_vector_delete(self):
        root = self.catalog.add_root(str(self.audio_root))
        path = self.audio_root / "new.wav"
        write_tone(path)
        stat = path.stat()
        prepared = PreparedFile(
            candidate=FileCandidate(
                path=path,
                normalized_path=str(path.resolve()).lower(),
                file_size=stat.st_size,
                modified_ns=stat.st_mtime_ns,
            ),
            content_hash="new-sample",
            features=AudioFeatures(duration=0.25),
        )

        new_work = self.catalog._persist_prepared(root["id"], prepared)
        self.assertTrue(new_work.is_new)
        vector = [1.0] + [0.0] * 511
        with (
            patch.object(self.embedder, "_load", return_value=False),
            patch.object(self.embedder, "text", return_value=vector),
            patch.object(
                self.vectors,
                "replace_samples",
                wraps=self.vectors.replace_samples,
            ) as replace,
        ):
            self.catalog._embed_batch([new_work])
        self.assertEqual(replace.call_args.kwargs["delete_sample_ids"], [])

        self.database.execute(
            "UPDATE samples SET analysis_status='pending' WHERE id=?",
            (new_work.sample_id,),
        )
        existing_work = self.catalog._persist_prepared(root["id"], prepared)
        self.assertFalse(existing_work.is_new)
        with (
            patch.object(self.embedder, "_load", return_value=False),
            patch.object(self.embedder, "text", return_value=vector),
            patch.object(
                self.vectors,
                "replace_samples",
                wraps=self.vectors.replace_samples,
            ) as replace,
        ):
            self.catalog._embed_batch([existing_work])
        self.assertEqual(
            replace.call_args.kwargs["delete_sample_ids"],
            [new_work.sample_id],
        )

    def test_deduplication_bm25_and_manual_override(self):
        first = self.audio_root / "TR808_Kick_Cm_128BPM.wav"
        duplicate = self.audio_root / "Copy_of_TR808_Kick_Cm_128BPM.wav"
        write_tone(first)
        duplicate.write_bytes(first.read_bytes())
        root = self.catalog.add_root(str(self.audio_root))
        first_id = self.catalog._ingest_file(root["id"], first)
        second_id = self.catalog._ingest_file(root["id"], duplicate)
        self.assertEqual(first_id, second_id)
        unlabeled = self.audio_root / "mystery.wav"
        write_tone(unlabeled, frequency=220)
        unlabeled_id = self.catalog._ingest_file(root["id"], unlabeled)

        locations = self.database.fetch_all(
            "SELECT * FROM file_locations WHERE sample_id=?", (first_id,)
        )
        self.assertEqual(len(locations), 2)
        direction = [1.0] + [0.0] * 511
        self.assertEqual(self.vectors.map_points(direction, direction), [])
        for sample_id in (first_id, unlabeled_id):
            self.vectors.upsert(
                vector_id=f"{sample_id}:summary:{MODEL_VERSION}",
                sample_id=sample_id,
                vector=direction,
                start_seconds=0,
                end_seconds=0.25,
                kind="summary",
                model_version=MODEL_VERSION,
            )
        points = self.vectors.map_points(direction, direction)
        self.assertEqual(points[0]["sample_id"], first_id)
        self.assertNotIn(unlabeled_id, {point["sample_id"] for point in points})
        self.assertTrue(all(point["sound_type"] for point in points))
        self.assertGreaterEqual(points[0]["x"], 0)
        self.assertLessEqual(points[0]["x"], 1)
        self.assertIn("x_score", points[0])
        self.assertIn("y_score", points[0])

        response = self.search.search(SearchPlan(query_text="TR808 kick"))
        self.assertTrue(response.results)
        self.assertEqual(response.results[0].id, first_id)
        self.assertTrue(response.results[0].signals.exact_match)
        self.assertIsNotNone(response.results[0].signals.bm25_rank)

        updated = self.catalog.patch_sample(
            first_id, SamplePatch(bpm=130, tags=["favorite kick", "808"])
        )
        self.assertEqual(updated["bpm"], 130)
        row = self.database.fetch_one(
            "SELECT manual_fields_json FROM samples WHERE id=?", (first_id,)
        )
        self.assertIn("bpm", row["manual_fields_json"])

    def test_descriptive_text_query_keeps_partial_keyword_matches(self):
        sample = self.audio_root / "Warm_Kick.wav"
        write_tone(sample)
        root = self.catalog.add_root(str(self.audio_root))
        sample_id = self.catalog._ingest_file(root["id"], sample)

        response = self.search.search(
            SearchPlan(query_text="warm acoustic kick with texture")
        )
        result = next(item for item in response.results if item.id == sample_id)

        self.assertIsNotNone(result.signals.bm25_rank)
        self.assertEqual(result.signals.keyword_score, 0.5)
        self.assertGreaterEqual(result.signals.match_score, 0)
        self.assertLessEqual(result.signals.match_score, 1)

    def test_contrastive_text_search_reverses_semantics_and_keeps_constraints(self):
        opposite = self.audio_root / "Alpha.wav"
        similar = self.audio_root / "Beta.wav"
        wrong_type = self.audio_root / "Gamma.wav"
        wrong_tempo = self.audio_root / "Delta.wav"
        for index, path in enumerate((opposite, similar, wrong_type, wrong_tempo)):
            write_tone(path, frequency=110 + index * 30)
        root = self.catalog.add_root(str(self.audio_root))
        opposite_id = self.catalog._ingest_file(root["id"], opposite)
        similar_id = self.catalog._ingest_file(root["id"], similar)
        wrong_type_id = self.catalog._ingest_file(root["id"], wrong_type)
        wrong_tempo_id = self.catalog._ingest_file(root["id"], wrong_tempo)
        for sample_id in (opposite_id, similar_id):
            self.catalog.patch_sample(sample_id, SamplePatch(bpm=140, sound_type="kick"))
        self.catalog.patch_sample(wrong_type_id, SamplePatch(bpm=140, sound_type="snare"))
        self.catalog.patch_sample(wrong_tempo_id, SamplePatch(bpm=100, sound_type="kick"))

        class DirectionAwareVectors:
            def __init__(self):
                self.vector = None
                self.sample_ids = None
                self.model_version = None

            def search(self, vector, limit=200, sample_ids=None, model_version=None):
                self.vector = vector
                self.sample_ids = sample_ids
                self.model_version = model_version
                rows = [
                    {"sample_id": opposite_id, "score": 0.95, "kind": "summary"},
                    {"sample_id": similar_id, "score": 0.05, "kind": "summary"},
                ]
                return [row for row in rows if sample_ids is None or row["sample_id"] in sample_ids]

        vectors = DirectionAwareVectors()
        search = SearchService(self.database, self.catalog, vectors, self.embedder)
        query_vector = [1.0] + [0.0] * 511
        with (
            patch.object(self.embedder, "_load", return_value=True),
            patch.object(self.embedder, "text", return_value=query_vector),
        ):
            response = search.search(
                SearchPlan(
                    query_text="dark kick at 140 BPM",
                    mode="contrastive",
                    ranking={"semantic": 1, "lexical": 0, "bpm": 0, "key": 0},
                )
            )

        self.assertEqual(vectors.vector[0], -1)
        self.assertEqual(vectors.model_version, MODEL_VERSION)
        self.assertEqual(set(vectors.sample_ids), {opposite_id, similar_id})
        self.assertEqual([item.id for item in response.results], [opposite_id, similar_id])

    def test_contrastive_audio_search_reverses_the_uploaded_reference_vector(self):
        first = self.audio_root / "First.wav"
        second = self.audio_root / "Second.wav"
        write_tone(first)
        write_tone(second, frequency=220)
        root = self.catalog.add_root(str(self.audio_root))
        first_id = self.catalog._ingest_file(root["id"], first)
        second_id = self.catalog._ingest_file(root["id"], second)
        query = self.root / "cache" / "uploads" / "reference.wav"
        query.parent.mkdir(parents=True)
        write_tone(query, frequency=330)

        class DirectionAwareVectors:
            def __init__(self):
                self.vector = None
                self.model_version = None

            def search(self, vector, limit=200, sample_ids=None, model_version=None):
                self.vector = vector
                self.model_version = model_version
                return [
                    {"sample_id": second_id, "score": 0.9, "kind": "summary"},
                    {"sample_id": first_id, "score": 0.1, "kind": "summary"},
                ]

        vectors = DirectionAwareVectors()
        search = SearchService(self.database, self.catalog, vectors, self.embedder)
        with (
            patch.object(self.embedder, "_load", return_value=True),
            patch.object(
                self.embedder,
                "audio",
                return_value=[1.0] + [0.0] * 511,
            ) as audio,
        ):
            response = search.search(
                SearchPlan(
                    audio_path=str(query),
                    audio_start_seconds=12.5,
                    mode="contrastive",
                )
            )

        audio.assert_called_once_with(query, start_seconds=12.5)
        self.assertEqual(vectors.vector[0], -1)
        self.assertEqual(vectors.model_version, MODEL_VERSION)
        self.assertEqual([item.id for item in response.results], [second_id, first_id])

    def test_import_reuses_known_audio_and_catalogs_new_audio(self):
        known = self.audio_root / "known.wav"
        write_tone(known)
        root = self.catalog.add_root(str(self.audio_root))
        known_id = self.catalog._ingest_file(root["id"], known)

        import_root = self.root / "imports"
        duplicate = import_root / "staged" / "duplicate.wav"
        duplicate.parent.mkdir(parents=True)
        duplicate.write_bytes(known.read_bytes())
        with patch.object(
            self.catalog,
            "_prepare_candidate",
            side_effect=AssertionError("exact imports should skip analysis"),
        ):
            sample_id, added, query_path = self.catalog.import_file(
                duplicate, import_root
            )
        self.assertEqual((sample_id, added, query_path), (known_id, False, known))
        self.assertEqual(len(self.catalog.list_roots()), 1)

        new_sample = import_root / "new" / "new.wav"
        new_sample.parent.mkdir(parents=True)
        write_tone(new_sample, frequency=220)
        new_id, added, query_path = self.catalog.import_file(
            new_sample, import_root
        )
        self.assertTrue(added)
        self.assertEqual(query_path, new_sample)
        self.assertEqual(len(self.catalog.list_roots()), 2)
        response = self.search.search(
            SearchPlan(audio_path=str(new_sample), exclude_sample_id=new_id)
        )
        self.assertNotIn(new_id, {sample.id for sample in response.results})

    def test_audio_search_reuses_an_indexed_samples_summary_vector(self):
        known = self.audio_root / "known.wav"
        write_tone(known)
        root = self.catalog.add_root(str(self.audio_root))
        known_id = self.catalog._ingest_file(root["id"], known)

        with (
            patch.object(self.embedder, "_load", return_value=False),
            patch(
                "backend.search.acoustic_fingerprint",
                side_effect=AssertionError("indexed audio should reuse its acoustic summary"),
            ),
            patch.object(
                self.embedder,
                "audio",
                side_effect=AssertionError("indexed audio should not be embedded again"),
            ),
            patch.object(
                self.vectors,
                "summary_vector",
                wraps=self.vectors.summary_vector,
            ) as summary_vector,
        ):
            self.search.search(
                SearchPlan(audio_path=str(known), exclude_sample_id=known_id)
            )

        summary_vector.assert_called_once_with(known_id, model_version=ACOUSTIC_MODEL_VERSION)

    def test_search_paginates_ranked_results(self):
        root = self.catalog.add_root(str(self.audio_root))
        for index in range(3):
            path = self.audio_root / f"page_{index}.wav"
            write_tone(path, frequency=220 + index * 20)
            self.catalog._ingest_file(root["id"], path)

        first = self.search.search(SearchPlan(limit=2))
        second = self.search.search(SearchPlan(limit=2, offset=2))

        self.assertEqual((len(first.results), len(second.results)), (2, 1))
        self.assertTrue({item.id for item in first.results}.isdisjoint(item.id for item in second.results))
        self.assertEqual(first.total_candidates, 3)

    def test_repeated_segments_cast_one_semantic_rrf_vote(self):
        repeated = self.audio_root / "segment_heavy.wav"
        single = self.audio_root / "single_hit.wav"
        write_tone(repeated)
        write_tone(single, frequency=220)
        root = self.catalog.add_root(str(self.audio_root))
        repeated_id = self.catalog._ingest_file(root["id"], repeated)
        single_id = self.catalog._ingest_file(root["id"], single)

        class RepeatedSegmentVectors:
            model_version = None

            def search(self, _vector, limit=200, sample_ids=None, model_version=None):
                self.model_version = model_version
                return [
                    {
                        "sample_id": repeated_id,
                        "score": 0.99,
                        "kind": "segment",
                        "start_seconds": 0,
                        "end_seconds": 10,
                    },
                    {
                        "sample_id": repeated_id,
                        "score": 0.98,
                        "kind": "segment",
                        "start_seconds": 5,
                        "end_seconds": 15,
                    },
                    {"sample_id": single_id, "score": 0.97, "kind": "summary"},
                ]

        vectors = RepeatedSegmentVectors()
        search = SearchService(self.database, self.catalog, vectors, self.embedder)
        with (
            patch.object(self.embedder, "_load", return_value=True),
            patch.object(self.embedder, "text", return_value=[1.0] + [0.0] * 511),
        ):
            response = search.search(SearchPlan(query_text="airy evolving texture"))
        by_id = {item.id: item for item in response.results}

        self.assertEqual(vectors.model_version, MODEL_VERSION)
        self.assertEqual(by_id[repeated_id].signals.vector_rank, 1)
        self.assertEqual(by_id[single_id].signals.vector_rank, 2)
        self.assertAlmostEqual(
            by_id[repeated_id].signals.rrf_score,
            round(0.60 / 61, 7),
        )
        self.assertEqual(len(by_id[repeated_id].match_regions), 2)

    def test_filename_tokens_outrank_an_unrelated_semantic_only_result(self):
        explicit = self.audio_root / "Kick_808_SP1200_01.wav"
        unrelated = self.audio_root / "Warm_Bass.wav"
        write_tone(explicit)
        write_tone(unrelated, frequency=220)
        root = self.catalog.add_root(str(self.audio_root))
        explicit_id = self.catalog._ingest_file(root["id"], explicit)
        unrelated_id = self.catalog._ingest_file(root["id"], unrelated)

        class SemanticOnlyVectors:
            model_version = None

            def search(self, _vector, limit=200, sample_ids=None, model_version=None):
                self.model_version = model_version
                return [{"sample_id": unrelated_id, "score": 0.99, "kind": "summary"}]

        fetch_all = self.database.fetch_all

        def late_lexical_match(sql, params=()):
            if "bm25(" in sql:
                return [
                    {"sample_id": f"missing-{rank}"} for rank in range(199)
                ] + [{"sample_id": explicit_id}]
            return fetch_all(sql, params)

        self.database.fetch_all = late_lexical_match

        vectors = SemanticOnlyVectors()
        search = SearchService(self.database, self.catalog, vectors, self.embedder)
        with (
            patch.object(self.embedder, "_load", return_value=True),
            patch.object(self.embedder, "text", return_value=[1.0] + [0.0] * 511),
        ):
            response = search.search(SearchPlan(query_text="808 kick"))

        self.assertEqual(vectors.model_version, MODEL_VERSION)
        self.assertEqual(response.results[0].id, explicit_id)
        self.assertTrue(response.results[0].signals.exact_match)

    def test_ordinary_text_search_applies_explicit_exact_key(self):
        am_path = self.audio_root / "Dreamy_Piano_Am.wav"
        dm_path = self.audio_root / "Dreamy_Piano_Dm.wav"
        write_tone(am_path)
        write_tone(dm_path, frequency=220)
        root = self.catalog.add_root(str(self.audio_root))
        am_id = self.catalog._ingest_file(root["id"], am_path)
        dm_id = self.catalog._ingest_file(root["id"], dm_path)
        self.catalog.patch_sample(
            am_id, SamplePatch(musical_key="Am", sound_type="piano")
        )
        self.catalog.patch_sample(
            dm_id, SamplePatch(musical_key="Dm", sound_type="piano")
        )

        class DmFirstVectors:
            model_version = None
            sample_ids = None

            def search(self, _vector, limit=200, sample_ids=None, model_version=None):
                self.model_version = model_version
                self.sample_ids = sample_ids
                if sample_ids is None:
                    return [
                        {"sample_id": dm_id, "score": 0.99, "kind": "summary"}
                    ]
                return (
                    [{"sample_id": am_id, "score": 0.8, "kind": "summary"}]
                    if am_id in sample_ids
                    else []
                )

        vectors = DmFirstVectors()
        search = SearchService(self.database, self.catalog, vectors, self.embedder)
        with (
            patch.object(self.embedder, "_load", return_value=True),
            patch.object(self.embedder, "text", return_value=[1.0] + [0.0] * 511),
        ):
            response = search.search(
                SearchPlan(
                    query_text="dreamy piano in Am",
                    ranking={"semantic": 1, "lexical": 0, "bpm": 0, "key": 0},
                )
            )

        self.assertEqual(vectors.model_version, MODEL_VERSION)
        self.assertEqual(set(vectors.sample_ids), {am_id})
        self.assertTrue(response.results)
        self.assertTrue(all(item.musical_key == "Am" for item in response.results))

    def test_semantic_axis_directions_survive_vector_store_restarts(self):
        class RecordingEmbedder:
            available = True

            def __init__(self):
                self.calls = 0

            def _load(self):
                return self.available

            def text(self, prompt):
                self.calls += 1
                value = 1.0 if "bright" in prompt or "aggressive" in prompt else -1.0
                return [value] + [0.0] * 511

        axes = {
            "x": {"negative": "Dark", "positive": "Bright"},
            "y": {"negative": "Smooth", "positive": "Aggressive"},
        }
        recording = RecordingEmbedder()
        first = self.vectors.semantic_directions("timbre", axes, recording)
        restarted = VectorStore(self.root / "vectors", self.database)
        second = restarted.semantic_directions("timbre", axes, recording)

        self.assertEqual(first, second)
        self.assertEqual(recording.calls, 4)

    def test_fallback_semantic_axes_are_not_persisted_as_clap(self):
        class RecordingEmbedder:
            def __init__(self, available, value):
                self.available = available
                self.value = value
                self.calls = 0

            def _load(self):
                return self.available

            def text(self, _prompt):
                self.calls += 1
                return [self.value] + [0.0] * 511

        axes = {
            "x": {"negative": "Dark", "positive": "Bright"},
            "y": {"negative": "Smooth", "positive": "Aggressive"},
        }
        fallback = RecordingEmbedder(False, 0.0)
        real_clap = RecordingEmbedder(True, 1.0)

        with self.assertRaisesRegex(ValueError, "CLAP is required"):
            self.vectors.semantic_directions("source", axes, fallback)
        self.assertIsNone(self.database.setting(f"semantic-directions:{MODEL_VERSION}:source"))
        restarted = VectorStore(self.root / "vectors", self.database)
        restarted.semantic_directions("source", axes, real_clap)

        self.assertEqual(fallback.calls, 0)
        self.assertEqual(real_clap.calls, 4)

    def test_scan_parallelizes_cpu_work_batches_embeddings_and_reuses_results(self):
        class RecordingEmbedder:
            error = None

            def __init__(self):
                self.batches: list[int] = []
                self.decoded_batches: list[int] = []
                self.embedding_active = threading.Event()
                self.prepared_during_embedding = threading.Event()
                self.storage_active = threading.Event()
                self.inferred_during_storage = threading.Event()

            def _load(self):
                return True

            def audio_batch(self, requests, *, decode_workers=4):
                self.batches.append(len(requests))
                return [[1.0] + [0.0] * 511 for _ in requests]

            def audio_arrays_batch(self, audios):
                if self.batches:
                    self.storage_active.wait(1)
                    if self.storage_active.is_set():
                        self.inferred_during_storage.set()
                self.batches.append(len(audios))
                self.decoded_batches.append(len(audios))
                self.embedding_active.set()
                time.sleep(0.1)
                try:
                    return [[1.0] + [0.0] * 511 for _ in audios]
                finally:
                    self.embedding_active.clear()

            def audio(self, _path, start_seconds=0, duration=10):
                return [1.0] + [0.0] * 511

            def text(self, _text):
                return [1.0] + [0.0] * 511

        for index in range(40):
            write_tone(self.audio_root / f"parallel_{index}.wav")
        root = self.catalog.add_root(str(self.audio_root))
        recording = RecordingEmbedder()
        parallel_catalog = Catalog(
            self.database,
            self.vectors,
            recording,
            self.jobs,
            cpu_workers=4,
            clap_batch_size=32,
        )
        thread_ids: set[int] = set()
        thread_lock = threading.Lock()

        def prepare(candidate):
            with thread_lock:
                thread_ids.add(threading.get_ident())
            time.sleep(0.03)
            if recording.embedding_active.is_set():
                recording.prepared_during_embedding.set()
            return PreparedFile(
                candidate=candidate,
                content_hash=f"parallel-{candidate.path.name}",
                features=AudioFeatures(duration=0.25),
                clap_audio=[0.0] * 12_000,
                timings={"decode_hash": 0.01},
            )

        store_embedding_batch = parallel_catalog._store_embedding_batch

        def delayed_storage(batch):
            recording.storage_active.set()
            try:
                time.sleep(0.1)
                return store_embedding_batch(batch)
            finally:
                recording.storage_active.clear()

        with (
            patch.object(parallel_catalog, "_prepare_candidate", side_effect=prepare),
            patch.object(
                parallel_catalog,
                "_store_embedding_batch",
                side_effect=delayed_storage,
            ),
        ):
            job_id = self.jobs.create("scan", root_id=root["id"])
            parallel_catalog._scan(job_id, root["id"])

        self.assertGreater(len(thread_ids), 1)
        self.assertIn(32, recording.batches)
        self.assertTrue(recording.decoded_batches)
        self.assertTrue(recording.prepared_during_embedding.is_set())
        self.assertTrue(recording.inferred_during_storage.is_set())
        ready = self.database.fetch_one(
            "SELECT COUNT(*) AS count FROM samples WHERE analysis_status='ready'"
        )
        self.assertEqual(ready["count"], 40)

        with patch.object(
            parallel_catalog,
            "_prepare_candidate",
            side_effect=AssertionError("completed files should be reused"),
        ):
            second_job = self.jobs.create("scan", root_id=root["id"])
            parallel_catalog._scan(second_job, root["id"])
        payload = self.database.fetch_one(
            "SELECT payload_json FROM jobs WHERE id=?", (second_job,)
        )["payload_json"]
        self.assertIn('"rate_per_second": 0.0', payload)
        self.assertIn('"cached": 40', payload)

    def test_latest_interrupted_scan_is_resumed(self):
        root = self.catalog.add_root(str(self.audio_root))
        interrupted = self.jobs.create("scan", root_id=root["id"])
        self.jobs.update(interrupted, status="interrupted")
        with patch.object(
            self.catalog,
            "enqueue_scan",
            return_value="resumed-job",
        ) as enqueue:
            self.assertEqual(
                self.catalog.resume_interrupted_scans(),
                ["resumed-job"],
            )
        enqueue.assert_called_once_with(root["id"])

    def test_reconciliation_waits_for_active_scan(self):
        first = self.catalog.add_root(str(self.audio_root))
        second_path = self.root / "second"
        second_path.mkdir()
        second = self.catalog.add_root(str(second_path))
        active_job = self.jobs.create("scan", root_id=first["id"])
        manager = WatchManager(self.catalog, self.database, reconcile_minutes=30)

        with patch.object(self.catalog, "enqueue_scan") as enqueue:
            manager._reconcile_once()
            enqueue.assert_not_called()

            self.jobs.update(active_job, status="completed")
            manager._reconcile_once()
            self.assertEqual(
                {call.args[0] for call in enqueue.call_args_list},
                {first["id"], second["id"]},
            )

    def test_scan_pauses_at_checkpoint_and_resumes_same_job(self):
        write_tone(self.audio_root / "pause_me.wav")
        root = self.catalog.add_root(str(self.audio_root))
        job_id = self.jobs.create("scan", root_id=root["id"])
        self.jobs.update(job_id, status="pausing")

        self.catalog._scan(job_id, root["id"])

        paused = self.database.fetch_one(
            "SELECT status,progress FROM jobs WHERE id=?", (job_id,)
        )
        paused_root = self.database.fetch_one(
            "SELECT status FROM library_roots WHERE id=?", (root["id"],)
        )
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(paused_root["status"], "paused")

        with patch.object(self.jobs, "submit") as submit:
            self.catalog.resume_scan(job_id)

        resumed = self.database.fetch_one(
            "SELECT status,progress FROM jobs WHERE id=?", (job_id,)
        )
        self.assertEqual(resumed["status"], "queued")
        self.assertEqual(resumed["progress"], paused["progress"])
        submit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
