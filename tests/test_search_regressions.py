from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.catalog import Catalog, canonical_path
from backend.database import Database
from backend.schemas import SearchFilters, SearchPlan
from backend.search import SearchResultsChanged, SearchService, apply_explicit_text_filters
from backend.vector_store import ACOUSTIC_MODEL_VERSION, MODEL_VERSION


class RankedVectors:
    def __init__(self, sample_ids):
        self.sample_ids = sample_ids

    def search(self, vector, limit=200, sample_ids=None, model_version=MODEL_VERSION):
        allowed = set(sample_ids) if sample_ids is not None else None
        matches = [sample_id for sample_id in self.sample_ids if allowed is None or sample_id in allowed]
        return [{"sample_id": sample_id, "score": 0.9, "kind": "summary"} for sample_id in matches[:limit]]


class SearchRegressionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Database(Path(self.temp.name) / "catalog.sqlite3")
        self.catalog = Catalog.__new__(Catalog)
        self.catalog.database = self.database
        self.vectors = RankedVectors([])
        self.embedder = SimpleNamespace(_load=lambda: True, text=lambda text: [1.0], available=True)
        self.service = SearchService(self.database, self.catalog, self.vectors, self.embedder)

    def tearDown(self):
        self.temp.cleanup()

    def add_samples(self, count):
        now = "2026-01-01T00:00:00+00:00"
        self.database.executemany(
            """INSERT INTO samples(id,content_hash,name,extension,bpm,duration,musical_key,
               instruments_json,genres_json,tags_json,favorite,created_at,updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(f"sample-{index:04}", f"hash-{index}", "warm " * 10, ".wav", 80, 1, "D#", "[]", "[]", "[]", 0, now, now) for index in range(count)],
        )
        return [f"sample-{index:04}" for index in range(count)]

    def set_matching(self, sample_ids):
        now = "2025-01-01T00:00:00+00:00"
        self.database.execute("INSERT INTO library_roots(id,path,name,created_at) VALUES(?,?,?,?)", ("chosen", str(Path(self.temp.name) / "samples"), "Chosen", now))
        for sample_id in sample_ids:
            self.database.execute(
                """UPDATE samples SET name='warm pad',bpm=120,duration=8,musical_key='G',
                   instruments_json=?,genres_json=?,tags_json=?,favorite=1,created_at=? WHERE id=?""",
                (json.dumps(["piano"]), json.dumps(["ambient"]), json.dumps(["special"]), now, sample_id),
            )
            self.database.execute(
                """INSERT INTO file_locations(id,sample_id,root_id,path,normalized_path,file_size,modified_ns,last_seen_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (f"location-{sample_id}", sample_id, "chosen", f"{sample_id}.wav", f"{sample_id}.wav", 1, 1, now),
            )

    def test_all_hard_filters_precede_vector_candidate_limit(self):
        ids = self.add_samples(260)
        expected = [ids[0], ids[-1]]
        self.set_matching(expected)
        self.vectors.sample_ids = ids
        for filters in (
            {"favorites_only": True}, {"bpm_min": 110, "bpm_max": 130},
            {"duration_min": 5, "duration_max": 10}, {"key": "C", "key_mode": "compatible"},
            {"tags": ["SPECIAL"]}, {"instruments": ["piano"]}, {"genres": ["ambient"]}, {"root_ids": ["chosen"]},
        ):
            with self.subTest(filters=filters):
                response = self.service.search(SearchPlan(query_text="texture", filters=filters))
                self.assertEqual({sample.id for sample in response.results}, set(expected))
                self.assertTrue(all(sample.signals.vector_rank is not None for sample in response.results))

    def test_lexical_filters_precede_candidate_limit(self):
        ids = self.add_samples(260)
        expected = [ids[0], ids[-1]]
        self.set_matching(expected)
        self.catalog._rebuild_search_documents(ids)
        response = self.service.search(SearchPlan(query_text="warm", filters={"tags": ["special"]}))
        self.assertEqual({sample.id for sample in response.results}, set(expected))
        self.assertTrue(all(sample.signals.bm25_rank is not None for sample in response.results))

    def test_lexical_pages_and_collection_have_identical_order_and_count(self):
        ids = self.add_samples(260)
        self.catalog._rebuild_search_documents(ids)
        self.embedder._load = lambda: False
        plan = SearchPlan(query_text="warm", limit=24)
        with patch.object(self.catalog, "serialize_sample", wraps=self.catalog.serialize_sample) as serialize:
            first = self.service.search(plan)
        self.assertEqual(first.total_candidates, 260)
        self.assertEqual(serialize.call_count, 24)
        self.assertIsNone(plan.result_version)
        self.assertTrue(first.plan.result_version)
        loaded = [sample.id for sample in first.results]
        while len(loaded) < first.total_candidates:
            next_plan = SearchPlan.model_validate({**first.plan.model_dump(), "offset": len(loaded)})
            page = self.service.search(next_plan)
            self.assertEqual(page.total_candidates, 260)
            self.assertEqual(page.plan.result_version, first.plan.result_version)
            self.assertTrue(page.results)
            loaded.extend(sample.id for sample in page.results)
        saved = self.service.search(first.plan.model_copy(update={"limit": 1000, "offset": 0}))
        self.assertEqual(loaded, ids)
        self.assertEqual([sample.id for sample in saved.results], loaded)
        self.assertEqual(saved.total_candidates, len(loaded))

    def test_pages_and_save_reject_changed_order_or_membership(self):
        ids = self.add_samples(4)
        first = self.service.search(SearchPlan(sort="duration", limit=2))
        self.database.execute("UPDATE samples SET duration=3 WHERE id=?", (ids[0],))
        for page in ({"offset": 2}, {"offset": 0, "limit": 1000}):
            with self.subTest(page=page), self.assertRaisesRegex(SearchResultsChanged, "Run the search again"):
                self.service.search(first.plan.model_copy(update=page))
        refreshed = self.service.search(SearchPlan(sort="duration", limit=2))
        self.assertNotEqual(refreshed.plan.result_version, first.plan.result_version)
        self.database.execute("DELETE FROM samples WHERE id=?", (ids[-1],))
        with self.assertRaises(SearchResultsChanged):
            self.service.search(refreshed.plan.model_copy(update={"offset": 2}))

    def test_vector_and_lexical_hits_are_fused_before_slicing_even_with_many_segments(self):
        ids = self.add_samples(267)
        self.catalog._rebuild_search_documents(ids[:203])
        self.vectors.sample_ids = [ids[-1]] * 35 + ids[100:]
        first = self.service.search(SearchPlan(query_text="warm", limit=24))
        self.assertEqual(first.total_candidates, len(ids))
        expected = self.service.search(first.plan.model_copy(update={"limit": 1000}))
        self.vectors.sample_ids.reverse()
        loaded = []
        for offset in range(0, len(ids), 67):
            response = self.service.search(first.plan.model_copy(update={"offset": offset, "limit": 67}))
            self.assertEqual(response.total_candidates, len(ids))
            loaded.extend(sample.id for sample in response.results)
        self.assertEqual([sample.id for sample in expected.results], loaded)
        self.assertCountEqual(loaded, ids)

    def test_vector_bound_is_explicit_and_independent_of_limit_and_offset(self):
        ids = self.add_samples(7)
        self.vectors.sample_ids = ids
        with patch("backend.search.VECTOR_HIT_LIMIT", 5):
            first = self.service.search(SearchPlan(query_text="text", limit=2))
            last = self.service.search(first.plan.model_copy(update={"offset": 4, "limit": 200}))
        self.assertEqual((first.total_candidates, last.total_candidates), (5, 5))
        self.assertEqual([sample.id for sample in last.results], [ids[4]])
        self.assertIn("first 5 matching vectors", " ".join(first.degraded))

    def test_large_catalog_has_no_unreachable_tail_beyond_previous_offset_ceiling(self):
        ids = self.add_samples(5011)
        response = self.service.search(SearchPlan(offset=5001, limit=24))
        self.assertEqual(response.total_candidates, len(ids))
        self.assertEqual([sample.id for sample in response.results], ids[5001:])

    def test_text_misses_never_expand_to_whole_catalog_or_exact_key_subset(self):
        ids = self.add_samples(3)
        self.database.execute("UPDATE samples SET sound_type='piano'")
        self.catalog._rebuild_search_documents(ids)
        self.embedder._load = lambda: False
        for plan in (
            SearchPlan(query_text="xylonoise"),
            SearchPlan(query_text="xylonoise", filters={"key": "D#", "key_mode": "exact"}),
            SearchPlan(query_text="xylonoise in D#"),
            SearchPlan(query_text="xylonoise at 80 BPM"),
            SearchPlan(query_text="xylonoise piano"),
            SearchPlan(query_text="the"),
        ):
            with self.subTest(query=plan.query_text):
                result = self.service.search(plan)
                self.assertEqual(result.total_candidates, 0)
                self.assertEqual(result.results, [])

    def test_blank_and_filter_only_search_can_browse_without_any_index(self):
        ids = self.add_samples(3)
        self.set_matching([ids[-1]])
        self.database.execute("UPDATE samples SET sound_type='kick' WHERE id=?", (ids[-1],))
        self.embedder._load = lambda: False
        for text, expected in (
            ("", ids), ("   ", ids), ("key of G", [ids[-1]]),
            ("120 BPM", [ids[-1]]), ("kick in G at 120 BPM", [ids[-1]]),
        ):
            with self.subTest(query=text):
                result = self.service.search(SearchPlan(query_text=text))
                self.assertEqual([item.id for item in result.results], expected)

    def test_missing_vector_index_does_not_invent_audio_or_text_matches(self):
        ids = self.add_samples(2)
        self.catalog._rebuild_search_documents(ids)
        reference = Path(self.temp.name) / "cache" / "reference.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"synthetic")
        self.embedder.audio = Mock(return_value=[1.0])
        for plan in (
            SearchPlan(query_text="xylonoise"),
            SearchPlan(audio_path=str(reference)),
            SearchPlan(query_text="warm", mode="contrastive"),
        ):
            with self.subTest(plan=plan):
                response = self.service.search(plan)
                self.assertEqual(response.results, [])
                self.assertIn("No compatible audio embeddings", " ".join(response.degraded))
        response = self.service.search(SearchPlan(query_text="warm"))
        self.assertEqual([item.id for item in response.results], ids)

    def test_contrastive_search_ranks_by_opposition_and_retains_hard_filters(self):
        warm, cold, excluded = self.add_samples(3)
        self.database.executemany(
            "UPDATE samples SET name=?, bpm=? WHERE id=?",
            [("warm", 120, warm), ("cold", 120, cold), ("other", 75, excluded)],
        )
        self.catalog._rebuild_search_documents([warm, cold, excluded])
        self.vectors.search = Mock(return_value=[
            {"sample_id": warm, "score": -1, "kind": "summary"},
            {"sample_id": cold, "score": 1, "kind": "summary"},
        ])
        response = self.service.search(SearchPlan(query_text="warm", mode="contrastive", filters={"bpm_min": 100}))
        self.assertEqual(self.vectors.search.call_args.args[0], [-1.0])
        self.assertCountEqual(self.vectors.search.call_args.kwargs["sample_ids"], [warm, cold])
        self.assertEqual([item.id for item in response.results], [cold, warm])
        self.assertEqual([item.signals.match_score for item in response.results], [1, 0])
        self.assertTrue(all(not item.signals.keyword_applied for item in response.results))
        self.assertTrue(all(item.signals.bm25_rank is None for item in response.results))

    def test_contrastive_search_without_a_direction_reports_how_to_enable_it(self):
        self.embedder._load = lambda: False
        for text in ("warm", None):
            with self.subTest(query=text), self.assertRaisesRegex(ValueError, "reference audio.*CLAP"):
                self.service.search(SearchPlan(query_text=text, mode="contrastive"))

    def test_an_empty_audio_signal_cannot_return_arbitrary_neighbors(self):
        reference = Path(self.temp.name) / "cache" / "stem.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"synthetic")
        self.vectors.sample_ids = self.add_samples(3)
        self.vectors.search = Mock(side_effect=AssertionError("no direction to search"))
        for vector in ([0.0], [float("nan")]):
            self.embedder.audio = Mock(return_value=vector)
            for mode in ("similar", "contrastive"):
                with self.subTest(mode=mode, vector=vector):
                    response = self.service.search(SearchPlan(audio_path=str(reference), mode=mode))
                    self.assertEqual(response.total_candidates, 0)
                    self.assertIn("no usable signal", " ".join(response.degraded))

    def test_blank_search_paginates_beyond_five_hundred_samples(self):
        ids = self.add_samples(620)
        with patch.object(self.catalog, "serialize_sample", wraps=self.catalog.serialize_sample) as serialize:
            response = self.service.search(SearchPlan(limit=200, offset=600))
        self.assertEqual(serialize.call_count, 20)
        self.assertEqual(response.total_candidates, 620)
        self.assertEqual([sample.id for sample in response.results], ids[600:])

    def test_blank_filtered_search_finds_older_samples(self):
        ids = self.add_samples(620)
        self.set_matching([ids[-1]])
        response = self.service.search(SearchPlan(filters={"favorites_only": True}))
        self.assertEqual([sample.id for sample in response.results], [ids[-1]])

    def test_metadata_prefilters_preserve_unicode_case_insensitivity(self):
        ids = self.add_samples(2)
        self.database.execute("UPDATE samples SET tags_json=? WHERE id=?", (json.dumps(["ÉLECTRONIQUE"]), ids[-1]))
        self.vectors.sample_ids = ids
        response = self.service.search(SearchPlan(query_text="texture", filters={"tags": ["électronique"]}))
        self.assertEqual([sample.id for sample in response.results], [ids[-1]])

    def test_relative_cache_path_accepts_uploaded_reference_only_inside_cache(self):
        cache = Path(self.temp.name) / "cache"
        cache.mkdir()
        reference = cache / "reference.wav"
        reference.write_bytes(b"audio")
        self.database.path = Path(os.path.relpath(self.database.path))
        self.assertEqual(self.service.validate_query_audio(str(reference)), reference.resolve())
        outside = Path(self.temp.name) / "outside.wav"
        outside.write_bytes(b"audio")
        with self.assertRaises(ValueError):
            self.service.validate_query_audio(str(outside))

    def test_unmigrated_reference_does_not_reuse_another_formats_stored_vector(self):
        sample_id = self.add_samples(1)[0]
        self.set_matching([sample_id])
        reference = Path(self.temp.name) / "cache" / "reference.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"reference audio")
        self.database.execute(
            "UPDATE samples SET analysis_status='ready',embedding_version=?,peak=0.5 WHERE id=?",
            (MODEL_VERSION, sample_id),
        )
        self.database.execute(
            "UPDATE file_locations SET path=?,normalized_path=?,content_hash='pcm:legacy' WHERE sample_id=?",
            (str(reference), canonical_path(reference), sample_id),
        )
        self.vectors.sample_ids = [sample_id]
        self.vectors.summary_vector = Mock(return_value=[1.0])
        self.embedder.cached = True
        self.embedder.audio = Mock(return_value=[1.0])
        self.service.search(SearchPlan(audio_path=str(reference)))
        self.embedder.audio.assert_called_once()
        self.vectors.summary_vector.assert_not_called()
        reference_stat = reference.stat()
        self.database.execute(
            "UPDATE file_locations SET content_hash='hash-0',file_size=?,modified_ns=? WHERE sample_id=?",
            (reference_stat.st_size, reference_stat.st_mtime_ns, sample_id),
        )
        self.embedder.audio.reset_mock()
        self.service.search(SearchPlan(audio_path=str(reference)))
        self.embedder.audio.assert_not_called()
        self.vectors.summary_vector.assert_called_once_with(sample_id, model_version=MODEL_VERSION)

    def test_changed_reference_does_not_reuse_its_pre_edit_summary(self):
        sample_id = self.add_samples(1)[0]
        self.set_matching([sample_id])
        reference = Path(self.temp.name) / "cache" / "reference.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"original audio")
        indexed_stat = reference.stat()
        self.database.execute("UPDATE samples SET analysis_status='ready',peak=0.5 WHERE id=?", (sample_id,))
        self.database.execute(
            """UPDATE file_locations SET path=?,normalized_path=?,content_hash='hash-0',
               file_size=?,modified_ns=? WHERE sample_id=?""",
            (str(reference), canonical_path(reference), indexed_stat.st_size, indexed_stat.st_mtime_ns, sample_id),
        )
        self.vectors.summary_vector = Mock(return_value=[1.0])
        self.embedder.audio = Mock(return_value=[1.0])
        self.service.search(SearchPlan(audio_path=str(reference)))
        self.vectors.summary_vector.assert_called_once_with(sample_id, model_version=MODEL_VERSION)
        self.embedder.audio.assert_not_called()

        for content, modified_ns in (
            (b"modified audio", indexed_stat.st_mtime_ns + 1_000_000_000),
            (b"longer modified audio", indexed_stat.st_mtime_ns),
        ):
            with self.subTest(size=len(content), modified_ns=modified_ns):
                reference.write_bytes(content)
                os.utime(reference, ns=(indexed_stat.st_atime_ns, modified_ns))
                self.vectors.summary_vector.reset_mock()
                self.embedder.audio.reset_mock()
                self.service.search(SearchPlan(audio_path=str(reference)))
                self.vectors.summary_vector.assert_not_called()
                self.embedder.audio.assert_called_once()

    def test_unavailable_text_model_does_not_compare_text_hashes_to_audio(self):
        ids = self.add_samples(1)
        self.catalog._rebuild_search_documents(ids)
        self.embedder._load = lambda: False
        self.embedder.text = Mock(side_effect=AssertionError("must not hash text for audio similarity"))
        with patch.object(self.vectors, "search", side_effect=AssertionError("incompatible vector spaces")):
            response = self.service.search(SearchPlan(query_text="warm"))
        self.assertEqual([sample.id for sample in response.results], ids)
        self.assertIsNone(response.results[0].signals.vector_rank)
        self.assertIn("filename and metadata", response.degraded[0])

    def test_unavailable_audio_model_searches_only_the_acoustic_index(self):
        self.add_samples(1)
        reference = Path(self.temp.name) / "cache" / "reference.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"synthetic")
        self.embedder._load = lambda: False
        with (
            patch("backend.search.acoustic_fingerprint", return_value=[1.0]),
            patch.object(self.vectors, "search", return_value=[]) as vector_search,
        ):
            response = self.service.search(SearchPlan(audio_path=str(reference)))
        self.assertEqual(vector_search.call_args.kwargs["model_version"], ACOUSTIC_MODEL_VERSION)
        self.assertIn("acoustic similarity", response.degraded[0])

    def test_failed_clap_audio_does_not_silently_search_acoustic_vectors_as_clap(self):
        reference = Path(self.temp.name) / "cache" / "reference.wav"
        reference.parent.mkdir()
        reference.write_bytes(b"synthetic")
        self.embedder.audio = Mock(side_effect=RuntimeError("decoder failed"))
        with self.assertRaisesRegex(ValueError, "Could not analyze reference"):
            self.service.search(SearchPlan(audio_path=str(reference)))

    def test_acoustic_fallback_cannot_silently_ignore_a_selected_start_time(self):
        self.embedder._load = lambda: False
        with self.assertRaisesRegex(ValueError, "start time requires the CLAP"):
            self.service.search(SearchPlan(audio_path="unused.wav", audio_start_seconds=10))


class TextFilterRegressionTest(unittest.TestCase):
    def test_sharp_major_keys_keep_the_accidental_in_each_supported_phrase(self):
        for text, expected, mode in (
            ("piano in C#", "C#", "exact"),
            ("key of F#", "F#", "exact"),
            ("compatible keys with G#", "G#", "compatible"),
            ("piano in C#, please", "C#", "exact"),
            ("piano in C#m", "C#m", "exact"),
            ("piano in Bb", "Bb", "exact"),
            ("key of db", "Db", "exact"),
        ):
            with self.subTest(text=text):
                filters = apply_explicit_text_filters(text, SearchFilters())
                self.assertEqual((filters.key, filters.key_mode), (expected, mode))

    def test_key_extraction_does_not_accept_a_partial_token(self):
        for text in ("key of C#word", "key of C##", "in Cminority", "in a room"):
            with self.subTest(text=text):
                self.assertIsNone(apply_explicit_text_filters(text, SearchFilters()).key)

    def test_sound_type_names_require_whole_words(self):
        for text in ("what is airy", "bassoon", "synthesis", "handclapping"):
            with self.subTest(text=text):
                self.assertEqual(apply_explicit_text_filters(text, SearchFilters()).sound_types, [])

    def test_specific_phrases_and_generic_families_match_catalog_taxonomy(self):
        for text, expected in (
            ("open hat", ["open hat"]), ("closed hi-hats", ["closed hat"]),
            ("synth lead", ["synth lead"]), ("synth pads", ["synth pad"]),
            ("hats", ["hat", "closed hat", "open hat"]),
            ("synth", ["synth", "synth lead", "synth pad"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(apply_explicit_text_filters(text, SearchFilters()).sound_types, expected)

    def test_explicit_type_selection_is_preserved(self):
        filters = SearchFilters(sound_types=["snare"])
        self.assertEqual(apply_explicit_text_filters("open hat", filters).sound_types, ["snare"])


if __name__ == "__main__":
    unittest.main()
