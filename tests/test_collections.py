from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from backend.schemas import SearchPlan, SearchResponse, SampleSummary
from backend.vector_store import ACOUSTIC_MODEL_VERSION, VectorStore


class FakeSearch:
    def __init__(self, sample_ids: list[str], total: int | None = None):
        self.sample_ids = sample_ids
        self.total = total if total is not None else len(sample_ids)
        self.last_plan: SearchPlan | None = None

    def search(self, plan: SearchPlan) -> SearchResponse:
        self.last_plan = plan
        return SearchResponse(
            plan=plan,
            results=[
                SampleSummary(id=sample_id, name=sample_id, path="", all_paths=[])
                for sample_id in self.sample_ids
            ],
            total_candidates=self.total,
            elapsed_ms=1,
        )


class CollectionApiTest(unittest.TestCase):
    REFERENCE = b"synthetic reference fixture"

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        with (
            patch.dict(os.environ, {"SAMPLE_LIBRARY_DATA": cls.temp.name, "ML_DEVICE": "cpu"}),
            patch.object(VectorStore, "_connect_lance"),
        ):
            spec = importlib.util.find_spec("backend.app")
            cls.backend = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.backend)
        cls.backend._model_state = ("ready", None)
        cls.client = TestClient(cls.backend.app, base_url="http://127.0.0.1:8765")
        cls.addClassCleanup(cls.client.close)
        now = "2026-08-11T00:00:00+00:00"
        with cls.backend.database.connection() as conn:
            conn.executemany(
                """
                INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at)
                VALUES(?,?,?,?,?,?)
                """,
                [
                    (f"sample-{index}", f"hash-{index}", f"Sample {index}", ".wav", now, now)
                    for index in range(1, 4)
                ],
            )

        cls.backend.catalog._rebuild_search_documents(["sample-1", "sample-2", "sample-3"])
        for index, vector in enumerate(([1.0, 0.0], [0.0, 1.0], [0.8, 0.6]), start=1):
            cls.backend.vectors.upsert(
                vector_id=f"summary-{index}", sample_id=f"sample-{index}",
                vector=vector, start_seconds=0, end_seconds=1,
                kind="summary", model_version=ACOUSTIC_MODEL_VERSION,
            )

    def setUp(self):
        self.backend.database.execute("UPDATE samples SET favorite=0, duration=NULL")
        self.backend.database.execute("DELETE FROM collection_samples")
        self.backend.database.execute(
            "DELETE FROM collections WHERE id<>?",
            (self.backend.FAVORITES_COLLECTION_ID,),
        )

    def test_api_rejects_untrusted_browser_origins(self):
        self.assertEqual(
            self.client.get(
                "/api/roots",
                headers={"Origin": "https://malicious.example"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.get(
                "/api/roots",
                headers={"Origin": "http://127.0.0.1:3000"},
            ).status_code,
            200,
        )
        self.assertEqual(self.client.get("/api/roots").status_code, 200)

    def test_api_rejects_nonlocal_hosts_even_without_origin(self):
        for host in ("attacker.example:8765", "localhost.attacker.example:8765", "192.168.1.10:8765"):
            with self.subTest(host=host):
                self.assertEqual(self.client.get("/api/roots", headers={"Host": host}).status_code, 400)
        self.assertEqual(
            self.client.get("/api/roots", headers=[("Host", "localhost"), ("Host", "attacker.example")]).status_code,
            400,
        )

    def test_api_accepts_loopback_hosts_and_origins(self):
        for host in ("localhost:8765", "127.0.0.1:8765", "[::1]:8765"):
            with self.subTest(host=host):
                response = self.client.get("/api/roots", headers={"Host": host, "Origin": f"http://{host}"})
                self.assertEqual(response.status_code, 200)

    def test_instance_identity_exposes_only_the_current_launch_header(self):
        for token in (None, "synthetic-launch-one", "synthetic-launch-two"):
            with self.subTest(token=token), patch.dict(os.environ):
                if token is None:
                    os.environ.pop("RESONANT_LAUNCH_TOKEN", None)
                else:
                    os.environ["RESONANT_LAUNCH_TOKEN"] = token
                response = self.client.get("/api/instance")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), {"service": "resonant-api", "protocol": 1})
                self.assertEqual(response.headers.get("X-Resonant-Instance"), token)
                self.assertEqual(response.headers.get("Cache-Control"), "no-store")

    def test_oversize_upload_returns_413_and_removes_partial_file(self):
        upload_dir = self.backend.session_dir(self.backend.settings.cache_dir)
        before = set(upload_dir.glob("*"))
        with patch.object(self.backend, "MAX_AUDIO_UPLOAD_BYTES", 2):
            response = self.client.post(
                "/api/uploads/audio", files={"file": ("reference.wav", b"abc", "audio/wav")}
            )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(set(upload_dir.glob("*")), before)

    def test_interrupted_and_cancelled_uploads_remove_partial_files(self):
        for error in (OSError("upload interrupted"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as directory:
                upload = AsyncMock()
                upload.filename = "reference.wav"
                upload.read.side_effect = [b"audio", error]
                with self.assertRaises(type(error)):
                    asyncio.run(self.backend.save_audio_upload(upload, Path(directory)))
                self.assertEqual(list(Path(directory).iterdir()), [])

    def post_reference(self, payload, *, save=False, filename="private reference.wav"):
        cache = self.backend.settings.cache_dir
        files_before = {path for path in cache.rglob("*") if path.is_file()}
        endpoint = "/api/collections/from-reference" if save else "/api/search/reference"
        with (
            patch("backend.audio.shutil.which", return_value=None),
            patch.object(self.backend.embedder, "_load", return_value=False),
            patch.object(self.backend.catalog, "import_file", side_effect=AssertionError("unexpected import")),
        ):
            response = self.client.post(
                endpoint,
                files={"file": (filename, self.REFERENCE, "audio/wav")},
                data={"payload": payload if isinstance(payload, str) else json.dumps(payload)},
            )
        self.assertEqual({path for path in cache.rglob("*") if path.is_file()}, files_before)
        self.assertNotIn(filename, response.text)
        self.assertNotIn("temporary-audio", response.text)
        self.assertEqual(self.backend.database.fetch_one("SELECT count(*) FROM samples")[0], 3)
        self.assertEqual(self.backend.database.fetch_all("SELECT * FROM library_roots"), [])
        self.assertEqual(self.backend.database.fetch_all("SELECT * FROM file_locations"), [])
        return response

    def test_temporary_reference_pages_and_saves_the_reviewed_order_excluding_the_source(self):
        digest = "file:" + hashlib.sha256(self.REFERENCE).hexdigest()
        self.backend.database.execute("UPDATE samples SET content_hash=? WHERE id='sample-1'", (digest,))
        self.addCleanup(self.backend.database.execute, "UPDATE samples SET content_hash='hash-1' WHERE id='sample-1'")
        paths = []

        def fingerprint(path):
            self.assertEqual(path.parent, self.backend.session_dir(self.backend.settings.cache_dir))
            self.assertEqual(path.read_bytes(), self.REFERENCE)
            paths.append(path)
            return [1.0, 0.0]

        with patch("backend.search.acoustic_fingerprint", side_effect=fingerprint):
            first = self.post_reference({"limit": 1, "audio_path": None})
            self.assertEqual(first.status_code, 200, first.text)
            plan = first.json()["plan"]
            self.assertIsNone(plan["audio_path"])
            self.assertEqual(plan["exclude_sample_id"], "sample-1")
            self.assertRegex(plan["result_version"], r"^[0-9a-f]{64}$")
            second = self.post_reference({**plan, "offset": 1})
            self.assertEqual(second.status_code, 200, second.text)
            reviewed = []
            for page in (first.json(), second.json()):
                self.assertEqual(page["total_candidates"], 2)
                self.assertEqual(page["plan"]["result_version"], plan["result_version"])
                reviewed.extend(item["id"] for item in page["results"])
            self.assertEqual(reviewed, ["sample-3", "sample-2"])
            saved = self.post_reference({"name": "Reference matches", "plan": plan, "confirmed": True}, save=True)
        self.assertEqual(saved.status_code, 201, saved.text)
        self.assertEqual(saved.json()["sample_ids"], reviewed)
        self.assertEqual(saved.json()["source_total"], len(reviewed))
        self.assertEqual(len(set(paths)), 3)
        self.assertTrue(all(not path.exists() for path in paths))

    def test_stale_text_and_reference_pages_and_collections_return_conflict(self):
        def search(payload, reference):
            if reference:
                return self.post_reference(payload)
            return self.client.post("/api/search", json=payload)

        with (
            patch.object(self.backend.embedder, "_load", return_value=False),
            patch("backend.search.acoustic_fingerprint", return_value=[1.0, 0.0]),
        ):
            for reference in (False, True):
                with self.subTest(reference=reference):
                    self.backend.database.execute("UPDATE samples SET duration=NULL")
                    first = search(
                        {"limit": 1, "sort": "duration", "query_text": None if reference else "sample"},
                        reference,
                    )
                    self.assertEqual(first.status_code, 200, first.text)
                    self.assertEqual(first.json()["total_candidates"], 3)
                    plan = first.json()["plan"]
                    self.assertEqual(first.json()["results"][0]["id"], "sample-1")
                    self.backend.database.execute("UPDATE samples SET duration=1 WHERE id='sample-3'")
                    page = search({**plan, "offset": 1}, reference)
                    payload = {"name": "Stale", "plan": plan, "confirmed": True}
                    saved = self.post_reference(payload, save=True) if reference else self.client.post(
                        "/api/collections/from-search", json=payload
                    )
                    for response in (page, saved):
                        self.assertEqual(response.status_code, 409, response.text)
                        self.assertIn("Run the search again", response.json()["detail"])
                    self.assertEqual(len(self.client.get("/api/collections").json()), 1)

    def test_reference_rejects_invalid_or_unreviewed_requests_without_retaining_audio(self):
        self.assertEqual(self.post_reference("{broken").status_code, 422)
        self.assertEqual(self.post_reference({"audio_path": "other.wav"}).status_code, 422)
        self.assertEqual(self.post_reference({}, filename="private.txt").status_code, 400)
        with patch.object(self.backend, "MAX_AUDIO_UPLOAD_BYTES", 2):
            self.assertEqual(self.post_reference({}).status_code, 413)
        for confirmed, plan in ((False, {"result_version": "a" * 64}), (True, {})):
            response = self.post_reference({"name": "Unreviewed", "confirmed": confirmed, "plan": plan}, save=True)
            self.assertEqual(response.status_code, 409)
        self.assertEqual(len(self.client.get("/api/collections").json()), 1)

    def test_reference_decode_errors_and_timeouts_remove_the_upload(self):
        self.assertEqual(self.post_reference({}).status_code, 400)
        for target in (self.backend, self.backend.search_service):
            attribute = "content_hash" if target is self.backend else "search"
            with self.subTest(stage=attribute), patch.object(
                target, attribute, side_effect=subprocess.TimeoutExpired("fixture", 1)
            ) as operation:
                self.assertEqual(self.post_reference({}).status_code, 400)
                operation.assert_called_once()

    def test_audio_prefers_verified_location_during_legacy_hash_migration(self):
        now = "2026-01-01T00:00:00+00:00"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "a-legacy.wav"
            verified = root / "z-verified.wav"
            old.write_bytes(b"unverified different format")
            verified.write_bytes(b"verified audio")
            self.backend.database.execute(
                "INSERT INTO library_roots(id,path,name,created_at) VALUES(?,?,?,?)",
                ("audio-migration-test", str(root), "Test", now),
            )
            try:
                self.backend.database.executemany(
                    """INSERT INTO file_locations(id,sample_id,root_id,path,normalized_path,file_size,
                       modified_ns,content_hash,last_seen_at) VALUES(?,?,?,?,?,?,?,?,?)""",
                    [(f"audio-{index}", "sample-1", "audio-migration-test", str(path), str(path),
                      path.stat().st_size, path.stat().st_mtime_ns, identity, now)
                     for index, (path, identity) in enumerate(((old, "pcm:legacy"), (verified, "hash-1")))],
                )
                response = self.client.get("/api/samples/sample-1/audio")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, b"verified audio")
                verified.unlink()
                unavailable = self.client.get("/api/samples/sample-1/audio")
                self.assertEqual(unavailable.status_code, 404)
                self.assertIn("rescan", unavailable.json()["detail"])
                self.assertTrue(old.is_file())
                self.assertEqual(self.backend.database.fetch_one(
                    "SELECT status FROM file_locations WHERE id='audio-1'"
                )["status"], "missing")
            finally:
                self.backend.database.execute("DELETE FROM library_roots WHERE id='audio-migration-test'")

    def test_playback_marks_missing_and_replaced_files_and_retries_a_verified_duplicate(self):
        now = "2026-01-01T00:00:00+00:00"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.backend.database.execute(
                "INSERT INTO library_roots(id,path,name,created_at) VALUES(?,?,?,?)",
                ("playback-root", str(root), "Test", now),
            )
            self.addCleanup(self.backend.database.execute, "DELETE FROM library_roots WHERE id='playback-root'")
            for name in ("a", "b", "c"):
                path = root / f"{name}.wav"
                path.write_bytes(b"verified audio")
                info = path.stat()
                self.backend.database.execute(
                    """INSERT INTO file_locations(id,sample_id,root_id,path,normalized_path,file_size,
                       modified_ns,content_hash,last_seen_at) VALUES(?,?,?,?,?,?,?,?,?)""",
                    (name, "sample-1", "playback-root", str(path), str(path),
                     info.st_size, info.st_mtime_ns, "hash-1", now),
                )
            (root / "a.wav").unlink()
            (root / "b.wav").write_bytes(b"another recording")
            response = self.client.get("/api/samples/sample-1/audio", headers={"Range": "bytes=0-7"})
            self.assertEqual(response.status_code, 206, response.text)
            self.assertEqual(response.content, b"verified")
            self.assertEqual(dict(self.backend.database.fetch_all(
                "SELECT id,status FROM file_locations WHERE root_id='playback-root'"
            )), {"a": "missing", "b": "changed", "c": "online"})
            (root / "c.wav").unlink()
            self.assertEqual(self.client.get("/api/samples/sample-1/audio").status_code, 404)

    def test_ranking_validation_includes_defaults_even_when_key_is_omitted(self):
        for weights in (
            {"semantic": 1, "lexical": 1},
            {"semantic": 1, "lexical": 0.351},
            {"semantic": 0, "lexical": 0, "bpm": 0, "key": 0},
            {"semantic": 0.9, "lexical": 0.6, "bpm": 0, "key": 0.1},
        ):
            with self.subTest(weights=weights), patch.object(self.backend.search_service, "search") as search:
                response = self.client.post("/api/search", json={"ranking": weights})
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn("ranking weights", response.json()["detail"][0]["msg"])
                search.assert_not_called()
        for weights in ({}, {"semantic": 1, "lexical": 0.35}, {"semantic": 0, "lexical": 0, "bpm": 0}):
            with self.subTest(weights=weights):
                response = self.client.post("/api/search", json={"ranking": weights})
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["plan"]["ranking"]["key"], 0.07)

    def test_sample_listing_filters_and_paginates_key_and_tempo(self):
        self.backend.database.execute(
            "UPDATE samples SET musical_key=NULL, bpm=NULL"
        )
        for sample_id, key, bpm, updated_at in [
            ("sample-1", "C", 120, "2026-08-11T00:00:03+00:00"),
            ("sample-2", "C", 130, "2026-08-11T00:00:02+00:00"),
            ("sample-3", "D", 120, "2026-08-11T00:00:01+00:00"),
        ]:
            self.backend.database.execute(
                "UPDATE samples SET musical_key=?, bpm=?, updated_at=? WHERE id=?",
                (key, bpm, updated_at, sample_id),
            )

        first = self.client.get(
            "/api/samples?key=C&seed=0&limit=1&offset=0"
        ).json()
        repeated = self.client.get(
            "/api/samples?key=C&seed=0&limit=1&offset=0"
        ).json()
        second = self.client.get(
            "/api/samples?key=C&seed=0&limit=1&offset=1"
        ).json()
        reshuffled = self.client.get(
            "/api/samples?key=C&seed=1&limit=1&offset=0"
        ).json()
        tempo = self.client.get(
            "/api/samples?bpm_min=117.5&bpm_max=122.5&limit=24"
        ).json()

        self.assertEqual(first["total"], 2)
        self.assertEqual(first["items"][0]["id"], "sample-2")
        self.assertEqual(repeated["items"], first["items"])
        self.assertEqual(second["items"][0]["id"], "sample-1")
        self.assertNotEqual(reshuffled["items"], first["items"])
        self.assertEqual(tempo["total"], 2)
        self.assertEqual(
            {item["id"] for item in tempo["items"]}, {"sample-1", "sample-3"}
        )
        self.assertEqual(
            self.client.get("/api/samples?bpm_min=130&bpm_max=120").status_code,
            400,
        )

    def test_key_facets_and_selection_group_flat_and_sharp_spellings_by_mode(self):
        for stored, major_ids in (
            (("A#", "Bb", "B♭m"), {"sample-1", "sample-2"}),
            (("A♯m", "Bb minor", "B♭"), {"sample-3"}),
        ):
            self.backend.database.executemany(
                "UPDATE samples SET musical_key=? WHERE id=?",
                [(value, f"sample-{index}") for index, value in enumerate(stored, 1)],
            )
            minor_ids = {"sample-1", "sample-2", "sample-3"} - major_ids
            keys = self.client.get("/api/facets").json()["keys"]
            self.assertEqual(
                {item["value"]: item["count"] for item in keys},
                {"A#": len(major_ids), "A#m": len(minor_ids)},
            )
            for spellings, expected in (
                (("A#", "A♯", "Bb", "B♭"), major_ids),
                (("A#m", "A♯m", "Bbm", "B♭ minor"), minor_ids),
            ):
                for spelling in spellings:
                    with self.subTest(stored=stored, key=spelling):
                        page = self.client.get("/api/samples", params={"key": spelling}).json()
                        self.assertEqual(page["total"], len(expected))
                        self.assertEqual({item["id"] for item in page["items"]}, expected)
            with patch.object(self.backend.embedder, "_load", return_value=False):
                exact = self.client.post("/api/search", json={"query_text": "in B♭ minor"}).json()
            self.assertEqual({item["id"] for item in exact["results"]}, minor_ids)

    def test_tempo_chart_matches_paginated_half_and_double_time_without_inflating_library_totals(self):
        self.backend.database.executemany(
            "UPDATE samples SET bpm=? WHERE id=?",
            [(60, "sample-1"), (120, "sample-2"), (240, "sample-3")],
        )
        bins = self.client.get("/api/facets").json()["bpms"]
        self.assertEqual(sum(item["count"] for item in bins), 3)
        self.assertEqual({item["value"]: item["match_count"] for item in bins}, {60: 2, 120: 3, 240: 2})
        for item in bins:
            with self.subTest(value=item["value"]):
                ids = []
                for offset in range(item["match_count"]):
                    page = self.client.get("/api/samples", params={
                        "bpm_bin": item["value"], "seed": 12, "offset": offset, "limit": 1,
                    }).json()
                    self.assertEqual(page["total"], item["match_count"])
                    ids.append(page["items"][0]["id"])
                self.assertEqual(len(set(ids)), item["match_count"])
        direct = self.client.get("/api/samples?bpm_min=117.5&bpm_max=122.5").json()
        self.assertEqual([item["id"] for item in direct["items"]], ["sample-2"])
        self.assertEqual(self.client.get("/api/samples?bpm_bin=121").status_code, 422)

    def test_adjacent_tempo_bins_never_share_their_boundary_at_any_scale(self):
        def selected(center):
            page = self.client.get("/api/samples", params={"bpm_bin": center}).json()
            return {item["id"] for item in page["items"]}

        for scale in (0.5, 1, 2):
            with self.subTest(scale=scale):
                self.backend.database.executemany(
                    "UPDATE samples SET bpm=? WHERE id=?",
                    [(value * scale, f"sample-{i}") for i, value in enumerate((117.5, 122.499, 122.5), 1)],
                )
                self.assertEqual(selected(115), set())
                self.assertEqual(selected(120), {"sample-1", "sample-2"})
                self.assertEqual(selected(125), {"sample-3"})
                bins = self.client.get("/api/facets").json()["bpms"]
                for item in bins:
                    self.assertEqual(item["match_count"], len(selected(item["value"])))
                if scale == 1:
                    direct = self.client.get("/api/samples?bpm_min=117.5&bpm_max=122.5").json()
                    self.assertEqual(direct["total"], 3)

    def test_search_snapshot_can_be_browsed_edited_and_deleted(self):
        search = FakeSearch(["sample-2", "sample-1", "sample-3"], total=1001)
        with patch.object(self.backend, "search_service", search):
            response = self.client.post(
                "/api/collections/from-search",
                json={
                    "name": "Drums",
                    "description": "Ranked hits",
                    "plan": SearchPlan(query_text="drums").model_dump(),
                    "confirmed": True,
                },
            )
        self.assertEqual(response.status_code, 201)
        collection = response.json()
        self.assertEqual(search.last_plan.limit, 1000)
        self.assertEqual(collection["sample_ids"], ["sample-2", "sample-1", "sample-3"])
        self.assertEqual(collection["sample_count"], 3)
        self.assertTrue(collection["truncated"])

        detail = self.client.get(
            f"/api/collections/{collection['id']}?limit=2&offset=1"
        ).json()
        self.assertEqual([item["id"] for item in detail["items"]], ["sample-1", "sample-3"])
        self.assertEqual(detail["sample_count"], 3)

        updated = self.client.patch(
            f"/api/collections/{collection['id']}",
            json={"name": "Late drums", "description": "After midnight"},
        )
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["name"], "Late drums")
        listed = self.client.get("/api/collections").json()
        self.assertEqual(next(item for item in listed if item["id"] == collection["id"])["sample_count"], 3)

        self.assertEqual(
            self.client.delete(f"/api/collections/{collection['id']}").status_code,
            204,
        )
        self.assertEqual(
            self.client.get(f"/api/collections/{collection['id']}").status_code,
            404,
        )

    def test_collection_creation_requires_confirmation_and_live_samples(self):
        unconfirmed = self.client.post(
            "/api/collections/from-search",
            json={
                "name": "Nope",
                "plan": SearchPlan().model_dump(),
                "confirmed": False,
            },
        )
        self.assertEqual(unconfirmed.status_code, 409)

        missing = self.client.post(
            "/api/collections",
            json={"name": "Missing", "sample_ids": ["gone"], "confirmed": True},
        )
        self.assertEqual(missing.status_code, 400)

        stem_matches = self.client.post(
            "/api/collections",
            json={
                "name": "Stem matches",
                "sample_ids": ["sample-1", "sample-2", "sample-1"],
                "confirmed": True,
            },
        )
        self.assertEqual(stem_matches.status_code, 201)
        self.assertEqual(stem_matches.json()["sample_ids"], ["sample-1", "sample-2"])
        self.assertEqual(
            [item["id"] for item in self.client.get("/api/collections").json()],
            [self.backend.FAVORITES_COLLECTION_ID, stem_matches.json()["id"]],
        )

    def test_favorites_collection_is_default_and_protected(self):
        collections = self.client.get("/api/collections").json()
        self.assertEqual(collections[0]["id"], self.backend.FAVORITES_COLLECTION_ID)
        self.assertEqual(collections[0]["name"], "Favorites")
        self.assertEqual(
            self.client.patch(
                f"/api/collections/{self.backend.FAVORITES_COLLECTION_ID}",
                json={"name": "Renamed"},
            ).status_code,
            409,
        )
        self.assertEqual(
            self.client.delete(
                f"/api/collections/{self.backend.FAVORITES_COLLECTION_ID}"
            ).status_code,
            409,
        )

    def test_favorite_patch_adds_and_removes_a_sample(self):
        updated = self.client.patch(
            "/api/samples/sample-1", json={"favorite": True}
        )
        self.assertEqual(updated.status_code, 200)
        self.assertTrue(updated.json()["favorite"])
        favorite = self.client.get(
            f"/api/collections/{self.backend.FAVORITES_COLLECTION_ID}"
        ).json()
        self.assertEqual(favorite["sample_ids"], ["sample-1"])

        updated = self.client.patch(
            "/api/samples/sample-1", json={"favorite": False}
        )
        self.assertEqual(updated.status_code, 200)
        self.assertFalse(updated.json()["favorite"])
        favorite = self.client.get(
            f"/api/collections/{self.backend.FAVORITES_COLLECTION_ID}"
        ).json()
        self.assertEqual(favorite["sample_ids"], [])

    def test_empty_search_cannot_create_collection(self):
        with patch.object(self.backend, "search_service", FakeSearch([])):
            response = self.client.post(
                "/api/collections/from-search",
                json={
                    "name": "Empty",
                    "plan": SearchPlan(query_text="nothing").model_dump(),
                    "confirmed": True,
                },
            )
        self.assertEqual(response.status_code, 409)

    def test_ingestion_parallelism_is_bounded_and_persisted(self):
        maximum = self.backend.catalog.total_threads
        response = self.client.patch(
            "/api/settings/ingestion",
            json={"cpu_workers": maximum},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["cpu_workers"], maximum)
        self.assertEqual(response.json()["max_cpu_workers"], maximum)
        self.assertEqual(
            self.backend.database.setting("ingest_cpu_workers"), maximum
        )
        self.assertEqual(
            self.client.patch(
                "/api/settings/ingestion",
                json={"cpu_workers": maximum + 1},
            ).status_code,
            400,
        )

        clap_batch_size = min(224, self.backend.clap_max_batch_size)
        response = self.client.patch(
            "/api/settings/ingestion",
            json={"clap_batch_size": clap_batch_size},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["clap_batch_size"], clap_batch_size)
        self.assertEqual(
            self.backend.database.setting("clap_batch_size"), clap_batch_size
        )
        self.assertEqual(
            self.client.patch(
                "/api/settings/ingestion",
                json={
                    "clap_batch_size": self.backend.clap_max_batch_size + 1
                },
            ).status_code,
            400,
        )

    def test_sample_import_endpoint_returns_catalog_identity(self):
        target = Path(self.temp.name) / "reference.wav"
        target.write_bytes(b"audio")
        with (
            patch.object(
                self.backend,
                "save_audio_upload",
                AsyncMock(return_value=(target, 5)),
            ),
            patch.object(
                self.backend.catalog,
                "import_file",
                return_value=("sample-new", True, target),
            ) as import_file,
        ):
            response = self.client.post(
                "/api/samples/import",
                files={"file": ("reference.wav", b"audio", "audio/wav")},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.json(),
            {
                "path": str(target),
                "name": "reference.wav",
                "size": 5,
                "sample_id": "sample-new",
                "added": True,
            },
        )
        import_file.assert_called_once()

    def test_semantic_map_caps_and_caches_random_sample_sets(self):
        self.backend._cached_embedding_map.cache_clear()
        with (
            patch.object(self.backend.embedder, "_load", return_value=True),
            patch.object(
                self.backend,
                "semantic_directions",
                return_value=([1.0], [1.0]),
            ),
            patch.object(
                self.backend.vectors,
                "map_points",
                side_effect=[
                    [{"sample_id": "first"}],
                    [{"sample_id": "second"}],
                ],
            ) as map_points,
        ):
            first = self.client.get("/api/map?view=timbre").json()
            cached = self.client.get("/api/map?view=timbre").json()
            refreshed = self.client.get(
                "/api/map?view=timbre&sample_set=1"
            ).json()

        self.assertEqual(first["points"], cached["points"])
        self.assertNotEqual(first["points"], refreshed["points"])
        self.assertEqual(map_points.call_count, 2)
        self.assertTrue(
            all(
                call.args[2] == self.backend.SEMANTIC_MAP_SAMPLE_LIMIT == 500
                for call in map_points.call_args_list
            )
        )


if __name__ == "__main__":
    unittest.main()
