from __future__ import annotations

import importlib
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch


class SyntheticVectors:
    def __init__(self):
        self.revision = 0
        self.points = [{"sample_id": "first"}]
        self.axis_calls = 0
        self.point_calls = 0

    def semantic_directions(self, view, axes, embedder):
        self.axis_calls += 1
        return [1.0], [1.0]

    def map_points(self, x_direction, y_direction, limit):
        self.point_calls += 1
        return [dict(point) for point in self.points]


class SemanticMapCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        with patch.dict(os.environ, {"SAMPLE_LIBRARY_DATA": cls.temp.name, "ML_DEVICE": "cpu"}):
            cls.backend = importlib.import_module("backend.app")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.ready = True
        self.vectors = SyntheticVectors()
        self.backend._cached_embedding_map.cache_clear()
        self.embedder_patch = patch.object(self.backend, "embedder", SimpleNamespace(_load=lambda: self.ready))
        self.vector_patch = patch.object(self.backend, "vectors", self.vectors)
        self.embedder_patch.start()
        self.vector_patch.start()
        self.addCleanup(self.embedder_patch.stop)
        self.addCleanup(self.vector_patch.stop)
        self.addCleanup(self.backend._cached_embedding_map.cache_clear)

    def test_missing_model_never_generates_or_caches_fallback_axes(self):
        self.ready = False
        unavailable = self.backend.cached_embedding_map("timbre", 0)
        self.assertFalse(unavailable["available"])
        self.assertEqual(unavailable["points"], [])
        self.assertEqual(self.vectors.axis_calls, 0)
        self.assertEqual(self.vectors.point_calls, 0)
        self.ready = True
        ready = self.backend.cached_embedding_map("timbre", 0)
        self.assertTrue(ready["available"])
        self.assertEqual(ready["points"], [{"sample_id": "first"}])
        self.assertEqual(self.vectors.axis_calls, 1)

    def test_vector_changes_and_deletions_invalidate_the_same_sample_set(self):
        self.backend.cached_embedding_map("timbre", 0)
        self.backend.cached_embedding_map("timbre", 0)
        self.assertEqual(self.vectors.point_calls, 1)
        self.vectors.points = [{"sample_id": "second"}]
        self.vectors.revision += 1
        updated = self.backend.cached_embedding_map("timbre", 0)
        self.assertEqual(updated["points"], self.vectors.points)
        self.vectors.points = []
        self.vectors.revision += 1
        deleted = self.backend.cached_embedding_map("timbre", 0)
        self.assertEqual(deleted["points"], [])
        self.assertEqual(self.vectors.point_calls, 3)

    def test_late_old_computation_cannot_overwrite_a_new_revision(self):
        old_started = threading.Event()
        release_old = threading.Event()
        first_call = True
        original = self.vectors.map_points

        def delayed_points(*args):
            nonlocal first_call
            result = original(*args)
            if first_call:
                first_call = False
                old_started.set()
                self.assertTrue(release_old.wait(5))
            return result

        with patch.object(self.vectors, "map_points", side_effect=delayed_points), ThreadPoolExecutor(max_workers=1) as executor:
            old_response = executor.submit(self.backend.cached_embedding_map, "timbre", 0)
            try:
                self.assertTrue(old_started.wait(5))
                self.vectors.points = [{"sample_id": "new"}]
                self.vectors.revision += 1
                self.assertEqual(self.backend.cached_embedding_map("timbre", 0)["points"], self.vectors.points)
            finally:
                release_old.set()
            self.assertEqual(old_response.result(timeout=5)["points"], [{"sample_id": "first"}])
        self.assertEqual(self.backend.cached_embedding_map("timbre", 0)["points"], [{"sample_id": "new"}])


if __name__ == "__main__":
    unittest.main()
