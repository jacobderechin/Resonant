from __future__ import annotations

import unittest

from backend.schemas import SearchFilters, SearchPlan
from scripts.benchmark_llms import (
    build_human_review,
    human_ndcg_at_k,
    ndcg_at_k,
    precision_at_k,
    score_plan,
    select_winner,
)


class BenchmarkScoringTest(unittest.TestCase):
    def test_score_plan_penalizes_invented_filters(self):
        fixture = {
            "oracle": {
                "query_text": "warm bass",
                "filters": {"sound_types": ["bass"]},
            },
            "required_query_terms": ["warm", "bass"],
            "critical_fields": ["filters.sound_types"],
        }
        correct = SearchPlan(
            query_text="warm bass",
            filters=SearchFilters(sound_types=["bass"]),
        )
        invented = SearchPlan(
            query_text="warm bass",
            filters=SearchFilters(sound_types=["bass"], genres=["house"]),
        )

        self.assertEqual(score_plan(correct, fixture)["accuracy"], 1)
        self.assertLess(
            score_plan(invented, fixture)["accuracy"],
            score_plan(correct, fixture)["accuracy"],
        )

    def test_score_plan_reports_critical_filter_accuracy(self):
        fixture = {
            "oracle": {
                "query_text": "piano",
                "filters": {"key": "Am", "key_mode": "exact"},
            },
            "required_query_terms": ["piano"],
            "critical_fields": ["filters.key", "filters.key_mode"],
        }
        wrong = SearchPlan(
            query_text="piano",
            filters=SearchFilters(key="Dm", key_mode="compatible"),
        )

        result = score_plan(wrong, fixture)

        self.assertEqual(result["critical_accuracy"], 0)
        self.assertIn("filters.key", result["failures"])
        self.assertIn("filters.key_mode", result["failures"])

    def test_score_plan_gives_fallback_no_model_credit(self):
        fixture = {
            "oracle": {
                "query_text": "kick",
                "filters": {"sound_types": ["kick"]},
            },
            "critical_fields": ["filters.sound_types"],
        }
        fallback = SearchPlan(
            query_text="kick",
            filters=SearchFilters(sound_types=["kick"]),
        )

        result = score_plan(fallback, fixture, model_used=False)

        self.assertEqual(result["accuracy"], 0)
        self.assertEqual(result["critical_accuracy"], 0)

    def test_precision_at_k_checks_explicit_constraints(self):
        fixture = {
            "oracle": {
                "query_text": "piano",
                "filters": {
                    "bpm_min": 115,
                    "bpm_max": 125,
                    "key": "Am",
                    "key_mode": "exact",
                    "sound_types": ["piano"],
                },
            }
        }
        results = [
            {"bpm": 120, "musical_key": "Am", "sound_type": "piano"},
            {"bpm": 140, "musical_key": "Am", "sound_type": "piano"},
        ]

        self.assertEqual(precision_at_k(results, fixture, 10), 0.5)

    def test_ndcg_rewards_oracle_order(self):
        self.assertEqual(ndcg_at_k(["a", "b"], ["a", "b"], 2), 1)
        self.assertLess(ndcg_at_k(["x", "a"], ["a", "b"], 2), 1)
        self.assertEqual(ndcg_at_k([], ["a", "b"], 2), 0)

    def test_human_ndcg_uses_graded_relevance(self):
        labels = {"a": 3, "b": 1}

        self.assertEqual(human_ndcg_at_k(["a", "b"], labels, 2), 1)
        self.assertLess(human_ndcg_at_k(["b", "a"], labels, 2), 1)

    def test_human_review_is_blinded_and_only_includes_disagreements(self):
        cases = {
            "fast": [
                {
                    "id": "same",
                    "prompt": "same prompt",
                    "results": [{"id": "a", "name": "A", "path": "A.wav"}],
                },
                {
                    "id": "different",
                    "prompt": "different prompt",
                    "results": [{"id": "a", "name": "A", "path": "A.wav"}],
                },
            ],
            "slow": [
                {
                    "id": "same",
                    "prompt": "same prompt",
                    "results": [{"id": "a", "name": "A", "path": "A.wav"}],
                },
                {
                    "id": "different",
                    "prompt": "different prompt",
                    "results": [{"id": "b", "name": "B", "path": "B.wav"}],
                },
            ],
        }

        review = build_human_review(cases, limit=8)

        self.assertEqual([case["id"] for case in review["queries"]], ["different"])
        self.assertTrue(review["queries"][0]["candidates"])
        self.assertNotIn("model", review["queries"][0]["candidates"][0])

    def test_select_winner_uses_cpu_latency_within_quality_band(self):
        models = [
            {
                "model": "fast",
                "quality": 0.91,
                "cpu_warm_total_p50_ms": 1000,
                "cpu_cold_total_ms": 1500,
                "loaded_bytes": 3_000_000_000,
                "eligible": True,
            },
            {
                "model": "slow",
                "quality": 0.94,
                "cpu_warm_total_p50_ms": 2000,
                "cpu_cold_total_ms": 2500,
                "loaded_bytes": 2_000_000_000,
                "eligible": True,
            },
            {
                "model": "inaccurate",
                "quality": 0.80,
                "cpu_warm_total_p50_ms": 100,
                "cpu_cold_total_ms": 200,
                "loaded_bytes": 1_000_000_000,
                "eligible": True,
            },
        ]

        self.assertEqual(select_winner(models), "fast")


if __name__ == "__main__":
    unittest.main()
