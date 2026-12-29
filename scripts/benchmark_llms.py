from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.llm import OllamaBackend, open_local_request
from backend.schemas import SearchFilters, SearchPlan
from backend.search import key_compatibility


def _field(data: dict, path: str):
    for part in path.split("."):
        data = data[part]
    return data


def _comparable(value):
    if isinstance(value, list):
        return sorted(str(item).lower() for item in value)
    if isinstance(value, str):
        return value.lower()
    return value


def score_plan(
    plan: SearchPlan, fixture: dict, *, model_used: bool = True
) -> dict:
    actual = plan.model_dump()
    oracle = SearchPlan.model_validate(fixture["oracle"]).model_dump()
    fields = [
        "audio_path",
        "sort",
        "limit",
        *(f"filters.{name}" for name in SearchFilters.model_fields),
        *(f"ranking.{name}" for name in type(plan.ranking).model_fields),
    ]
    failures = [
        path
        for path in fields
        if _comparable(_field(actual, path)) != _comparable(_field(oracle, path))
    ]
    query = (plan.query_text or "").lower()
    if not all(term.lower() in query for term in fixture.get("required_query_terms", [])):
        failures.append("query_text")
    if any(term.lower() in query for term in fixture.get("forbidden_query_terms", [])):
        failures.append("query_text")
    total = len(fields) + 1
    critical = fixture.get("critical_fields", [])
    critical_failures = [path for path in critical if path in failures]
    unique_failures = set(failures)
    passed = total - len(unique_failures) if model_used else 0
    critical_passed = len(critical) - len(critical_failures) if model_used else 0
    return {
        "accuracy": passed / total,
        "passed": passed,
        "total": total,
        "critical_accuracy": (
            critical_passed / len(critical)
            if critical
            else float(model_used)
        ),
        "critical_passed": critical_passed,
        "critical_total": len(critical),
        "unsafe_invented_paths": int(
            bool(actual["audio_path"] and not oracle["audio_path"])
            or bool(actual["filters"]["root_ids"] and not oracle["filters"]["root_ids"])
        ),
        "failures": sorted(unique_failures),
    }


def precision_at_k(results: list[dict], fixture: dict, k: int = 10) -> float:
    filters = SearchPlan.model_validate(fixture["oracle"]).filters
    constrained = bool(
        filters.sound_types
        or filters.key
        or filters.bpm_min is not None
        or filters.bpm_max is not None
    )
    if not constrained:
        return 1.0
    selected = results[:k]
    if not selected:
        return 0.0

    def matches(item: dict) -> bool:
        if filters.sound_types and (item.get("sound_type") or "").lower() not in {
            value.lower() for value in filters.sound_types
        }:
            return False
        if filters.bpm_min is not None and (
            item.get("bpm") is None or item["bpm"] < filters.bpm_min
        ):
            return False
        if filters.bpm_max is not None and (
            item.get("bpm") is None or item["bpm"] > filters.bpm_max
        ):
            return False
        if filters.key:
            compatibility = key_compatibility(filters.key, item.get("musical_key"))
            if filters.key_mode == "exact" and compatibility != 1:
                return False
            if filters.key_mode == "compatible" and compatibility < 0.82:
                return False
        return True

    return sum(matches(item) for item in selected) / len(selected)


def ndcg_at_k(result_ids: list[str], oracle_ids: list[str], k: int = 10) -> float:
    relevance = {
        sample_id: k - rank
        for rank, sample_id in enumerate(oracle_ids[:k])
    }

    def dcg(ids: list[str]) -> float:
        return sum(
            (2 ** relevance.get(sample_id, 0) - 1) / math.log2(rank + 2)
            for rank, sample_id in enumerate(ids[:k])
        )

    ideal = dcg(oracle_ids)
    return dcg(result_ids) / ideal if ideal else 0.0


def human_ndcg_at_k(
    result_ids: list[str], labels: dict[str, int], k: int = 5
) -> float:
    def dcg(relevances: list[int]) -> float:
        return sum(
            (2**relevance - 1) / math.log2(rank + 2)
            for rank, relevance in enumerate(relevances[:k])
        )

    actual = dcg([labels.get(sample_id, 0) for sample_id in result_ids])
    ideal = dcg(sorted(labels.values(), reverse=True))
    return actual / ideal if ideal else 0.0


def build_human_review(cases_by_model: dict[str, list[dict]], limit: int = 8) -> dict:
    by_id = {
        model: {case["id"]: case for case in cases}
        for model, cases in cases_by_model.items()
    }
    common_ids = set.intersection(*(set(cases) for cases in by_id.values()))
    queries = []
    for case_id in sorted(common_ids):
        cases = [by_id[model][case_id] for model in sorted(by_id)]
        ranked = [[item["id"] for item in case["results"][:5]] for case in cases]
        materially_different = any(
            left[:1] != right[:1]
            or len(set(left) & set(right)) / max(1, len(set(left) | set(right))) < 0.8
            for index, left in enumerate(ranked)
            for right in ranked[index + 1 :]
        )
        if not materially_different:
            continue
        candidates = {
            item["id"]: item
            for case in cases
            for item in case["results"][:3]
        }
        blinded = []
        for sample_id, item in candidates.items():
            review_id = hashlib.sha256(
                f"{case_id}\0{sample_id}".encode("utf-8")
            ).hexdigest()[:12]
            blinded.append(
                {
                    "review_id": review_id,
                    "sample_id": sample_id,
                    "name": item["name"],
                    "path": item["path"],
                    "relevance": None,
                }
            )
        queries.append(
            {
                "id": case_id,
                "prompt": cases[0]["prompt"],
                "candidates": sorted(blinded, key=lambda item: item["review_id"]),
            }
        )
        if len(queries) == limit:
            break
    return {
        "version": 1,
        "instructions": "Set each relevance value to 0 (irrelevant), 1, 2, or 3 (ideal).",
        "queries": queries,
    }


def select_winner(models: list[dict]) -> str | None:
    eligible = [item for item in models if item.get("eligible")]
    if not eligible:
        return None
    best_quality = max(item["quality"] for item in eligible)
    shortlist = [item for item in eligible if item["quality"] >= best_quality - 0.05]
    winner = min(
        shortlist,
        key=lambda item: (
            item["cpu_warm_total_p50_ms"],
            item.get("cpu_cold_total_ms", math.inf),
            item.get("loaded_bytes", math.inf),
        ),
    )
    return winner["model"]


class BenchmarkBackend(OllamaBackend):
    def __init__(self, base_url: str, model: str, *, cpu_only: bool = False):
        super().__init__(base_url, model)
        self.cpu_only = cpu_only
        self.last_chat_metrics: dict | None = None

    def _request(self, method, path, payload=None, timeout=8):
        if path == "/api/chat" and payload is not None:
            payload = {**payload, "options": {**payload.get("options", {})}}
            if self.cpu_only:
                payload["options"]["num_gpu"] = 0
        response = super()._request(method, path, payload, timeout)
        if path == "/api/chat":
            self.last_chat_metrics = {
                key: response.get(key)
                for key in (
                    "total_duration",
                    "load_duration",
                    "prompt_eval_count",
                    "prompt_eval_duration",
                    "eval_count",
                    "eval_duration",
                )
            }
        return response


def request_json(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
    timeout: float = 120,
) -> dict:
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}{path}",
        method=method,
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        with open_local_request(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"{method} {path} failed: {exc.code} {detail}") from exc


def compact_results(results: list[dict], limit: int = 10) -> list[dict]:
    return [
        {
            key: item.get(key)
            for key in (
                "id",
                "name",
                "path",
                "bpm",
                "musical_key",
                "sound_type",
                "final_score",
            )
        }
        for item in results[:limit]
    ]


def search(api_url: str, plan: SearchPlan) -> tuple[dict, float]:
    started = time.perf_counter()
    response = request_json(
        api_url,
        "/api/search",
        method="POST",
        payload=plan.model_dump(mode="json"),
    )
    return response, (time.perf_counter() - started) * 1000


def tokens_per_second(metrics: dict | None) -> float | None:
    if not metrics or not metrics.get("eval_count") or not metrics.get("eval_duration"):
        return None
    return metrics["eval_count"] / (metrics["eval_duration"] / 1_000_000_000)


def run_chat_case(
    backend: BenchmarkBackend, api_url: str, fixture: dict
) -> dict:
    started = time.perf_counter()
    backend.last_chat_metrics = None
    plan_started = time.perf_counter()
    plan, used = backend.plan(
        fixture["prompt"],
        SearchFilters.model_validate(fixture.get("current_filters", {})),
    )
    plan_ms = (time.perf_counter() - plan_started) * 1000
    plan_metrics = backend.last_chat_metrics
    response, retrieval_ms = search(api_url, plan)
    backend.last_chat_metrics = None
    explanation_started = time.perf_counter()
    answer = backend.explain(fixture["prompt"], response["results"]) if used else None
    explanation_ms = (time.perf_counter() - explanation_started) * 1000
    explanation_metrics = backend.last_chat_metrics
    return {
        "llm_used": used,
        "answered": answer is not None,
        "plan_ms": plan_ms,
        "retrieval_ms": retrieval_ms,
        "explanation_ms": explanation_ms,
        "total_ms": (time.perf_counter() - started) * 1000,
        "planner_tokens_per_second": tokens_per_second(plan_metrics),
        "explanation_tokens_per_second": tokens_per_second(explanation_metrics),
    }


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def loaded_model(backend: BenchmarkBackend, model: str) -> dict:
    response = backend._request("GET", "/api/ps", timeout=5)
    return next(
        (
            item
            for item in response.get("models", [])
            if (item.get("name") or item.get("model")) == model
        ),
        {},
    )


def measure_mode(
    ollama_url: str,
    api_url: str,
    model: str,
    fixtures: list[dict],
    repeats: int,
    *,
    cpu_only: bool,
) -> dict:
    mode = "cpu" if cpu_only else "gpu"
    backend = BenchmarkBackend(ollama_url, model, cpu_only=cpu_only)
    backend.unload(model)
    print(f"[{model}] {mode} cold run", file=sys.stderr, flush=True)
    cold = run_chat_case(backend, api_url, fixtures[0])
    process = loaded_model(backend, model)
    warm = []
    for repeat in range(repeats):
        for index, fixture in enumerate(fixtures, start=1):
            print(
                f"[{model}] {mode} warm {repeat + 1}/{repeats} case {index}/{len(fixtures)}",
                file=sys.stderr,
                flush=True,
            )
            warm.append(run_chat_case(backend, api_url, fixture))
    backend.unload(model)
    summary: dict[str, float | int | bool | None | dict] = {
        "cold": cold,
        "loaded": process,
        "successful": cold["llm_used"]
        and cold["answered"]
        and all(item["llm_used"] and item["answered"] for item in warm),
    }
    for key in ("plan_ms", "retrieval_ms", "explanation_ms", "total_ms"):
        values = [item[key] for item in warm]
        summary[f"warm_{key.removesuffix('_ms')}_p50_ms"] = statistics.median(values)
        summary[f"warm_{key.removesuffix('_ms')}_p95_ms"] = percentile(values, 0.95)
    for key in ("planner_tokens_per_second", "explanation_tokens_per_second"):
        values = [item[key] for item in warm if item[key] is not None]
        summary[f"warm_{key}_median"] = statistics.median(values) if values else None
    return summary


def has_result_constraints(fixture: dict) -> bool:
    filters = SearchPlan.model_validate(fixture["oracle"]).filters
    return bool(
        filters.sound_types
        or filters.key
        or filters.bpm_min is not None
        or filters.bpm_max is not None
    )


def evaluate_quality(
    ollama_url: str,
    api_url: str,
    model: str,
    fixtures: list[dict],
    oracle_results: dict[str, dict],
) -> dict:
    backend = BenchmarkBackend(ollama_url, model)
    backend.unload(model)
    cases = []
    for index, fixture in enumerate(fixtures, start=1):
        print(
            f"[{model}] quality case {index}/{len(fixtures)}: {fixture['id']}",
            file=sys.stderr,
            flush=True,
        )
        started = time.perf_counter()
        plan, used = backend.plan(
            fixture["prompt"],
            SearchFilters.model_validate(fixture.get("current_filters", {})),
        )
        planner_ms = (time.perf_counter() - started) * 1000
        response, retrieval_ms = search(api_url, plan)
        results = compact_results(response["results"])
        scored = score_plan(plan, fixture, model_used=used)
        scored["precision_at_10"] = (
            precision_at_k(results, fixture) if used else 0.0
        )
        scored["ndcg_at_10"] = (
            ndcg_at_k(
                [item["id"] for item in results],
                [item["id"] for item in oracle_results[fixture["id"]]["results"]],
            )
            if used
            else 0.0
        )
        cases.append(
            {
                "id": fixture["id"],
                "prompt": fixture["prompt"],
                "human_review": fixture.get("human_review", False),
                "llm_used": used,
                "planner_ms": planner_ms,
                "retrieval_ms": retrieval_ms,
                "plan": plan.model_dump(mode="json"),
                "score": scored,
                "results": results,
            }
        )
    backend.unload(model)
    passed = sum(case["score"]["passed"] for case in cases)
    total = sum(case["score"]["total"] for case in cases)
    critical_passed = sum(case["score"]["critical_passed"] for case in cases)
    critical_total = sum(case["score"]["critical_total"] for case in cases)
    constrained = [
        case
        for case, fixture in zip(cases, fixtures)
        if has_result_constraints(fixture)
    ]
    intent_accuracy = passed / total
    precision = statistics.mean(
        case["score"]["precision_at_10"] for case in constrained
    )
    ndcg = statistics.mean(case["score"]["ndcg_at_10"] for case in cases)
    automated_quality = 0.4 * intent_accuracy + 0.2 * precision + 0.4 * ndcg
    return {
        "schema_valid_rate": sum(case["llm_used"] for case in cases) / len(cases),
        "intent_accuracy": intent_accuracy,
        "critical_accuracy": critical_passed / critical_total,
        "constraint_precision_at_10": precision,
        "oracle_ndcg_at_10": ndcg,
        "unsafe_invented_paths": sum(
            case["score"]["unsafe_invented_paths"] for case in cases
        ),
        "automated_quality": automated_quality,
        "cases": cases,
    }


def existing_labels(path: Path) -> dict[str, int]:
    if not path.exists():
        return {}
    review = json.loads(path.read_text(encoding="utf-8"))
    return {
        candidate["review_id"]: candidate["relevance"]
        for query in review.get("queries", [])
        for candidate in query.get("candidates", [])
        if candidate.get("relevance") in {0, 1, 2, 3}
    }


def apply_human_scores(models: list[dict], review: dict) -> bool:
    labels_by_query = {}
    complete = True
    for query in review["queries"]:
        labels = {}
        for candidate in query["candidates"]:
            relevance = candidate.get("relevance")
            if relevance not in {0, 1, 2, 3}:
                complete = False
            else:
                labels[candidate["sample_id"]] = relevance
        if labels and len(labels) == len(query["candidates"]):
            labels_by_query[query["id"]] = labels
    for model in models:
        if model.get("status") != "ok":
            continue
        human_scores = []
        for case in model["cases"]:
            labels = labels_by_query.get(case["id"])
            if labels:
                human_scores.append(
                    human_ndcg_at_k(
                        [item["id"] for item in case["results"]], labels, 5
                    )
                )
        model["human_ndcg_at_5"] = (
            statistics.mean(human_scores) if human_scores else None
        )
        model["quality"] = (
            0.8 * model["automated_quality"] + 0.2 * model["human_ndcg_at_5"]
            if human_scores
            else model["automated_quality"]
        )
    return complete


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ollama", default="http://127.0.0.1:11434")
    parser.add_argument("--api", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["phi4-mini:3.8b", "granite4.1:3b", "qwen3:4b"],
    )
    parser.add_argument(
        "--fixtures",
        type=Path,
        default=Path(__file__).parents[1] / "benchmarks" / "search_plans.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parents[1] / "benchmarks" / "llm_eval_results.json",
    )
    parser.add_argument(
        "--human-review",
        type=Path,
        default=Path(__file__).parents[1] / "benchmarks" / "human_review.json",
    )
    parser.add_argument("--latency-repeats", type=int, default=3)
    args = parser.parse_args()
    fixtures = json.loads(args.fixtures.read_text(encoding="utf-8"))
    if len({fixture["id"] for fixture in fixtures}) != len(fixtures):
        raise SystemExit("fixture ids must be unique")
    for fixture in fixtures:
        SearchPlan.model_validate(fixture["oracle"])
        SearchFilters.model_validate(fixture.get("current_filters", {}))
    request_json(args.api, "/api/health", timeout=10)
    oracle_results = {}
    print(f"Building {len(fixtures)} oracle result sets", file=sys.stderr, flush=True)
    for fixture in fixtures:
        response, _ = search(args.api, SearchPlan.model_validate(fixture["oracle"]))
        oracle_results[fixture["id"]] = {
            "results": compact_results(response["results"])
        }
    latency_fixtures = [fixture for fixture in fixtures if fixture.get("latency")]
    models = []
    for model in args.models:
        health = BenchmarkBackend(args.ollama, model).health()
        details = next(
            (
                item
                for item in health.get("details", [])
                if (item.get("name") or item.get("model")) == model
            ),
            None,
        )
        if details is None:
            models.append({"model": model, "status": "not installed", "eligible": False})
            continue
        try:
            quality = evaluate_quality(
                args.ollama, args.api, model, fixtures, oracle_results
            )
            gpu = measure_mode(
                args.ollama,
                args.api,
                model,
                latency_fixtures,
                args.latency_repeats,
                cpu_only=False,
            )
            cpu = measure_mode(
                args.ollama,
                args.api,
                model,
                latency_fixtures,
                args.latency_repeats,
                cpu_only=True,
            )
            cpu_loaded = cpu.get("loaded") or {}
            cpu_verified = bool(cpu_loaded) and not cpu_loaded.get("size_vram", 0)
            item = {
                "model": model,
                "status": "ok",
                "digest": details.get("digest"),
                "installed_bytes": details.get("size"),
                "parameters": details.get("details", {}).get("parameter_size"),
                "quantization": details.get("details", {}).get("quantization_level"),
                "context_length": details.get("details", {}).get("context_length"),
                **quality,
                "quality": quality["automated_quality"],
                "gpu": gpu,
                "cpu": cpu,
                "cpu_verified": cpu_verified,
                "cpu_warm_total_p50_ms": cpu["warm_total_p50_ms"],
                "cpu_cold_total_ms": cpu["cold"]["total_ms"],
                "loaded_bytes": cpu_loaded.get("size", math.inf),
            }
            item["eligible"] = bool(
                item["schema_valid_rate"] >= 0.95
                and item["critical_accuracy"] >= 0.95
                and item["unsafe_invented_paths"] == 0
                and cpu["successful"]
                and cpu_verified
                and item["loaded_bytes"] < 12_000_000_000
            )
            models.append(item)
        except Exception as exc:
            models.append(
                {
                    "model": model,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "eligible": False,
                }
            )
    review_cases = {
        model["model"]: [
            case
            for case in model["cases"]
            if case["human_review"] and case["llm_used"]
        ]
        for model in models
        if model.get("status") == "ok"
    }
    review = (
        build_human_review(review_cases)
        if len(review_cases) >= 2
        else {"version": 1, "instructions": "", "queries": []}
    )
    saved_labels = existing_labels(args.human_review)
    for query in review["queries"]:
        for candidate in query["candidates"]:
            candidate["relevance"] = saved_labels.get(candidate["review_id"])
    human_complete = apply_human_scores(models, review)
    winner = select_winner(models)
    report = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "catalog": request_json(args.api, "/api/health", timeout=10),
        "selection": {
            "winner": winner,
            "provisional": not human_complete,
            "quality_band": 0.05,
            "cpu_ram_target_gb": 16,
            "loaded_memory_ceiling_gb": 12,
        },
        "fixtures": len(fixtures),
        "models": models,
    }
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.human_review.write_text(json.dumps(review, indent=2), encoding="utf-8")
    summary = {
        "results": str(args.output),
        "human_review": str(args.human_review),
        "selection": report["selection"],
        "models": [
            {
                key: item.get(key)
                for key in (
                    "model",
                    "status",
                    "quality",
                    "automated_quality",
                    "human_ndcg_at_5",
                    "schema_valid_rate",
                    "critical_accuracy",
                    "cpu_warm_total_p50_ms",
                    "eligible",
                    "error",
                )
            }
            for item in models
        ],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
