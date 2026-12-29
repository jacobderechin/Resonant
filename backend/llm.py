from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any

from .config import is_loopback_authority
from .schemas import SearchFilters, SearchPlan
from .search import apply_explicit_text_filters


MODEL_CANDIDATES = [
    {
        "id": "phi4-mini:3.8b",
        "label": "Phi-4 Mini",
        "size": "2.5 GB",
        "license": "MIT",
    },
]


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_LOCAL_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects())


def open_local_request(request: urllib.request.Request, *, timeout: float):
    if request.type != "http" or not is_loopback_authority(request.host or ""):
        raise ValueError("Local requests require a loopback HTTP destination")
    return _LOCAL_OPENER.open(request, timeout=timeout)


class OllamaBackend:
    def __init__(self, base_url: str, default_model: str):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        timeout: float = 8,
    ) -> dict:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            method=method,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with open_local_request(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def available_models(self) -> list[dict]:
        try:
            response = self._request("GET", "/api/tags", timeout=0.5)
            return response.get("models", [])
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            return []

    def health(self) -> dict:
        try:
            response = self._request("GET", "/api/tags", timeout=0.5)
            models = response.get("models", [])
            available = True
        except (OSError, urllib.error.URLError, json.JSONDecodeError):
            models = []
            available = False
        return {
            "available": available,
            "models": [model.get("name") or model.get("model") for model in models],
            "details": models,
            "url": self.base_url,
        }

    def _reachable(self) -> bool:
        try:
            self._request("GET", "/api/version", timeout=0.5)
            return True
        except Exception:
            return False

    def unload(self, model: str | None = None) -> None:
        try:
            self._request(
                "POST",
                "/api/generate",
                {"model": model or self.default_model, "keep_alive": 0},
                timeout=5,
            )
        except Exception:
            pass

    def pull(self, model: str, on_progress=None) -> dict:
        request = urllib.request.Request(
            f"{self.base_url}/api/pull",
            method="POST",
            data=json.dumps({"model": model, "stream": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        final: dict[str, Any] = {}
        with open_local_request(request, timeout=60 * 60) as response:
            for raw_line in response:
                if not raw_line.strip():
                    continue
                payload = json.loads(raw_line.decode("utf-8"))
                final = payload
                if on_progress:
                    total = float(payload.get("total") or 0)
                    completed = float(payload.get("completed") or 0)
                    progress = completed / total if total else None
                    on_progress(progress, payload.get("status", "Downloading model"))
        return final

    def plan(self, message: str, current_filters: SearchFilters) -> tuple[SearchPlan, bool]:
        installed = {item for item in self.health()["models"] if item}
        model = self.default_model
        if not any(name == model or name.startswith(f"{model}:") for name in installed):
            return self.fallback_plan(message, current_filters), False
        template = SearchPlan().model_dump()
        prompt = (
            "Turn the user's request into a conservative music-sample SearchPlan. "
            "Keep descriptive words in query_text. Only set filters literally requested. "
            "A number is BPM only when the user says BPM; never infer numbers from adjectives. "
            "Only set tags, genres, or instruments when the user names that field. "
            "Sound types must be named in the request and limited to kick, snare, clap, hat, bass, vocal, piano, guitar, synth, fx, or ambience. "
            "Use exact key mode for 'in Am' or 'key of Am'; use compatible only when the user asks for compatible keys. "
            "Never invent paths or root IDs. For approximate BPM, use a +/- 5 BPM range. "
            "Return only a JSON plan object, never a schema. Start from this template: "
            + json.dumps(template, separators=(",", ":"))
        )
        try:
            response = self._request(
                "POST",
                "/api/chat",
                {
                    "model": model,
                    "messages": [
                        {"role": "system", "content": prompt},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "request": message,
                                    "current_filters": current_filters.model_dump(),
                                }
                            ),
                        },
                    ],
                    "format": "json",
                    "think": False,
                    "stream": False,
                    "keep_alive": "5m",
                    "options": {"temperature": 0, "num_predict": 1000},
                },
                timeout=45,
            )
            content = response.get("message", {}).get("content", "")
            plan = SearchPlan.model_validate_json(content)
            plan.filters = apply_explicit_text_filters(message, plan.filters)
            return plan, True
        except Exception:
            return self.fallback_plan(message, current_filters), False

    def explain(self, message: str, results: list[dict]) -> str | None:
        installed = {item for item in self.health()["models"] if item}
        if self.default_model not in installed:
            return None
        compact = [
            {
                "name": item.get("name"),
                "bpm": item.get("bpm"),
                "key": item.get("musical_key"),
                "type": item.get("sound_type"),
                "score": item.get("final_score"),
            }
            for item in results[:12]
        ]
        try:
            response = self._request(
                "POST",
                "/api/chat",
                {
                    "model": self.default_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Explain these retrieved music samples briefly. "
                                "Only make claims present in the data. Mention sample names exactly."
                            ),
                        },
                        {
                            "role": "user",
                            "content": json.dumps(
                                {"request": message, "retrieved_samples": compact}
                            ),
                        },
                    ],
                    "think": False,
                    "stream": False,
                    "keep_alive": "5m",
                    "options": {"temperature": 0.2, "num_predict": 500},
                },
                timeout=45,
            )
            return response.get("message", {}).get("content") or None
        except Exception:
            return None

    @staticmethod
    def fallback_plan(message: str, current_filters: SearchFilters) -> SearchPlan:
        filters = apply_explicit_text_filters(message, current_filters)
        return SearchPlan.model_validate(
            {"query_text": message, "filters": filters.model_dump()}
        )
