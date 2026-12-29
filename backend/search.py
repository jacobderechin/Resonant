from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .audio import AudioDecodeError, acoustic_fingerprint, legacy_acoustic_fingerprint, normalize_search_text
from .catalog import CLAP_WINDOW_SECONDS, Catalog, canonical_path, file_identity, row_json
from .database import Database
from .schemas import SearchFilters, SearchPlan, SearchResponse, SearchSignals, SampleSummary
from .vector_store import (
    ACOUSTIC_MODEL_VERSION, LEGACY_ACOUSTIC_MODEL_VERSION, MODEL_VERSION,
    Embedder, VectorStore,
)


VECTOR_HIT_LIMIT = 5_000


class SearchResultsChanged(ValueError):
    pass


@dataclass(slots=True)
class _Hit:
    vector_rank: int | None = None
    bm25_rank: int | None = None
    semantic: float = 0.0
    rrf: float = 0.0
    path_text: str = ""
    regions: list[dict] | None = None


KEY_TO_PC = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "FB": 4,
    "F": 5,
    "E#": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
    "CB": 11,
}

LEXICAL_STOP_WORDS = {
    "a",
    "an",
    "and",
    "around",
    "at",
    "bpm",
    "compatible",
    "for",
    "find",
    "from",
    "in",
    "key",
    "keys",
    "me",
    "of",
    "please",
    "show",
    "the",
    "to",
    "with",
}


_KEY_PATTERN = r"([A-G])([#b♯♭]?)(?:\s*(minor|min|major|maj|m))?"


def _key_parts(match: re.Match) -> tuple[str, bool]:
    accidental = match.group(2).lower().replace("♯", "#").replace("♭", "b")
    mode = match.group(3) or ""
    return match.group(1).upper() + accidental, mode == "m" or mode.lower() in {"min", "minor"}


def parse_key(value: str | None) -> tuple[int, bool] | None:
    if not value:
        return None
    match = re.fullmatch(_KEY_PATTERN, value.strip(), re.I)
    if not match:
        return None
    note, minor = _key_parts(match)
    return KEY_TO_PC[note.upper()], minor


def canonical_key(value: str | None) -> str | None:
    parsed = parse_key(value)
    if parsed is None:
        return None
    pitch, minor = parsed
    notes = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
    return notes[pitch] + ("m" if minor else "")


def key_compatibility(query: str | None, candidate: str | None) -> float:
    left = parse_key(query)
    right = parse_key(candidate)
    if left is None or right is None:
        return 0
    left_pc, left_minor = left
    right_pc, right_minor = right
    if left == right:
        return 1
    if left_minor != right_minor:
        relative = (left_pc + (3 if left_minor else 9)) % 12
        if relative == right_pc:
            return 0.92
    distance = min((left_pc - right_pc) % 12, (right_pc - left_pc) % 12)
    if left_minor == right_minor and distance in {5, 7}:
        return 0.82
    if distance == 1:
        return 0.68
    return max(0, 0.45 - distance * 0.07)


def bpm_compatibility(query: float | None, candidate: float | None) -> float:
    if not query or not candidate:
        return 0
    distances = [
        abs(query - candidate),
        abs(query - candidate * 2),
        abs(query - candidate / 2),
    ]
    distance = min(distances)
    return max(0.0, 1.0 - distance / max(8.0, query * 0.08))


def lexical_tokens(text: str) -> list[str]:
    return [
        token
        for token in normalize_search_text(text).split()
        if token and token not in LEXICAL_STOP_WORDS
    ]


def fts_query(text: str) -> str:
    tokens = [token.replace('"', '""') for token in lexical_tokens(text)]
    return " OR ".join(f'"{token}"*' for token in tokens[:30])


def keyword_coverage(query: str, document: str) -> float:
    requested = set(lexical_tokens(query))
    if not requested:
        return 0.0
    available = set(normalize_search_text(document).split())
    matched = sum(
        any(token.startswith(requested_token) for token in available)
        for requested_token in requested
    )
    return matched / len(requested)


def match_score(
    plan: SearchPlan,
    signals: dict,
    semantic_score: float,
    keyword_score: float,
    bpm_score: float,
    key_score: float,
    keyword_applied: bool,
    target_bpm: float | None,
) -> float:
    weighted_score = 0.0
    applied_weight = 0.0

    if signals["vector_rank"] is not None and plan.ranking.semantic:
        weighted_score += plan.ranking.semantic * max(0.0, min(1.0, semantic_score))
        applied_weight += plan.ranking.semantic
    if keyword_applied and plan.ranking.lexical:
        weighted_score += plan.ranking.lexical * keyword_score
        applied_weight += plan.ranking.lexical
    if target_bpm is not None and plan.ranking.bpm:
        weighted_score += plan.ranking.bpm * bpm_score
        applied_weight += plan.ranking.bpm
    if plan.filters.key and plan.ranking.key:
        weighted_score += plan.ranking.key * key_score
        applied_weight += plan.ranking.key

    return max(0.0, min(1.0, weighted_score / applied_weight)) if applied_weight else 0.0


def apply_explicit_text_filters(text: str, filters: SearchFilters) -> SearchFilters:
    return _parse_text(text, filters)[0]


def _parse_text(text: str, filters: SearchFilters) -> tuple[SearchFilters, str]:
    result = filters.model_copy(deep=True)
    bpm_match = re.search(r"\b(\d{2,3})\s*bpm\b", text, re.I)
    if bpm_match:
        bpm = float(bpm_match.group(1))
        if 20 <= bpm <= 400:
            result.bpm_min = max(20, bpm - 5)
            result.bpm_max = min(400, bpm + 5)
            text = text[:bpm_match.start()] + " " + text[bpm_match.end():]

    key_pattern = _KEY_PATTERN + r"(?![\w#♯♭])"
    key_match = re.search(
        rf"\bcompatible(?:\s+keys?)?\s+with\s+{key_pattern}", text, re.I
    )
    key_mode = "compatible"
    if not key_match:
        key_match = re.search(rf"\bkey\s+of\s+{key_pattern}", text, re.I)
        key_mode = "exact"
    if not key_match:
        candidate = re.search(rf"\bin\s+{key_pattern}", text, re.I)
        if candidate and (candidate.group(1).isupper() or candidate.group(3)):
            key_match = candidate
            key_mode = "exact"
    if key_match:
        note, minor = _key_parts(key_match)
        result.key = note + ("m" if minor else "")
        result.key_mode = key_mode
        text = text[:key_match.start()] + " " + text[key_match.end():]

    remaining = text
    sound_types: list[str] = []
    families = (
        (r"\bclosed[\s-]+(?:hi[\s-]*)?hats?\b", ["closed hat"]),
        (r"\bopen[\s-]+(?:hi[\s-]*)?hats?\b", ["open hat"]),
        (r"\bsynth[\s-]+leads?\b", ["synth lead"]),
        (r"\bsynth[\s-]+pads?\b", ["synth pad"]),
        (r"\b(?:hi[\s-]*)?hats?\b", ["hat", "closed hat", "open hat"]),
        (r"\bsynths?\b", ["synth", "synth lead", "synth pad"]),
    )
    for pattern, labels in families:
        if re.search(pattern, remaining, re.I):
            sound_types.extend(labels)
            remaining = re.sub(pattern, " ", remaining, flags=re.I)
    for label in (
        "kick", "snare", "clap", "bass", "vocal", "piano", "guitar",
        "cymbal", "percussion", "strings", "brass", "woodwind", "fx", "ambience",
    ):
        suffix = "" if label.endswith("s") or label in {"percussion", "woodwind", "fx", "ambience"} else "s?"
        pattern = rf"\b{re.escape(label)}{suffix}\b"
        if re.search(pattern, remaining, re.I):
            sound_types.append(label)
            remaining = re.sub(pattern, " ", remaining, flags=re.I)
    if sound_types and not result.sound_types:
        result.sound_types = list(dict.fromkeys(sound_types))
    if not set(sound_types).issubset(result.sound_types):
        remaining = text
    return SearchFilters.model_validate(result.model_dump()), remaining


class SearchService:
    def __init__(
        self,
        database: Database,
        catalog: Catalog,
        vectors: VectorStore,
        embedder: Embedder,
    ):
        self.database = database
        self.catalog = catalog
        self.vectors = vectors
        self.embedder = embedder

    def _filter_sql(self, plan: SearchPlan) -> tuple[str, tuple]:
        clauses: list[str] = []
        params: list[object] = []
        filters = plan.filters
        for column, value, operator in (
            ("bpm", filters.bpm_min, ">="),
            ("bpm", filters.bpm_max, "<="),
            ("duration", filters.duration_min, ">="),
            ("duration", filters.duration_max, "<="),
        ):
            if value is not None:
                clauses.append(f"samples.{column}{operator}?")
                params.append(value)
        if filters.favorites_only:
            clauses.append("samples.favorite=1")
        if plan.exclude_sample_id:
            clauses.append("samples.id<>?")
            params.append(plan.exclude_sample_id)
        if filters.key:
            minimum = 1 if filters.key_mode == "exact" else 0.65
            keys = [
                row["musical_key"]
                for row in self.database.fetch_all("SELECT DISTINCT musical_key FROM samples")
                if key_compatibility(filters.key, row["musical_key"]) >= minimum
            ]
            clauses.append("samples.musical_key IN ({})".format(",".join("?" for _ in keys)) if keys else "0")
            params.extend(keys)
        if filters.sound_types:
            clauses.append("samples.sound_type IN ({})".format(",".join("?" for _ in filters.sound_types)))
            params.extend(filters.sound_types)
        for requested, column in (
            (filters.instruments, "instruments_json"),
            (filters.genres, "genres_json"),
            (filters.tags, "tags_json"),
        ):
            if requested:
                clauses.append(
                    f"EXISTS (SELECT 1 FROM json_each(samples.{column}) "
                    "WHERE unicode_lower(value) IN ({}))".format(",".join("?" for _ in requested))
                )
                params.extend(value.lower() for value in requested)
        if filters.root_ids:
            clauses.append(
                "EXISTS (SELECT 1 FROM file_locations WHERE sample_id=samples.id "
                "AND root_id IN ({}))".format(",".join("?" for _ in filters.root_ids))
            )
            params.extend(filters.root_ids)
        return " AND ".join(clauses), tuple(params)

    def search(self, plan: SearchPlan) -> SearchResponse:
        started = time.perf_counter()
        text = (plan.query_text or "").strip()
        plan = plan.model_copy(update={"query_text": text or None})
        remaining = text
        if text:
            plan.filters, remaining = _parse_text(text, plan.filters)
        filters_only = remaining != text and all(
            token in LEXICAL_STOP_WORDS for token in re.findall(r"\w+", remaining.lower())
        )
        contrastive = plan.mode == "contrastive"
        browse = not contrastive and not plan.audio_path and (not text or filters_only)
        degraded: list[str] = []
        queries = self._query_vectors(plan, degraded)
        if contrastive and not queries:
            raise ValueError(
                "Contrastive search requires reference audio or a text query with CLAP installed."
            )
        usable = [
            ([-value for value in vector] if contrastive else vector, model)
            for vector, model in queries if any(vector) and all(map(math.isfinite, vector))
        ]
        if queries and not usable:
            degraded.append("The query produced no usable signal for audio matching.")

        with self.database.connection() as conn:
            if not conn.in_transaction:
                conn.execute("BEGIN")
            sql, params = self._filter_sql(plan)
            hits: dict[str, _Hit] = {}
            if usable:
                self._vector_hits(plan, usable, sql, params, hits, degraded)
            skip_lexical = contrastive or (plan.audio_path is not None and not usable)
            query = "" if skip_lexical else fts_query(text if filters_only else remaining)
            if query:
                self._lexical_hits(plan, query, sql, params, hits, degraded)

            ranked = self._rank(conn, plan, sql, params, hits, browse)
            version = hashlib.sha256(json.dumps([item[1] for item in ranked]).encode()).hexdigest()
            if plan.result_version is not None and plan.result_version != version:
                raise SearchResultsChanged("The results changed. Run the search again to review the updated matches.")
            plan.result_version = version
            page = ranked[plan.offset:plan.offset + plan.limit]
            results = self._summaries(plan, page, hits, bool(query))
        return SearchResponse(
            plan=plan,
            results=results,
            total_candidates=len(ranked),
            elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            degraded=sorted(set(degraded)),
        )

    def _query_vectors(
        self, plan: SearchPlan, degraded: list[str]
    ) -> list[tuple[list[float], str]]:
        clap_ready = self.embedder._load() if plan.audio_path or plan.query_text else False
        if plan.audio_path:
            if plan.audio_start_seconds and not clap_ready:
                raise ValueError("Selecting an audio start time requires the CLAP model; install it or search from the beginning")
            path = self.validate_query_audio(plan.audio_path)
            reference_stat = path.stat()
            reference = self.database.fetch_one(
                """
                SELECT locations.sample_id, samples.duration, samples.peak
                FROM file_locations AS locations
                JOIN samples ON samples.id=locations.sample_id
                WHERE locations.normalized_path=?
                  AND locations.file_size=? AND locations.modified_ns=?
                  AND (locations.file_identity IS NULL OR locations.file_identity=?)
                  AND locations.content_hash=samples.content_hash
                  AND samples.analysis_status='ready'
                """,
                (canonical_path(path), reference_stat.st_size, reference_stat.st_mtime_ns,
                 file_identity(reference_stat)),
            )
            def indexed(model: str) -> list[float] | None:
                if not reference or plan.audio_start_seconds:
                    return None
                if model == MODEL_VERSION and not (
                    0 < (reference["duration"] or 0) <= CLAP_WINDOW_SECONDS
                    and (reference["peak"] or 0) > 0
                ):
                    return None
                return self.vectors.summary_vector(reference["sample_id"], model_version=model)

            if clap_ready:
                vector = indexed(MODEL_VERSION)
                if vector is None:
                    try:
                        vector = self.embedder.audio(path, start_seconds=plan.audio_start_seconds)
                    except RuntimeError as exc:
                        raise ValueError("Could not analyze reference audio with CLAP") from exc
                if plan.audio_start_seconds or not any(vector) or not all(map(math.isfinite, vector)):
                    return [(vector, MODEL_VERSION)]
                versions = self._acoustic_versions(plan, prefer_clap=True)
                if not versions:
                    return [(vector, MODEL_VERSION)]
                degraded.append(
                    "No samples in this selection have CLAP embeddings yet. "
                    "Using acoustic similarity until they are indexed."
                )
            else:
                degraded.append("CLAP is unavailable; using local acoustic similarity")
                versions = self._acoustic_versions(plan, prefer_clap=False)
            queries = []
            if not versions or ACOUSTIC_MODEL_VERSION in versions:
                vector = indexed(ACOUSTIC_MODEL_VERSION)
                if vector is None:
                    vector = acoustic_fingerprint(path)
                queries.append((vector, ACOUSTIC_MODEL_VERSION))
            if LEGACY_ACOUSTIC_MODEL_VERSION in versions:
                vector = indexed(LEGACY_ACOUSTIC_MODEL_VERSION)
                if vector is None:
                    try:
                        vector = legacy_acoustic_fingerprint(path)
                    except AudioDecodeError:
                        if not queries:
                            raise
                        degraded.append("Could not decode this reference for the older acoustic index.")
                if vector is not None:
                    queries.append((vector, LEGACY_ACOUSTIC_MODEL_VERSION))
            return queries
        if plan.query_text and clap_ready:
            return [(self.embedder.text(plan.query_text), MODEL_VERSION)]
        if plan.query_text:
            degraded.append("CLAP is unavailable; using filename and metadata search")
        return []

    def _acoustic_versions(self, plan: SearchPlan, *, prefer_clap: bool) -> set[str]:
        with self.database.read_snapshot() as conn:
            sql, params = self._filter_sql(plan)
            summary = "SELECT 1 FROM embedding_segments e WHERE e.model_version=? AND e.kind='summary'"
            if sql:
                summary = f"SELECT 1 FROM samples WHERE {sql} AND EXISTS ({summary} AND e.sample_id=samples.id)"
            def available(version: str) -> bool:
                return conn.execute(summary + " LIMIT 1", (*params, version)).fetchone() is not None

            if prefer_clap and available(MODEL_VERSION):
                return set()
            return {version for version in (ACOUSTIC_MODEL_VERSION, LEGACY_ACOUSTIC_MODEL_VERSION)
                    if available(version)}

    def _vector_hits(
        self, plan: SearchPlan, queries: list[tuple[list[float], str]], sql: str, params: tuple,
        hits: dict[str, _Hit], degraded: list[str],
    ) -> None:
        allowed = None
        clap = any(model == MODEL_VERSION for _, model in queries)
        if sql:
            columns = """id, EXISTS (
                SELECT 1 FROM embedding_segments e
                WHERE e.model_version=? AND e.kind='summary' AND e.sample_id=samples.id
            ) AS indexed""" if clap else "id"
            candidates = self.database.fetch_all(
                f"SELECT {columns} FROM samples WHERE {sql} ORDER BY id",
                (MODEL_VERSION, *params) if clap else params,
            )
            allowed = [row["id"] for row in candidates]
            if not allowed:
                return
            if clap:
                indexed, total = sum(row["indexed"] for row in candidates), len(allowed)
        elif clap:
            indexed, total = self.database.fetch_one(
                """SELECT COUNT(*), (SELECT COUNT(*) FROM samples)
                   FROM embedding_segments WHERE model_version=? AND kind='summary'""",
                (MODEL_VERSION,),
            )
        if clap and indexed < total:
            degraded.append(
                f"CLAP covers {indexed:,} of {total:,} samples in this selection. "
                "Similarity results exclude samples without CLAP embeddings."
            )
        rows = [
            row for vector, model in queries
            for row in self.vectors.search(
                vector, limit=VECTOR_HIT_LIMIT + 1, sample_ids=allowed, model_version=model,
            )
        ]
        if not rows:
            degraded.append("No compatible audio embeddings were found for this search.")
            return
        if len(rows) > VECTOR_HIT_LIMIT:
            degraded.append(
                f"Semantic retrieval is limited to the first {VECTOR_HIT_LIMIT:,} matching vectors."
            )
        rows.sort(key=lambda row: (
            -float(row["score"]), row["sample_id"], row.get("start_seconds", 0),
            row.get("end_seconds", 0), row.get("vector_id", ""),
        ))
        for row in rows[:VECTOR_HIT_LIMIT]:
            sample_id = row["sample_id"]
            cosine = max(-1.0, min(1.0, float(row["score"])))
            semantic = (1 + cosine) / 2 if plan.mode == "contrastive" else max(0, cosine)
            if sample_id not in hits:
                rank = len(hits) + 1
                hits[sample_id] = _Hit(
                    vector_rank=rank, semantic=semantic, rrf=plan.ranking.semantic / (60 + rank)
                )
            hit = hits[sample_id]
            if row.get("kind") == "segment":
                if hit.regions is None:
                    hit.regions = []
                if len(hit.regions) < 5:
                    hit.regions.append({
                        "start": row.get("start_seconds", 0),
                        "end": row.get("end_seconds", 0),
                        "score": semantic,
                    })

    def _lexical_hits(
        self, plan: SearchPlan, query: str, sql: str, params: tuple,
        hits: dict[str, _Hit], degraded: list[str],
    ) -> None:
        try:
            rows = self.database.fetch_all(
                f"""
                SELECT sample_search.sample_id, sample_search.path_text,
                       bm25(sample_search,0.0,6.0,4.0,1.5,1.0) AS score
                FROM sample_search
                JOIN samples ON samples.id=sample_search.sample_id
                WHERE sample_search MATCH ?
                {f'AND {sql}' if sql else ''}
                ORDER BY score, sample_search.sample_id
                """,
                (query, *params),
            )
        except sqlite3.OperationalError:
            degraded.append("Filename and metadata search is unavailable.")
            return
        for rank, row in enumerate(rows, start=1):
            hit = hits.setdefault(row["sample_id"], _Hit())
            hit.bm25_rank = rank
            hit.path_text = (row["path_text"] or "") if "path_text" in row.keys() else ""
            hit.rrf += plan.ranking.lexical / (60 + rank)

    @staticmethod
    def _keyword_bonus(row, query: str, path: str) -> tuple[bool, bool, float]:
        if not query:
            return False, False, 0
        filename = normalize_search_text(row["name"])
        if query == filename:
            return True, True, 0.9
        if query in filename:
            return True, True, 0.8
        tokens = set(query.split())
        if tokens.issubset(filename.split()):
            return True, True, 0.7
        tags = normalize_search_text(" ".join(
            row_json(row, "tags_json") + row_json(row, "instruments_json") + row_json(row, "genres_json")
        ))
        if query in tags or tokens.issubset(tags.split()):
            return False, True, 0.45
        if tokens.issubset(path.split()):
            return False, True, 0.3
        return False, False, 0.15

    def _rank(
        self, conn: sqlite3.Connection, plan: SearchPlan, sql: str, params: tuple,
        hits: dict[str, _Hit], browse: bool,
    ) -> list[tuple]:
        if not browse:
            if not hits:
                return []
            restriction = "samples.id IN (SELECT value FROM json_each(?))"
            sql = f"{sql} AND {restriction}" if sql else restriction
            params = (*params, json.dumps(list(hits)))

        rows = conn.execute(
            f"""
            SELECT id, name, duration, bpm, musical_key, bpm_confidence, key_confidence,
                   tags_json, instruments_json, genres_json
            FROM samples {f'WHERE {sql}' if sql else ''}
            ORDER BY created_at DESC, id
            """,
            params,
        )
        query = normalize_search_text(plan.query_text or "")
        target_bpm = self._target_bpm(plan)
        ranked = []
        empty = _Hit()
        for row in rows:
            sample_id = row["id"]
            hit = hits.get(sample_id, empty)
            priority = False
            if plan.mode == "contrastive":
                score = hit.semantic
            else:
                score = hit.rrf * 100
                score += plan.ranking.bpm * bpm_compatibility(target_bpm, row["bpm"])
                score += plan.ranking.key * key_compatibility(plan.filters.key, row["musical_key"])
                if hit.bm25_rank:
                    priority, _, bonus = self._keyword_bonus(row, query, hit.path_text)
                    score += bonus
                score += max(row["bpm_confidence"] or 0, row["key_confidence"] or 0) * 0.015
            if plan.sort in {"bpm", "duration"}:
                value = row[plan.sort]
                key = (value is None, value)
            elif plan.sort == "key":
                key = (row["musical_key"] is None, row["musical_key"])
            elif plan.sort == "newest":
                key = ()
            else:
                key = (not priority, -score)
            ranked.append((key, sample_id, score))
        ranked.sort(key=lambda item: item[0])
        return ranked

    def _summaries(
        self, plan: SearchPlan, page: list[tuple], hits: dict[str, _Hit], keyword_applied: bool,
    ) -> list[SampleSummary]:
        if not page:
            return []
        rows = {
            row["id"]: row for row in self.database.fetch_all(
                "SELECT * FROM samples WHERE id IN (SELECT value FROM json_each(?))",
                (json.dumps([sample_id for _, sample_id, _ in page]),),
            )
        }
        text = plan.query_text or ""
        query = normalize_search_text(text)
        target_bpm = self._target_bpm(plan)
        results = []
        ordered_rows = [rows[sample_id] for _, sample_id, _ in page]
        for (_, sample_id, score), serialized in zip(
            page, self.catalog.serialize_samples(ordered_rows), strict=True
        ):
            row = rows[sample_id]
            if any(
                type(peak) not in (float, int) or not 0 <= peak <= 1
                for peak in serialized.get("waveform", [])
            ):
                serialized["waveform"] = []
            hit = hits.get(sample_id, _Hit())
            keyword_score = 0.0
            exact = False
            if keyword_applied:
                path = hit.path_text or normalize_search_text(serialized["path"])
                _, exact, _ = self._keyword_bonus(row, query, path)
                keyword_score = keyword_coverage(text, " ".join([
                    row["name"], *serialized["tags"], *serialized["instruments"], *serialized["genres"],
                    path, row["notes"] or "", row["sound_type"] or "", row["musical_key"] or "",
                    str(round(row["bpm"])) if row["bpm"] else "",
                ]))
            bpm_score = bpm_compatibility(target_bpm, row["bpm"])
            key_score = key_compatibility(plan.filters.key, row["musical_key"])
            normalized_match = hit.semantic if plan.mode == "contrastive" else match_score(
                plan, {"vector_rank": hit.vector_rank}, hit.semantic, keyword_score,
                bpm_score, key_score, keyword_applied, target_bpm,
            )
            signals = SearchSignals(
                vector_rank=hit.vector_rank,
                bm25_rank=hit.bm25_rank,
                exact_match=exact,
                semantic_score=round(hit.semantic, 5),
                keyword_score=round(keyword_score, 5),
                bpm_score=round(bpm_score, 5),
                key_score=round(key_score, 5),
                keyword_applied=keyword_applied,
                bpm_applied=target_bpm is not None,
                key_applied=bool(plan.filters.key),
                match_score=round(normalized_match, 5),
                rrf_score=round(hit.rrf, 7),
            )
            results.append(SampleSummary(
                **{key: value for key, value in serialized.items() if key in SampleSummary.model_fields},
                final_score=round(score, 6),
                signals=signals,
                match_regions=hit.regions or [],
            ))
        return results

    def validate_query_audio(self, raw_path: str) -> Path:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists() or not path.is_file():
            raise ValueError("Audio query does not exist")
        roots = [Path(row["path"]).resolve() for row in self.database.fetch_all("SELECT path FROM library_roots")]
        cache_root = (self.database.path.parent / "cache").resolve()
        allowed = [*roots, cache_root]
        if not any(path == root or root in path.parents for root in allowed):
            raise ValueError("Audio queries must be within a registered root or app cache")
        return path

    @staticmethod
    def _target_bpm(plan: SearchPlan) -> float | None:
        if plan.filters.bpm_min and plan.filters.bpm_max:
            return (plan.filters.bpm_min + plan.filters.bpm_max) / 2
        return plan.filters.bpm_min or plan.filters.bpm_max

