from __future__ import annotations

from datetime import datetime
from math import fsum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RootCreate(StrictModel):
    path: str = Field(min_length=1, max_length=4096)


class IngestionSettingsPatch(StrictModel):
    cpu_workers: int | None = Field(default=None, ge=1)
    clap_batch_size: int | None = Field(default=None, ge=1)


class LibraryRoot(BaseModel):
    id: str
    path: str
    name: str
    status: str
    file_count: int = 0
    last_scan_at: datetime | None = None
    created_at: datetime


class Job(BaseModel):
    id: str
    kind: str
    status: str
    progress: float
    message: str
    root_id: str | None = None
    created_at: datetime
    updated_at: datetime


class SearchFilters(StrictModel):
    bpm_min: float | None = Field(default=None, ge=20, le=400)
    bpm_max: float | None = Field(default=None, ge=20, le=400)
    key: str | None = Field(default=None, max_length=8)
    key_mode: Literal["exact", "compatible"] = "compatible"
    sound_types: list[str] = Field(default_factory=list, max_length=25)
    instruments: list[str] = Field(default_factory=list, max_length=50)
    genres: list[str] = Field(default_factory=list, max_length=50)
    tags: list[str] = Field(default_factory=list, max_length=50)
    root_ids: list[str] = Field(default_factory=list, max_length=50)
    duration_min: float | None = Field(default=None, ge=0, le=7200)
    duration_max: float | None = Field(default=None, ge=0, le=7200)
    favorites_only: bool = False

    @field_validator("key")
    @classmethod
    def normalize_key(cls, value: str | None) -> str | None:
        return value.strip() if value else None


class RankingPreferences(StrictModel):
    semantic: float = Field(default=0.60, ge=0, le=1)
    lexical: float = Field(default=0.25, ge=0, le=1)
    bpm: float = Field(default=0.08, ge=0, le=1)
    key: float = Field(default=0.07, ge=0, le=1)

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        total = fsum((self.semantic, self.lexical, self.bpm, self.key))
        if total <= 0 or total > 1.5:
            raise ValueError("ranking weights must total more than 0 and at most 1.5")
        return self


class SearchPlan(StrictModel):
    query_text: str | None = Field(default=None, max_length=500)
    audio_path: str | None = Field(default=None, max_length=4096)
    audio_start_seconds: float = Field(default=0, ge=0, le=7200)
    exclude_sample_id: str | None = Field(default=None, max_length=128)
    mode: Literal["similar", "contrastive"] = "similar"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    ranking: RankingPreferences = Field(default_factory=RankingPreferences)
    sort: Literal["relevance", "newest", "bpm", "key", "duration"] = "relevance"
    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=2_147_483_647)
    result_version: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class SearchRequest(SearchPlan):
    explain: bool = True


class SearchSignals(BaseModel):
    vector_rank: int | None = None
    bm25_rank: int | None = None
    exact_match: bool = False
    semantic_score: float = 0
    keyword_score: float = 0
    bpm_score: float = 0
    key_score: float = 0
    keyword_applied: bool = False
    bpm_applied: bool = False
    key_applied: bool = False
    match_score: float = 0
    rrf_score: float = 0


class SampleSummary(BaseModel):
    id: str
    name: str
    path: str
    all_paths: list[str]
    duration: float | None = None
    bpm: float | None = None
    bpm_confidence: float | None = None
    musical_key: str | None = None
    key_confidence: float | None = None
    sound_type: str | None = None
    instruments: list[str] = Field(default_factory=list)
    genres: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    favorite: bool = False
    notes: str = ""
    analysis_status: str = "pending"
    waveform: list[float] = Field(default_factory=list)
    final_score: float | None = None
    signals: SearchSignals | None = None
    match_regions: list[dict] = Field(default_factory=list)


class SearchResponse(BaseModel):
    plan: SearchPlan
    results: list[SampleSummary]
    total_candidates: int
    elapsed_ms: float
    degraded: list[str] = Field(default_factory=list)


class SamplePatch(StrictModel):
    bpm: float | None = Field(default=None, ge=20, le=400)
    musical_key: str | None = Field(default=None, max_length=8)
    sound_type: str | None = Field(default=None, max_length=80)
    instruments: list[str] | None = Field(default=None, max_length=50)
    genres: list[str] | None = Field(default=None, max_length=50)
    tags: list[str] | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=5000)
    favorite: bool | None = None


class ChatRequest(StrictModel):
    message: str = Field(min_length=1, max_length=2000)
    current_filters: SearchFilters = Field(default_factory=SearchFilters)


class ChatResponse(BaseModel):
    answer: str
    plan: SearchPlan
    results: list[SampleSummary]
    total_candidates: int
    llm_used: bool
    collection_proposal: dict | None = None


class CollectionCreate(StrictModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    sample_ids: list[str] = Field(default_factory=list, max_length=1000)
    confirmed: bool = False


class CollectionFromSearchCreate(StrictModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    plan: SearchPlan
    confirmed: bool = False


class CollectionPatch(StrictModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)


class StemJobCreate(StrictModel):
    path: str = Field(min_length=1, max_length=4096)
    query_text: str | None = Field(default=None, max_length=500)
    mode: Literal["similar", "contrastive"] = "similar"
    start_seconds: float = Field(default=0, ge=0, le=7200)


class ModelInfo(BaseModel):
    id: str
    label: str
    kind: str
    status: str
    installed: bool
    active: bool = False
    size: str | None = None
    license: str | None = None
    revision: str | None = None
