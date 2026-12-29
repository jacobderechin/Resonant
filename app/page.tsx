import { ChangeEvent, FormEvent, memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";

const API = "http://127.0.0.1:8765";
const SEARCH_PAGE_SIZE = 24;
const LIBRARY_PAGE_SIZE = 100;
const LIBRARY_ROW_HEIGHT = 74;
const FAVORITES_COLLECTION_ID = "favorites";
const STEM_WAVEFORM_BARS = 180;
const MAX_WAVEFORM_FILE_BYTES = 128 * 1024 * 1024;

type View = "search" | "library" | "map" | "keys" | "stems" | "collections" | "settings";
type SearchMode = "similar" | "contrastive";

type Sample = {
  id: string;
  name: string;
  path: string;
  all_paths?: string[];
  duration?: number | null;
  bpm?: number | null;
  bpm_confidence?: number | null;
  musical_key?: string | null;
  key_confidence?: number | null;
  sound_type?: string | null;
  instruments?: string[];
  genres?: string[];
  tags?: string[];
  favorite?: boolean;
  notes?: string;
  analysis_status?: string;
  final_score?: number | null;
  waveform?: number[];
  signals?: {
    vector_rank?: number | null;
    exact_match?: boolean;
    semantic_score?: number;
    keyword_score?: number;
    bpm_score?: number;
    key_score?: number;
    keyword_applied?: boolean;
    bpm_applied?: boolean;
    key_applied?: boolean;
    match_score?: number;
  } | null;
};

declare global {
  interface Window {
    resonantDesktop?: {
      startDrag: (sampleId: string) => Promise<boolean>;
    };
  }
}

type LibraryPage = { items: Sample[]; total: number };

type Root = {
  id: string;
  name: string;
  path: string;
  status: string;
  file_count: number;
};

type Job = {
  id: string;
  kind: string;
  root_id?: string | null;
  status: string;
  progress: number;
  message: string;
  payload?: Record<string, unknown>;
};

type Facets = {
  keys: { value: string; count: number }[];
  bpms: { value: number; count: number; match_count?: number }[];
  sound_types: { value: string; count: number }[];
};

type SearchPlan = Record<string, unknown> & {
  query_text?: string | null;
  audio_path?: string | null;
  result_version?: string | null;
  exclude_sample_id?: string | null;
  mode?: SearchMode;
  filters?: {
    key?: string | null;
    sound_types?: string[];
  };
};

type BrowseSelection =
  | { kind: "key"; value: string; seed: number }
  | { kind: "bpm"; value: number; seed: number };

type Collection = {
  id: string;
  name: string;
  description: string;
  sample_ids: string[];
  sample_count: number;
  created_at: string;
  updated_at: string;
};

type CollectionDetail = Collection & { items: Sample[] };

type MapPoint = {
  sample_id: string;
  name: string;
  x: number;
  y: number;
  x_score: number;
  y_score: number;
  sound_type?: string | null;
  musical_key?: string | null;
};

type MapView = "timbre" | "envelope" | "space" | "source" | "role";
type MapAxis = { negative: string; positive: string };
type MapAxes = { x: MapAxis; y: MapAxis };

const mapViewOptions: { id: MapView; label: string }[] = [
  { id: "timbre", label: "Timbre" },
  { id: "envelope", label: "Envelope" },
  { id: "space", label: "Space" },
  { id: "source", label: "Source" },
  { id: "role", label: "Musical role" },
];

const defaultMapAxes: MapAxes = {
  x: { negative: "Dark", positive: "Bright" },
  y: { negative: "Smooth", positive: "Aggressive" },
};

type Health = {
  status: string;
  catalog_revision?: string | null;
  samples: number;
  roots: number;
  components?: {
    ffmpeg?: { available: boolean };
    accelerator?: { available: boolean; backend: "cuda" | "rocm" | "xpu" | "cpu"; device?: string | null; fallback_reason?: string | null };
    ollama?: { available: boolean; models?: string[] };
    lancedb?: { available: boolean; backend: string; recovering?: boolean };
    clap?: { available: boolean; cached: boolean; status?: "loading" | "ready" | "error"; loaded?: boolean; error?: string | null; model?: string; revision?: string; license?: string };
    demucs?: { available: boolean; cached: boolean };
    ingestion?: {
      available: boolean;
      cpu_workers: number;
      max_cpu_workers: number;
      active_workers?: number | null;
      analysis_mode?: "process" | "thread" | null;
      recommended_cpu_workers?: number;
      recommended_clap_batch_size?: number;
      clap_batch_size: number;
      max_clap_batch_size: number;
      effective_batch_size?: number;
      clap_vram_estimated_mib?: number | null;
      vram_total_mib?: number | null;
      clap_benchmark?: "ready" | "pending" | "unavailable";
      pipeline: string;
    };
    models?: {
      id: string;
      label: string;
      status: string;
      installed: boolean;
      active: boolean;
      size?: string;
      license?: string;
    }[];
  };
};

function clapReady(health: Health | null) {
  return health?.status === "ok" && (health.components?.clap?.status ?? "ready") === "ready";
}

function demucsReady(health: Health | null) {
  const model = health?.components?.demucs;
  return model?.available && model.cached;
}

const navItems: { id: View; label: string; glyph: string }[] = [
  { id: "search", label: "Search", glyph: "⌕" },
  { id: "library", label: "Library", glyph: "▤" },
  { id: "map", label: "Semantic map", glyph: "⠿" },
  { id: "keys", label: "Keys & tempo", glyph: "♬" },
  { id: "stems", label: "Stem match", glyph: "≋" },
  { id: "collections", label: "Collections", glyph: "◇" },
  { id: "settings", label: "Settings", glyph: "⚙" },
];

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: {
      ...(init?.body != null && !(init.body instanceof FormData) ? { "Content-Type": "application/json" } : {}),
      ...init?.headers,
    },
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({ detail: response.statusText }));
    const detail = Array.isArray(payload.detail)
      ? payload.detail.map((item: { msg: string }) => item.msg).join(". ")
      : payload.detail;
    throw Object.assign(new Error(detail ?? "Request failed"), { status: response.status });
  }
  if (response.status === 204) return undefined as T;
  return response.json();
}

function formatDuration(value?: number | null) {
  if (value == null) return "—";
  if (value < 60) return `${value.toFixed(value < 10 ? 2 : 1)}s`;
  return `${Math.floor(value / 60)}:${Math.round(value % 60).toString().padStart(2, "0")}`;
}

function formatProgress(value: number) {
  const percent = Math.max(0, Math.min(1, value)) * 100;
  if (percent > 0 && percent < 1) return `${percent.toFixed(2)}%`;
  if (percent < 10) return `${percent.toFixed(1)}%`;
  return `${Math.round(percent)}%`;
}

async function dragSample(event: React.DragEvent<HTMLElement>, sample: Sample) {
  event.preventDefault();
  if (!window.resonantDesktop) {
    window.alert("Open Resonant with start.ps1 to drag samples into a DAW.");
    return;
  }
  let started: boolean;
  try {
    started = await window.resonantDesktop.startDrag(sample.id);
  } catch {
    started = false;
  }
  if (!started) window.alert("Unable to drag this sound. Check the linked folder and rescan it.");
}

function defaultCollectionName(plan: SearchPlan, reference: File | null) {
  const queryText = plan?.query_text?.trim();
  if (queryText) return queryText.slice(0, 120);
  const soundType = plan?.filters?.sound_types?.[0];
  if (soundType) return `${soundType} samples`.slice(0, 120);
  if (plan?.filters?.key) return `${plan.filters.key} samples`;
  if (reference) return "Audio matches";
  return "Search results";
}

const Waveform = memo(function Waveform({ values, active = false }: { values?: number[]; active?: boolean }) {
  if (!values?.length || values.some(peak => !Number.isFinite(peak) || peak < 0 || peak > 1)) {
    return <span className="waveform waveform-unavailable">Waveform unavailable</span>;
  }
  const count = Math.min(44, values.length);
  const bars = Array.from({ length: count }, (_, index) => {
    const start = Math.floor(index * values.length / count);
    const end = Math.floor((index + 1) * values.length / count);
    let peak = 0;
    for (let i = start; i < end; i++) peak = Math.max(peak, values[i]);
    return peak;
  });
  return (
    <span className={`waveform ${active ? "waveform-active" : ""}`} aria-hidden="true">
      {bars.map((value, index) => <i key={index} style={{ height: `${value * 100}%` }} />)}
    </span>
  );
});

function ScoreRing({ value }: { value?: number | null }) {
  if (value == null) {
    return <span className="score-ring unscored"><span>—</span></span>;
  }
  const percent = Math.round(Math.min(1, Math.max(0, value ?? 0)) * 100);
  return (
    <span className="score-ring" title={`Evidence-weighted match: ${percent}%`} aria-label={`Evidence-weighted match: ${percent}%`} style={{ "--score": `${percent * 3.6}deg` } as React.CSSProperties}>
      <span>{percent}</span>
    </span>
  );
}

function SignalDots({ signals }: { signals: NonNullable<Sample["signals"]> }) {
  const musicalApplied = signals.bpm_applied || signals.key_applied;
  if (signals.vector_rank == null && !signals.keyword_score && !musicalApplied) return null;
  return (
    <span className="signal-dots" aria-label="Matching signals">
      {signals.vector_rank != null && <i className="semantic" title="Audio semantics used" />}
      {!!signals.keyword_score && <i className="lexical" title="Keyword match found" />}
      {musicalApplied && <i className="musical" title="Musical criteria used" />}
    </span>
  );
}

export default function Home() {
  const [view, setView] = useState<View>("search");
  const [health, setHealth] = useState<Health | null>(null);
  const [roots, setRoots] = useState<Root[]>([]);
  const [samples, setSamples] = useState<Sample[]>([]);
  const [sampleTotal, setSampleTotal] = useState(0);
  const [librarySnapshot, setLibrarySnapshot] = useState<LibraryPage | null>(null);
  const [libraryLoading, setLibraryLoading] = useState(false);
  const [libraryError, setLibraryError] = useState<string | null>(null);
  const [results, setResults] = useState<Sample[]>([]);
  const [resultTotal, setResultTotal] = useState(0);
  const [resultMode, setResultMode] = useState<SearchMode>("similar");
  const [jobs, setJobs] = useState<Job[]>([]);
  const [facets, setFacets] = useState<Facets>({ keys: [], bpms: [], sound_types: [] });
  const [mapPoints, setMapPoints] = useState<MapPoint[]>([]);
  const [mapView, setMapView] = useState<MapView>("timbre");
  const [mapAxes, setMapAxes] = useState<MapAxes>(defaultMapAxes);
  const [mapLoading, setMapLoading] = useState(false);
  const [mapSampleSet, setMapSampleSet] = useState(0);
  const [collections, setCollections] = useState<Collection[]>([]);
  const [collectionDetail, setCollectionDetail] = useState<CollectionDetail | null>(null);
  const [openCollectionId, setOpenCollectionId] = useState<string | null>(null);
  const [collectionDialogOpen, setCollectionDialogOpen] = useState(false);
  const [collectionSampleIds, setCollectionSampleIds] = useState<string[] | null>(null);
  const [collectionDraft, setCollectionDraft] = useState({ name: "", description: "" });
  const [collectionBusy, setCollectionBusy] = useState(false);
  const [collectionError, setCollectionError] = useState<string | null>(null);
  const [favoriteBusy, setFavoriteBusy] = useState(false);
  const [query, setQuery] = useState("");
  const [searchMode, setSearchMode] = useState<SearchMode>("similar");
  const [searchAudio, setSearchAudio] = useState<File | null>(null);
  const [searchDragActive, setSearchDragActive] = useState(false);
  const [selected, setSelected] = useState<Sample | null>(null);
  const [playing, setPlaying] = useState<string | null>(null);
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [folderDialogOpen, setFolderDialogOpen] = useState(false);
  const [folderPath, setFolderPath] = useState("");
  const [folderError, setFolderError] = useState<string | null>(null);
  const [folderBusy, setFolderBusy] = useState(false);
  const [bpmRange, setBpmRange] = useState<[number, number]>([60, 180]);
  const [keyFilter, setKeyFilter] = useState<string>("");
  const [keyMode, setKeyMode] = useState<"exact" | "compatible">("exact");
  const [typeFilter, setTypeFilter] = useState<string>("");
  const [browseSelection, setBrowseSelection] = useState<BrowseSelection | null>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [hasSearched, setHasSearched] = useState(false);
  const [stemFile, setStemFile] = useState<File | null>(null);
  const [stemAudioUrl, setStemAudioUrl] = useState<string | null>(null);
  const [stemMode, setStemMode] = useState<SearchMode>("similar");
  const [stemJob, setStemJob] = useState<Job | null>(null);
  const [stemStarting, setStemStarting] = useState(false);
  const [stemNotice, setStemNotice] = useState<string | null>(null);
  const [jobActionBusy, setJobActionBusy] = useState<string | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const [refreshing, setRefreshing] = useState(false);
  const [refreshFailed, setRefreshFailed] = useState(false);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const playbackRef = useRef<{ id: string; name: string } | null>(null);
  const stemAudioUrlRef = useRef<string | null>(null);
  const stemRequestVersionRef = useRef(0);
  const stemAbortRef = useRef<AbortController | null>(null);
  const libraryLoadingRef = useRef(false);
  const resultRequestVersionRef = useRef(0);
  const activeViewRef = useRef<View>("search");
  const lastSearchRef = useRef<{ plan: SearchPlan; reference: File | null } | null>(null);
  const searchAbortRef = useRef<AbortController | null>(null);

  const connected = health?.status === "ok";
  const modelReady = clapReady(health);
  const stemSetupRequired = demucsReady(health) === false;
  const selectedMapPoint = mapPoints.find(point => point.sample_id === selected?.id);
  const collectionMatchCount = collectionSampleIds?.length ?? resultTotal;
  const canContrast = Boolean(searchAudio || query.trim());

  function changeView(nextView: View) {
    if (activeViewRef.current !== nextView) {
      resultRequestVersionRef.current += 1;
      if (activeViewRef.current === "search" && (searchAudio || lastSearchRef.current?.reference)) {
        chooseReference(null);
      }
      if (activeViewRef.current === "stems") {
        chooseStemFile(null, true);
      }
      if (activeViewRef.current === "collections") setCollectionDetail(null);
      setBusy(false);
    }
    activeViewRef.current = nextView;
    setView(nextView);
  }

  const loadedRevisionRef = useRef<string | null>(null);
  const refreshVersionRef = useRef(0);
  const refreshPendingRef = useRef(false);
  const refresh = useCallback(async (mode?: "poll") => {
    if (mode === "poll" && refreshPendingRef.current) return;
    const version = ++refreshVersionRef.current;
    refreshPendingRef.current = true;
    let receivedHealth = false;
    try {
      const nextHealth = await api<Health>("/api/health?quick=true");
      if (version !== refreshVersionRef.current) return;
      receivedHealth = true;
      setHealth(nextHealth);
      if (mode === "poll" && nextHealth.catalog_revision && nextHealth.catalog_revision === loadedRevisionRef.current) {
        setRefreshFailed(false);
        return;
      }
      const firstPage = api<LibraryPage>(`/api/samples?limit=${LIBRARY_PAGE_SIZE}`).then(page => {
        if (version !== refreshVersionRef.current) return;
        setSamples(page.items);
        setSampleTotal(page.total);
        setLibrarySnapshot(current => current && page.total < current.total ? null : current);
        if (page.items.length) setSelected(current => current ?? page.items[0]);
      });
      const [nextRoots, nextJobs, nextFacets, nextCollections] = await Promise.all([
        api<Root[]>("/api/roots"),
        api<Job[]>("/api/jobs?limit=25&include_active=true"),
        api<Facets>("/api/facets"),
        api<typeof collections>("/api/collections"),
        firstPage,
      ]);
      if (version !== refreshVersionRef.current) return;
      loadedRevisionRef.current = nextHealth.catalog_revision ?? null;
      setRoots(nextRoots);
      setJobs(nextJobs);
      setFacets(nextFacets);
      setCollections(nextCollections);
      setRefreshFailed(false);
    } catch {
      if (version !== refreshVersionRef.current) return;
      loadedRevisionRef.current = null;
      if (!receivedHealth) setHealth(null);
      setRefreshFailed(true);
    } finally {
      if (version === refreshVersionRef.current) refreshPendingRef.current = false;
    }
  }, []);

  async function loadMoreLibrary() {
    if (libraryLoadingRef.current) return;
    const snapshot = librarySnapshot ?? { items: samples, total: sampleTotal };
    const anchor = snapshot.items.at(-1);
    if (!anchor || snapshot.items.length >= snapshot.total) return;
    libraryLoadingRef.current = true;
    setLibrarySnapshot(snapshot);
    setLibraryLoading(true);
    setLibraryError(null);
    try {
      const nextPage = (total: number) => {
        const offset = snapshot.items.length - 1 + Math.max(0, total - snapshot.total);
        return api<LibraryPage>(`/api/samples?limit=${LIBRARY_PAGE_SIZE + 1}&offset=${offset}`);
      };
      let page = await nextPage(sampleTotal);
      if (page.total > sampleTotal) page = await nextPage(page.total);
      const more = page.items.slice(1);
      const existing = new Set(snapshot.items.map(item => item.id));
      if (page.total < snapshot.total || page.items[0]?.id !== anchor.id || !more.length || more.some(item => existing.has(item.id))) {
        throw new Error("The library changed during paging. Choose Show latest to reload it.");
      }
      setLibrarySnapshot(current => current && { ...current, items: [...current.items, ...more] });
    } catch (error) {
      setLibraryError(error instanceof Error ? error.message : "Could not load more samples");
    } finally {
      libraryLoadingRef.current = false;
      setLibraryLoading(false);
    }
  }

  async function manualRefresh() {
    setRefreshing(true);
    try {
      await refresh();
    } finally {
      setRefreshing(false);
    }
  }

  function showLatestLibrary() {
    setLibrarySnapshot(null);
    setLibraryError(null);
    window.scrollTo(0, 0);
    void manualRefresh();
  }

  useEffect(() => {
    void refresh();
    return () => { refreshVersionRef.current += 1; };
  }, [refresh]);

  const pollMs = health?.components?.clap?.status === "loading" ? 600 : 5000;
  useEffect(() => {
    const timer = window.setInterval(() => void refresh("poll"), pollMs);
    return () => window.clearInterval(timer);
  }, [refresh, pollMs]);

  useEffect(() => () => {
    resultRequestVersionRef.current += 1;
    stemRequestVersionRef.current += 1;
    searchAbortRef.current?.abort();
    stemAbortRef.current?.abort();
    lastSearchRef.current = null;
    playbackRef.current = null;
    if (stemAudioUrlRef.current) URL.revokeObjectURL(stemAudioUrlRef.current);
  }, []);

  useEffect(() => {
    if (view !== "map" || !modelReady) return;
    let active = true;
    setMapLoading(true);
    setMapPoints([]);
    api<{ points: MapPoint[]; axes: MapAxes }>(`/api/map?view=${mapView}&sample_set=${mapSampleSet}`)
      .then(result => {
        if (!active) return;
        setMapPoints(result.points);
        setMapAxes(result.axes);
      })
      .catch(() => { if (active) setMapPoints([]); })
      .finally(() => { if (active) setMapLoading(false); });
    return () => { active = false; };
  }, [view, mapView, mapSampleSet, modelReady]);

  useEffect(() => {
    if (!stemJob || ["completed", "failed", "cancelled"].includes(stemJob.status)) return;
    let active = true;
    const requestVersion = stemRequestVersionRef.current;
    const timer = window.setInterval(async () => {
      try {
        const next = await api<Job>(`/api/jobs/${stemJob.id}`);
        if (active && requestVersion === stemRequestVersionRef.current) setStemJob(next);
      } catch {
        return;
      }
    }, 1800);
    return () => { active = false; window.clearInterval(timer); };
  }, [stemJob]);

  function discardSearchResults() {
    resultRequestVersionRef.current += 1;
    searchAbortRef.current?.abort();
    searchAbortRef.current = null;
    lastSearchRef.current = null;
    setBusy(false);
    setHasSearched(false);
    setResults([]);
    setResultTotal(0);
    setCollectionDialogOpen(false);
  }

  function chooseReference(file: File | null) {
    discardSearchResults();
    setSearchAudio(file);
    setNotice(null);
  }

  function searchBody(payload: object, reference: File | null) {
    const serialized = JSON.stringify(payload);
    if (!reference) return serialized;
    const form = new FormData();
    form.append("file", reference);
    form.append("payload", serialized);
    return form;
  }

  async function runSearch(event?: FormEvent, append = false, audioFile = searchAudio) {
    event?.preventDefault();
    if (!modelReady) return;
    const previous = append ? lastSearchRef.current : null;
    if (append && !previous) return;
    if (!append) {
      discardSearchResults();
      setBrowseSelection(null);
    }
    const reference = previous ? previous.reference : audioFile;
    const requestVersion = ++resultRequestVersionRef.current;
    searchAbortRef.current?.abort();
    const controller = new AbortController();
    searchAbortRef.current = controller;
    setBusy(true);
    setNotice(null);
    try {
      const payload = previous ? { ...previous.plan, offset: results.length } : {
        query_text: query || null,
        audio_path: null,
        exclude_sample_id: null,
        mode: reference || canContrast ? searchMode : "similar",
        filters: {
          bpm_min: bpmRange[0] === 60 ? null : bpmRange[0],
          bpm_max: bpmRange[1] === 180 ? null : bpmRange[1],
          key: keyFilter || null,
          key_mode: keyMode,
          sound_types: typeFilter ? [typeFilter] : [],
          instruments: [],
          genres: [],
          tags: [],
          root_ids: [],
          duration_min: null,
          duration_max: null,
          favorites_only: false,
        },
        ranking: { semantic: .6, lexical: .25, bpm: .08, key: .07 },
        sort: "relevance",
        limit: SEARCH_PAGE_SIZE,
        offset: 0,
      };
      const endpoint = reference ? "/api/search/reference" : "/api/search";
      const response = await api<{ plan: SearchPlan; results: Sample[]; total_candidates: number; degraded: string[]; elapsed_ms: number }>(endpoint, {
        method: "POST",
        body: searchBody(payload, reference),
        signal: controller.signal,
      });
      if (requestVersion !== resultRequestVersionRef.current) return;
      setHasSearched(true);
      setResults(current => append ? [...current, ...response.results] : response.results);
      setResultTotal(response.total_candidates);
      if (!append) {
        lastSearchRef.current = { plan: { ...response.plan, audio_path: null }, reference };
        setResultMode(response.plan.mode ?? "similar");
        setSelected(response.results[0] ?? null);
      }
      setNotice(response.degraded.join(" · ") || `${response.total_candidates} matches in ${response.elapsed_ms} ms`);
    } catch (error) {
      if (requestVersion !== resultRequestVersionRef.current) return;
      if (error instanceof Error && "status" in error && error.status === 409) discardSearchResults();
      setNotice(error instanceof Error ? error.message : "Search failed");
    } finally {
      if (searchAbortRef.current === controller) searchAbortRef.current = null;
      if (requestVersion === resultRequestVersionRef.current) setBusy(false);
    }
  }

  function dropSearchAudio(event: React.DragEvent<HTMLFormElement>) {
    event.preventDefault();
    setSearchDragActive(false);
    const file = event.dataTransfer.files[0];
    if (!file) return;
    setSearchAudio(file);
    void runSearch(undefined, false, file);
  }

  async function browseSamples(selection: BrowseSelection, append = false) {
    const requestVersion = ++resultRequestVersionRef.current;
    const params = new URLSearchParams({
      limit: String(SEARCH_PAGE_SIZE),
      offset: String(append ? results.length : 0),
      seed: String(selection.seed),
    });
    if (selection.kind === "key") {
      params.set("key", selection.value);
    } else {
      params.set("bpm_bin", String(selection.value));
    }
    setBusy(true);
    setNotice(null);
    if (!append) {
      setResults([]);
      setResultTotal(0);
    }
    try {
      const response = await api<{ items: Sample[]; total: number }>(`/api/samples?${params}`);
      if (requestVersion !== resultRequestVersionRef.current) return;
      setHasSearched(false);
      setResults(current => append ? [...current, ...response.items] : response.items);
      setResultTotal(response.total);
      if (!append) setSelected(response.items[0] ?? null);
    } catch (error) {
      if (requestVersion === resultRequestVersionRef.current) setNotice(error instanceof Error ? error.message : "Could not browse samples");
    } finally {
      if (requestVersion === resultRequestVersionRef.current) setBusy(false);
    }
  }

  function browseKey(value: string) {
    const selection: BrowseSelection = { kind: "key", value, seed: Math.floor(Math.random() * 0x80000000) };
    setBrowseSelection(selection);
    void browseSamples(selection);
  }

  function browseBpm(value: number) {
    const selection: BrowseSelection = { kind: "bpm", value, seed: Math.floor(Math.random() * 0x80000000) };
    setBrowseSelection(selection);
    void browseSamples(selection);
  }

  function openCollectionDialog() {
    const search = lastSearchRef.current;
    if (busy || !search || !results.length) return;
    setCollectionSampleIds(null);
    setCollectionDraft({ name: defaultCollectionName(search.plan, search.reference), description: "" });
    setCollectionError(null);
    setCollectionDialogOpen(true);
  }

  function openStemCollectionDialog(sampleIds: string[]) {
    const uniqueIds = [...new Set(sampleIds)];
    if (!uniqueIds.length) return;
    const sourceName = stemFile?.name.replace(/\.[^.]+$/, "") || "Stem";
    setCollectionSampleIds(uniqueIds);
    setCollectionDraft({ name: `${sourceName} stem matches`.slice(0, 120), description: "" });
    setCollectionError(null);
    setCollectionDialogOpen(true);
  }

  async function saveCollection(event: FormEvent) {
    event.preventDefault();
    const name = collectionDraft.name.trim();
    const search = lastSearchRef.current;
    if (!name || collectionBusy || (!collectionSampleIds && (!search || !modelReady))) return;
    setCollectionBusy(true);
    setCollectionError(null);
    try {
      const details = { name, description: collectionDraft.description.trim(), confirmed: true };
      let created: Collection;
      if (collectionSampleIds) {
        created = await api<Collection>("/api/collections", {
          method: "POST",
          body: JSON.stringify({ ...details, sample_ids: collectionSampleIds }),
        });
      } else if (search) {
        const endpoint = search.reference ? "/api/collections/from-reference" : "/api/collections/from-search";
        created = await api<Collection>(endpoint, {
          method: "POST",
          body: searchBody({ ...details, plan: search.plan }, search.reference),
        });
        if (lastSearchRef.current !== search) return;
      } else return;
      setCollections(current => [created, ...current.filter(item => item.id !== created.id)]);
      setCollectionDialogOpen(false);
      setCollectionSampleIds(null);
      setOpenCollectionId(created.id);
      changeView("collections");
      void refresh();
    } catch (error) {
      if (!collectionSampleIds && lastSearchRef.current !== search) return;
      if (!collectionSampleIds && error instanceof Error && "status" in error && error.status === 409) {
        discardSearchResults();
        setNotice(error.message);
        return;
      }
      setCollectionError(error instanceof Error ? error.message : "Could not create the collection");
    } finally {
      setCollectionBusy(false);
    }
  }

  function applySampleUpdate(updated: Sample) {
    const merge = (item: Sample) => item.id === updated.id ? { ...item, ...updated } : item;
    setSelected(current => current && merge(current));
    setSamples(current => current.map(merge));
    setLibrarySnapshot(current => current && { ...current, items: current.items.map(merge) });
    setResults(current => current.map(merge));
    setCollectionDetail(current => current && { ...current, items: current.items.map(merge) });
    setMapPoints(current => current.map(point => point.sample_id === updated.id
      ? { ...point, sound_type: updated.sound_type, musical_key: updated.musical_key }
      : point));
    setStemJob(current => {
      const matches = current?.payload?.results as Record<string, Sample[]> | undefined;
      if (!current || !matches) return current;
      const results = Object.fromEntries(Object.entries(matches).map(([stem, items]) => [stem, items.map(merge)]));
      return { ...current, payload: { ...current.payload, results } };
    });
  }

  async function toggleFavorite(sample: Sample) {
    if (favoriteBusy) return;
    setFavoriteBusy(true);
    setNotice(null);
    try {
      const updated = await api<Sample>(`/api/samples/${sample.id}`, {
        method: "PATCH",
        body: JSON.stringify({ favorite: !sample.favorite }),
      });
      applySampleUpdate(updated);
      setCollections(current => current.map(collection => {
        if (collection.id !== FAVORITES_COLLECTION_ID) return collection;
        const sampleIds = updated.favorite
          ? [...collection.sample_ids.filter(id => id !== updated.id), updated.id]
          : collection.sample_ids.filter(id => id !== updated.id);
        return { ...collection, sample_ids: sampleIds, sample_count: sampleIds.length, updated_at: new Date().toISOString() };
      }));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Could not update Favorites");
    } finally {
      setFavoriteBusy(false);
    }
  }

  function addFolder() {
    if (!modelReady) return;
    setNotice(null);
    setFolderError(null);
    setFolderPath("");
    setFolderDialogOpen(true);
  }

  async function chooseFolder() {
    setFolderError(null);
    try {
      const selection = await api<{ path: string | null }>("/api/dialogs/folder", { method: "POST" });
      if (selection.path) setFolderPath(selection.path);
    } catch (error) {
      setFolderError(error instanceof Error ? error.message : "Could not open Windows File Explorer");
    }
  }

  async function submitFolder(event: FormEvent) {
    event.preventDefault();
    if (!modelReady) return;
    const path = folderPath.trim().replace(/^"(.*)"$/, "$1");
    if (!path) {
      setFolderError("Enter the full path to your sample folder.");
      return;
    }
    setFolderBusy(true);
    setFolderError(null);
    try {
      const root = await api<Root>("/api/roots", { method: "POST", body: JSON.stringify({ path }) });
      await api(`/api/roots/${root.id}/scan`, { method: "POST" });
      setNotice(`Indexing ${root.name} in the background`);
      setFolderDialogOpen(false);
      setFolderPath("");
      await refresh();
    } catch (error) {
      setFolderError(error instanceof Error ? error.message : "Could not add folder");
    } finally {
      setFolderBusy(false);
    }
  }

  function finishPlayback(failed = false) {
    const request = playbackRef.current;
    if (!request) return;
    playbackRef.current = null;
    setPlaying(null);
    if (failed) setPlaybackError(`Could not play “${request.name}”. Check that the file is available and the format is supported.`);
  }

  async function playSample(sample: Sample) {
    const audio = audioRef.current;
    if (!audio) return;
    const stopping = playbackRef.current?.id === sample.id;
    finishPlayback();
    audio.pause();
    setPlaybackError(null);
    if (stopping) return;

    const request = { id: sample.id, name: sample.name };
    playbackRef.current = request;
    try {
      audio.src = `${API}/api/samples/${encodeURIComponent(sample.id)}/audio`;
      await audio.play();
      if (playbackRef.current === request) setPlaying(sample.id);
    } catch {
      if (playbackRef.current === request) finishPlayback(true);
    }
  }

  async function selectMapSample(sampleId: string) {
    try {
      const sample = samples.find(item => item.id === sampleId)
        ?? await api<Sample>(`/api/samples/${sampleId}`);
      setSelected(sample);
      setInspectorOpen(true);
    } catch {
      setNotice("That sample is no longer available.");
    }
  }

  function chooseStemFile(file: File | null, keepJob = false) {
    if (!keepJob || stemAbortRef.current) stemRequestVersionRef.current += 1;
    stemAbortRef.current?.abort();
    stemAbortRef.current = null;
    setStemStarting(false);
    setStemNotice(null);
    if (stemAudioUrlRef.current) URL.revokeObjectURL(stemAudioUrlRef.current);
    const audioUrl = file ? URL.createObjectURL(file) : null;
    stemAudioUrlRef.current = audioUrl;
    setStemAudioUrl(audioUrl);
    if (!keepJob) setStemJob(null);
    setStemFile(file);
  }

  async function startStemMatch(startSeconds: number) {
    if (!modelReady || !stemFile || stemAbortRef.current || stemSetupRequired) return;
    const requestVersion = ++stemRequestVersionRef.current;
    const controller = new AbortController();
    stemAbortRef.current = controller;
    setStemStarting(true);
    setStemNotice(null);
    setStemJob(null);
    try {
      const form = new FormData();
      form.append("file", stemFile);
      form.append("mode", stemMode);
      form.append("start_seconds", String(startSeconds));
      const job = await api<Job>("/api/stems/upload", {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      if (requestVersion === stemRequestVersionRef.current) setStemJob(job);
    } catch (error) {
      if (requestVersion !== stemRequestVersionRef.current) return;
      if (error instanceof Error && "status" in error && error.status === 409) void refresh();
      setStemNotice(error instanceof Error ? error.message : "Stem job failed");
    } finally {
      if (stemAbortRef.current === controller) stemAbortRef.current = null;
      if (requestVersion === stemRequestVersionRef.current) setStemStarting(false);
    }
  }

  async function changeJobState(job: Job, action: "pause" | "resume") {
    if (action === "resume" && !modelReady) return;
    setJobActionBusy(job.id);
    setJobError(null);
    try {
      const updated = await api<Job>(`/api/jobs/${job.id}/${action}`, { method: "POST" });
      setJobs(current => current.map(item => item.id === updated.id ? updated : item));
      await refresh();
    } catch (error) {
      setJobError(error instanceof Error ? error.message : `Could not ${action} ingestion`);
    } finally {
      setJobActionBusy(null);
    }
  }

  const latestActiveJob = ["running", "pausing", "queued", "paused"]
    .map(status => jobs.find(job => job.status === status))
    .find(Boolean);

  return (
    <div className="app-shell">
      <audio ref={audioRef}
        onEnded={event => { if (event.currentTarget.ended) finishPlayback(); }}
        onError={event => { if (event.currentTarget.error) finishPlayback(true); }}
      />
      {(playbackError || jobError) && (
        <div role="alert" className="playback-error">
          <span>{playbackError || jobError}</span>
          <button type="button" aria-label={playbackError ? "Dismiss playback error" : "Dismiss scan error"}
            onClick={() => playbackError ? setPlaybackError(null) : setJobError(null)}>×</button>
        </div>
      )}
      <aside className="sidebar">
        <button className="brand" onClick={() => changeView("search")} aria-label="Resonant home">
          <span className="brand-mark"><i /><i /><i /><i /></span>
          <span><strong>RESONANT</strong><small>sample intelligence</small></span>
        </button>

        <nav aria-label="Primary navigation">
          <p className="nav-label">Workspace</p>
          {navItems.slice(0, 5).map(item => (
            <button key={item.id} className={view === item.id ? "active" : ""} disabled={item.id === "map" && !modelReady} onClick={() => changeView(item.id)}>
              <span>{item.glyph}</span>{item.label}
              {item.id === "library" && <em>{health?.samples ?? "…"}</em>}
            </button>
          ))}
          <p className="nav-label nav-space">Organize</p>
          {navItems.slice(5).map(item => (
            <button key={item.id} className={view === item.id ? "active" : ""} onClick={() => changeView(item.id)}>
              <span>{item.glyph}</span>{item.label}
            </button>
          ))}
        </nav>

      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumbs"><span>Library</span><b>/</b><strong>{navItems.find(item => item.id === view)?.label}</strong></div>
          <div className="top-actions">
            {latestActiveJob && (
              <div className={`job-control ${latestActiveJob.status}`}>
                <button className="job-chip" onClick={() => changeView("settings")}>
                  {["pausing", "paused"].includes(latestActiveJob.status) ? <span className="pause-glyph">Ⅱ</span> : <span className="spinner" />}
                  {formatProgress(latestActiveJob.progress)} · {latestActiveJob.message}
                </button>
                {latestActiveJob.kind === "scan" && (
                  <button
                    className="job-action"
                    disabled={jobActionBusy !== null || latestActiveJob.status === "pausing" || (latestActiveJob.status === "paused" && !modelReady)}
                    onClick={() => void changeJobState(latestActiveJob, latestActiveJob.status === "paused" ? "resume" : "pause")}
                    aria-label={latestActiveJob.status === "paused" ? "Resume ingestion" : "Pause ingestion"}
                  >
                    {latestActiveJob.status === "paused" ? "Resume" : latestActiveJob.status === "pausing" ? "Pausing…" : "Pause"}
                  </button>
                )}
              </div>
            )}
            <button
              className={`icon-button ${refreshing ? "refreshing" : ""} ${refreshFailed ? "failed" : ""}`}
              title={refreshing ? "Refreshing library data" : refreshFailed ? "Refresh failed — try again" : "Refresh library data"}
              aria-label={refreshing ? "Refreshing library data" : refreshFailed ? "Refresh failed — try again" : "Refresh library data"}
              aria-busy={refreshing}
              disabled={refreshing}
              onClick={() => void manualRefresh()}
            ><span>{refreshFailed && !refreshing ? "!" : "↻"}</span></button>
            <button className="add-button" disabled={!modelReady} onClick={addFolder}>＋ Add folder</button>
          </div>
        </header>

        {!connected && refreshFailed && (
          <div className="model-notice" role="alert">Local engine unavailable. Retrying automatically…</div>
        )}
        {!modelReady && health && (
          <ModelNotice health={health} onBrowse={view === "search" && health.samples ? () => changeView("library") : undefined} />
        )}

        {view === "search" && (
          <div className="content search-view">
            <section className="hero">
              <div className="hero-copy">
                <div className="hero-kicker"><span /> Local-first sample intelligence</div>
                <h1>Search less.<br /><em>Hear more.</em></h1>
                <p>Describe a sound, drop a reference, or search by musical context. Resonant finds the right sample without moving a single file.</p>
              </div>
              <form
                className={`search-box ${searchDragActive ? "dragging" : ""}`}
                onSubmit={runSearch}
                onDragEnter={event => { if (event.dataTransfer.types.includes("Files")) setSearchDragActive(true); }}
                onDragOver={event => event.preventDefault()}
                onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setSearchDragActive(false); }}
                onDrop={dropSearchAudio}
              >
                <span className="search-glyph">⌕</span>
                <input value={query} onChange={event => setQuery(event.target.value)} placeholder="Dusty kick around 90 BPM…" aria-label="Search samples" />
                <label className={searchAudio ? "audio-query active" : "audio-query"} title="Add a reference sound">
                  <input type="file" accept="audio/*,.aif,.aiff" aria-label="Choose reference audio" aria-describedby="reference-privacy" onChange={event => {
                    const file = event.currentTarget.files?.[0];
                    event.currentTarget.value = "";
                    if (file) chooseReference(file);
                  }} />
                  <span aria-hidden="true">{searchAudio ? "●" : "↥"}</span>
                </label>
                <button disabled={busy || !modelReady}>{busy ? "Searching…" : "Search library"}</button>
              </form>
              <small className="reference-privacy" id="reference-privacy">
                Reference audio stays on this computer. Each search, page or save uses a temporary copy. The file stays out of your library.
              </small>
              {searchAudio && (
                <div className="active-search-filters">
                  <button type="button" className="filter-chip audio-file-chip" onClick={() => chooseReference(null)} aria-label={`Remove ${searchAudio.name} from search`}>
                    Reference: {searchAudio.name} ×
                  </button>
                </div>
              )}
              <div className="prompt-row" aria-label="Example searches">
                <span>Try</span>
                {["warm analog bass", "tight acoustic snare", "dreamy piano in Am"].map(prompt => (
                  <button type="button" key={prompt} onClick={() => setQuery(prompt)}>{prompt}</button>
                ))}
              </div>
              <details className="advanced-options">
                <summary>Advanced options</summary>
                <div className="filter-row">
                  <select value={typeFilter} onChange={event => setTypeFilter(event.target.value)} aria-label="Sound type">
                    <option value="">All sound types</option>
                    {(facets.sound_types.length ? facets.sound_types.map(item => item.value) : ["kick", "snare", "hat", "bass", "piano", "synth", "vocal"]).map(value => <option key={value}>{value}</option>)}
                  </select>
                  <select value={keyFilter} onChange={event => setKeyFilter(event.target.value)} aria-label="Musical key">
                    <option value="">Any key</option>
                    {["C", "Cm", "C#", "C#m", "D", "Dm", "D#", "D#m", "E", "Em", "F", "Fm", "F#", "F#m", "G", "Gm", "G#", "G#m", "A", "Am", "A#", "A#m", "B", "Bm"].map(value => <option key={value}>{value}</option>)}
                  </select>
                  <select value={keyMode} onChange={event => setKeyMode(event.target.value as "exact" | "compatible")} aria-label="Key matching" disabled={!keyFilter}>
                    <option value="exact">Exact key</option>
                    <option value="compatible">Compatible keys</option>
                  </select>
                  <select value={canContrast ? searchMode : "similar"} onChange={event => setSearchMode(event.target.value as SearchMode)} aria-label="Search mode">
                    <option value="similar">Closest matches</option>
                    <option value="contrastive" disabled={!canContrast}>Contrastive · least similar</option>
                  </select>
                  <button type="button" className="filter-chip" onClick={() => setBpmRange(bpmRange[0] === 60 ? [118, 128] : [60, 180])}>
                    ♩ {bpmRange[0] === 60 ? "Any tempo" : `${bpmRange[0]}–${bpmRange[1]} BPM`}
                  </button>
                  <button type="button" className="filter-chip" onClick={() => { setTypeFilter(""); setKeyFilter(""); setKeyMode("exact"); setSearchMode("similar"); setBpmRange([60, 180]); }}>Reset</button>
                </div>
                {!canContrast && <small className="reference-privacy">Contrastive search needs a reference sound or a text query.</small>}
              </details>
              {notice && <p className="notice" role="status">{notice}</p>}
              <div className="hero-stats">
                <span><strong>{health?.samples.toLocaleString() ?? "…"}</strong> indexed sounds</span>
                <span><strong>{health?.roots ?? "…"}</strong> linked {health?.roots === 1 ? "location" : "locations"}</span>
                <span><i className={connected ? "ready" : ""} /> {connected ? "Private and running locally" : refreshFailed ? "Local engine unavailable" : "Connecting to local engine…"}</span>
              </div>
            </section>

            {hasSearched && (
              <section className="results-section">
                <div className="results-header">
                  <div><p className="eyebrow">{resultMode === "contrastive" ? "CONTRASTIVE RESULTS" : "SEARCH RESULTS"}</p><h2>{results.length}{results.length < resultTotal ? ` of ${resultTotal}` : ""} {resultTotal === 1 ? "match" : "matches"}</h2></div>
                  <div className="results-actions">
                    <div className="ranking-key"><span><i className="semantic" /> {resultMode === "contrastive" ? "contrast" : "semantic"}</span>{resultMode !== "contrastive" && <span><i className="lexical" /> BM25</span>}<span><i className="musical" /> musical</span></div>
                    {results.length > 0 && <button className="make-collection" onClick={openCollectionDialog} disabled={busy || !modelReady}>＋ Make collection</button>}
                  </div>
                </div>
                {results.length ? (
                  <>
                    <p className="drag-hint">↗ Drag any result into your DAW</p>
                    <SampleList samples={results} selected={selected} playing={playing} onSelect={setSelected} onPlay={playSample} onFavorite={toggleFavorite} favoriteBusy={favoriteBusy} dragEnabled />
                    {results.length < resultTotal && <button className="load-more" onClick={() => void runSearch(undefined, true)} disabled={busy || !modelReady}>{busy ? "Loading…" : `Load more results · ${resultTotal - results.length} remaining`}</button>}
                  </>
                ) : (
                  <SearchEmptyState
                    catalogEmpty={!samples.length}
                    query={query}
                    onAdd={modelReady ? addFolder : undefined}
                    onReset={() => { chooseReference(null); setQuery(""); }}
                  />
                )}
              </section>
            )}
          </div>
        )}

        {view === "library" && (!samples.length && health?.samples !== 0 ? (
          <div className="content" role="status">{refreshFailed ? "Could not load the library. Try refreshing." : "Loading library…"}</div>
        ) : (
          <LibraryView samples={librarySnapshot?.items ?? samples} total={sampleTotal} snapshotTotal={librarySnapshot?.total} onShowLatest={showLatestLibrary} tempoTotal={facets.bpms.reduce((sum, item) => sum + item.count, 0)} keyTotal={facets.keys.reduce((sum, item) => sum + item.count, 0)} roots={roots} onAdd={modelReady ? addFolder : undefined} selected={selected} playing={playing} onSelect={setSelected} onPlay={playSample} loading={libraryLoading} error={libraryError} onLoadMore={loadMoreLibrary} />
        ))}

        {view === "map" && modelReady && (
          <SoundMap points={mapPoints} mapView={mapView} axes={mapAxes} loading={mapLoading} selectedId={selected?.id} onViewChange={setMapView} onRefresh={() => setMapSampleSet(current => current + 1)} onSelect={selectMapSample} />
        )}

        {view === "keys" && (
          <KeysTempoView
            facets={facets}
            selection={browseSelection}
            results={results}
            total={resultTotal}
            busy={busy}
            notice={notice}
            selected={selected}
            playing={playing}
            onKey={browseKey}
            onBpm={browseBpm}
            onSelect={setSelected}
            onPlay={playSample}
            onFavorite={toggleFavorite}
            favoriteBusy={favoriteBusy}
            onLoadMore={() => browseSelection && void browseSamples(browseSelection, true)}
          />
        )}

        {view === "stems" && (
          <StemView key={stemAudioUrl ?? "empty"} file={stemFile} audioUrl={stemAudioUrl} job={stemJob} mode={stemMode} busy={stemStarting} setupRequired={stemSetupRequired} modelReady={modelReady} notice={stemNotice} playing={playing} onFile={chooseStemFile} onMode={setStemMode} onStart={startStemMatch} onPlay={playSample} onSave={openStemCollectionDialog} />
        )}

        {view === "collections" && (
          <CollectionsView
            collections={collections}
            detail={collectionDetail}
            setDetail={setCollectionDetail}
            activeId={openCollectionId}
            selected={selected}
            playing={playing}
            onOpen={setOpenCollectionId}
            onSearch={() => { setOpenCollectionId(null); changeView("search"); }}
            onSelect={setSelected}
            onPlay={playSample}
            onChanged={collection => setCollections(current => current.map(item => item.id === collection.id ? collection : item))}
            onDeleted={collectionId => {
              setCollections(current => current.filter(item => item.id !== collectionId));
              setOpenCollectionId(null);
            }}
          />
        )}

        {view === "settings" && (
          <SettingsView health={health} refreshFailed={refreshFailed} roots={roots} jobs={jobs} onAdd={addFolder} onRefresh={refresh}
            onJobAction={changeJobState} jobBusy={jobActionBusy} />
        )}
      </main>

      <aside className={`inspector ${inspectorOpen ? "open" : "closed"}`}>
        <button className="inspector-toggle" onClick={() => setInspectorOpen(value => !value)}>{inspectorOpen ? "›" : "‹"}</button>
        {inspectorOpen && (
          selected ? (
              <section className="sample-detail">
                <div className="detail-cover">
                  <Waveform values={selected.waveform} active={playing === selected.id} />
                  <button className="large-play" aria-label={`${playing === selected.id ? "Pause" : "Play"} ${selected.name}`} onClick={() => void playSample(selected)}>{playing === selected.id ? "Ⅱ" : "▶"}</button>
                </div>
                <div className="detail-title"><div><p className="eyebrow">SELECTED SAMPLE</p><h3>{selected.name}</h3></div><button className={selected.favorite ? "favorite active" : "favorite"} aria-label={selected.favorite ? `Remove ${selected.name} from Favorites` : `Add ${selected.name} to Favorites`} aria-pressed={!!selected.favorite} disabled={favoriteBusy} onClick={() => void toggleFavorite(selected)}>{selected.favorite ? "♥" : "♡"}</button></div>
                <p className="detail-path" title={selected.path}>{selected.path}</p>
                <div className="fact-grid">
                  <div><small>BPM</small><strong>{selected.bpm ? Math.round(selected.bpm) : "—"}</strong></div>
                  <div><small>KEY</small><strong>{selected.musical_key ?? "—"}</strong></div>
                  <div><small>LENGTH</small><strong>{formatDuration(selected.duration)}</strong></div>
                  <div><small>TYPE</small><strong>{selected.sound_type ?? "—"}</strong></div>
                </div>
                {view === "map" && selectedMapPoint && (
                  <div className="axis-scores">
                    <p className="eyebrow">SEMANTIC POSITION</p>
                    <div><span>{mapAxes.x.negative} ↔ {mapAxes.x.positive}</span><b>{describeAxis(selectedMapPoint.x_score, mapAxes.x)}</b></div>
                    <div><span>{mapAxes.y.negative} ↔ {mapAxes.y.positive}</span><b>{describeAxis(selectedMapPoint.y_score, mapAxes.y)}</b></div>
                  </div>
                )}
                <MetadataEditor key={selected.id} sample={selected} onSaved={applySampleUpdate} />
                <div className="tag-cloud">{[...(selected.instruments ?? []), ...(selected.tags ?? [])].slice(0, 8).map(tag => <span key={tag}>{tag}</span>)}</div>
                {selected.signals && (
                  <div className="why-match">
                    <p className="eyebrow">WHY IT MATCHED</p>
                    <div><span>Overall match</span><b>{formatProgress(selected.signals.match_score ?? 0)}</b></div>
                    <div><span>Audio semantics</span>{selected.signals.vector_rank != null ? <span className="signal-value"><meter min="0" max="1" value={selected.signals.semantic_score ?? 0} /><b>{formatProgress(selected.signals.semantic_score ?? 0)}</b></span> : <b>Not used</b>}</div>
                    <div><span>Keyword match</span>{selected.signals.keyword_applied ? selected.signals.keyword_score ? <span className="signal-value"><meter min="0" max="1" value={selected.signals.keyword_score} /><b>{formatProgress(selected.signals.keyword_score)}</b></span> : <b>No keyword match</b> : <b>Not requested</b>}</div>
                  </div>
                )}
                <div className="detail-actions">
                  <button onClick={() => api(`/api/samples/${selected.id}/reveal`, { method: "POST" })}>Reveal</button>
                  <button onClick={() => api(`/api/samples/${selected.id}/copy`, { method: "POST" })}>Copy file</button>
                </div>
              </section>
          ) : <div className="empty-detail">Choose a sample to inspect its musical fingerprint.</div>
        )}
      </aside>

      {folderDialogOpen && (
        <div className="folder-modal-backdrop" role="presentation" onMouseDown={() => !folderBusy && setFolderDialogOpen(false)}>
          <section
            className="folder-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="folder-modal-title"
            onMouseDown={event => event.stopPropagation()}
          >
            <div className="folder-modal-heading">
              <span className="folder-modal-icon">＋</span>
              <div>
                <p className="eyebrow">LINK A LIBRARY</p>
                <h2 id="folder-modal-title">Add a sample folder</h2>
              </div>
              <button type="button" className="folder-modal-close" aria-label="Close" onClick={() => setFolderDialogOpen(false)} disabled={folderBusy}>×</button>
            </div>
            <form onSubmit={submitFolder}>
              <label htmlFor="folder-path">Full Windows folder path</label>
              <input
                id="folder-path"
                autoFocus
                value={folderPath}
                onChange={event => setFolderPath(event.target.value)}
                onClick={() => void chooseFolder()}
                placeholder="D:\Samples"
                title="Choose a folder in Windows File Explorer"
                spellCheck={false}
                autoComplete="off"
              />
              <p className="folder-modal-help">Click the path box to open Windows File Explorer, or paste a full path. Every subfolder will be scanned automatically.</p>
              {folderError && <p className="folder-modal-error" role="alert">{folderError}</p>}
              <div className="folder-modal-actions">
                <button type="button" onClick={() => setFolderDialogOpen(false)} disabled={folderBusy}>Cancel</button>
                <button type="submit" disabled={!modelReady || folderBusy || !folderPath.trim()}>{folderBusy ? "Linking…" : "Link folder"}</button>
              </div>
            </form>
          </section>
        </div>
      )}

      {collectionDialogOpen && (
        <div className="folder-modal-backdrop" role="presentation" onMouseDown={() => !collectionBusy && setCollectionDialogOpen(false)}>
          <section
            className="folder-modal collection-modal"
            role="dialog"
            aria-modal="true"
            aria-labelledby="collection-modal-title"
            onMouseDown={event => event.stopPropagation()}
          >
            <div className="folder-modal-heading">
              <span className="folder-modal-icon">◇</span>
              <div>
                <p className="eyebrow">{collectionSampleIds ? "SAVE STEM MATCHES" : "SAVE THIS SEARCH"}</p>
                <h2 id="collection-modal-title">Make collection</h2>
              </div>
              <button type="button" className="folder-modal-close" aria-label="Close" onClick={() => setCollectionDialogOpen(false)} disabled={collectionBusy}>×</button>
            </div>
            <form onSubmit={saveCollection}>
              <label htmlFor="collection-name">Collection name</label>
              <input
                id="collection-name"
                autoFocus
                value={collectionDraft.name}
                maxLength={120}
                onChange={event => setCollectionDraft(current => ({ ...current, name: event.target.value }))}
              />
              <label htmlFor="collection-description">Description <span>optional</span></label>
              <textarea
                id="collection-description"
                value={collectionDraft.description}
                maxLength={1000}
                onChange={event => setCollectionDraft(current => ({ ...current, description: event.target.value }))}
                placeholder="What makes this group useful?"
              />
              <p className="folder-modal-help">
                {collectionSampleIds
                  ? `This will save all ${collectionMatchCount.toLocaleString()} unique stem matches.`
                  : resultTotal > 1000
                  ? `This will save the first 1,000 of ${resultTotal.toLocaleString()} ranked matches.`
                  : `This will save all ${resultTotal.toLocaleString()} ranked ${resultTotal === 1 ? "match" : "matches"}.`}
              </p>
              {collectionError && <p className="folder-modal-error" role="alert">{collectionError}</p>}
              <div className="folder-modal-actions">
                <button type="button" onClick={() => setCollectionDialogOpen(false)} disabled={collectionBusy}>Cancel</button>
                <button type="submit" disabled={collectionBusy || !collectionDraft.name.trim() || (!collectionSampleIds && !modelReady)}>{collectionBusy ? "Saving…" : "Save collection"}</button>
              </div>
            </form>
          </section>
        </div>
      )}
    </div>
  );
}

function ModelNotice({ health, onBrowse }: { health: Health; onBrowse?: () => void }) {
  const clap = health.components?.clap;
  const failed = clap?.status === "error";
  return (
    <div className="model-notice" role={failed ? "alert" : "status"}>
      {failed ? (
        <span><b>CLAP failed to load.</b> {clap.error || "Run setup-desktop.ps1 and restart Resonant."}</span>
      ) : (
        <span><i className="spinner" /> <b>Loading CLAP…</b> Search, imports and stem matching will be ready shortly.</span>
      )}
      {onBrowse && <button type="button" onClick={onBrowse}>Browse library</button>}
    </div>
  );
}

function SearchEmptyState({ catalogEmpty, query, onAdd, onReset }: {
  catalogEmpty: boolean;
  query: string;
  onAdd?: () => void;
  onReset: () => void;
}) {
  if (!catalogEmpty) {
    return (
      <div className="no-results">
        <span className="empty-search-icon">⌕</span>
        <div>
          <h3>No close matches{query ? ` for “${query}”` : ""}</h3>
          <p>Try fewer descriptive words, broaden the BPM or key filters, or attach a reference sound.</p>
        </div>
        <button onClick={onReset}>Clear search</button>
      </div>
    );
  }
  return (
    <div className="catalog-onboarding">
      <div className="onboarding-intro">
        <span className="onboarding-mark"><i /><i /><i /><i /><i /></span>
        <div>
          <p className="eyebrow">BUILD YOUR INDEX</p>
          <h3>Your sounds, finally searchable.</h3>
          <p>Link any sample folder. Resonant scans every subfolder in place, analyzes the audio, and keeps your originals untouched.</p>
        </div>
        <button disabled={!onAdd} onClick={onAdd}>＋ Link your first folder</button>
      </div>
      <ol>
        <li><span>01</span><div><b>Choose folders</b><small>Link as many locations or drives as you need.</small></div></li>
        <li><span>02</span><div><b>Index in the background</b><small>Extract tempo, key, tags, features, and embeddings.</small></div></li>
        <li><span>03</span><div><b>Search everything</b><small>Use words, audio references, filters, or full songs.</small></div></li>
      </ol>
    </div>
  );
}

function libraryWindow(count: number, first: number, last: number, focused: number | null) {
  const rows = new Set([0, count - 1]);
  for (let i = Math.max(0, first - 8); i < Math.min(count, last + 8); i++) rows.add(i);
  if (focused !== null) {
    rows.add(focused - 1);
    rows.add(focused);
    rows.add(focused + 1);
  }
  return [...rows].filter(i => i >= 0 && i < count).sort((a, b) => a - b);
}

function LibraryRows({ samples, renderRow }: { samples: Sample[]; renderRow: (sample: Sample) => React.ReactNode }) {
  const body = useRef<HTMLDivElement>(null);
  const [range, setRange] = useState({ first: 0, last: 16 });
  const [focused, setFocused] = useState<number | null>(null);
  useLayoutEffect(() => {
    const element = body.current;
    if (!element) return;
    const measure = () => {
      const top = element.getBoundingClientRect().top;
      const first = Math.floor(-top / LIBRARY_ROW_HEIGHT);
      const last = Math.ceil((window.innerHeight - top) / LIBRARY_ROW_HEIGHT);
      setRange(old => old.first === first && old.last === last ? old : { first, last });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(document.body);
    window.addEventListener("scroll", measure, { passive: true });
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", measure);
      window.removeEventListener("resize", measure);
    };
  }, []);

  return (
    <div className="library-window" role="list" aria-label="Loaded samples" ref={body}>
      <span key={samples.length} aria-hidden="true" style={{ display: "block", height: samples.length * LIBRARY_ROW_HEIGHT }} />
      {libraryWindow(samples.length, range.first, range.last, focused).map(index => (
        <div
          key={samples[index].id}
          role="listitem"
          aria-posinset={index + 1}
          aria-setsize={samples.length}
          style={{ position: "absolute", top: index * LIBRARY_ROW_HEIGHT, width: "100%", height: LIBRARY_ROW_HEIGHT }}
          onFocus={() => setFocused(index)}
          onBlur={() => setFocused(null)}
        >
          {renderRow(samples[index])}
        </div>
      ))}
    </div>
  );
}

function SampleList({ samples, selected, playing, onSelect, onPlay, onFavorite, favoriteBusy = false, showMatch = true, dragEnabled = false, windowed = false }: {
  samples: Sample[];
  selected: Sample | null;
  playing: string | null;
  onSelect: (sample: Sample) => void;
  onPlay: (sample: Sample) => void;
  onFavorite?: (sample: Sample) => void;
  favoriteBusy?: boolean;
  showMatch?: boolean;
  dragEnabled?: boolean;
  windowed?: boolean;
}) {
  const renderRow = (sample: Sample) => (
    <div
      key={sample.id}
      className={`sample-row ${selected?.id === sample.id ? "selected" : ""} ${dragEnabled ? "draggable" : ""}`}
      draggable={dragEnabled}
      onDragStart={dragEnabled ? event => dragSample(event, sample) : undefined}
      onClick={() => onSelect(sample)}
      onKeyDown={event => {
        if (event.target === event.currentTarget && (event.key === "Enter" || event.key === " ")) {
          event.preventDefault();
          onSelect(sample);
        }
      }}
      role="button"
      tabIndex={0}
    >
      <span className="sample-identity">
        <button className="play" onClick={event => { event.stopPropagation(); onPlay(sample); }} aria-label={`${playing === sample.id ? "Pause" : "Play"} ${sample.name}`}>{playing === sample.id ? "Ⅱ" : "▶"}</button>
        <span><b>{sample.name}</b><small>{sample.sound_type ?? sample.instruments?.[0] ?? "analyzing"} · {formatDuration(sample.duration)}</small></span>
      </span>
      <Waveform values={sample.waveform} active={playing === sample.id} />
      <strong>{sample.bpm ? Math.round(sample.bpm) : "—"}</strong>
      <strong className="key-badge">{sample.musical_key ?? "—"}</strong>
      {onFavorite && <button className={sample.favorite ? "row-favorite active" : "row-favorite"} aria-label={sample.favorite ? `Remove ${sample.name} from Favorites` : `Add ${sample.name} to Favorites`} aria-pressed={!!sample.favorite} disabled={favoriteBusy} onKeyDown={event => event.stopPropagation()} onClick={event => { event.stopPropagation(); onFavorite(sample); }}>{sample.favorite ? "♥" : "♡"}</button>}
      {showMatch && <span className="match-cell"><ScoreRing value={sample.signals?.match_score} />{sample.signals && <SignalDots signals={sample.signals} />}</span>}
    </div>
  );
  return (
    <div className={`sample-list ${showMatch ? "" : "no-match"} ${onFavorite ? "with-favorite" : ""}`}>
      <div className="sample-list-head"><span>Sample</span><span>Waveform</span><span>BPM</span><span>Key</span>{onFavorite && <span>Favorite</span>}{showMatch && <span>Match</span>}</div>
      {windowed ? <LibraryRows samples={samples} renderRow={renderRow} /> : samples.map(renderRow)}
    </div>
  );
}

function LibraryView({ samples, total, snapshotTotal, onShowLatest, tempoTotal, keyTotal, roots, onAdd, selected, playing, onSelect, onPlay, loading, error, onLoadMore }: {
  samples: Sample[]; total: number; tempoTotal: number; keyTotal: number; roots: Root[]; onAdd?: () => void; selected: Sample | null; playing: string | null; onSelect: (sample: Sample) => void; onPlay: (sample: Sample) => void;
  loading: boolean; error: string | null; onLoadMore: () => void;
  snapshotTotal?: number; onShowLatest: () => void;
}) {
  const remaining = (snapshotTotal ?? total) - samples.length;
  return (
    <div className="content page-view">
      <div className="page-title"><div><p className="eyebrow">YOUR SOURCE OF TRUTH</p><h1>Sample library</h1><p>{total.toLocaleString()} unique sounds across {roots.length} linked {roots.length === 1 ? "location" : "locations"}.</p></div></div>
      <div className="summary-cards">
        <article><small>CATALOGED</small><strong>{total.toLocaleString()}</strong><span>unique sounds</span></article>
        <article><small>WITH TEMPO</small><strong>{tempoTotal.toLocaleString()}</strong><span>ready to beat-match</span></article>
        <article><small>WITH KEY</small><strong>{keyTotal.toLocaleString()}</strong><span>harmonically mapped</span></article>
      </div>
      {samples.length ? (
        <>
          {snapshotTotal !== undefined && (
            <div className="library-snapshot">
              <span>{total > snapshotTotal ? `${(total - snapshotTotal).toLocaleString()} newly indexed` : "Keeping your place while you browse"}</span>
              <button className="secondary-button" onClick={onShowLatest} disabled={loading}>Show latest</button>
            </div>
          )}
          <SampleList windowed samples={samples} selected={selected} playing={playing} onSelect={onSelect} onPlay={onPlay} />
          {error && snapshotTotal !== undefined && <p className="notice" role="alert">{error}</p>}
          {remaining > 0 && <button className="load-more" onClick={onLoadMore} disabled={loading}>{loading ? "Loading…" : `Load more samples · ${remaining} remaining`}</button>}
        </>
      ) : (
        <SearchEmptyState catalogEmpty query="" onAdd={onAdd} onReset={() => undefined} />
      )}
    </div>
  );
}

function describeAxis(score: number, axis: MapAxis) {
  if (Math.abs(score) < .05) return "Centered";
  return `${Math.round(Math.abs(score) * 100)}% toward ${score < 0 ? axis.negative : axis.positive}`;
}

function SoundMap({ points, mapView, axes, loading, selectedId, onViewChange, onRefresh, onSelect }: {
  points: MapPoint[];
  mapView: MapView;
  axes: MapAxes;
  loading: boolean;
  selectedId?: string;
  onViewChange: (view: MapView) => void;
  onRefresh: () => void;
  onSelect: (sampleId: string) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const context = canvas.getContext("2d");
    if (!context) return;
    const draw = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const width = canvas.clientWidth;
      const height = canvas.clientHeight;
      canvas.width = Math.max(1, Math.floor(width * ratio));
      canvas.height = Math.max(1, Math.floor(height * ratio));
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      context.clearRect(0, 0, width, height);
      context.globalAlpha = .92;
      for (const point of points) {
        const type = point.sound_type ?? "";
        const isDrum = /kick|snare|hat|clap|drum|percussion|cymbal/i.test(type);
        const isMelodic = /bass|piano|guitar|strings|brass|woodwind|synth|vocal/i.test(type);
        const isTexture = /fx|ambience/i.test(type);
        context.fillStyle = isDrum ? "#ff7a61" : isMelodic ? "#c2e84d" : isTexture ? "#aaa3ff" : "#788f8a";
        context.beginPath();
        context.arc(point.x * width, point.y * height, 3.5, 0, Math.PI * 2);
        context.fill();
      }
      context.globalAlpha = 1;
    };
    draw();
    window.addEventListener("resize", draw);
    return () => window.removeEventListener("resize", draw);
  }, [points]);

  function selectNearest(event: React.MouseEvent<HTMLCanvasElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    const nearest = points.reduce<{ point: MapPoint; distance: number } | null>((best, point) => {
      const distance = Math.hypot(point.x - x, point.y - y);
      return !best || distance < best.distance ? { point, distance } : best;
    }, null);
    if (!nearest || nearest.distance > .035) return;
    onSelect(nearest.point.sample_id);
  }

  const selectedPoint = points.find(point => point.sample_id === selectedId);

  return (
    <div className="content page-view">
      <div className="page-title">
        <div><p className="eyebrow">CLAP SEMANTIC PROJECTION</p><h1>Semantic map</h1><p>Choose a view to arrange samples between meaningful audio qualities. Select a point to inspect its scores.</p></div>
        <div className="map-controls">
          <div className="map-control-row">
            <label>VIEW<select value={mapView} onChange={event => onViewChange(event.target.value as MapView)}>{mapViewOptions.map(option => <option key={option.id} value={option.id}>{option.label}</option>)}</select></label>
            <button className="secondary-button" disabled={loading} onClick={onRefresh}>{loading ? "Refreshing…" : "Refresh samples"}</button>
          </div>
          <div className="map-legend"><span>● drums</span><span>● melodic</span><span>● texture</span><span>● unclassified</span></div>
        </div>
      </div>
      <div className="sound-map">
        <div className="axis-label axis-x-negative">{axes.x.negative}</div>
        <div className="axis-label axis-x-positive">{axes.x.positive}</div>
        <div className="axis-label axis-y-negative">{axes.y.negative}</div>
        <div className="axis-label axis-y-positive">{axes.y.positive}</div>
        <canvas ref={canvasRef} onClick={selectNearest} aria-label={`Interactive ${mapView} projection of ${points.length} samples`} />
        {selectedPoint && <span className="map-selection" style={{ left: `${selectedPoint.x * 100}%`, top: `${selectedPoint.y * 100}%` }} />}
        {loading && <div className="map-empty"><span className="spinner" /><b>Projecting your sounds</b><small>Comparing CLAP embeddings with the selected axes.</small></div>}
        {!loading && !points.length && <div className="map-empty"><span>⠿</span><b>No labeled embeddings yet</b><small>Samples appear after analysis assigns a sound type.</small></div>}
      </div>
    </div>
  );
}

function KeysTempoView({ facets, selection, results, total, busy, notice, selected, playing, onKey, onBpm, onSelect, onPlay, onFavorite, favoriteBusy, onLoadMore }: {
  facets: Facets;
  selection: BrowseSelection | null;
  results: Sample[];
  total: number;
  busy: boolean;
  notice: string | null;
  selected: Sample | null;
  playing: string | null;
  onKey: (key: string) => void;
  onBpm: (bpm: number) => void;
  onSelect: (sample: Sample) => void;
  onPlay: (sample: Sample) => void;
  onFavorite: (sample: Sample) => void;
  favoriteBusy: boolean;
  onLoadMore: () => void;
}) {
  const keys = ["C", "Cm", "C#", "C#m", "D", "Dm", "D#", "D#m", "E", "Em", "F", "Fm", "F#", "F#m", "G", "Gm", "G#", "G#m", "A", "Am", "A#", "A#m", "B", "Bm"];
  const keyCounts = new Map(facets.keys.map(item => [item.value, item.count]));
  const flats: Record<string, string> = { "C#": "D♭", "D#": "E♭", "F#": "G♭", "G#": "A♭", "A#": "B♭" };
  function keyLabel(key: string) {
    const flat = flats[key.slice(0, 2)];
    return flat ? `${key} / ${flat}${key.slice(2)}` : key;
  }
  const bpms = facets.bpms.map(item => ({ value: item.value, matches: item.match_count ?? item.count }));
  const max = Math.max(...bpms.map(item => item.matches), 1);
  const label = selection?.kind === "key" ? `${keyLabel(selection.value)} samples` : `${selection?.value} BPM samples`;
  return (
    <div className="content page-view">
      <div className="page-title"><div><p className="eyebrow">MUSICAL BROWSER</p><h1>Keys & tempo</h1><p>Move through the library using relationships your DAW already understands.</p></div></div>
      <section className="key-section">
        <div className="section-title"><h2>Harmonic palette</h2><span>{facets.keys.reduce((sum, item) => sum + item.count, 0).toLocaleString()} keyed samples</span></div>
        <div className="key-grid">{keys.map(key => {
          const active = selection?.kind === "key" && selection.value === key;
          return <button key={key} className={active ? "active" : ""} aria-pressed={active} onClick={() => onKey(key)}>
            <strong>{keyLabel(key)}</strong><span>{keyCounts.get(key) ?? 0}</span>
          </button>;
        })}</div>
      </section>
      <section className="tempo-section">
        <div className="section-title"><h2>Tempo matches</h2><span>5 BPM bins include half-time and double-time matches</span></div>
        {bpms.length ? <div className="tempo-chart" style={{ overflowX: "auto" }}>{bpms.map(item => {
          const active = selection?.kind === "bpm" && selection.value === item.value;
          return <button key={item.value} className={active ? "active" : ""} aria-pressed={active} onClick={() => onBpm(item.value)}
            aria-label={`Browse ${item.value} BPM, ${item.matches} ${item.matches === 1 ? "match" : "matches"}`}
            style={{ minWidth: 24, "--bar": `${Math.max(8, item.matches / max * 100)}%` } as React.CSSProperties}>
            <i /><span>{item.value}</span><small>{item.matches}</small>
          </button>;
        })}</div> : <div className="chart-empty">Tempo data appears after your first library scan.</div>}
      </section>
      {selection && (
        <section className="results-section" aria-live="polite">
          <div className="results-header"><div><p className="eyebrow">BROWSE RESULTS</p><h2>{busy ? `Finding ${label}` : `${results.length}${results.length < total ? ` of ${total}` : ""} ${total === 1 ? "match" : "matches"} for ${label}`}</h2></div></div>
          {notice && <p className="notice">{notice}</p>}
          {busy ? (
            <div className="chart-empty">Searching the library…</div>
          ) : results.length ? (
            <>
              <SampleList samples={results} selected={selected} playing={playing} onSelect={onSelect} onPlay={onPlay} onFavorite={onFavorite} favoriteBusy={favoriteBusy} showMatch={false} />
              {results.length < total && <button className="load-more" onClick={onLoadMore}>Load more results · {total - results.length} remaining</button>}
            </>
          ) : (
            <div className="no-results"><span className="empty-search-icon">⌕</span><div><h3>No samples found</h3><p>Choose another key or tempo range.</p></div></div>
          )}
        </section>
      )}
    </div>
  );
}

function StemView({ file, audioUrl, job, mode, busy, setupRequired, modelReady, notice, playing, onFile, onMode, onStart, onPlay, onSave }: { file: File | null; audioUrl: string | null; job: Job | null; mode: SearchMode; busy: boolean; setupRequired: boolean; modelReady: boolean; notice: string | null; playing: string | null; onFile: (file: File | null) => void; onMode: (mode: SearchMode) => void; onStart: (startSeconds: number) => void; onPlay: (sample: Sample) => void; onSave: (sampleIds: string[]) => void }) {
  const stemResults = (job?.payload?.results ?? {}) as Record<string, Sample[]>;
  const stemWarnings = (job?.payload?.degraded ?? {}) as Record<string, string[]>;
  const sampleIds = [...new Set(Object.values(stemResults).flat().map(sample => sample.id))];
  const contrastive = (job?.payload?.mode ?? mode) === "contrastive";
  const [playhead, setPlayhead] = useState(0);
  const [duration, setDuration] = useState(0);
  const [waveform, setWaveform] = useState<number[] | null>(null);
  const playerRef = useRef<HTMLAudioElement | null>(null);
  const matching = busy || Boolean(job && !["completed", "failed", "cancelled"].includes(job.status));
  const windowEnd = duration ? Math.min(duration, playhead + 10) : playhead + 10;
  const playheadPercent = duration ? playhead / duration * 100 : 0;
  const windowPercent = duration ? (windowEnd - playhead) / duration * 100 : 0;

  useEffect(() => {
    if (!file || file.size > MAX_WAVEFORM_FILE_BYTES) {
      setWaveform([]);
      return;
    }
    let active = true;
    const context = new AudioContext();
    void file.arrayBuffer()
      .then(buffer => context.decodeAudioData(buffer))
      .then(audio => {
        if (!active) return;
        const channel = audio.getChannelData(0);
        const count = Math.min(channel.length, STEM_WAVEFORM_BARS);
        const peaks = Array.from({ length: count }, (_, index) => {
          const start = Math.floor(index * channel.length / count);
          const end = Math.floor((index + 1) * channel.length / count);
          let total = 0;
          for (let sample = start; sample < end; sample += 1) total += Math.abs(channel[sample]);
          return total / Math.max(1, end - start);
        });
        const loudest = Math.max(...peaks, .01);
        setWaveform(peaks.map(peak => peak / loudest));
      })
      .catch(() => { if (active) setWaveform([]); })
      .finally(() => void context.close());
    return () => { active = false; };
  }, [file]);

  function seek(nextTime: number) {
    const next = Math.max(0, Math.min(duration, nextTime));
    if (playerRef.current) playerRef.current.currentTime = next;
    setPlayhead(next);
  }

  function seekFromWaveform(clientX: number, element: HTMLDivElement) {
    const bounds = element.getBoundingClientRect();
    seek((clientX - bounds.left) / bounds.width * duration);
  }

  return (
    <div className="content page-view">
      <div className="page-title"><div><p className="eyebrow">REFERENCE-TO-LIBRARY</p><h1>Stem match</h1><p>Find the {contrastive ? "least similar" : "closest"} library matches for vocals, drums, bass and other sounds in a selected clip.</p></div>{job?.status === "completed" && sampleIds.length > 0 && <button className="make-collection" onClick={() => onSave(sampleIds)}>＋ Save {sampleIds.length} matches as collection</button>}</div>
      <label className="stem-mode">Search mode<select value={mode} disabled={matching} onChange={event => onMode(event.target.value as SearchMode)}><option value="similar">Closest matches</option><option value="contrastive">Contrastive · least similar</option></select></label>
      {setupRequired ? (
        <p className="notice" role="status">Stem matching requires Demucs. Close Resonant and run <code>.\scripts\setup-desktop.ps1</code> in PowerShell. For missing Python packages or damaged model files, follow the repair steps in README.md.</p>
      ) : notice && <p className="notice" role="status">{notice}</p>}
      <label className="drop-zone">
        <input type="file" accept="audio/*,.wav,.aif,.aiff,.flac,.mp3,.m4a,.aac,.ogg" aria-label="Choose a song" aria-describedby="stem-privacy" disabled={matching} onChange={(event: ChangeEvent<HTMLInputElement>) => {
          const next = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (next) onFile(next);
        }} />
        <span className="drop-icon" aria-hidden="true">≋</span>
        <strong>{file ? file.name : "Choose a song to analyze"}</strong>
        <small>{file ? `${(file.size / 1024 / 1024).toFixed(1)} MB · ready locally` : "WAV, AIFF, FLAC, MP3, M4A, AAC or OGG"}</small>
      </label>
      <div className="stem-privacy">
        <span id="stem-privacy">Resonant uses a temporary local copy of your song. Demucs separates only the selected clip, up to 10 seconds.</span>
        {file && <button className="secondary-button" type="button" onClick={() => onFile(null)} disabled={matching}>Clear song</button>}
      </div>
      {file && audioUrl && (
        <section className="stem-player">
          <div className="stem-player-heading"><span>Selected matching window</span><b>{formatDuration(playhead)}–{formatDuration(windowEnd)}</b></div>
          <div
            className="stem-waveform"
            role="slider"
            tabIndex={0}
            aria-label="Song playhead and matching window"
            aria-valuemin={0}
            aria-valuemax={Math.round(duration)}
            aria-valuenow={Math.round(playhead)}
            aria-valuetext={formatDuration(playhead)}
            onPointerDown={event => { event.currentTarget.setPointerCapture(event.pointerId); seekFromWaveform(event.clientX, event.currentTarget); }}
            onPointerMove={event => { if (event.currentTarget.hasPointerCapture(event.pointerId)) seekFromWaveform(event.clientX, event.currentTarget); }}
            onKeyDown={event => {
              if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
                event.preventDefault();
                seek(playhead + (event.key === "ArrowLeft" ? -1 : 1) * (event.shiftKey ? 5 : 1));
              }
            }}
          >
            {waveform?.length ? (
              <span className="stem-waveform-bars" aria-hidden="true">{waveform.map((value, index) => <i key={index} style={{ height: `${value * 100}%` }} />)}</span>
            ) : (
              <span className="stem-waveform-message">{waveform === null ? "Reading waveform…" : "Waveform unavailable"}</span>
            )}
            <span className="stem-match-window" aria-hidden="true" style={{ left: `${playheadPercent}%`, width: `${windowPercent}%` }}><small>10 sec match</small></span>
            <span className="stem-playhead" aria-hidden="true" style={{ left: `${playheadPercent}%` }} />
          </div>
          <div className="stem-waveform-times" aria-hidden="true"><span>0:00</span><span>{formatDuration(duration)}</span></div>
          <audio ref={playerRef} key={audioUrl} src={audioUrl} controls preload="metadata" onLoadedMetadata={event => { setDuration(event.currentTarget.duration || 0); setPlayhead(0); }} onTimeUpdate={event => setPlayhead(event.currentTarget.currentTime)} />
          <button type="button" className="make-collection" onClick={() => onStart(Math.min(playhead, Math.max(0, duration - 0.1)))} disabled={!modelReady || matching || setupRequired}>{matching ? "Matching…" : `Match 10 seconds from ${formatDuration(playhead)}`}</button>
        </section>
      )}
      {job && (
        <div className="stem-progress"><div><span>{job.message} · from {formatDuration(Number(job.payload?.start_seconds ?? 0))}</span><b>{Math.round(job.progress * 100)}%</b></div><i><span style={{ width: `${job.progress * 100}%` }} /></i></div>
      )}
      <div className="stem-grid">
        {["vocals", "drums", "bass", "other"].map((stem, index) => (
          <article key={stem}>
            <header><span className={`stem-number stem-${index}`}>0{index + 1}</span><div><h3>{stem}</h3><small>{stemResults[stem] ? `${stemResults[stem].length} ${contrastive ? "contrasts" : "matches"}` : "Waiting for analysis"}</small></div></header>
            {stemWarnings[stem]?.length > 0 && <p className="notice" role="status">{stemWarnings[stem].join(" · ")}</p>}
            {(stemResults[stem] ?? []).slice(0, 4).map(sample => <div className="stem-result" key={sample.id}><button className="mini-play" onClick={() => onPlay(sample)} aria-label={`${playing === sample.id ? "Pause" : "Play"} ${sample.name}`}>{playing === sample.id ? "Ⅱ" : "▶"}</button><span><b>{sample.name}</b><small>{sample.bpm ? `${Math.round(sample.bpm)} BPM` : "unpitched"} · {sample.musical_key ?? "—"}</small></span><em>{formatProgress(sample.signals?.match_score ?? 0)}</em></div>)}
          </article>
        ))}
      </div>
    </div>
  );
}

function CollectionsView({ collections, detail, setDetail, activeId, selected, playing, onOpen, onSearch, onSelect, onPlay, onChanged, onDeleted }: {
  collections: Collection[];
  detail: CollectionDetail | null;
  setDetail: React.Dispatch<React.SetStateAction<CollectionDetail | null>>;
  activeId: string | null;
  selected: Sample | null;
  playing: string | null;
  onOpen: (collectionId: string | null) => void;
  onSearch: () => void;
  onSelect: (sample: Sample) => void;
  onPlay: (sample: Sample) => void;
  onChanged: (collection: Collection) => void;
  onDeleted: (collectionId: string) => void;
}) {
  const [loading, setLoading] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [confirmingDelete, setConfirmingDelete] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState({ name: "", description: "" });
  const collectionRequestVersionRef = useRef(0);
  const activeCollectionUpdatedAt = collections.find(collection => collection.id === activeId)?.updated_at;

  function openCollection(collectionId: string | null) {
    collectionRequestVersionRef.current += 1;
    setLoading(false);
    setError(null);
    setEditing(false);
    setConfirmingDelete(false);
    onOpen(collectionId);
  }

  useEffect(() => {
    const requestVersion = ++collectionRequestVersionRef.current;
    setLoading(false);
    if (!activeId) return;
    let active = true;
    api<CollectionDetail>(`/api/collections/${activeId}?limit=${SEARCH_PAGE_SIZE}`)
      .then(collection => {
        if (!active || requestVersion !== collectionRequestVersionRef.current) return;
        setDetail(collection);
        setDraft({ name: collection.name, description: collection.description });
        setError(null);
      })
      .catch(fetchError => { if (active && requestVersion === collectionRequestVersionRef.current) setError(fetchError instanceof Error ? fetchError.message : "Could not open the collection"); })
    return () => { active = false; collectionRequestVersionRef.current += 1; };
  }, [activeId, activeCollectionUpdatedAt, setDetail]);

  async function loadMore() {
    if (!activeId || !detail || detail.id !== activeId) return;
    const requestVersion = ++collectionRequestVersionRef.current;
    setLoading(true);
    setError(null);
    try {
      const page = await api<CollectionDetail>(`/api/collections/${activeId}?limit=${SEARCH_PAGE_SIZE}&offset=${detail.items.length}`);
      if (requestVersion !== collectionRequestVersionRef.current) return;
      setDetail(current => current?.id === activeId && page.id === activeId ? { ...page, items: [...current.items, ...page.items] } : current);
    } catch (loadError) {
      if (requestVersion === collectionRequestVersionRef.current) setError(loadError instanceof Error ? loadError.message : "Could not load more samples");
    } finally {
      if (requestVersion === collectionRequestVersionRef.current) setLoading(false);
    }
  }

  async function saveDetails(event: FormEvent) {
    event.preventDefault();
    if (!activeId || !detail || !draft.name.trim()) return;
    setActionBusy(true);
    setError(null);
    try {
      const updated = await api<Collection>(`/api/collections/${activeId}`, {
        method: "PATCH",
        body: JSON.stringify({ name: draft.name.trim(), description: draft.description.trim() }),
      });
      setDetail(current => current ? { ...current, ...updated, items: current.items } : current);
      onChanged(updated);
      setEditing(false);
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not update the collection");
    } finally {
      setActionBusy(false);
    }
  }

  async function removeCollection() {
    if (!activeId || !detail) return;
    setActionBusy(true);
    setError(null);
    try {
      await api(`/api/collections/${activeId}`, { method: "DELETE" });
      onDeleted(activeId);
    } catch (deleteError) {
      setError(deleteError instanceof Error ? deleteError.message : "Could not delete the collection");
    } finally {
      setActionBusy(false);
      setConfirmingDelete(false);
    }
  }

  if (activeId) {
    const fallback = collections.find(collection => collection.id === activeId);
    const visibleDetail = detail?.id === activeId ? detail : null;
    const isFavorites = activeId === FAVORITES_COLLECTION_ID;
    return (
      <div className="content page-view collection-detail-view">
        <button className="collection-back" disabled={actionBusy} onClick={() => openCollection(null)}>← All collections</button>
        {visibleDetail ? (
          <>
            <div className="page-title collection-detail-title">
              {editing ? (
                <form className="collection-edit" onSubmit={saveDetails}>
                  <label>Name<input autoFocus value={draft.name} maxLength={120} onChange={event => setDraft(current => ({ ...current, name: event.target.value }))} /></label>
                  <label>Description<textarea value={draft.description} maxLength={1000} onChange={event => setDraft(current => ({ ...current, description: event.target.value }))} /></label>
                  <div><button type="button" onClick={() => { setEditing(false); setDraft({ name: visibleDetail.name, description: visibleDetail.description }); }} disabled={actionBusy}>Cancel</button><button type="submit" disabled={actionBusy || !draft.name.trim()}>{actionBusy ? "Saving…" : "Save changes"}</button></div>
                </form>
              ) : (
                <div><p className="eyebrow">{visibleDetail.sample_count.toLocaleString()} SAVED SAMPLES</p><h1>{visibleDetail.name}</h1><p>{visibleDetail.description || "A saved snapshot from your library search."}</p><small>Updated {new Date(visibleDetail.updated_at).toLocaleDateString()}</small></div>
              )}
              {!isFavorites && !editing && (confirmingDelete ? (
                <div className="collection-delete-confirm" role="alert">
                  <p>Delete this collection? Its samples and source files will stay untouched.</p>
                  <div><button onClick={() => setConfirmingDelete(false)} disabled={actionBusy}>Cancel</button><button className="danger" onClick={() => void removeCollection()} disabled={actionBusy}>{actionBusy ? "Deleting…" : "Delete permanently"}</button></div>
                </div>
              ) : <div className="collection-detail-actions"><button onClick={() => setEditing(true)}>Edit details</button><button className="danger" onClick={() => setConfirmingDelete(true)}>Delete collection</button></div>)}
            </div>
            {error && <p className="collection-error" role="alert">{error}</p>}
            {visibleDetail.items.length ? (
              <>
                <SampleList samples={visibleDetail.items} selected={selected} playing={playing} onSelect={onSelect} onPlay={onPlay} />
                {visibleDetail.items.length < visibleDetail.sample_count && <button className="load-more" onClick={() => void loadMore()} disabled={loading}>{loading ? "Loading…" : `Load more samples · ${visibleDetail.sample_count - visibleDetail.items.length} remaining`}</button>}
              </>
            ) : <div className="collection-empty-state"><span>{isFavorites ? "♡" : "◇"}</span><h2>This collection is empty</h2><p>{isFavorites ? "Use the heart button on any sound to save it here." : "Run a search to make a new collection with matching samples."}</p><button onClick={onSearch}>Go to search</button></div>}
          </>
        ) : error ? (
          <div className="collection-empty-state"><span>!</span><h2>{error || `Could not find ${fallback?.name ?? "that collection"}`}</h2><button onClick={() => openCollection(null)}>Back to collections</button></div>
        ) : <div className="collection-loading">Opening {fallback?.name ?? "collection"}…</div>}
      </div>
    );
  }

  return (
    <div className="content page-view">
      <div className="page-title collection-page-title"><div><p className="eyebrow">CURATED LOCALLY</p><h1>Collections</h1><p>Save useful neighborhoods of sound without changing the folders on disk.</p></div>{collections.length > 0 && <button onClick={onSearch}>＋ New from search</button>}</div>
      {collections.length ? (
        <div className="collection-grid">
          {collections.map(collection => (
            <button className="collection-card" key={collection.id} onClick={() => openCollection(collection.id)}>
              <span className="collection-card-icon">{collection.id === FAVORITES_COLLECTION_ID ? "♡" : "◇"}</span>
              <small>{(collection.sample_count ?? collection.sample_ids.length).toLocaleString()} SAMPLES</small>
              <h3>{collection.name}</h3>
              <p>{collection.description || "A saved snapshot from your library search."}</p>
              <em>Updated {new Date(collection.updated_at).toLocaleDateString()} <b>Open →</b></em>
            </button>
          ))}
        </div>
      ) : (
        <div className="collection-empty-state collection-empty-page">
          <span>◇</span>
          <p className="eyebrow">BUILD YOUR FIRST COLLECTION</p>
          <h2>Turn a good search into a reusable crate.</h2>
          <p>Search your library, then use Make collection to save every ranked match in order.</p>
          <button onClick={onSearch}>Search and make a collection</button>
        </div>
      )}
    </div>
  );
}

function SettingsView({ health, refreshFailed, roots, jobs, onAdd, onRefresh, onJobAction, jobBusy }: {
  health: Health | null;
  refreshFailed: boolean;
  roots: Root[];
  jobs: Job[];
  onAdd: () => void;
  onRefresh: () => Promise<void>;
  onJobAction: (job: Job, action: "pause" | "resume") => Promise<void>;
  jobBusy: string | null;
}) {
  const [scanBusy, setScanBusy] = useState<string | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);
  const modelReady = clapReady(health);
  const components = health?.components;
  const loading = components?.clap?.status === "loading";
  const [optionalChecks, setOptionalChecks] = useState<Health["components"] | null>();
  useEffect(() => {
    if (!health || loading) return;
    const controller = new AbortController();
    api<Health>("/api/health", { signal: controller.signal })
      .then(result => { if (!controller.signal.aborted) setOptionalChecks(result.components); })
      .catch(() => { if (!controller.signal.aborted) setOptionalChecks(null); });
    return () => controller.abort();
  }, [health, loading]);

  async function rescan(root: Root) {
    if (!modelReady) return;
    setScanBusy(root.id);
    setScanError(null);
    try {
      await api(`/api/roots/${encodeURIComponent(root.id)}/scan`, { method: "POST" });
      await onRefresh();
    } catch (error) {
      setScanError(error instanceof Error ? error.message : "Could not start the scan.");
    } finally {
      setScanBusy(null);
    }
  }
  const connected = health?.status === "ok";
  const engineLabel = modelReady ? "Local engine ready" : connected ? "Local engine online"
    : refreshFailed ? "Engine offline" : "Connecting to local engine…";
  const stemReady = demucsReady(health);
  const ingestion = components?.ingestion;
  const activeCpuWorkers = ingestion?.cpu_workers;
  const [cpuWorkersDraft, setCpuWorkersDraft] = useState<number | null>(null);
  const cpuWorkers = cpuWorkersDraft ?? activeCpuWorkers ?? 1;
  const [savingCpuWorkers, setSavingCpuWorkers] = useState(false);
  const activeClapBatchSize = ingestion?.clap_batch_size;
  const [clapBatchDraft, setClapBatchDraft] = useState<number | null>(null);
  const clapBatchSize = clapBatchDraft ?? activeClapBatchSize ?? 1;
  const [savingClapBatchSize, setSavingClapBatchSize] = useState(false);
  const recommendedWorkers = modelReady ? ingestion?.recommended_cpu_workers : undefined;
  const recommendedBatch = ingestion?.recommended_clap_batch_size;
  const workerDetail = ingestion?.active_workers
    ? `${ingestion.active_workers} CPU ${ingestion.analysis_mode === "process" ? "processes" : "threads"} active`
    : `Up to ${ingestion?.cpu_workers} CPU workers`;
  const accelerator = modelReady ? components?.accelerator : undefined;
  const acceleratorLabel = !modelReady ? "Accelerator" : accelerator?.backend === "xpu"
    ? "Intel XPU"
    : accelerator?.backend === "rocm"
      ? "AMD ROCm"
      : accelerator?.backend === "cuda"
        ? "CUDA"
        : "CPU";
  const clapVramPercent = ingestion?.clap_vram_estimated_mib && ingestion.vram_total_mib
    ? Math.round(100 * ingestion.clap_vram_estimated_mib / ingestion.vram_total_mib)
    : null;
  const clapBatchDetail = !modelReady ? "Clips per inference batch" : accelerator?.backend === "cpu"
    ? "Clips per CPU inference batch"
    : clapVramPercent !== null
      ? `Locally benchmarked at ~${clapVramPercent}% VRAM`
      : "Batch size can decrease if memory runs low";
  const checks = [
    ["FFmpeg", components?.ffmpeg?.available, "Decode common production formats"],
    [acceleratorLabel, accelerator?.backend === "cpu" || accelerator?.available, !modelReady ? "Checked during model startup" : accelerator?.fallback_reason ?? accelerator?.device ?? "Local CPU inference"],
    ["LanceDB", components?.lancedb?.available, components?.lancedb?.recovering ? "Checking index · SQLite search active" : components?.lancedb?.backend ?? "SQLite fallback"],
    ["CLAP", loading || !health ? undefined : modelReady, loading ? "Loading audio and text embeddings…" : components?.clap?.status === "error" ? "Run desktop setup to verify the model" : "Required · audio and text embeddings"],
    ["Ollama", optionalChecks?.ollama?.available, optionalChecks === undefined ? "Pending local check" : optionalChecks === null ? "Check failed" : optionalChecks.ollama?.available ? "Local planning ready" : "Deterministic fallback"],
    ["Demucs", stemReady, stemReady === false ? "Run desktop setup to repair Demucs" : "Required · four-stem separation"],
    ["Ingestion", loading ? undefined : ingestion?.available, !modelReady ? "Requires CLAP" : ingestion ? `${workerDetail} · ${acceleratorLabel} batches of ${ingestion.effective_batch_size ?? ingestion.clap_batch_size}` : "Parallel pipeline"],
  ] as [string, boolean | undefined, string][];
  async function pullModel(modelId: string) {
    try {
      await api(`/api/models/${encodeURIComponent(modelId)}/pull`, { method: "POST" });
      onRefresh();
    } catch (error) {
      window.alert(error instanceof Error ? error.message : "Could not start the model download.");
    }
  }
  async function saveCpuWorkers(useRecommended = false) {
    if (!modelReady) return;
    if (useRecommended && (!recommendedWorkers || !recommendedBatch)) return;
    setSavingCpuWorkers(true);
    if (useRecommended) setSavingClapBatchSize(true);
    try {
      await api("/api/settings/ingestion", {
        method: "PATCH",
        body: JSON.stringify(useRecommended
          ? { cpu_workers: recommendedWorkers, clap_batch_size: recommendedBatch }
          : { cpu_workers: cpuWorkers }),
      });
      await onRefresh();
      setCpuWorkersDraft(null);
      if (useRecommended) setClapBatchDraft(null);
    } catch (error) {
      window.alert(error instanceof Error ? error.message : "Could not update ingestion parallelism.");
    } finally {
      setSavingCpuWorkers(false);
      if (useRecommended) setSavingClapBatchSize(false);
    }
  }
  async function saveClapBatchSize() {
    if (!modelReady) return;
    setSavingClapBatchSize(true);
    try {
      await api("/api/settings/ingestion", {
        method: "PATCH",
        body: JSON.stringify({ clap_batch_size: clapBatchSize }),
      });
      await onRefresh();
      setClapBatchDraft(null);
    } catch (error) {
      window.alert(error instanceof Error ? error.message : "Could not update CLAP batch size.");
    } finally {
      setSavingClapBatchSize(false);
    }
  }
  return (
    <div className="content page-view">
      <div className="page-title">
        <div><p className="eyebrow">LOCAL SYSTEM</p><h1>Settings & health</h1><p>Manage linked folders, local models and processing limits.</p></div>
        <div className="settings-actions">
          <div className="system-pill" role="status">
            <span className={connected ? "online" : "offline"} />
            <div><b>{engineLabel}</b><small>{accelerator?.device ?? "Local runtime"}</small></div>
          </div>
          <button className="secondary-button" onClick={onRefresh}>Refresh checks</button>
        </div>
      </div>
      <section className="settings-section"><div className="section-title"><h2>Runtime checks</h2><span>{checks.filter(item => item[1]).length}/{checks.length} ready</span></div><div className="check-grid">{checks.map(([name, ready, detail]) => <article key={name}><span className={ready ? "check ready" : "check"}>{ready === undefined ? "…" : ready ? "✓" : "!"}</span><div><b>{name}</b><small>{detail}</small></div></article>)}</div></section>
      <section className="settings-section">
        <div className="section-title"><h2>Ingestion parallelism</h2>
          {recommendedWorkers && recommendedBatch ? (
            <button className="secondary-button"
              disabled={!modelReady || savingCpuWorkers || savingClapBatchSize ||
                (recommendedWorkers === activeCpuWorkers && recommendedBatch === activeClapBatchSize &&
                  cpuWorkersDraft === null && clapBatchDraft === null)}
              onClick={() => void saveCpuWorkers(true)}>
              Use recommended · {recommendedWorkers} workers / {recommendedBatch} windows
            </button>
          ) : null}
        </div>
        <div className="parallelism-control">
          <label htmlFor="ingest-cpu-workers"><b>CPU worker limit</b><small>New and resumed scans use available cores and memory</small></label>
          <input
            id="ingest-cpu-workers"
            type="range"
            min="1"
            max={ingestion?.max_cpu_workers ?? 1}
            value={cpuWorkers}
            disabled={!modelReady || !ingestion || savingCpuWorkers}
            onInput={event => setCpuWorkersDraft(Number(event.currentTarget.value))}
          />
          <output htmlFor="ingest-cpu-workers">{cpuWorkers}</output>
          <button className="secondary-button" disabled={!modelReady || !ingestion || savingCpuWorkers || cpuWorkers === ingestion.cpu_workers} onClick={() => void saveCpuWorkers()}>{savingCpuWorkers ? "Saving…" : "Apply"}</button>
        </div>
        <div className="parallelism-control">
          <label htmlFor="clap-batch-size"><b>CLAP batch size</b><small>{clapBatchDetail}</small></label>
          <input
            id="clap-batch-size"
            type="range"
            min="1"
            max={ingestion?.max_clap_batch_size ?? 1}
            value={clapBatchSize}
            disabled={!modelReady || !ingestion || savingClapBatchSize}
            onInput={event => setClapBatchDraft(Number(event.currentTarget.value))}
          />
          <output htmlFor="clap-batch-size">{clapBatchSize}</output>
          <button className="secondary-button" disabled={!modelReady || !ingestion || savingClapBatchSize || clapBatchSize === ingestion.clap_batch_size} onClick={() => void saveClapBatchSize()}>{savingClapBatchSize ? "Saving…" : "Apply"}</button>
        </div>
      </section>
      <section className="settings-section"><div className="section-title"><h2>Audio embedding model</h2><span>Required · checked at startup</span></div><div className="model-list"><article><span className={`model-radio ${modelReady ? "active" : ""}`} /><div><b>LAION CLAP HTSAT unfused</b><small>512 dimensions · {components?.clap?.license ?? "Apache-2.0"} · revision {components?.clap?.revision?.slice(0, 12) ?? "8fa0f1c6d043"}</small></div><em className={modelReady ? "installed" : ""}>{components?.clap?.status ?? (modelReady ? "ready" : "…")}</em></article></div></section>
      <section className="settings-section"><div className="section-title"><h2>Language models</h2><span>Ollama · unloaded before stem jobs</span></div><div className="model-list">{(optionalChecks?.models ?? []).map(model => <article key={model.id}><span className={`model-radio ${model.active ? "active" : ""}`} /><div><b>{model.label}</b><small>{model.size} · {model.license}</small></div>{model.installed ? <em className="installed">{model.status}</em> : <button className="model-install" onClick={() => pullModel(model.id)}>Install</button>}</article>)}</div></section>
      <TaxonomyEditor />
      <section className="settings-section">
        <div className="section-title"><h2>Linked folders</h2><button disabled={!modelReady} onClick={onAdd}>＋ Add folder</button></div>
        {scanError && <p className="notice" role="alert">{scanError}</p>}
        {roots.map(root => {
          const scans = jobs.filter(job => job.kind === "scan" && job.root_id === root.id &&
            ["queued", "running", "pausing", "paused"].includes(job.status));
          const failed = jobs.find(job => job.root_id === root.id && job.kind === "scan" && job.status === "failed");
          const warning = root.status === "failed" ? (failed?.message || "Scan incomplete. Check folder access and retry.")
            : root.status === "offline" ? "Folder offline. Reconnect and rescan." : null;
          return <div key={root.id}>
            <div className="settings-root">
              <span className={`status-dot ${root.status}`} />
              <div><b>{root.name}</b><small title={root.path}>{root.path}</small>
                {warning && <small className="scan-warning">{warning}</small>}
              </div>
              <em>{root.file_count.toLocaleString()} physical files</em>
              {!scans.length && <button className="secondary-button" disabled={!modelReady || scanBusy !== null}
                onClick={() => void rescan(root)}>{scanBusy === root.id ? "Queuing…" : "Rescan"}</button>}
            </div>
            {scans.map(job => <div key={job.id} className="settings-root scan-control">
              <div><b>{job.status === "paused" ? "Paused" : job.message}</b></div>
              <em>{formatProgress(job.progress)}</em>
              <button className="secondary-button" disabled={jobBusy !== null || job.status === "pausing" || (job.status === "paused" && !modelReady)}
                aria-label={`${job.status === "paused" ? "Resume" : "Pause"} scan of ${root.name}`}
                onClick={() => void onJobAction(job, job.status === "paused" ? "resume" : "pause")}>
                {job.status === "paused" ? "Resume" : job.status === "pausing" ? "Pausing…" : "Pause"}
              </button>
            </div>)}
          </div>;
        })}
        {!roots.length && <button className="wide-empty" disabled={!modelReady} onClick={onAdd}>Link a folder to begin recursive indexing</button>}
      </section>
    </div>
  );
}

type MetadataDraft = Partial<Record<"bpm" | "musical_key" | "sound_type" | "tags", string>>;

function metadataPatch(sample: Sample, draft: MetadataDraft) {
  const patch: Pick<Sample, keyof MetadataDraft> = {};
  if (draft.bpm !== undefined) {
    const bpm = draft.bpm.trim() ? Number(draft.bpm) : null;
    if (bpm !== null && (!Number.isFinite(bpm) || bpm < 20 || bpm > 400)) {
      throw new Error("Enter a BPM between 20 and 400 or clear the field.");
    }
    if (bpm !== (sample.bpm ?? null)) patch.bpm = bpm;
  }
  for (const key of ["musical_key", "sound_type"] as const) {
    const raw = draft[key];
    if (raw === undefined) continue;
    const value = raw.trim() || null;
    if (value !== (sample[key] ?? null)) patch[key] = value;
  }
  const previousTags = sample.tags ?? [];
  if (draft.tags !== undefined && draft.tags !== previousTags.join(", ")) {
    const tags = draft.tags.split(",").map(value => value.trim()).filter(Boolean);
    if (tags.length > 100) throw new Error("Use up to 100 tags.");
    if (tags.length !== previousTags.length || tags.some((tag, index) => tag !== previousTags[index])) {
      patch.tags = tags;
    }
  }
  return patch;
}

function MetadataEditor({ sample, onSaved }: { sample: Sample; onSaved: (sample: Sample) => void }) {
  const [draft, setDraft] = useState<MetadataDraft | null>(null);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function closeEditor() {
    setDraft(null);
    setError(null);
  }

  async function save(event: FormEvent) {
    event.preventDefault();
    if (!draft || saving) return;
    setSaving(true);
    setError(null);
    try {
      const patch = metadataPatch(sample, draft);
      if (Object.keys(patch).length) {
        const updated = await api<Sample>(`/api/samples/${sample.id}`, {
          method: "PATCH",
          body: JSON.stringify(patch),
        });
        onSaved(updated);
      }
      closeEditor();
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not save sample metadata.");
    } finally {
      setSaving(false);
    }
  }
  if (!draft) return <button className="edit-metadata" onClick={() => setDraft({})}>Edit catalog metadata</button>;
  return (
    <form className="metadata-editor" onSubmit={save}>
      <label>BPM<input type="number" min="20" max="400" step="any" disabled={saving} value={draft.bpm ?? sample.bpm ?? ""} onChange={event => setDraft({ ...draft, bpm: event.target.value })} /></label>
      <label>Key<input maxLength={8} disabled={saving} value={draft.musical_key ?? sample.musical_key ?? ""} onChange={event => setDraft({ ...draft, musical_key: event.target.value })} /></label>
      <label>Type<input maxLength={80} disabled={saving} value={draft.sound_type ?? sample.sound_type ?? ""} onChange={event => setDraft({ ...draft, sound_type: event.target.value })} /></label>
      <label className="full">Tags<input disabled={saving} value={draft.tags ?? (sample.tags ?? []).join(", ")} onChange={event => setDraft({ ...draft, tags: event.target.value })} /></label>
      {error && <p className="notice" role="alert" style={{ gridColumn: "1 / -1" }}>{error}</p>}
      <div className="metadata-actions">
        <button type="button" disabled={saving} onClick={closeEditor}>Cancel</button>
        <button type="submit" disabled={saving}>{saving ? "Saving…" : "Save"}</button>
      </div>
    </form>
  );
}

function TaxonomyEditor() {
  const [taxonomy, setTaxonomy] = useState<{ sound_types: string[]; genres: string[] } | null>(null);
  const [value, setValue] = useState("");
  useEffect(() => {
    api<{ sound_types: string[]; genres: string[] }>("/api/taxonomy").then(setTaxonomy).catch(() => undefined);
  }, []);
  if (!taxonomy) return null;
  async function add() {
    const label = value.trim().toLowerCase();
    if (!label) return;
    const updated = await api<typeof taxonomy>("/api/taxonomy", {
      method: "PATCH",
      body: JSON.stringify({ sound_types: [...taxonomy!.sound_types, label] }),
    });
    setTaxonomy(updated);
    setValue("");
  }
  async function remove(label: string) {
    const updated = await api<typeof taxonomy>("/api/taxonomy", {
      method: "PATCH",
      body: JSON.stringify({ sound_types: taxonomy!.sound_types.filter(item => item !== label) }),
    });
    setTaxonomy(updated);
  }
  return (
    <section className="settings-section">
      <div className="section-title"><h2>Saved sound labels</h2><span>Automatic tagging uses built-in labels</span></div>
      <div className="taxonomy-tags">{taxonomy.sound_types.map(label => <button key={label} onClick={() => remove(label)}>{label} ×</button>)}</div>
      <div className="taxonomy-add"><input value={value} onChange={event => setValue(event.target.value)} placeholder="Add a sound type" /><button onClick={add}>Add label</button></div>
    </section>
  );
}
