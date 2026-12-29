import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import vm from "node:vm";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

const source = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const ast = ts.createSourceFile("page.tsx", source, ts.ScriptTarget.Latest, true, ts.ScriptKind.TSX);
const compile = code => ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX } }).outputText;

function homeFunctions(names, context, componentName = "Home") {
  const component = ast.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === componentName);
  const functions = component.body.statements.filter(node => ts.isFunctionDeclaration(node) && names.includes(node.name?.text));
  assert.equal(functions.length, names.length);
  vm.createContext(context);
  vm.runInContext(compile(functions.map(node => node.getText(ast)).join("\n")), context);
  return context;
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function pollContext() {
  const component = ast.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === "Home");
  const declaration = component.body.statements.find(node =>
    ts.isVariableStatement(node) && node.declarationList.declarations[0].name.getText(ast) === "refresh"
  );
  const context = {
    refreshVersionRef: { current: 0 }, loadedRevisionRef: { current: null },
    refreshPendingRef: { current: false }, LIBRARY_PAGE_SIZE: 100, useCallback: fn => fn,
    setHealth(value) { context.health = value; }, setRefreshFailed(value) { context.failed = value; },
    setRoots() {}, setSamples(value) { context.samples = value; }, setSampleTotal(value) { context.sampleTotal = value; },
    setLibrarySnapshot(update) { context.librarySnapshot = update(context.librarySnapshot); },
    setSelected() {}, setJobs() {}, setFacets() {}, setCollections() {},
    calls: [], revision: "one",
    async api(path) {
      context.calls.push(path);
      if (path === "/api/health?quick=true") return {
        status: "ok", catalog_revision: context.revision, components: { clap: { status: context.clapStatus } },
      };
      if (path.startsWith("/api/samples")) return context.page ?? { items: [], total: 0 };
      return [];
    },
  };
  vm.createContext(context);
  vm.runInContext(compile(declaration.getText(ast) + "\nglobalThis.run = refresh;"), context);
  return context;
}

test("idle polls only fetch health, while changes and manual refreshes fetch the catalog", async () => {
  const state = pollContext();
  await state.run();
  assert.equal(state.calls.length, 6);
  assert.ok(state.calls.includes("/api/jobs?limit=25&include_active=true"));
  state.calls.length = 0;
  await state.run("poll");
  assert.deepEqual(state.calls, ["/api/health?quick=true"]);
  state.revision = "two";
  await state.run("poll");
  assert.equal(state.calls.length, 7);
  await state.run();
  assert.equal(state.calls.length, 13);
  state.revision = null;
  await state.run("poll");
  assert.equal(state.calls.length, 19);
});

test("the library opens before facets finish and model readiness changes independently of the catalog", async () => {
  const state = pollContext();
  const slowFacets = deferred();
  const api = state.api;
  state.api = path => path === "/api/facets" ? slowFacets.promise : api(path);
  state.clapStatus = "loading";
  state.page = { items: [{ id: "kick" }], total: 1 };
  const initial = state.run();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(state.health.components.clap.status, "loading");
  assert.equal(state.samples[0].id, "kick");
  assert.equal(state.loadedRevisionRef.current, null);
  slowFacets.resolve({});
  await initial;
  assert.equal(state.loadedRevisionRef.current, "one");
  state.calls.length = 0;
  state.clapStatus = "ready";
  await state.run("poll");
  assert.deepEqual(state.calls, ["/api/health?quick=true"]);
  assert.equal(state.health.components.clap.status, "ready");
});

test("a late first page cannot replace a newer catalog snapshot", async () => {
  const state = pollContext();
  const delayed = deferred();
  const api = state.api;
  state.api = path => path.startsWith("/api/samples") ? delayed.promise : api(path);
  const initial = state.run();
  await new Promise(resolve => setImmediate(resolve));
  state.api = api;
  state.revision = "two";
  state.page = { items: [{ id: "new" }], total: 1 };
  await state.run();
  delayed.resolve({ items: [{ id: "old" }], total: 2 });
  await initial;
  assert.equal(state.samples[0].id, "new");
  assert.equal(state.sampleTotal, 1);
  assert.equal(state.loadedRevisionRef.current, "two");
});

test("a slow polling response cannot hide a newer refresh or cache a failed load", async () => {
  const state = pollContext();
  const response = deferred();
  const api = state.api;
  let pending = 0;
  state.api = () => { pending++; return response.promise; };
  const old = state.run("poll");
  await state.run("poll");
  assert.equal(pending, 1);
  state.api = api;
  await state.run();
  response.resolve({ catalog_revision: "old" });
  await old;
  assert.equal(state.health.catalog_revision, "one");
  state.api = async path => {
    if (path === "/api/facets") throw new Error("unavailable");
    return api(path);
  };
  await state.run();
  assert.equal(state.failed, true);
  assert.equal(state.health.status, "ok", "a failed facet request does not take the engine offline");
  state.api = api;
  state.calls.length = 0;
  await state.run("poll");
  assert.equal(state.calls.length, 6);
  assert.equal(state.failed, false);
});

function playbackContext() {
  const attempts = [];
  const audio = {
    pause() {},
    play() {
      const attempt = deferred();
      attempts.push(attempt);
      return attempt.promise;
    },
  };
  const context = {
    API: "http://127.0.0.1:8765", audioRef: { current: audio }, playbackRef: { current: null },
    playing: null, attempts,
    setPlaying(value) { context.playing = value; },
    setPlaybackError(value) { context.error = value; },
  };
  return homeFunctions(["finishPlayback", "playSample"], context);
}

test("playback waits for success and clears rejected, interrupted and finished previews", async () => {
  const context = playbackContext();
  const sample = { id: "A", name: "Bass" };
  const first = context.playSample(sample);
  assert.equal(context.playing, null);
  context.attempts[0].reject(new Error("unavailable"));
  await first;
  assert.equal(context.playing, null);
  assert.match(context.error, /Could not play.*Bass/);
  const retry = context.playSample(sample);
  assert.equal(context.error, null);
  context.attempts[1].resolve();
  await retry;
  assert.equal(context.playing, "A");
  context.finishPlayback(true);
  assert.equal(context.playing, null);
  assert.match(context.error, /Bass/);
  const next = context.playSample(sample);
  context.attempts[2].resolve();
  await next;
  context.finishPlayback();
  assert.equal(context.error, null);
  assert.equal(context.playing, null);
});

test("late playback settlement cannot undo a pause or overwrite a newer sample", async () => {
  const context = playbackContext();
  const a = { id: "A", name: "Bass" };
  const b = { id: "B", name: "Drums" };
  const canceled = context.playSample(a);
  await context.playSample(a);
  context.attempts[0].resolve();
  await canceled;
  assert.equal(context.playing, null);
  const old = context.playSample(a);
  const current = context.playSample(b);
  context.attempts[2].resolve();
  await current;
  context.attempts[1].reject(new Error("superseded"));
  await old;
  assert.equal(context.playing, "B");
  assert.equal(context.error, null);
  await context.playSample(b);
  assert.equal(context.playing, null);
  assert.equal(context.attempts.length, 3);
});

function metadataContext(sample, draft) {
  const context = {
    sample, draft, saving: false, requests: [], Error,
    setSaving(value) { context.saving = value; },
    setError(value) { context.error = value; },
    setDraft(value) { context.draft = value; },
    onSaved(value) { context.saved = value; },
    async api(path, { method, body }) {
      const patch = JSON.parse(body);
      context.requests.push({ path, method, patch });
      return { ...sample, ...patch };
    },
  };
  homeFunctions(["save", "closeEditor"], context, "MetadataEditor");
  const makePatch = ast.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === "metadataPatch");
  vm.runInContext(compile(makePatch.getText(ast)), context);
  return context;
}

test("metadata saves send only changed fields and distinguish a deliberate clear", async () => {
  const sample = { id: "A", bpm: 120.5, musical_key: null, sound_type: "pad", tags: ["original"] };
  const editor = metadataContext(sample, { tags: "original, new", bpm: "120.50", musical_key: "", sound_type: "pad " });
  await editor.save({ preventDefault() {} });
  assert.deepEqual(editor.requests, [
    { path: "/api/samples/A", method: "PATCH", patch: { tags: ["original", "new"] } },
  ]);
  assert.equal(editor.saved.bpm, 120.5);
  assert.equal(editor.draft, null);
  editor.draft = { bpm: "", sound_type: "", tags: "" };
  await editor.save({ preventDefault() {} });
  assert.deepEqual(editor.requests[1].patch, { bpm: null, sound_type: null, tags: [] });
});

test("cancel discards the draft and no-op edits never mark automatic metadata as manual", async () => {
  const editor = metadataContext({ id: "A", tags: ["a", "b"] }, { bpm: "120" });
  editor.closeEditor();
  assert.equal(editor.draft, null);
  editor.draft = { tags: " a,b ", bpm: "" };
  await editor.save({ preventDefault() {} });
  assert.equal(editor.requests.length, 0);
  assert.equal(editor.draft, null);
});

test("invalid values and failed metadata saves leave the draft available to correct or retry", async () => {
  const editor = metadataContext({ id: "A" }, { bpm: "401" });
  await editor.save({ preventDefault() {} });
  assert.match(editor.error, /BPM/);
  assert.equal(editor.draft.bpm, "401");
  assert.equal(editor.requests.length, 0);
  editor.draft = { tags: Array(101).fill("label").join(",") };
  await editor.save({ preventDefault() {} });
  assert.match(editor.error, /100 tags/);
  assert.equal(editor.requests.length, 0);
  editor.draft = { bpm: "122.75" };
  const response = deferred();
  editor.api = () => response.promise;
  const pending = editor.save({ preventDefault() {} });
  assert.equal(editor.saving, true);
  response.reject(new Error("Sample not found"));
  await pending;
  assert.equal(editor.error, "Sample not found");
  assert.equal(editor.saving, false);
  assert.equal(editor.draft.bpm, "122.75");
  assert.equal(editor.saved, undefined);
});

test("reselecting an edited collection item keeps its new BPM across a later tag save", async () => {
  const a = { id: "A", bpm: 90, tags: ["old"] };
  const b = { id: "B", bpm: 88 };
  const context = {
    selected: b, samples: [a, b], results: [{ ...a, signals: { match_score: 0.8 } }],
    collectionDetail: { items: [a, b] }, librarySnapshot: { items: [a, b], total: 10 }, mapPoints: [{ sample_id: "A" }],
    stemJob: { payload: { results: { drums: [a] } } },
  };
  for (const name of ["selected", "samples", "results", "collectionDetail", "librarySnapshot", "mapPoints", "stemJob"]) {
    context[`set${name[0].toUpperCase()}${name.slice(1)}`] = update => { context[name] = update(context[name]); };
  }
  homeFunctions(["applySampleUpdate"], context);
  context.applySampleUpdate({ ...a, bpm: 110, musical_key: "G" });
  assert.equal(context.selected, b, "a delayed edit must not change the user's newer selection");
  assert.equal(context.samples[0].bpm, 110);
  assert.equal(context.librarySnapshot.items[0].bpm, 110);
  assert.equal(context.results[0].bpm, 110);
  assert.equal(context.results[0].signals.match_score, 0.8);
  assert.equal(context.mapPoints[0].musical_key, "G");
  assert.equal(context.stemJob.payload.results.drums[0].bpm, 110);
  context.selected = context.collectionDetail.items[0];
  assert.equal(context.selected.bpm, 110);
  const editor = metadataContext(context.selected, { tags: "new" });
  editor.onSaved = context.applySampleUpdate;
  await editor.save({ preventDefault() {} });
  assert.deepEqual(editor.requests[0].patch, { tags: ["new"] });
  assert.equal(context.selected.bpm, 110);
  assert.deepEqual(context.collectionDetail.items[0].tags, ["new"]);
});

function stemContext(api, stemSetupRequired = false) {
  const context = {
    stemFile: new File(["fixture"], "first.wav"), stemMode: "similar",
    stemAudioUrlRef: { current: null }, stemRequestVersionRef: { current: 0 },
    stemAbortRef: { current: null }, AbortController, FormData, Error,
    stemSetupRequired, modelReady: true, revoked: [],
    URL: { revokeObjectURL(url) { context.revoked.push(url); }, createObjectURL: file => `blob:${file.name}` },
    setStemNotice: value => { context.notice = value; },
    setStemStarting: value => { context.starting = value; },
    setStemAudioUrl() {},
    refresh() { context.refreshed = true; },
    setStemJob: value => { context.stemJob = value; },
    setStemFile: value => { context.stemFile = value; },
    api,
  };
  return homeFunctions(["chooseStemFile", "startStemMatch"], context);
}

test("the first stem job submits only the song and matching options without prompting", async () => {
  const calls = [];
  const api = async (path, init) => { calls.push({ path, ...init }); return { id: "job" }; };
  const context = stemContext(api);
  context.stemMode = "contrastive";
  await context.startStemMatch(12.5);
  assert.equal(calls.length, 1);
  const { path, body, method } = calls[0];
  assert.equal(path, "/api/stems/upload");
  assert.equal(method, "POST");
  assert.deepEqual([...body.keys()].sort(), ["file", "mode", "start_seconds"]);
  assert.equal(body.get("file"), context.stemFile);
  assert.equal(body.get("mode"), "contrastive");
  assert.equal(body.get("start_seconds"), "12.5");
  assert.equal(context.stemJob.id, "job");
});

test("missing Demucs package or weights shows setup guidance and prevents upload", async () => {
  const { StemView, SettingsView, demucsReady } = pageComponents();
  assert.equal(demucsReady(null), undefined);
  assert.equal(demucsReady({ components: { demucs: { available: true, cached: true } } }), true);
  for (const demucs of [{ available: false, cached: true }, { available: true, cached: false }]) {
    const health = { status: "ok", components: { demucs } };
    const setupRequired = demucsReady(health) === false;
    let uploaded = false;
    const context = stemContext(() => { uploaded = true; }, setupRequired);
    await context.startStemMatch(0);
    assert.equal(uploaded, false);
    const stems = renderToStaticMarkup(React.createElement(StemView, {
      file: context.stemFile, audioUrl: "blob:fixture", mode: "similar", setupRequired, modelReady: true,
    }));
    assert.match(stems, /Stem matching requires Demucs.*setup-desktop\.ps1/);
    assert.match(stems, /<button[^>]*disabled=""[^>]*>Match 10 seconds/);
    const settings = renderToStaticMarkup(React.createElement(SettingsView, { health, roots: [], jobs: [] }));
    assert.match(settings, /Run desktop setup to repair Demucs/);
  }
});

test("a model removed after the health check refreshes status and shows the setup error", async () => {
  const context = stemContext(async () => {
    throw Object.assign(new Error("Run desktop setup"), { status: 409 });
  });
  await context.startStemMatch(0);
  assert.equal(context.refreshed, true);
  assert.equal(context.notice, "Run desktop setup");
});

test("selecting a new stem file discards the previous upload response", async () => {
  const upload = deferred();
  const requests = [];
  const context = stemContext(async (path, init) => { requests.push({ path, ...init }); return upload.promise; });
  const pending = context.startStemMatch(0);
  context.chooseStemFile({ name: "second.wav" });
  upload.resolve({ id: "old-job" });
  await pending;
  assert.equal(context.stemFile.name, "second.wav");
  assert.equal(context.stemJob, null);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].path, "/api/stems/upload");
  assert.equal(requests[0].signal.aborted, true);
  assert.equal(context.starting, false);
});

test("a superseded stem job error cannot replace a newer selection", async () => {
  const job = deferred();
  const context = stemContext(() => job.promise);
  const pending = context.startStemMatch(0);
  context.chooseStemFile({ name: "second.wav" });
  job.reject(new Error("Stale failure"));
  await pending;
  assert.equal(context.stemJob, null);
  assert.equal(context.notice, null);
});

test("leaving the stem view releases the source while allowing an accepted job to finish", async () => {
  const context = stemContext(async () => ({ id: "accepted" }));
  context.chooseStemFile(context.stemFile);
  await context.startStemMatch(0);
  const version = context.stemRequestVersionRef.current;
  context.chooseStemFile(null, true);
  assert.equal(context.stemRequestVersionRef.current, version);
  assert.equal(context.stemFile, null);
  assert.deepEqual(context.revoked, ["blob:first.wav"]);
  assert.equal(context.stemJob.id, "accepted");
});

function libraryPaging(api) {
  const context = {
    samples: Array.from({ length: 100 }, (_, index) => ({ id: String(index) })),
    sampleTotal: 230, librarySnapshot: null, api,
    LIBRARY_PAGE_SIZE: 100, libraryLoadingRef: { current: false },
    setLibraryLoading() {}, setLibraryError(value) { context.error = value; },
    setLibrarySnapshot(value) { context.librarySnapshot = typeof value === "function" ? value(context.librarySnapshot) : value; },
  };
  return homeFunctions(["loadMoreLibrary"], context);
}

test("library pagination requests the next page once and keeps every unique row", async () => {
  const page = deferred();
  const requests = [];
  const context = libraryPaging(path => { requests.push(path); return page.promise; });
  const pending = context.loadMoreLibrary();
  await context.loadMoreLibrary();
  page.resolve({ items: Array.from({ length: 101 }, (_, index) => ({ id: String(index + 99) })), total: 230 });
  await pending;
  assert.deepEqual(requests, ["/api/samples?limit=101&offset=99"]);
  assert.equal(context.librarySnapshot.items.length, 200);
  assert.equal(new Set(context.librarySnapshot.items.map(sample => sample.id)).size, 200);
  assert.equal(context.libraryLoadingRef.current, false);
});

test("polls keep a paged library stable while updating the live first page and catalog count", async () => {
  const state = pollContext();
  const pinned = { items: Array.from({ length: 200 }, (_, id) => ({ id })), total: 230 };
  state.librarySnapshot = pinned;
  for (let i = 1; i <= 30; i++) {
    state.revision = String(i);
    state.page = { items: Array.from({ length: 100 }, (_, n) => ({ id: n + i * 100 })), total: 230 + i * 100 };
    await state.run("poll");
    assert.equal(state.librarySnapshot, pinned);
    assert.equal(state.librarySnapshot.items.length, 200);
    assert.equal(state.samples, state.page.items);
    assert.equal(state.sampleTotal, state.page.total);
  }
  state.page = { items: [], total: 0 };
  await state.run();
  assert.equal(state.librarySnapshot, null, "a smaller catalog drops the stale snapshot");
});

test("paging corrects for new batches, detects reordered anchors, and never mixes pages", async () => {
  const requests = [];
  const context = libraryPaging(async path => {
    requests.push(path);
    const offset = Number(path.split("offset=")[1]);
    return { items: Array.from({ length: 101 }, (_, n) => ({ id: String(n + offset - 80) })), total: 310 };
  });
  await context.loadMoreLibrary();
  assert.deepEqual(requests, ["/api/samples?limit=101&offset=99", "/api/samples?limit=101&offset=179"]);
  assert.equal(context.librarySnapshot.items.length, 200);
  assert.equal(context.librarySnapshot.items[199].id, "199");
  assert.equal(context.librarySnapshot.total, 230);
  context.sampleTotal = 310;
  context.api = async path => {
    assert.equal(path, "/api/samples?limit=101&offset=279");
    return { items: [{ id: "wrong" }, { id: "200" }], total: 310 };
  };
  await context.loadMoreLibrary();
  assert.match(context.error, /Show latest/);
  assert.equal(context.librarySnapshot.items.length, 200);
});

function pageComponents() {
  const require = createRequire(import.meta.url);
  const compiledModule = { exports: {} };
  vm.runInNewContext(compile(`${source}\nexport { LibraryView, StemView, KeysTempoView, SettingsView, ModelNotice, libraryWindow, clapReady, demucsReady };`), { exports: compiledModule.exports, module: compiledModule, require });
  return compiledModule.exports;
}

test("startup distinguishes connecting, model loading, failure and a ready engine", () => {
  const { default: Home, clapReady, ModelNotice, SettingsView, StemView } = pageComponents();
  const render = (component, props = {}) => renderToStaticMarkup(React.createElement(component, props));
  const home = render(Home);
  assert.match(home, /Connecting to local engine/);
  assert.doesNotMatch(home, /engine unavailable/i);
  assert.match(home, /<button[^>]*disabled=""[^>]*>Search library/);
  assert.match(home, /<button[^>]*disabled=""[^>]*>＋ Add folder/);
  assert.match(home, /<button[^>]*disabled=""[^>]*><span>⠿<\/span>Semantic map/);
  assert.equal(clapReady(null), false);
  assert.equal(clapReady({ status: "ok" }), true, "legacy engines require CLAP before serving");
  const props = {
    roots: ["Bass", "Drums", "Piano"].map(name => ({ id: name, name, file_count: 1 })),
    jobs: [{ id: "1", kind: "scan", root_id: "Bass", status: "paused" }, { id: "2", kind: "scan", root_id: "Drums", status: "running" }],
    jobBusy: null,
  };
  const health = { status: "ok", components: {
    clap: { status: "loading" }, ingestion: { cpu_workers: 2, clap_batch_size: 48 },
  } };
  for (const status of ["loading", "error", "ready"]) {
    health.components.clap = { status, error: status === "error" ? "weights missing" : null };
    const ready = clapReady(health);
    assert.equal(ready, status === "ready");
    const settings = render(SettingsView, { ...props, health });
    assert.doesNotMatch(settings, /Engine offline/);
    assert.equal(/<button[^>]*disabled=""[^>]*>Resume/.test(settings), !ready);
    assert.equal(/<button[^>]*disabled=""[^>]*>Rescan/.test(settings), !ready);
    assert.equal(/<input id="ingest-cpu-workers"[^>]*disabled=""/.test(settings), !ready);
    assert.doesNotMatch(settings, /<button[^>]*disabled=""[^>]*>Pause/);
    const stems = render(StemView, { file: { name: "song.wav" }, audioUrl: "blob:fixture", modelReady: ready });
    assert.equal(/<button[^>]*disabled=""[^>]*>Match 10 seconds/.test(stems), !ready);
    if (!ready) {
      const notice = render(ModelNotice, { health, onBrowse() {} });
      assert.match(notice, /Browse library/);
      if (status === "loading") {
        assert.match(notice, /role="status".*Loading CLAP/);
        assert.doesNotMatch(settings, /setup to verify the model/);
      } else {
        assert.match(notice, /role="alert".*weights missing/);
      }
    }
  }
});

test("waiting for CLAP blocks model actions but preserves reference files and key browsing", async () => {
  const { context, pending, requests } = browsingContext();
  context.modelReady = false;
  const event = { preventDefault() {} };
  await context.runSearch(event);
  const file = new File(["fixture"], "reference.wav");
  context.dropSearchAudio({ ...event, dataTransfer: { files: [file] } });
  assert.equal(context.searchAudio, file);
  assert.equal(requests.length, 0);
  const browse = context.browseSamples({ kind: "key", value: "Am", seed: 12 });
  assert.match(requests[0].path, /api\/samples\?.*key=Am/);
  pending[0].resolve({ items: [{ id: "kick" }], total: 1 });
  await browse;
  assert.equal(context.results[0].id, "kick");
  const stems = stemContext(() => assert.fail("unexpected upload"));
  stems.modelReady = false;
  await stems.startStemMatch(0);
  assert.equal(stems.starting, undefined);
  const home = homeFunctions(["submitFolder", "changeJobState"], { modelReady: false });
  await home.submitFolder(event);
  await home.changeJobState({ id: "test" }, "resume");
  const settings = homeFunctions(["saveCpuWorkers", "saveClapBatchSize", "rescan"], { modelReady: false }, "SettingsView");
  await settings.saveCpuWorkers();
  await settings.saveClapBatchSize();
  await settings.rescan({ id: "test" });
});

test("recommended ingestion settings are applied together and manual CPU changes preserve batch size", async () => {
  const requests = [];
  const settings = homeFunctions(["saveCpuWorkers"], {
    cpuWorkers: 3, recommendedWorkers: 4, recommendedBatch: 48, modelReady: true,
    setSavingCpuWorkers() {}, setSavingClapBatchSize() {},
    setCpuWorkersDraft() {}, setClapBatchDraft() {}, onRefresh() {},
    api: (path, { method, body }) => requests.push([path, method, JSON.parse(body)]),
  }, "SettingsView");
  await settings.saveCpuWorkers(true);
  await settings.saveCpuWorkers();
  assert.deepEqual(requests, [
    ["/api/settings/ingestion", "PATCH", { cpu_workers: 4, clap_batch_size: 48 }],
    ["/api/settings/ingestion", "PATCH", { cpu_workers: 3 }],
  ]);
});

test("settings exposes every paused scan and offers a retry for incomplete folders", () => {
  const { SettingsView } = pageComponents();
  const roots = ["Bass", "Drums", "Piano"].map(name => ({
    id: name, name, path: name, file_count: 10, status: name === "Piano" ? "failed" : "paused",
  }));
  const jobs = roots.slice(0, 2).map(root => ({
    id: root.id, root_id: root.id, kind: "scan", status: "paused", progress: 0.5,
  }));
  const html = renderToStaticMarkup(React.createElement(SettingsView, { roots, jobs, jobBusy: null }));
  assert.match(html, /Resume scan of Bass/);
  assert.match(html, /Resume scan of Drums/);
  assert.match(html, /Scan incomplete/);
  assert.equal(html.match(/>Rescan</g).length, 1);
});

test("stem cards display why silence has no matches", () => {
  const { StemView } = pageComponents();
  const job = { progress: 1, payload: { results: { vocals: [] }, degraded: { vocals: ["No usable signal"] } } };
  const html = renderToStaticMarkup(React.createElement(StemView, { mode: "similar", job }));
  assert.match(html, /No usable signal/);
  assert.match(html, /0 matches/);
});

test("file pickers describe local temporary use and the stem length before selection", () => {
  const { default: Home, StemView } = pageComponents();
  const home = renderToStaticMarkup(React.createElement(Home));
  assert.match(home, /aria-describedby="reference-privacy"/);
  assert.match(home, /id="reference-privacy">[^<]*temporary copy[^<]*out of your library/);
  assert.match(home, /<option value="contrastive" disabled=""/);
  const stems = renderToStaticMarkup(React.createElement(StemView, { mode: "similar" }));
  assert.match(stems, /aria-describedby="stem-privacy"/);
  assert.match(stems, /id="stem-privacy">[^<]*temporary local copy[^<]*selected clip, up to 10 seconds/);
});

test("the library renders rows past 100 and provides a pagination control", () => {
  const { LibraryView } = pageComponents();
  const props = {
    samples: Array.from({ length: 125 }, (_, index) => ({ id: String(index), name: `sample-${index}`, path: `/synthetic/${index}.wav` })),
    total: 230, tempoTotal: 0, keyTotal: 0, roots: [], selected: null, playing: null,
    loading: false, error: null, onAdd() {}, onSelect() {}, onPlay() {}, onLoadMore() {},
  };
  const html = renderToStaticMarkup(React.createElement(LibraryView, props));
  assert.match(html, /sample-124/);
  assert.match(html, /Load more samples · 105 remaining/);
  const complete = renderToStaticMarkup(React.createElement(LibraryView, { ...props, total: 125 }));
  assert.doesNotMatch(complete, /Load more samples/);
});

test("large libraries mount a bounded row window and retain keyboard neighbors far from view", () => {
  const { LibraryView, libraryWindow } = pageComponents();
  const samples = Array.from({ length: 10000 }, (_, id) => ({ id: String(id), name: `sample-${id}`, waveform: Array(160).fill(.2) }));
  const html = renderToStaticMarkup(React.createElement(LibraryView, {
    samples, total: 11000, snapshotTotal: 10100, tempoTotal: 0, keyTotal: 0, roots: [],
  }));
  assert.ok(html.match(/class="sample-row/g).length < 40);
  assert.match(html, /aria-hidden="true" style="display:block;height:740000px"/);
  assert.match(html, /aria-posinset="10000" aria-setsize="10000"/);
  assert.match(html, /900 newly indexed/);
  assert.match(html, /Show latest/);
  assert.match(html, /Load more samples · 100 remaining/);
  const middle = [...libraryWindow(samples.length, 5000, 5015, 222)];
  assert.equal(middle[0], 0);
  assert.equal(middle.at(-1), 9999);
  assert.ok(middle.length < 40);
  for (const id of [221, 222, 223, 4999, 5000, 5014, 5015]) assert.ok(middle.includes(id));
  assert.deepEqual([...libraryWindow(3, -4, 12, 0)], [0, 1, 2]);
  assert.deepEqual([...libraryWindow(0, 0, 12, null)], []);
});

function browsingContext() {
  const pending = [];
  const requests = [];
  const context = {
    SEARCH_PAGE_SIZE: 24, URLSearchParams, AbortController, FormData, Error,
    results: [], searchAudio: null, canContrast: false, modelReady: true,
    query: "synthetic query", searchMode: "similar", bpmRange: [60, 180], keyFilter: "", keyMode: "exact", typeFilter: "",
    lastSearchRef: { current: null }, searchAbortRef: { current: null },
    resultRequestVersionRef: { current: 0 }, activeViewRef: { current: "keys" },
    collectionDraft: { name: "Saved", description: "" }, collectionSampleIds: null, collectionBusy: false,
    setCollectionDialogOpen(value) { context.dialog = value; },
    setCollectionBusy(value) { context.collectionBusy = value; },
    setCollectionError(value) { context.collectionError = value; },
    setCollections() {}, setOpenCollectionId() {}, setCollectionSampleIds() {}, refresh() {},
    setSearchAudio(file) { context.searchAudio = file; }, setSearchDragActive() {},
    setBusy(value) { context.busy = value; }, setNotice(value) { context.notice = value; },
    setHasSearched() {}, setResultTotal() {}, setResultMode() {}, setSelected() {},
    setBrowseSelection(value) { context.selection = value; }, setView(value) { context.view = value; },
    setResults(update) { context.results = typeof update === "function" ? update(context.results) : update; },
    api(path, init) {
      requests.push({ path, ...init });
      const request = deferred();
      pending.push(request);
      return request.promise;
    },
  };
  homeFunctions(["browseSamples", "runSearch", "changeView", "discardSearchResults", "chooseReference",
    "searchBody", "dropSearchAudio", "saveCollection"], context);
  return { context, pending, requests };
}

function searchPage(id = "A") {
  return {
    results: [{ id }], total_candidates: 2, degraded: [], elapsed_ms: 1,
    plan: { query_text: "synthetic query", audio_path: null, result_version: "a".repeat(64), offset: 0 },
  };
}

test("reference search, paging and save reuse the original File and version without importing it", async () => {
  const { context, pending, requests } = browsingContext();
  context.changeView("search");
  const file = new File(["fixture"], "reference.wav");
  context.dropSearchAudio({ preventDefault() {}, dataTransfer: { files: [file] } });
  assert.equal(requests[0].path, "/api/search/reference");
  assert.equal(requests[0].body.get("file"), file);
  assert.equal(JSON.parse(requests[0].body.get("payload")).audio_path, null);
  const page = searchPage();
  page.plan.exclude_sample_id = "existing";
  pending[0].resolve(page);
  await new Promise(resolve => setImmediate(resolve));
  context.query = "unsent edits";
  const more = context.runSearch(undefined, true);
  assert.equal(requests[1].path, "/api/search/reference");
  assert.equal(requests[1].body.get("file"), file);
  assert.deepEqual(JSON.parse(requests[1].body.get("payload")), { ...page.plan, offset: 1 });
  pending[1].resolve(searchPage("B"));
  await more;
  assert.equal(context.results.length, 2);
  const save = context.saveCollection({ preventDefault() {} });
  assert.equal(requests[2].path, "/api/collections/from-reference");
  assert.equal(requests[2].body.get("file"), file);
  const payload = JSON.parse(requests[2].body.get("payload"));
  assert.equal(payload.confirmed, true);
  assert.deepEqual(payload.plan, page.plan);
  pending[2].resolve({ id: "collection" });
  await save;
  assert.equal(context.view, "collections");
  assert.equal(context.searchAudio, null);
  assert.equal(context.lastSearchRef.current, null);
});

test("ordinary text search and save still send JSON with the reviewed result version", async () => {
  const { context, pending, requests } = browsingContext();
  context.changeView("search");
  const first = context.runSearch();
  assert.equal(requests[0].path, "/api/search");
  assert.equal(JSON.parse(requests[0].body).query_text, context.query);
  pending[0].resolve(searchPage());
  await first;
  const save = context.saveCollection({ preventDefault() {} });
  assert.equal(requests[1].path, "/api/collections/from-search");
  assert.deepEqual(JSON.parse(requests[1].body).plan, searchPage().plan);
  pending[1].resolve({ id: "collection" });
  await save;
  assert.equal(context.view, "collections");
});

for (const action of ["clear", "replace", "navigate"]) test(`${action} releases a reference and prevents a late page or stale save`, async () => {
  const { context, pending, requests } = browsingContext();
  context.changeView("search");
  context.chooseReference(new File(["first"], "first.wav"));
  const search = context.runSearch();
  pending[0].resolve(searchPage());
  await search;
  const more = context.runSearch(undefined, true);
  if (action === "navigate") context.changeView("library");
  else context.chooseReference(action === "clear" ? null : new File(["second"], "second.wav"));
  assert.equal(requests[1].signal.aborted, true);
  pending[1].resolve(searchPage("old"));
  await more;
  assert.equal(context.results.length, 0);
  assert.equal(context.lastSearchRef.current, null);
  assert.equal(context.searchAudio?.name, action === "replace" ? "second.wav" : undefined);
  await context.saveCollection({ preventDefault() {} });
  assert.equal(requests.length, 2);
});

for (const action of ["append", "save"]) test(`a result conflict on ${action} requires a fresh search`, async () => {
  const { context, pending } = browsingContext();
  context.changeView("search");
  const first = context.runSearch();
  pending[0].resolve(searchPage());
  await first;
  const replay = action === "append"
    ? context.runSearch(undefined, true)
    : context.saveCollection({ preventDefault() {} });
  pending[1].reject(Object.assign(new Error("Run the search again"), { status: 409 }));
  await replay;
  assert.equal(context.results.length, 0);
  assert.equal(context.dialog, false);
  assert.equal(context.lastSearchRef.current, null);
  assert.equal(context.notice, "Run the search again");
  assert.equal(context.busy, false);
});

test("the musical browser labels enharmonic keys and shows the clickable tempo match count", () => {
  const { KeysTempoView } = pageComponents();
  const facets = {
    keys: [{ value: "A#", count: 2 }, { value: "A#m", count: 1 }],
    bpms: [{ value: 120, count: 1, match_count: 3 }],
  };
  const html = renderToStaticMarkup(React.createElement(KeysTempoView, {
    facets, selection: { kind: "key", value: "A#m" }, results: [], total: 0, busy: true,
  }));
  assert.match(html, /3 keyed samples/);
  assert.match(html, /<strong>A# \/ B♭<\/strong><span>2<\/span>/);
  assert.match(html, /aria-pressed="true"><strong>A#m \/ B♭m<\/strong><span>1<\/span>/);
  assert.match(html, /Finding A#m \/ B♭m samples/);
  assert.match(html, /Browse 120 BPM, 3 matches/);
  assert.match(html, /<span>120<\/span><small>3<\/small>/);
});

test("browsing sends the chosen bin and stable seed on every page and URL-encodes sharp keys", async () => {
  const { context, requests, pending } = browsingContext();
  const selection = { kind: "bpm", value: 120, seed: 42 };
  for (const offset of [0, 1]) {
    const page = context.browseSamples(selection, offset > 0);
    const params = new URL(requests[offset].path, "http://127.0.0.1").searchParams;
    assert.deepEqual(Object.fromEntries(params), {
      limit: "24", offset: String(offset), seed: "42", bpm_bin: "120",
    });
    pending[offset].resolve({ items: [{ id: String(offset) }], total: 2 });
    await page;
  }
  const key = context.browseSamples({ kind: "key", value: "A#m", seed: 11 });
  assert.match(requests[2].path, /key=A%23m/);
  assert.doesNotMatch(requests[2].path, /bpm_bin/);
  pending[2].resolve({ items: [], total: 0 });
  await key;
});

test("a late key response cannot overwrite a newer tempo page or append to it", async () => {
  const { context, pending } = browsingContext();
  context.results = [{ id: "old-key-page" }];
  const oldPage = context.browseSamples({ kind: "key", value: "C", seed: 1 }, true);
  const current = context.browseSamples({ kind: "bpm", value: 120, seed: 2 });
  pending[1].resolve({ items: [{ id: "tempo-match" }], total: 1 });
  await current;
  pending[0].resolve({ items: [{ id: "stale-key-match" }], total: 2 });
  await oldPage;
  assert.equal(context.results.length, 1);
  assert.equal(context.results[0].id, "tempo-match");
});

test("an older browse failure cannot clear the current request's loading state or error", async () => {
  const { context, pending } = browsingContext();
  const old = context.browseSamples({ kind: "key", value: "C", seed: 1 });
  const current = context.browseSamples({ kind: "key", value: "D", seed: 2 });
  pending[0].reject(new Error("stale failure"));
  await old;
  assert.equal(context.busy, true);
  assert.equal(context.notice, null);
  pending[1].resolve({ items: [{ id: "D-match" }], total: 1 });
  await current;
  assert.equal(context.busy, false);
  assert.equal(context.results[0].id, "D-match");
});

test("navigation invalidates browse requests before a new search starts", async () => {
  const { context, pending } = browsingContext();
  const old = context.browseSamples({ kind: "key", value: "C", seed: 1 });
  context.changeView("search");
  const current = context.runSearch();
  pending[0].resolve({ items: [{ id: "stale-key-match" }], total: 1 });
  await old;
  assert.equal(context.busy, true);
  assert.equal(context.results.length, 0);
  pending[1].resolve({ results: [{ id: "search-match" }], plan: { query_text: "synthetic query" }, total_candidates: 1, degraded: [], elapsed_ms: 1 });
  await current;
  assert.equal(context.results[0].id, "search-match");
  assert.equal(context.selection, null);
});

for (const outcome of ["success", "failure"]) test(`a stale collection page ${outcome} cannot replace the newly opened collection`, async () => {
  const pending = [];
  const context = {
    SEARCH_PAGE_SIZE: 24, activeId: "A", detail: { id: "A", items: [{ id: "A-1" }] },
    collectionRequestVersionRef: { current: 0 },
    setLoading(value) { context.loading = value; }, setError(value) { context.error = value; },
    setEditing() {}, setConfirmingDelete() {}, onOpen(value) { context.activeId = value; },
    setDetail(update) { context.detail = typeof update === "function" ? update(context.detail) : update; },
    api() { const request = deferred(); pending.push(request); return request.promise; },
  };
  homeFunctions(["loadMore", "openCollection"], context, "CollectionsView");
  const old = context.loadMore();
  context.openCollection("B");
  context.detail = { id: "B", items: [{ id: "B-1" }] };
  const current = context.loadMore();
  if (outcome === "success") pending[0].resolve({ id: "A", items: [{ id: "A-2" }] });
  else pending[0].reject(new Error("stale collection failure"));
  await old;
  assert.equal(context.detail.id, "B");
  assert.equal(context.detail.items.length, 1);
  assert.equal(context.loading, true);
  assert.equal(context.error, null);
  pending[1].resolve({ id: "B", items: [{ id: "B-2" }] });
  await current;
  assert.equal(context.detail.id, "B");
  assert.equal(context.detail.items.map(item => item.id).join(","), "B-1,B-2");
  assert.equal(context.loading, false);
});
