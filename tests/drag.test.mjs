import assert from "node:assert/strict";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { startSampleDrag } from "../desktop/drag.mjs";

const sampleId = "ab223344-1234-4444-a000-987654321abc";
const token = "a".repeat(32);
const origin = "http://127.0.0.1:3000";

async function fixture(t) {
  const base = await mkdtemp(path.join(os.tmpdir(), "resonant-drag-"));
  t.after(async () => {
    assert.equal(path.dirname(base), path.resolve(os.tmpdir()));
    await rm(base, { recursive: true, force: true });
  });
  const file = path.join(base, "🎧 copy [2].WAV");
  await writeFile(file, "fixture");
  const frame = { url: origin + "/search" };
  const drags = [];
  const sender = { mainFrame: frame, startDrag: item => drags.push(item) };
  const event = { sender, senderFrame: frame };
  const requests = [];
  const reply = (p = file, instance = token, status = 200) =>
    Response.json({ path: p }, { status, headers: { "X-Resonant-Instance": instance } });
  const options = {
    window: { webContents: sender, isDestroyed: () => false },
    allowedOrigin: origin, launchToken: token, icon: () => "icon",
    request: async (...args) => { requests.push(args); return reply(); },
  };
  return { options, event, drags, file, reply, requests };
}

test("native drag accepts a catalog ID and uses only the current verified copy", async t => {
  const { options, event, drags, file, requests } = await fixture(t);
  assert.equal(await startSampleDrag(event, sampleId, options), true);
  assert.equal(requests[0][0], `http://127.0.0.1:8765/api/samples/${sampleId}/drag-path`);
  assert.equal(requests[0][1].redirect, "error");
  assert.equal(requests[0][1].cache, "no-store");
  assert.deepEqual(drags, [{ file, icon: "icon" }]);
});

test("drag rejects raw paths, foreign frames and absent instance identity before lookup", async t => {
  const { options, event, drags, file, requests } = await fixture(t);
  for (const id of [file, "../other", "file:///sample.wav", sampleId + "?cache", null]) {
    assert.equal(await startSampleDrag(event, id, options), false);
  }
  assert.equal(await startSampleDrag(event, sampleId, { ...options, launchToken: undefined }), false);
  assert.equal(await startSampleDrag({ ...event, senderFrame: { ...event.senderFrame } }, sampleId, options), false);
  event.senderFrame.url = "http://127.0.0.1:3001/";
  assert.equal(await startSampleDrag(event, sampleId, options), false);
  assert.deepEqual(requests, []);
  assert.deepEqual(drags, []);
});

test("drag stops on a disappeared sample, another launch, non-file or navigation during lookup", async t => {
  const { options, event, drags, file, reply } = await fixture(t);
  const folder = file + ".wav";
  await mkdir(folder);
  const other = file + ".txt";
  await writeFile(other, "other");
  for (const request of [
    () => reply(file, "b".repeat(32)),
    () => reply(file, token, 404),
    () => reply(folder),
    () => reply(other),
    () => reply(file + ".missing.wav"),
    () => reply("relative.wav"),
    () => { throw new Error("service exited"); },
    () => { event.senderFrame.url = "about:blank"; return reply(); },
  ]) {
    assert.equal(await startSampleDrag(event, sampleId, { ...options, request }), false);
  }
  assert.deepEqual(drags, []);
});
