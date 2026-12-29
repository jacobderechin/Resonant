import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import vm from "node:vm";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";

const source = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const code = ts.transpileModule(source + "\nexport { SampleList, StemView, Waveform };", {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
}).outputText;
const page = { exports: {} };
vm.runInNewContext(code, { module: page, exports: page.exports, require: createRequire(import.meta.url) });
const { default: Home, SampleList, StemView, Waveform } = page.exports;
const render = (component, props) => renderToStaticMarkup(React.createElement(component, props));
const heights = html => [...html.matchAll(/height:([\d.]+)%/g)].map(match => Number(match[1]));

test("result rows show each sample's own peaks across the full preview", () => {
  const early = Array(160).fill(0);
  early[0] = 0.25;
  early[2] = 0.5;
  const late = Array(160).fill(0);
  late[159] = 1;
  const samples = [early, late, []].map((waveform, id) => ({ id: String(id), name: "fixture", waveform }));
  const html = render(SampleList, { samples });
  assert.deepEqual(heights(html), [50, ...Array(86).fill(0), 100]);
  assert.equal(html.match(/Waveform unavailable/g)?.length, 1);
});

test("short and silent previews preserve real levels, missing or invalid data has no bars", () => {
  assert.deepEqual(heights(render(Waveform, { values: [0, 0, 0.25, 0] })), [0, 0, 25, 0]);
  for (const values of [undefined, [], [1, NaN], [0, -1], [1.1]]) {
    const html = render(Waveform, { values });
    assert.match(html, /Waveform unavailable/);
    assert.deepEqual(heights(html), []);
  }
});

test("file pickers use enabled native controls and idle stems have no synthetic previews", () => {
  const stems = render(StemView, { mode: "similar" });
  assert.doesNotMatch(stems, /class="waveform|stem-waveform-bars/);
  for (const [html, name] of [[render(Home), "Choose reference audio"], [stems, "Choose a song"]]) {
    const input = html.match(/<input type="file"[^>]*>/)?.[0];
    assert.ok(input?.includes('aria-label="' + name + '"'));
    assert.doesNotMatch(input, /disabled|hidden|tabindex="-1"/i);
  }
  assert.match(render(StemView, { mode: "similar", busy: true }), /<input type="file"[^>]*disabled/);
});
