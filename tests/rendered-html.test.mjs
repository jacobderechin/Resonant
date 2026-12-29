import assert from "node:assert/strict";
import { once } from "node:events";
import fs, { mkdirSync, mkdtempSync, readFileSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { request } from "node:http";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import vm from "node:vm";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import ts from "typescript";
import { startServer } from "../desktop/server.mjs";

async function launch(t, root) {
  const server = await startServer({ root, port: 0, token: "synthetic-instance" });
  t.after(() => new Promise((resolve, reject) => server.close(error => error ? reject(error) : resolve())));
  const { address, port } = server.address();
  assert.equal(address, "127.0.0.1");
  async function read(path, headers = {}, method = "GET") {
    const req = request({ host: address, port, path, method, headers, agent: false });
    req.end();
    const [response] = await once(req, "response");
    const chunks = [];
    for await (const chunk of response) chunks.push(chunk);
    return { status: response.statusCode, headers: response.headers, body: Buffer.concat(chunks) };
  }
  return { read, origin: "http://" + address + ":" + port };
}

function fixture(t) {
  const parent = realpathSync.native(tmpdir());
  const dir = mkdtempSync(join(parent, "resonant-client-"));
  t.after(() => {
    assert.equal(dirname(dir), parent);
    rmSync(dir, { recursive: true, force: true });
  });
  const root = join(dir, "client");
  mkdirSync(root);
  writeFileSync(join(root, "index.html"), "<div id='root'></div>");
  return { dir, root };
}

test("serves the Vite build and its module, styles, icon and cover image", async t => {
  const { read, origin } = await launch(t);
  const { status, headers, body } = await read("/");
  assert.equal(status, 200);
  assert.match(headers["content-type"], /^text\/html\b/i);
  const html = body.toString();
  assert.match(html, /<title>Resonant . Local Sample Intelligence<\/title>/i);
  assert.match(html, /<div id="root"><\/div>/);
  const script = html.match(/<script[^>]+type="module"[^>]+src="(\/assets\/[^"]+\.js)"/);
  const stylesheet = html.match(/<link[^>]+href="(\/assets\/[^"]+\.css)"/);
  assert.ok(script, "built page must reference a local module");
  assert.ok(stylesheet, "built page must reference local styles");
  for (const [path, type] of [
    [script[1], "text/javascript"], [stylesheet[1], "text/css"],
    ["/favicon.svg", "image/svg+xml"], ["/og.png", "image/png"],
  ]) {
    const file = await read(path, { origin });
    assert.equal(file.status, 200, path);
    assert.ok(file.body.length > 0, path);
    assert.equal(file.headers["content-type"].split(";")[0], type);
    assert.equal(file.headers["x-content-type-options"], "nosniff");
  }
});

test("restricts the client to local resources and keeps readiness metadata separate", async t => {
  const { root } = fixture(t);
  mkdirSync(join(root, "assets"));
  writeFileSync(join(root, "assets", "font-1.woff2"), "fixture font");
  const { read } = await launch(t, root);
  const page = await read("/index.html");
  assert.equal(page.status, 200);
  assert.equal(page.headers["x-resonant-instance"], undefined);
  const policy = page.headers["content-security-policy"].split("; ");
  for (const directive of [
    "default-src 'none'", "script-src 'self'", "font-src 'self'", "style-src-attr 'unsafe-inline'",
    "frame-ancestors 'none'", "connect-src http://127.0.0.1:8765", "media-src http://127.0.0.1:8765 blob: data:",
  ]) assert.ok(policy.includes(directive), directive);
  const font = await read("/assets/font-1.woff2", {}, "HEAD");
  assert.equal(font.headers["content-type"], "font/woff2");
  assert.equal(font.body.length, 0);
  assert.equal(Number(font.headers["content-length"]), "fixture font".length);
  const ready = await read("/__resonant/instance");
  assert.equal(ready.status, 200);
  assert.equal(ready.headers["x-resonant-instance"], "synthetic-instance");
  assert.equal(ready.headers["cache-control"], "no-store");
  assert.deepEqual(JSON.parse(ready.body), { service: "resonant-ui", protocol: 1 });
  for (const headers of [{ host: "untrusted.invalid" }, { origin: "null" }, { origin: "http://127.0.0.1:8765" }]) {
    for (const path of ["/", "/__resonant/instance"]) {
      const rejected = await read(path, headers);
      assert.equal(rejected.status, 403);
      assert.equal(rejected.headers["x-resonant-instance"], undefined);
    }
  }
  assert.equal((await read("/", {}, "POST")).status, 405);
});

test("only serves approved files from the startup build", async t => {
  const { dir, root } = fixture(t);
  mkdirSync(join(root, "assets"));
  writeFileSync(join(root, "extra.js"), "not a client asset");
  writeFileSync(join(root, "assets", "extra.js.map"), "source map");
  writeFileSync(join(dir, "outside.js"), "outside the client");
  const { read } = await launch(t, root);
  writeFileSync(join(root, "assets", "late.js"), "added after startup");
  for (const path of [
    "/extra.js", "/assets/extra.js.map", "/assets/late.js",
    "/assets/../index.html", "/assets/%2e%2e/index.html", "/../outside.js",
    "/@vite/client", "/app/page.tsx", "/.data/catalog.sqlite3", "/desktop/main.mjs",
  ]) {
    const result = await read(path);
    assert.equal(result.status, 404, path);
    assert.equal(result.body.length, 0, path);
  }
});

test("rejects hard links, symbolic links and assets with a different real path", async t => {
  const { dir, root } = fixture(t);
  const assets = join(root, "assets");
  mkdirSync(assets);
  const names = ["normal.js", "hard.js", "symbolic.js", "redirect.js"];
  for (const name of names) writeFileSync(join(assets, name), "fixture");
  const stat = fs.lstatSync;
  const realPath = fs.realpathSync.native;
  t.mock.method(fs, "lstatSync", (path, options) => {
    const info = stat(path, options);
    if (path === join(assets, "hard.js")) info.nlink = 2;
    if (path === join(assets, "symbolic.js")) info.isSymbolicLink = () => true;
    return info;
  });
  t.mock.method(fs.realpathSync, "native", (path, options) =>
    path === join(assets, "redirect.js") ? join(dir, "outside.js") : realPath(path, options));
  const { read } = await launch(t, root);
  assert.equal((await read("/assets/normal.js")).status, 200);
  for (const name of names.slice(1)) assert.equal((await read("/assets/" + name)).status, 404, name);
});

test("renders the initial Resonant application shell independently of the static entry", () => {
  const source = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
  const compiled = ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  const exports = {};
  vm.runInNewContext(compiled, { exports, require: createRequire(import.meta.url) });
  const html = renderToStaticMarkup(React.createElement(exports.default));
  assert.match(html, /RESONANT/);
  assert.match(html, /Search less/);
  assert.match(html, /Local-first sample intelligence/i);
  assert.doesNotMatch(html, /Your sounds, finally searchable/i);
  assert.doesNotMatch(html, /Recently indexed/i);
  assert.match(html, /<details class="advanced-options"><summary>Advanced options<\/summary>/i);
  assert.doesNotMatch(html, /<details class="advanced-options" open/i);
  assert.match(html, /aria-label="Key matching"/i);
  assert.match(html, />Exact key</i);
  assert.doesNotMatch(html, /codex-preview|Your site is taking shape/);
});
