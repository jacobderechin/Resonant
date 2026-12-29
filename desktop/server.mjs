import { once } from "node:events";
import fs from "node:fs";
import { createServer, validateHeaderValue } from "node:http";
import { extname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { readinessMiddleware } from "./readiness.mjs";

const HOST = "127.0.0.1";
const CLIENT = fileURLToPath(new URL("../dist/client", import.meta.url));
const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".woff2": "font/woff2",
  ".svg": "image/svg+xml",
  ".png": "image/png",
};
const CSP = [
  "default-src 'none'",
  "base-uri 'none'",
  "frame-ancestors 'none'",
  "form-action 'none'",
  "script-src 'self'",
  "style-src 'self'",
  "style-src-attr 'unsafe-inline'",
  "img-src 'self' blob: data:",
  "font-src 'self'",
  "connect-src http://127.0.0.1:8765",
  "media-src http://127.0.0.1:8765 blob: data:",
].join("; ");

function regularEntry(path, directory = false) {
  const info = fs.lstatSync(path, { throwIfNoEntry: false });
  if (!info || info.isSymbolicLink()) return false;
  if (directory ? !info.isDirectory() : !info.isFile() || info.nlink !== 1) return false;
  return relative(path, fs.realpathSync.native(path)) === "";
}

function loadClient(root) {
  const files = new Map();
  const missingBuild = "Missing or invalid Resonant UI build. Run scripts/setup-desktop.ps1 before starting.";
  if (!regularEntry(root, true)) throw new Error(missingBuild);
  function add(name) {
    const path = join(root, name);
    if (regularEntry(path)) {
      files.set("/" + name, { body: fs.readFileSync(path), type: TYPES[extname(name)] });
    }
  }
  add("index.html");
  if (!files.has("/index.html")) throw new Error(missingBuild);
  files.set("/", files.get("/index.html"));
  add("favicon.svg");
  add("og.png");
  const assets = join(root, "assets");
  if (regularEntry(assets, true)) {
    for (const name of fs.readdirSync(assets)) {
      if (/^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*\.(?:js|css|woff2)$/.test(name)) add("assets/" + name);
    }
  }
  return files;
}

export async function startServer({ port = 3000, root = CLIENT, token = process.env.RESONANT_LAUNCH_TOKEN } = {}) {
  const files = loadClient(resolve(root));
  if (token) validateHeaderValue("X-Resonant-Instance", token);
  const identify = readinessMiddleware(token);
  const server = createServer({ joinDuplicateHeaders: true }, (request, response) => {
    response.setHeader("Content-Security-Policy", CSP);
    response.setHeader("X-Content-Type-Options", "nosniff");
    response.setHeader("Cross-Origin-Resource-Policy", "same-origin");
    response.setHeader("Referrer-Policy", "no-referrer");
    response.setHeader("Cache-Control", "no-store");
    const host = HOST + ":" + request.socket.localPort;
    const { origin } = request.headers;
    if (request.headers.host !== host || (origin !== undefined && origin !== "http://" + host)) {
      return response.writeHead(403).end();
    }
    if (request.method !== "GET" && request.method !== "HEAD") {
      return response.writeHead(405, { Allow: "GET, HEAD" }).end();
    }
    identify(request, response, () => {
      const file = files.get(request.url.split("?", 1)[0]);
      if (!file) return response.writeHead(404).end();
      response.setHeader("Content-Type", file.type);
      response.setHeader("Content-Length", file.body.length);
      response.end(request.method === "HEAD" ? undefined : file.body);
    });
  });
  server.listen({ host: HOST, port });
  await once(server, "listening");
  return server;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  await startServer();
}
