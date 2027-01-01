import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = file => readFileSync(new URL("../" + file, import.meta.url), "utf8").replaceAll("\r", "");
const project = JSON.parse(read("package.json"));
const lock = read("pnpm-lock.yaml");
const policy = read("pnpm-workspace.yaml");
const runtime = read("scripts/runtime.ps1");

test("the client has no server-components stack or formerly patched parser dependencies", () => {
  const packages = lock.split("\npackages:\n")[1].split("\nsnapshots:\n")[0];
  assert.doesNotMatch(packages, /^ {2}'?(?:vinext|next|react-server-dom-\S+|@vitejs\/plugin-rsc|image-size|braces)@/m);
  assert.doesNotMatch(lock, /\b(?:patchedDependencies:|tarball:|file:|https?:|git\+|link:)/);
  const records = packages.split(/^ {2}(?=\S)/m).slice(1);
  assert.ok(records.length > 0);
  for (const record of records) {
    assert.match(record, /^[^\n]+\n {4}resolution: \{integrity: sha512-[\w+/]{86}==\}\n/);
  }
});

test("direct dependencies are pinned and the supply-chain checks remain enabled", () => {
  for (const [name, version] of Object.entries({ ...project.dependencies, ...project.devDependencies })) {
    assert.match(version, /^\d+\.\d+\.\d+$/, name);
  }
  assert.equal(project.dependencies.react, project.dependencies["react-dom"]);
  for (const field of [
    "minimumReleaseAge: 10080", "trustPolicy: no-downgrade", "blockExoticSubdeps: true",
    "verifyDepsBeforeRun: error", "ignoreScripts: true", "strictDepBuilds: true",
    "engineStrict: true", "registry: https://registry.npmjs.org/",
  ]) assert.ok(policy.split("\n").includes(field), field);
  assert.doesNotMatch(policy, /ignoreGhsas|ignoreCves|trustPolicyExclude/i);
  const reviewed = "minimumReleaseAgeExclude:\n  - electron@45.8.3\n  - minimatch@11.0.25\n";
  assert.doesNotMatch(policy.replace(reviewed, ""), /minimumReleaseAgeExclude|^\s*-/im);
  assert.equal(project.engines.node, "^24.24.0 || ^26.15.1");
  assert.match(read("scripts/setup-desktop.ps1"), /install --frozen-lockfile --ignore-scripts/);
});

test("the reviewed security releases are bound to their signed lockfile digests", () => {
  const verifier = read("scripts/check-registry.mjs");
  for (const id of ["electron@45.8.3", "minimatch@11.0.25"]) {
    const digest = lock.split("\n  " + id + ":\n    resolution: {integrity: ")[1]?.split("}")[0];
    assert.ok(digest && verifier.includes('integrity: "' + digest + '"'), id);
  }
  assert.ok(lock.includes("'@isaacs/nonrecursive-glob-match@1.1.13':"));
});

test("setup, startup and audits check the Python interpreter", () => {
  for (const file of ["scripts/setup-desktop.ps1", "start.ps1", "scripts/audit-dependencies.ps1"]) {
    assert.ok(read(file).includes("Assert-ResonantPython"), file);
  }
});

test("the tool pins agree with the manifest and the installed Electron archive metadata", () => {
  const electron = project.devDependencies.electron;
  const checksums = JSON.parse(read("node_modules/electron/checksums.json"));
  assert.equal(JSON.parse(read("node_modules/electron/package.json")).version, electron);
  assert.ok(runtime.includes("$ResonantElectronVersion = '" + electron + "'"));
  const digest = checksums["electron-v" + electron + "-win32-x64.zip"];
  assert.match(digest, /^[a-f0-9]{64}$/);
  assert.ok(runtime.includes("$ResonantElectronArchiveHash = '" + digest + "'"));
  const node = read(".node-version").trim();
  assert.ok(project.engines.node.includes("^" + node));
  assert.ok(runtime.includes("$ResonantNodeVersion = '" + node + "'"));
  assert.ok(runtime.includes("$ResonantPnpmVersion = '" + project.packageManager.split("@")[1] + "'"));
});
