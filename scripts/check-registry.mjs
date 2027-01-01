import { createPublicKey, verify } from "node:crypto";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";

const keys = new Map([
  ["SHA256:DhQ8wR5APBvFHLF/+Tc+AYvPOdTpcIDqOhxsBHRwC7U", {
    der: "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEY6Ya7W++7aUPzvMTrezH6Ycx3c+HOKYCcNGybJZSCJq/fd7Qa8uuAKtdIkUQtQiEKERhAmE5lMMJhP8OkDOa2g==",
    until: Infinity,
  }],
  ["SHA256:jl3bwswu80PjjokCgh0o2w5c2U4LhQAE57gj9cz1kzA", {
    der: "MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAE1Olb3zMAFFxXKHiIkQO5cJ3Yhl5i6UPp+IhuteBJbuHcA5UogKo0EWtlWwW6KSaKoTNEYL7JlCQiVnkhBktUgg==",
    until: Date.parse("2025-01-29T00:00:00Z"),
  }],
]);

const lock = readFileSync("pnpm-lock.yaml", "utf8").replaceAll("\r", "");
const packages = lock.split("\npackages:\n")[1]?.split("\nsnapshots:\n")[0];
assert.ok(packages && !/\b(?:tarball:|file:|https?:|git\+|link:)/.test(lock), "Unexpected lock source");
const entries = [...packages.matchAll(/^ {2}'?((?:@[\w.-]+\/)?[\w.-]+)@([\w.+-]+)'?:\n {4}resolution: \{integrity: (sha512-[\w+/=]+)\}$/gm)];
assert.ok(entries.length && entries.length === packages.match(/^ {2}\S/gm)?.length, "Unsupported resolution");
const cutoff = Date.now() - 7 * 86400000;
// Security fixes reviewed 2027-01-01. Each exception expires when the original
// artifact turns seven days old. The signature and all other checks still apply.
const securityReleases = new Map([
  ["electron@45.8.3", {
    published: Date.parse("2026-12-30T00:15:16.708Z"),
    integrity: "sha512-Vw6IddBVwV6xCBpdLPOl7aPUUhLI7ZWbA7733YU1TXKj16d2tJ+5/6IsRA9K37Y9JtHNDE7NRn6ufcHYH8KrtA==",
  }],
  ["minimatch@11.0.25", {
    published: Date.parse("2026-12-25T21:29:13.651Z"),
    integrity: "sha512-Oru0C4Ixg+f5WOkcNlaA3a3ZSsLFuCcAlQ0WLA38XtPK55REJF5HwH2nU/c2uCwdDf4vpzrXsYQ/Bx4oigVlVA==",
  }],
]);
let signed = 0;
let provenance = 0;
const hooks = new Set(["preinstall", "install", "postinstall"]);
const pending = entries.slice();
async function worker() {
  while (pending.length) {
    const [, name, version, integrity] = pending.shift();
    const id = name + "@" + version;
    try {
      const response = await fetch("https://registry.npmjs.org/" + name.replace("/", "%2f"), {
        redirect: "error", signal: AbortSignal.timeout(30000),
      });
      assert.ok(response.ok, "Registry HTTP " + response.status);
      const data = await response.json();
      const manifest = data.versions[version];
      const published = Date.parse(data.time[version]);
      const reviewed = securityReleases.get(id);
      if (reviewed) {
        assert.equal(integrity, reviewed.integrity, "Security release digest mismatch");
        assert.equal(published, reviewed.published, "Security release publication date changed");
      }
      assert.ok(published <= cutoff || (reviewed && published <= Date.now()), "Missing date or inside release hold");
      assert.equal(manifest.name, name);
      assert.equal(manifest.version, version);
      assert.ok(!manifest.deprecated, "Deprecated package");
      assert.equal(manifest.dist.integrity, integrity, "Registry digest mismatch");
      assert.ok(manifest.dist.tarball.startsWith("https://registry.npmjs.org/"), "Unexpected tarball source");
      assert.ok(manifest.dist.signatures?.some(({keyid, sig}) => {
        const key = keys.get(keyid);
        if (!key || published >= key.until) return false;
        const publicKey = createPublicKey({key:Buffer.from(key.der, "base64"), type:"spki", format:"der"});
        return verify("sha256", Buffer.from(id + ":" + integrity), publicKey, Buffer.from(sig, "base64"));
      }), "Missing or invalid registry signature");
      signed++;
      if (manifest.dist.attestations?.provenance) provenance++;
      const scripts = Object.keys(manifest.scripts ?? {}).filter(k => hooks.has(k));
      if (id === "fsevents@2.3.3" && manifest.os?.join() === "darwin" &&
          process.platform === "win32" && scripts.join() === "install") {
        console.log(id, "macOS only, skipped on this host");
        continue;
      }
      assert.ok(!scripts.length, "Review lifecycle hooks " + scripts.join(", "));
    } catch (err) {
      console.error(id, err.message);
      process.exitCode = 1;
    }
  }
}

await Promise.all(Array.from({length: 5}, worker));
console.log(signed, "of", entries.length, "registry signatures verified.", provenance, "packages advertise provenance.");
