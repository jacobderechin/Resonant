# Dependency updates for Windows x64

Use the [install instructions](../README.md#install) for normal setup. This
procedure is for reviewing new releases. Work on a clean copy without personal
files, credentials, caches, models or a running instance. Do not run an older
lockfile to investigate its advisories. Read the lockfile and release metadata
first.

## Review the release before downloading code

1. Check official release notes and security notices, package ownership, recent
   publishing changes and supported versions. Treat a new maintainer, missing
   provenance, an unexpected URL or a newly introduced install script as a
   reason to stop and investigate. Keep a copy of the previous manifests.
2. Hold application dependencies for at least seven days. Review exact versions,
   overrides and lockfile changes, including optional and platform packages.
   Do not relax the hold or suppress advisories to obtain a green build.
3. Obtain digests independently of the downloaded artifact. A valid registry
   signature binds the name, version and integrity value. It cannot rule out
   compromised publisher accounts or malicious content. Inspect the source diff,
   lifecycle hooks, native binaries and provenance for newly introduced code.
4. Use a disposable low-privilege environment for the first build. Keep
   installation separate from build and runtime execution. Registry metadata
   checks contact public services and disclose package names and versions.
   Missing metadata, timeouts and signature failures require investigation.

## Security review on January 1, 2027

The Windows launcher keeps Node.js 24.24.0. The optional Node 26 engine
minimum is 26.15.1 for the [JSON.parse fix](https://nodejs.org/en/blog/vulnerability/december-2026-json-parse-vulnerability).
Python requires a 64-bit 3.12 build at least as recent as 3.12.16. Revisit
the [pending CPython security fixes](https://docs.python.org/3.12/whatsnew/changelog.html#python-next)
when the next 3.12 patch ships. The Python security pins include pip 26.3.1.

Three security releases were expedited after checking registry signatures,
package integrity, publishing metadata and lifecycle hooks.

- [Electron 45.8.3](https://releases.electronjs.org/release/v45.8.3) includes
  Chromium 156.0.8078.159, additional security backports and Node 24.24.0.
- [pnpm 11.29.2](https://github.com/pnpm/pnpm/releases/tag/v11.29.2) updates
  the bundled tar and minimatch packages and restricts a revoked release key.
  The bootstrap script verifies its SHA-512 and the launcher checks both CLI files.
- [minimatch 11.0.25](https://github.com/advisories/GHSA-p9q2-3w37-w9wr)
  and [nonrecursive-glob-match 1.1.13](https://github.com/advisories/GHSA-69rp-mmxg-f33g)
  address the lint dependencies. The latter already met the seven-day hold.

The two early npm lock entries are restricted to exact versions in the
workspace and exact publication times and SHA-512 digests in the registry
check. Their normal seven-day holds end on January 1 at 21:29 UTC for
minimatch and January 6 at 00:15 UTC for Electron. Remove these two entries
and their matching checks after the hold. No advisory is suppressed.

## Node.js, pnpm and Electron

Use [Node security releases](https://nodejs.org/en/blog/vulnerability/december-2026-security-releases),
[official Node checksums](https://nodejs.org/dist/v24.24.0/SHASUMS256.txt),
[pnpm releases](https://github.com/pnpm/pnpm/releases/tag/v11.29.2) and
[Electron releases](https://releases.electronjs.org/release/v45.8.3).
Record any expedited bootstrap security update and its review date.

- Keep `.node-version`, `package.json` and [runtime.ps1](../scripts/runtime.ps1)
  synchronized. Review the Windows x64 Node SHA-256 and OpenJS Authenticode
  signature. Compare pnpm's official registry signature and SHA-512 integrity,
  then pin SHA-256 for its entry point and the extracted CLI bundle.
  [Bootstrap](../scripts/bootstrap-tools.ps1) installs into `.tools` only.
- For Electron, inspect the Windows x64 ZIP digest in the signed npm package
  against the corresponding GitHub release asset. Pin the reviewed ZIP and
  executable hashes. Review the embedded Node and Chromium versions independently.
  [Runtime preparation](../scripts/prepare-electron.ps1) checks the versions
  and package checksum before extracting into a staging directory.
- Keep `.tools` private and writable only by a trusted account. An executable
  check on launch does not revalidate every extracted DLL or resource. Recreate
  the tools in a clean source directory if local modification is suspected.
  Do not use an unverified mirror, global npm installer or automatic update command.

## JavaScript candidates

Edit exact manifest versions first. Keep React and React DOM aligned. Review
[workspace overrides](../pnpm-workspace.yaml) for stale or newly incompatible
ranges. In a clean project copy with the updated manifest, resolve metadata only.

```powershell
.\scripts\bootstrap-tools.ps1
. .\scripts\runtime.ps1
Invoke-ResonantPnpm install --lockfile-only --ignore-scripts --no-frozen-lockfile
& $ResonantNode scripts/check-registry.mjs
if ($LASTEXITCODE) { throw 'Registry verification failed' }
Invoke-ResonantPnpm audit
```

Compare the new lock with the previous one. Confirm the dependency paths and
the reason for every override. [check-registry.mjs](../scripts/check-registry.mjs)
accepts the registry-only lock format used here, checks pinned npm ECDSA keys,
SHA-512, release age and deprecations, and flags install hooks. The sole hook
exception is the macOS-only optional file watcher on Windows. No install
scripts are enabled. The provenance count reports advertised attestations.
It does not verify their contents. Review any signing-key rotation independently.

Review the [dependency tests](../tests/dependency-security.test.mjs) before
running `.\scripts\setup-desktop.ps1`. Setup repeats registry checks, uses
the frozen lock, prepares Electron and builds the client.

## Python candidates

Use dedicated virtual environments. Keep exact direct pins in
[requirements.txt](../requirements.txt). Review wheel metadata and hashes
before installing changed packages. Check supported Python and platform tags,
yanked files, entry points, startup hooks such as `.pth` files, native payloads
and wheel `RECORD` digests. Avoid source builds and unreviewed extras.

For the 14 security and model dependency pins, maintain [python-security.txt](../scripts/python-security.txt)
with hashes for both supported Windows interpreter tags. To update only these
pins in an existing dedicated environment after review, use the following.

```powershell
.\.venv\Scripts\python.exe -I -m pip --isolated install --only-binary=:all: --no-deps --require-hashes --uploaded-prior-to=P7D -r scripts\python-security.txt
.\.venv\Scripts\python.exe -I -m pip check
.\.venv\Scripts\python.exe -I scripts\audit-python.py
```

Generate a candidate **only from a clean, reviewed Windows x64 Python 3.12 CPU
environment** with the intended complete dependency set. The generator uses
installed names and versions and reads PyPI metadata. It does not download
wheels or establish the integrity of an existing installation.

```powershell
.\.venv\Scripts\python.exe -I scripts\lock-python.py candidate.lock
```

Inspect every change before replacing `requirements-win-py312.lock`. Check the
candidate against each wheel's published SHA-256. Use the project interpreter to run `scripts\audit-python.py --locked`.
Follow the README's hash-enforced
install in a fresh virtual environment. Do not substitute a CPU lock for a
GPU build. Validate each accelerator's vendor artifact separately. A PyTorch
local build is checked against its public base version on PyPI. An advisory
scan and `pip check` cover different failure modes.

### Standard Windows CUDA build

The [runtime setup](../scripts/prepare_runtime.py) checks the system driver,
the first visible device and the installed PyTorch version. It requires
CUDA driver API 13.0 or newer and compute capability 7.5 or newer for
automatic installation. The [wheel pin](../scripts/torch-cu130-win-py312.txt)
covers only CPython 3.12 on Windows x64. The CPU lock supplies the dependencies.

For updates, compare the exact filename and SHA-256 with the
[official CUDA 13 wheel index](https://download.pytorch.org/whl/cu130/torch/).
Review the [driver requirements](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html),
supported architectures, archive contents, RECORD and dependency metadata.
Keep the public release in sync with both Python manifests. Install with
`--only-binary=:all: --no-deps --require-hashes` in a disposable environment.
Check CLAP output on both devices and with CUDA hidden. Verify that a CPU-only
machine keeps the base install. Recheck compatibility before changing the
version or device detection rules.

## Model updates

- Review upstream model ownership, source, license and exact commit before
  changing a model. Verify file digests against the pinned revision. Reject
  unexpected files, executable model code or unreviewed serialization formats.
- For [HTDemucs](../backend/stem_worker.py), keep the safetensors file,
  length, digest, source order and fixed architecture together. Confirm the
  state dictionary matches strictly. Only [runtime setup](../scripts/prepare_runtime.py)
  downloads this file. Test a clean install, a partial file, a changed byte,
  missing offline weights, redirect rejection and offline reuse. Confirm the
  first stem job runs without a network request or prompt. Never enable a fallback loader.
- For [CLAP](../backend/clap_files.py), update the complete revision, file
  allowlist and all SHA-256 digests together. Check cache discovery, local
  weights-only loading, compatible embeddings and reindexing. A change to
  embedding semantics needs a new index version.

## Verify the release candidate

```powershell
.\scripts\audit-dependencies.ps1
.\scripts\audit-dependencies.ps1 -Verify
```

The first command checks the JavaScript lock, Python CPU lock and installed
environment. The second also runs desktop setup with `-KeepTorch`, verifies
CLAP and HTDemucs, then runs TypeScript, lint, client tests and isolated CPU
backend tests.

- Follow the [installation instructions](../README.md#install) on a fresh
  Windows profile with empty package caches. Test CPU-only and GPU setups.
- Test an upgrade on a copy of an existing catalog. Check that edits,
  favorites and collections survive the upgrade.
- Check folder selection, audio playback, reference search, stem matching,
  clipboard access and dragging a result into a DAW. Verify that a second
  launch reuses the services and closing the window stops them.

## Source distribution

For a manual GitHub upload, check the file list before committing.

- Include `app/`, `backend/`, `desktop/`, `public/`, `scripts/`, `tests/` and `docs/`.
- Include `README.md`, `.env.example`, `.gitignore`, `.node-version`, `package.json`,
  `pnpm-lock.yaml`, `pnpm-workspace.yaml`, `requirements.txt`, `requirements-win-py312.lock`,
  `start.ps1`, `stop.ps1`, `logs.ps1`, `eslint.config.mjs`, `tsconfig.json` and `vite.config.ts`.
- Check that GitHub includes the dotfiles listed above. Leave out local data,
  secrets, installed tools, dependencies, build output, logs, benchmarks,
  symlinks, junctions and caches such as `.vinext/` and `__pycache__/`.
  Keep `.data/` on your machine.
