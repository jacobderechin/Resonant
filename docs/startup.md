# Setup and troubleshooting

## Setup help

Run these checks in PowerShell from the folder containing `start.ps1`.

```powershell
Get-Command ffmpeg, ffprobe, tar.exe
ffmpeg -version
ffprobe -version
. .\scripts\runtime.ps1
Assert-ResonantPython -Interpreter '.\.venv\Scripts\python.exe'
```

- **Python is missing or moved.** Use 64-bit CPython 3.12.16 or a newer 3.12
  patch. Check `py -3.12 --version`. If you use a standalone interpreter, set
  `$standalone` in the install block to its full `python.exe` path. Close
  Resonant, rename a broken `.venv` and repeat the
  [installation](../README.md#install). Leave `.data` in place.
- **FFmpeg or FFprobe is missing or outdated.** Put the folder containing
  both executables ahead of older copies on your `PATH`. Reopen PowerShell
  and repeat the checks before launching Resonant.
- **PowerShell blocks a script.** Review the downloaded scripts before running
  them. For a trusted copy, you can run the blocked script in a single process
  with `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-desktop.ps1`
  or `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\start.ps1`.
- **CUDA setup fails.** To keep the working CPU installation, run
  `.\scripts\setup-desktop.ps1 -KeepTorch`.

### Repair CLAP or HTDemucs

Close Resonant and check `.\logs.ps1 -Service api`. If a checksum failed,
move the damaged model file aside before retrying. Use the same Windows
account and data folder for setup and launch.

With the Python packages installed and internet access available, run
the following command to verify both models and download any missing files
without changing PyTorch.

```powershell
.\.venv\Scripts\python.exe -I -B scripts\prepare_runtime.py --keep-torch
```

If a Python package is missing, repeat the [installation](../README.md#install)
in a fresh `.venv`. Restart with `.\start.ps1`.

## Search or Add folder is unavailable

While CLAP loads, choose **Browse library** to preview existing samples,
edit metadata or organize collections. Search, imports and stem matching
become available automatically. If Resonant displays a model error, follow
the [repair steps](#repair-clap-or-htdemucs).

## Large folder scans

- In **Settings → Ingestion parallelism**, choose **Use recommended** to
  apply the suggested CPU worker count and CLAP batch size. The change
  takes effect on the next new or resumed scan.
- In **Settings → Linked folders**, choose **Resume** to continue a paused
  scan. Resonant reuses completed work, even after a restart.
- If a folder went offline, reconnect it and choose **Rescan**.
- While browsing during a scan, choose **Show latest** to see newly indexed
  samples after loading more results.

## Slow startup

Run these commands after a fresh launch to see elapsed times in milliseconds.

```powershell
.\logs.ps1 -Service startup
.\logs.ps1 -Service api | Select-String 'Startup '
```

The desktop log records when the window can appear (`ready_to_show`). The
API log records when the catalog opens (`library_ready`) and when search
becomes available (`model_ready`). First-time GPU setup can take longer.

## Local API

Other programs on your computer can access Resonant's local API. Use a
trusted Windows account and keep the API on loopback.

Use `GET /api/health?quick=true` to check `components.clap.status` without
waiting for the optional Ollama check. The status can change even when
`catalog_revision` stays the same.

| Status | What to do |
| --- | --- |
| `loading` | Wait before retrying. Model-dependent routes return HTTP 503 with `Retry-After: 1`. |
| `ready` | Submit searches, imports and other model-dependent requests. |
| `error` | Check `components.clap.error` and repair the model before restarting. |
