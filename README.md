# Resonant

Resonant is a Windows desktop app for finding and organizing audio samples.
It analyzes your library locally and leaves your original files untouched.

## Features

- **Search by sound.** Describe what you want, search by filename or drop in a
  reference clip to find similar or contrasting sounds.
- **Browse by key and tempo.** Filter by musical key and BPM, including
  half-time and double-time matches.
- **Explore the semantic map.** See how samples relate by timbre, envelope,
  space, source or musical role.
- **Match stems.** Choose a 10-second clip to find samples that match its
  vocals, drums, bass or other instruments.
- **Build collections.** Preview samples, mark favorites, save search results
  as collections and drag sounds into your DAW.

Resonant reads WAV, AIFF, FLAC, MP3, M4A, AAC and OGG files.

## Requirements

- Windows x64 with Windows PowerShell 5.1 and `tar.exe`
- 64-bit Python 3.12 with the `py` launcher
- FFmpeg and FFprobe on your `PATH`
- Internet access during setup

Setup installs Node.js, pnpm and Electron locally. It also downloads CLAP for
search and HTDemucs for stem separation (about 702 MB combined).

**A GPU is optional.** Both models run on CPU. On compatible NVIDIA systems,
setup downloads an additional 1.92 GB for GPU support. To use CPU only, add
`-KeepTorch` to the `setup-desktop.ps1` command below.

## Install

Clone the repository or download and extract the source from GitHub.
Open PowerShell in the folder containing `start.ps1` and run this block once.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    py -3.12 -m venv .venv
    if ($LASTEXITCODE) { throw 'Could not create the Python environment.' }

    $python = '.\.venv\Scripts\python.exe'
    & $python -I .\scripts\audit-python.py --locked
    if ($LASTEXITCODE) { throw 'Python lock verification failed.' }

    & $python -I -m pip --isolated install --index-url https://pypi.org/simple `
        --only-binary=:all: --require-hashes -r .\requirements-win-py312.lock
    if ($LASTEXITCODE) { throw 'Python installation failed.' }

    & $python -I -m pip check
    if ($LASTEXITCODE) { throw 'Python dependencies are inconsistent.' }
    & $python -I .\scripts\audit-python.py
    if ($LASTEXITCODE) { throw 'Python advisory check failed.' }

    .\scripts\setup-desktop.ps1
}
```

If a check fails, see [Setup help](docs/startup.md#setup-help).

## Start Resonant

To launch the app, run this command from the same folder.

```powershell
.\start.ps1
```

1. Once CLAP finishes loading, choose **Add folder** and select your sample
   folder. Resonant scans subfolders automatically and watches for changes.
2. As samples appear, try searching for “dusty kick” or drop a clip into the
   search box. Choose **Search library**.
3. Preview a result, mark it as a favorite or drag it into your DAW.

## Local data and privacy

Your samples and reference clips stay on your computer. Before upgrading,
close Resonant and back up `.data` to keep your catalog, favorites, collections
and imported files. Back up linked sample folders separately.
