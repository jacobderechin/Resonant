from __future__ import annotations

import argparse
import ctypes
from importlib.metadata import version
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import clap_files, stem_worker
from backend.config import get_settings


STEM_URL = (
    "https://huggingface.co/adefossez/HTDemucs/resolve/"
    f"{stem_worker.REVISION}/{stem_worker.WEIGHT_NAME}"
)


class _HubRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urlsplit(newurl)
        host = dest.hostname or ""
        if (dest.scheme != "https" or dest.username is not None or dest.port not in (443, None)
                or not (host == "huggingface.co" or host.endswith((".hf.co", ".huggingface.co")))):
            raise RuntimeError("Unexpected stem model download location")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def prepare_stem_model(offline: bool) -> None:
    if not stem_worker.dependencies_installed():
        raise RuntimeError("Install the required Demucs and safetensors Python packages as described in README.md.")
    path = stem_worker.weights_path(get_settings().data_dir)
    if path.is_symlink() or path.exists():
        try:
            stem_worker.verified_weights(path)
        except (OSError, RuntimeError) as exc:
            raise RuntimeError(f"{exc} Check {path}.") from exc
    else:
        if offline:
            raise RuntimeError(
                f"Required HTDemucs weights are missing at {path}. "
                "Set HF_HUB_OFFLINE=0 and repeat setup online."
            )
        print("Downloading required HTDemucs weights from Hugging Face (84 MB).", flush=True)
        opener = build_opener(ProxyHandler({}), _HubRedirects())
        with opener.open(STEM_URL, timeout=60) as response:
            blob = stem_worker.verify_bytes(response.read(stem_worker.WEIGHT_SIZE + 1))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
        candidate = Path(tmp.name)
        try:
            with tmp:
                tmp.write(blob)
            candidate.replace(path)
        finally:
            candidate.unlink(missing_ok=True)
    print(f"Verified HTDemucs at revision {stem_worker.REVISION[:12]}.")


def prepare_model(offline: bool) -> None:
    model_id = clap_files.MODEL_ID
    directory = clap_files.cached_snapshot(model_id)
    if directory is None:
        if offline:
            raise RuntimeError(
                "Required CLAP files are missing. Set HF_HUB_OFFLINE=0 and repeat setup online."
            )
        print(f"Downloading required {model_id} weights and configuration from Hugging Face.", flush=True)
        clap_files.download_snapshot(model_id)
        directory = clap_files.cached_snapshot(model_id)
    if directory is None:
        raise RuntimeError("The required CLAP download is incomplete. Repeat setup.")
    try:
        clap_files.verify_snapshot(directory)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"{exc} Check the cache at {directory}. Move damaged files aside and rerun setup."
        ) from exc
    print(f"Verified {model_id} at revision {clap_files.REVISION[:12]}.")


def cuda_supported() -> bool:
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
        return False
    if ctypes.sizeof(ctypes.c_void_p) != 8 or os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
        return False
    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        api, count, device, major, minor = (ctypes.c_int() for _ in range(5))
        if driver.cuInit(0) or driver.cuDriverGetVersion(ctypes.byref(api)) or api.value < 13000:
            return False
        if driver.cuDeviceGetCount(ctypes.byref(count)) or count.value < 1:
            return False
        if driver.cuDeviceGet(ctypes.byref(device), 0):
            return False
        if driver.cuDeviceComputeCapability(ctypes.byref(major), ctypes.byref(minor), device):
            return False
        return (major.value, minor.value) >= (7, 5)
    except (AttributeError, OSError):
        return False


def prepare_torch(keep_torch: bool, offline: bool) -> None:
    installed = version("torch")
    requested = os.environ.get("ML_DEVICE", "auto").strip().lower()
    if (keep_torch or offline or installed != "2.13.0"
            or requested not in {"auto", "cuda"} or not cuda_supported()):
        print(f"Keeping PyTorch {installed}. Resonant selects the available device at startup.")
        return
    if Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the project .venv for CUDA setup.")
    print("Compatible NVIDIA GPU detected. Installing the verified CUDA 13 PyTorch wheel (1.92 GB).",
          flush=True)
    subprocess.run([
        sys.executable, "-I", "-B", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "install", "--index-url", "https://download.pytorch.org/whl/cu130", "--only-binary=:all:",
        "--no-deps", "--require-hashes", "-r", str(ROOT / "scripts" / "torch-cu130-win-py312.txt"),
    ], check=True)
    subprocess.run([sys.executable, "-I", "-B", "-m", "pip", "--isolated",
                    "--disable-pip-version-check", "check"], check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep-torch", action="store_true")
    args = parser.parse_args()
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {"1", "on", "yes", "true"}
    prepare_model(offline)
    prepare_stem_model(offline)
    prepare_torch(args.keep_torch, offline)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError:
        sys.exit("CUDA setup failed. Check the error above. To keep a working CPU install, "
                 r"run .\scripts\setup-desktop.ps1 -KeepTorch.")
    except Exception as error:
        sys.exit(f"Runtime setup failed. {error}")
