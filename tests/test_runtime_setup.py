import hashlib
from unittest.mock import Mock, patch

import pytest

from backend import clap_files
from scripts import prepare_runtime as runtime


@pytest.fixture
def model_cache(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"test weights").hexdigest()
    monkeypatch.setattr(clap_files, "FILES", {"fixture.bin": digest})
    path = tmp_path / "fixture.bin"
    monkeypatch.setattr(clap_files, "cached_snapshot", lambda model: tmp_path if path.is_file() else None)
    return path


def test_first_setup_downloads_pinned_model_and_offline_reuse_verifies(model_cache):
    def fetch(model):
        assert model == clap_files.MODEL_ID
        model_cache.write_bytes(b"test weights")

    with patch.object(clap_files, "download_snapshot", side_effect=fetch) as download:
        runtime.prepare_model(False)
        runtime.prepare_model(True)
        model_cache.write_bytes(b"tampered")
        with pytest.raises(RuntimeError, match="verification failed"):
            runtime.prepare_model(False)
        download.assert_called_once_with(clap_files.MODEL_ID)


def test_empty_offline_and_incomplete_online_caches_stop_setup(model_cache):
    with patch.object(clap_files, "download_snapshot") as download:
        with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE"):
            runtime.prepare_model(True)
        download.assert_not_called()
        with pytest.raises(RuntimeError, match="incomplete"):
            runtime.prepare_model(False)


@pytest.mark.parametrize("keep,offline,installed,requested,compatible", [
    (False, False, "2.13.0", "auto", False),
    (True, False, "2.13.0", "auto", True),
    (False, True, "2.13.0", "cuda", True),
    (False, False, "2.13.0", "cpu", True),
    (False, False, "2.13.0", "xpu", True),
    (False, False, "2.13.0+cu130", "auto", True),
])
def test_no_gpu_install_if_unavailable_or_unwanted(monkeypatch, keep, offline, installed, requested, compatible):
    monkeypatch.setenv("ML_DEVICE", requested)
    monkeypatch.setattr(runtime, "version", lambda name: installed)
    monkeypatch.setattr(runtime, "cuda_supported", lambda: compatible)
    with patch.object(runtime.subprocess, "run") as run:
        runtime.prepare_torch(keep, offline)
        run.assert_not_called()


def test_cuda_setup_only_changes_pinned_torch(monkeypatch):
    monkeypatch.setenv("ML_DEVICE", "auto")
    monkeypatch.setattr(runtime.sys, "prefix", str(runtime.ROOT / ".venv"))
    monkeypatch.setattr(runtime, "version", lambda name: "2.13.0")
    monkeypatch.setattr(runtime, "cuda_supported", lambda: True)
    run = Mock()
    monkeypatch.setattr(runtime.subprocess, "run", run)
    runtime.prepare_torch(False, False)
    install, check = run.call_args_list
    args, = install.args
    assert {"--isolated", "--only-binary=:all:", "--no-deps", "--require-hashes",
            "https://download.pytorch.org/whl/cu130"} <= set(args)
    assert args[-1] == str(runtime.ROOT / "scripts" / "torch-cu130-win-py312.txt")
    assert check.args[0][-1] == "check"
    assert install.kwargs["check"] and check.kwargs["check"]
