from fractions import Fraction
import hashlib
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.request import Request

import pytest

from backend import stem_worker as worker
from scripts import prepare_runtime as runtime


WEIGHTS = b"small synthetic checkpoint"
CORRUPT = b"!" + WEIGHTS[1:]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("SAMPLE_LIBRARY_DATA", str(tmp_path))
    monkeypatch.setattr(worker, "WEIGHT_SIZE", len(WEIGHTS))
    monkeypatch.setattr(worker, "WEIGHT_SHA256", hashlib.sha256(WEIGHTS).hexdigest())
    opener = Mock()
    monkeypatch.setattr(runtime, "build_opener", opener)
    return worker.weights_path(tmp_path), opener


@pytest.mark.parametrize("offline", ["1", "True", "ON", " yes "])
def test_missing_model_requires_online_setup(cache, monkeypatch, offline):
    path, opener = cache
    monkeypatch.setenv("HF_HUB_OFFLINE", offline)
    monkeypatch.setattr(sys, "argv", ["prepare_runtime.py", "--keep-torch"])
    monkeypatch.setattr(runtime, "prepare_model", Mock())
    with pytest.raises(RuntimeError, match="HTDemucs.*missing.*HF_HUB_OFFLINE"):
        runtime.main()
    monkeypatch.delenv("HF_HUB_OFFLINE")
    with pytest.raises(RuntimeError, match="missing.*setup"):
        worker.verified_weights(path)
    opener.assert_not_called()
    assert not path.exists()


def test_setup_requires_python_dependencies(cache, monkeypatch):
    path, opener = cache
    monkeypatch.setattr(worker, "dependencies_installed", lambda: False)
    with pytest.raises(RuntimeError, match="Demucs and safetensors"):
        runtime.prepare_stem_model(False)
    opener.assert_not_called()
    assert not path.exists()


def test_linked_cache_is_never_used_or_overwritten(cache, monkeypatch):
    path, opener = cache
    monkeypatch.setattr(Path, "is_symlink", lambda self: self == path)
    with pytest.raises(RuntimeError, match="linked"):
        runtime.prepare_stem_model(False)
    with pytest.raises(RuntimeError, match="linked"):
        worker.verified_weights(path)
    opener.assert_not_called()


def test_cached_weights_are_reverified_without_implicit_repair(cache, monkeypatch):
    path, opener = cache
    path.parent.mkdir(parents=True)
    path.write_bytes(WEIGHTS)
    monkeypatch.setenv("HF_HUB_OFFLINE", "yes")
    runtime.prepare_stem_model(True)
    assert worker.verified_weights(path) == WEIGHTS
    monkeypatch.delenv("HF_HUB_OFFLINE")
    for damaged in (CORRUPT, WEIGHTS[:-1], WEIGHTS + b"!"):
        path.write_bytes(damaged)
        with pytest.raises(RuntimeError, match="verification failed"):
            runtime.prepare_stem_model(False)
        with pytest.raises(RuntimeError, match="verification failed"):
            worker.verified_weights(path)
        assert path.read_bytes() == damaged
    opener.assert_not_called()


@pytest.mark.parametrize("download", [b"", WEIGHTS[:-1], CORRUPT, WEIGHTS + b"!"])
def test_invalid_download_is_never_published(cache, download):
    path, opener = cache
    opener.return_value.open.return_value = BytesIO(download)
    with pytest.raises(RuntimeError, match="verification failed"):
        runtime.prepare_stem_model(False)
    assert not path.exists()
    assert not list(path.parent.glob("*"))


def test_verified_download_is_published_atomically_and_reused(cache, monkeypatch):
    path, opener = cache
    opener.return_value.open.return_value = BytesIO(WEIGHTS)
    replace = Path.replace
    published = []

    def observe_replace(candidate, target):
        assert candidate.parent == path.parent
        assert target == path and not path.exists()
        assert candidate.read_bytes() == WEIGHTS
        published.append(candidate)
        return replace(candidate, target)

    monkeypatch.setattr(Path, "replace", observe_replace)
    monkeypatch.setattr(sys, "argv", ["prepare_runtime.py", "--keep-torch"])
    monkeypatch.setattr(runtime, "prepare_model", Mock())
    monkeypatch.setattr(runtime, "prepare_torch", Mock())
    runtime.main()
    runtime.prepare_torch.assert_called_once_with(True, False)
    assert len(published) == 1
    assert list(path.parent.iterdir()) == [path]
    runtime.prepare_stem_model(False)
    assert worker.verified_weights(path) == WEIGHTS
    proxy, redirects = opener.call_args.args
    assert proxy.proxies == {}
    assert isinstance(redirects, runtime._HubRedirects)
    assert f"/resolve/{worker.REVISION}/{worker.WEIGHT_NAME}" in runtime.STEM_URL
    opener.return_value.open.assert_called_once_with(runtime.STEM_URL, timeout=60)


def test_interrupted_publication_leaves_no_partial_model(cache, monkeypatch):
    path, opener = cache
    opener.return_value.open.return_value = BytesIO(WEIGHTS)
    monkeypatch.setattr(Path, "replace", Mock(side_effect=PermissionError("cache busy")))
    with pytest.raises(PermissionError, match="cache busy"):
        runtime.prepare_stem_model(False)
    assert list(path.parent.iterdir()) == []


@pytest.mark.parametrize("destination", [
    "http://huggingface.co/weights",
    "https://huggingface.co.example/weights",
    "https://example.org/weights",
    "https://user@huggingface.co/weights",
    "https://huggingface.co:444/weights",
    "file:///weights",
])
def test_download_rejects_untrusted_redirects(destination):
    with pytest.raises(RuntimeError, match="Unexpected stem model download location"):
        runtime._HubRedirects().redirect_request(Request(runtime.STEM_URL), None, 302, "", {}, destination)


def test_hub_storage_redirect_is_allowed():
    destination = "https://cas-bridge.xethub.hf.co/weights"
    request = runtime._HubRedirects().redirect_request(
        Request(runtime.STEM_URL), None, 302, "", {}, destination
    )
    assert request.full_url == destination


def test_bad_cache_is_rejected_before_model_construction(cache, monkeypatch, tmp_path):
    path, opener = cache
    path.parent.mkdir(parents=True)
    path.write_bytes(CORRUPT)
    build = Mock()
    apply = Mock()
    monkeypatch.setattr(worker, "build_model", build)
    monkeypatch.setitem(sys.modules, "demucs.apply", SimpleNamespace(apply_model=apply))
    with pytest.raises(RuntimeError, match="verification failed"):
        worker.separate(bytes(16), path, tmp_path, "cpu")
    build.assert_not_called()
    apply.assert_not_called()
    opener.assert_not_called()


def test_gpu_failure_retries_stem_inference_with_verified_weights_on_cpu(monkeypatch, tmp_path):
    import torch

    build = Mock()
    verify = Mock(return_value=WEIGHTS)
    apply = Mock(side_effect=[RuntimeError("driver lost"), torch.zeros(1, 4, 2, 2)])
    monkeypatch.setattr(worker, "verified_weights", verify)
    monkeypatch.setattr(worker, "build_model", build)
    monkeypatch.setitem(sys.modules, "demucs.apply", SimpleNamespace(apply_model=apply))
    worker.separate(bytes(16), tmp_path / "weights", tmp_path, "cuda")
    verify.assert_called_once()
    assert [c.args[0] for c in build.call_args_list] == [WEIGHTS, WEIGHTS]
    assert [c.kwargs["device"] for c in apply.call_args_list] == ["cuda", "cpu"]
    assert all((tmp_path / f"{source}.wav").exists() for source in worker.SOURCES)


def test_safetensors_metadata_cannot_choose_the_model_or_constructor(monkeypatch):
    import torch
    from safetensors.torch import save

    constructor = Mock()
    monkeypatch.setitem(sys.modules, "demucs.htdemucs", SimpleNamespace(HTDemucs=constructor))
    weight = torch.tensor([0.25])
    blob = save(
        {"test_weight": weight},
        metadata={"class": "OtherArchitecture", "kwargs": '{"bottom_channels":1}', "sources": '["custom"]'},
    )
    model = worker.build_model(blob)
    constructor.assert_called_once_with(
        sources=["drums", "bass", "other", "vocals"], segment=Fraction(39, 5),
        multi_freqs=[], dconv_mode=3, bottom_channels=512, t_dropout=0.02, t_sparse_attn_window=400,
    )
    loaded = constructor.return_value.load_state_dict
    loaded.assert_called_once()
    assert loaded.call_args.kwargs == {"strict": True}
    state, = loaded.call_args.args
    assert list(state) == ["test_weight"]
    torch.testing.assert_close(state["test_weight"], weight)
    assert model is constructor.return_value.eval.return_value
