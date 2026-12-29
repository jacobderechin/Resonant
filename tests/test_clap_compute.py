from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pytest
import torch
from transformers import ClapFeatureExtractor, ClapModel, ClapProcessor

from backend.clap_files import MODEL_ID
from backend.vector_store import (
    Embedder, _optimize_clap_processor, clap_batch_size_for_profile, detect_torch_device,
)


@pytest.mark.parametrize("preferred", ["auto", "cuda", "xpu", "cpu"])
def test_cpu_only_build_has_no_required_accelerator_modules(preferred):
    assert detect_torch_device(preferred, SimpleNamespace()) == "cpu"


def test_failed_driver_probe_tries_another_device_then_cpu():
    driver = SimpleNamespace(is_available=Mock(side_effect=RuntimeError("driver unavailable")))
    module = SimpleNamespace(cuda=driver, xpu=SimpleNamespace(is_available=lambda: True))
    assert detect_torch_device("auto", module) == "xpu"
    assert detect_torch_device("cuda", module) == "cpu"
    module.xpu = driver
    assert detect_torch_device("auto", module) == "cpu"
    with patch.object(torch, "cuda", driver):
        embedder = Embedder(MODEL_ID, "cuda")
    assert embedder.device == "cpu" and "CUDA" in embedder.fallback_reason


def test_profile_respects_current_free_vram_and_allows_small_batches():
    profile = {"backend": "cuda", "total_mib": 16384, "base_mib": 700, "per_clip_mib": 100}
    accelerator = SimpleNamespace(
        current_device=lambda: 0,
        mem_get_info=lambda index: (1200 * 1024**2, 16384 * 1024**2),
        memory_reserved=lambda index: 800 * 1024**2,
    )
    with patch.object(torch, "cuda", accelerator):
        assert clap_batch_size_for_profile(profile, 0.5) == 3
        accelerator.mem_get_info = lambda index: (0, 16384 * 1024**2)
        assert clap_batch_size_for_profile(profile, 0.5) == 1
        accelerator.mem_get_info = Mock(side_effect=OSError("device unavailable"))
        assert clap_batch_size_for_profile(profile, 0.5) == 1
    assert clap_batch_size_for_profile(None, 0.5) == 24


def test_partial_model_transfer_reloads_verified_local_weights_on_cpu(tmp_path):
    embedder = Embedder(MODEL_ID, "cpu")
    embedder.device = "cuda"
    partial = Mock()
    partial.eval.return_value = partial
    partial.to.side_effect = RuntimeError("GPU setup failed")
    cpu = Mock()
    cpu.eval.return_value = cpu
    with (
        patch("backend.vector_store.cached_snapshot", return_value=tmp_path),
        patch("backend.vector_store.verify_snapshot") as verify,
        patch.object(ClapProcessor, "from_pretrained", return_value=SimpleNamespace()),
        patch.object(ClapModel, "from_pretrained", side_effect=[partial, cpu]) as loader,
    ):
        assert embedder._load(), embedder.error
    assert embedder.device == "cpu" and embedder._model is cpu
    assert "initialization" in embedder.fallback_reason
    assert verify.call_args_list == [call(tmp_path), call(tmp_path)]
    assert loader.call_args_list == [
        call(tmp_path, local_files_only=True, use_safetensors=False, weights_only=True),
    ] * 2


class _Inputs:
    def __init__(self, values):
        self.values = list(values)

    def to(self, device):
        return (device, self.values)


class _Model:
    def __init__(self, capacity):
        self.capacity = capacity
        self.device = "cuda"
        self.calls = []
        self.transfers = 0

    def to(self, device):
        self.device = device
        return self

    def get_audio_features(self, input_features):
        device, rows = input_features
        assert self.device == device
        self.calls.append((device, len(rows)))
        if device != "cpu" and len(rows) > self.capacity:
            raise RuntimeError("CUDA out of memory")
        vectors = Mock()
        vectors.detach.return_value = vectors
        vectors.cpu.side_effect = self._readback
        self.rows = rows
        return SimpleNamespace(pooler_output=vectors)

    def _readback(self):
        self.transfers += 1
        return SimpleNamespace(tolist=lambda: self.rows)

    def get_text_features(self, input_ids):
        if self.device != "cpu":
            raise RuntimeError("Device reset")
        return self.get_audio_features(input_ids)


def _simulated_cuda(capacity):
    embedder = Embedder(MODEL_ID, "cpu")
    embedder.device = "cuda"
    embedder._model = _Model(capacity)
    embedder._processor = lambda **kw: (
        {"input_features": _Inputs(kw["audio"])} if "audio" in kw
        else {"input_ids": _Inputs([[3.0, 4.0]])}
    )
    embedder._torch = SimpleNamespace(
        inference_mode=nullcontext, cuda=SimpleNamespace(empty_cache=Mock())
    )
    return embedder


def test_oom_shrinks_future_batches_and_reads_back_once_per_batch():
    embedder = _simulated_cuda(2)
    clips = [[1.0, 0], [0, 2.0], [3.0, 4.0], [-4.0, 3.0]]
    expected = [[1.0, 0], [0, 1.0], [0.6, 0.8], [-0.8, 0.6]]
    assert embedder.audio_arrays_batch(clips) == expected
    assert embedder.device == "cuda" and embedder.batch_limit == 2
    assert embedder.audio_arrays_batch(clips) == expected
    assert embedder._model.calls == [("cuda", 4)] + [("cuda", 2)] * 4
    assert embedder._model.transfers == 4
    embedder._torch.cuda.empty_cache.assert_called_once()


def test_single_clip_oom_continues_with_cpu_clap_in_original_order():
    embedder = _simulated_cuda(0)
    clips = [[1.0, 0], [0, 2.0], [3.0, 4.0]]
    actual = embedder.audio_arrays_batch(clips)
    assert actual == [[1.0, 0], [0, 1.0], [0.6, 0.8]]
    assert embedder.device == "cpu" and embedder.available and not embedder.error
    assert embedder._model.calls == [("cuda", 3), ("cuda", 1), ("cpu", 1), ("cpu", 2)]
    assert "inference" in embedder.fallback_reason


def test_driver_failure_during_text_search_moves_future_audio_to_cpu():
    embedder = _simulated_cuda(8)
    embedder._torch.cuda.empty_cache.side_effect = RuntimeError("driver lost")
    assert embedder.text("sample") == [0.6, 0.8]
    assert embedder.audio_arrays_batch([[0, 1]]) == [[0.0, 1.0]]
    assert embedder.device == "cpu" and embedder._model.calls == [("cpu", 1)] * 2


def test_invalid_input_does_not_switch_devices_or_retry():
    embedder = _simulated_cuda(8)
    embedder._processor = Mock(side_effect=ValueError("invalid input"))
    with pytest.raises(ValueError, match="invalid input"):
        embedder.audio_arrays_batch([None, None])
    assert embedder.device == "cuda" and not embedder._model.calls
    embedder._processor.assert_called_once()


def test_batched_processor_matches_stock_clap_repeat_padding_and_mel_values():
    original = ClapFeatureExtractor(truncation="rand_trunc", padding="repeatpad", frequency_min=50)
    processor = SimpleNamespace(feature_extractor=original)
    _optimize_clap_processor(processor)
    assert processor.feature_extractor is not original
    rng = np.random.default_rng(15)
    signals = [
        np.zeros(6000, dtype=np.float32),
        rng.normal(0, 0.1, 12347).astype(np.float32),
        rng.normal(0, 0.1, 480000).astype(np.float32),
        np.pad(np.array([0.75], dtype=np.float32), (2000, 34567)),
    ]
    signals.extend(rng.normal(0, 0.1, length).astype(np.float32)
                   for length in (12001, 72000, 29999, 30000, 50000))
    expected = original(signals, sampling_rate=48000, return_tensors="pt")
    with patch("backend.vector_store.os.cpu_count", return_value=8):
        actual = processor.feature_extractor(signals, sampling_rate=48000, return_tensors="pt")
    assert set(actual.keys()) == set(expected.keys())
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)


def test_nonstandard_processor_is_unchanged():
    original = ClapFeatureExtractor(truncation="fusion")
    processor = SimpleNamespace(feature_extractor=original)
    _optimize_clap_processor(processor)
    assert processor.feature_extractor is original
