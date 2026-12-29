from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

import librosa
from librosa.core import constantq
import numpy as np
import pytest

from backend import audio, cqt_cache


@pytest.fixture(autouse=True)
def fresh_cache():
    cqt_cache._cached_vqt.cache_clear()
    yield
    cqt_cache._cached_vqt.cache_clear()


def test_cached_chroma_is_exact_and_does_not_patch_librosa():
    rng = np.random.default_rng(136)
    clips = [rng.standard_normal(144000, dtype=np.float32)[::2] for _ in range(2)]
    expected = [librosa.feature.chroma_cqt(y=clip, sr=24000) for clip in clips]
    before = constantq.__vqt_filter_fft
    builds = Mock(wraps=before)
    wrap = cqt_cache._cache_filters
    with patch.object(cqt_cache, "_cache_filters", side_effect=lambda _: wrap(builds)):
        for clip, reference in zip(clips, expected):
            np.testing.assert_array_equal(cqt_cache.key_chroma(clip, 24000), reference)
        initial = builds.call_count
        assert initial >= 7
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda x: cqt_cache.key_chroma(x, 24000), clips * 3))
        for result, reference in zip(results, expected * 3):
            np.testing.assert_array_equal(result, reference)
        assert builds.call_count == initial
        assert constantq.__vqt_filter_fft is before


def test_filter_values_are_exact_isolated_and_bounded(monkeypatch):
    monkeypatch.setattr(cqt_cache, "_MAX_BANKS", 2)
    build = Mock(side_effect=lambda f, alpha: (f.copy(), 123, alpha.copy()))
    filters = cqt_cache._cache_filters(build)
    freq = np.array([1.0, 2.0])
    alpha = np.array([0.1, 0.2])
    kernel, _, lengths = filters(freq, alpha=alpha)
    kernel *= 100
    lengths[:] = 0
    kernel, _, lengths = filters(freq.copy(), alpha=alpha.copy())
    np.testing.assert_array_equal(kernel, freq)
    np.testing.assert_array_equal(lengths, alpha)
    assert build.call_count == 1
    alpha[0] = np.nextafter(alpha[0], 1.0)
    assert filters(freq, alpha=alpha)[2][0] == alpha[0]
    assert build.call_count == 2
    freq[0] = np.nextafter(freq[0], 2.0)
    for _ in range(2):
        assert filters(freq, alpha=alpha)[0][0] == freq[0]
    assert build.call_count == 4


def test_incompatible_librosa_runs_stock_chroma(monkeypatch):
    monkeypatch.setattr(librosa, "__version__", "unreviewed")
    assert cqt_cache._cached_vqt() is None
    clip = np.zeros(72000, dtype=np.float32)
    with patch.object(librosa.feature, "chroma_cqt") as stock:
        assert cqt_cache.key_chroma(clip, 24000) is stock.return_value
        stock.assert_called_once_with(y=clip, sr=24000)


def test_adapter_failure_preserves_complete_analysis():
    clip = np.random.default_rng(732).standard_normal(72000, dtype=np.float32)
    args = Path("fixture.wav"), (3., 48000, 1, 24), clip, 24000
    normal = audio._analyze_samples(*args)
    assert not normal.warnings
    broken = Mock(side_effect=ValueError("incompatible filter API"))
    with patch.object(cqt_cache, "_cached_vqt", return_value=broken):
        assert audio._analyze_samples(*args) == normal
    broken.assert_called_once()
