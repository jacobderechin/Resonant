from __future__ import annotations

from functools import lru_cache
from threading import Lock
from types import FunctionType


_MAX_BANKS = 7 * 100


def _cache_filters(build):
    import numpy as np

    banks = {}
    lock = Lock()

    def token(value):
        if isinstance(value, np.ndarray):
            return value.dtype, value.shape, value.tobytes()
        return type(value), value

    def filters(*args, **kwargs):
        key = tuple(map(token, args)), tuple((k, token(v)) for k, v in sorted(kwargs.items()))
        with lock:
            bank = banks.get(key)
        if bank is None:
            bank = build(*args, **kwargs)
            with lock:
                if len(banks) < _MAX_BANKS:
                    banks[key] = bank
        basis, size, lengths = bank
        return basis.copy(), size, lengths.copy()

    return filters


@lru_cache(maxsize=1)
def _cached_vqt():
    try:
        import librosa
        if librosa.__version__ != "0.11.0":
            return None
        from librosa.core import constantq

        original = constantq.vqt
        if original.__globals__ is not vars(constantq):
            return None
        namespace = vars(constantq).copy()
        namespace["__vqt_filter_fft"] = _cache_filters(namespace["__vqt_filter_fft"])
        transform = FunctionType(original.__code__, namespace, argdefs=original.__defaults__)
        transform.__kwdefaults__ = original.__kwdefaults__
        return transform
    except Exception:
        return None


def key_chroma(audio, rate: int):
    import librosa
    import numpy as np

    if rate == 24000 and audio.dtype == np.float32:
        transform = _cached_vqt()
        if transform is not None:
            try:
                spectrum = np.abs(transform(
                    audio, sr=rate, n_bins=7 * 36, bins_per_octave=36, gamma=0, tuning=None,
                ))
                return librosa.feature.chroma_cqt(C=spectrum, sr=rate)
            except Exception:
                pass
    return librosa.feature.chroma_cqt(y=audio, sr=rate)
