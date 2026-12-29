from __future__ import annotations

import aifc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from array import array
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .cqt_cache import key_chroma


SUPPORTED_EXTENSIONS = {
    ".wav",
    ".wave",
    ".aif",
    ".aiff",
    ".flac",
    ".mp3",
    ".m4a",
    ".aac",
    ".ogg",
}

_LOCAL_INPUT_OPTIONS = (
    "-protocol_whitelist", "file",
    "-format_whitelist", "wav,w64,aiff,flac,mp3,mov,mp4,m4a,3gp,3g2,mj2,aac,ogg",
)
_HASH_TIMEOUT_SECONDS = 180
_MAX_PREVIEW_BYTES = 48 * 1024**2


class AudioDecodeError(ValueError):
    pass


def _ffmpeg_path(path: Path) -> str:
    value = str(path.absolute())
    if (os.name != "nt" or value.startswith(("\\\\?\\", "\\\\.\\"))
            or len(value.encode("utf-16-le", errors="surrogatepass")) < 260 * 2):
        return value
    value = os.path.normpath(value)
    if value.startswith("\\\\"):
        return "\\\\?\\UNC\\" + value[2:]
    return "\\\\?\\" + value


def pcm_content_hash(digest: str, sample_rate: int, channels: int) -> str:
    return f"pcm-v2:{sample_rate}:{channels}:{digest}"


def browser_audio_path(source: Path, cache_dir: Path, sample_id: str) -> Path:
    if source.suffix.lower() not in {".aif", ".aiff"}:
        return source
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to preview AIFF files")
    preview_dir = cache_dir / "playback"
    preview_dir.mkdir(parents=True, exist_ok=True)
    target = preview_dir / f"{sample_id}.wav"
    if target.exists():
        return target
    with tempfile.NamedTemporaryFile(
        dir=preview_dir, suffix=".wav", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        result = subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                *_LOCAL_INPUT_OPTIONS,
                "-i",
                _ffmpeg_path(source),
                "-vn",
                "-c:a",
                "pcm_s16le",
                _ffmpeg_path(temporary_path),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
        )
        if result.returncode != 0:
            raise RuntimeError("Could not create audio preview")
        temporary_path.replace(target)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Could not create audio preview") from exc
    finally:
        temporary_path.unlink(missing_ok=True)
    return target

KEY_PATTERN = re.compile(
    r"(?<![a-z])(?P<note>[a-g])(?P<accidental>[#b]?)(?P<mode>m|min|maj|major|minor)?(?![a-z])",
    re.IGNORECASE,
)
BPM_PATTERN = re.compile(r"(?<!\d)(?P<bpm>\d{2,3})(?:\s?bpm)?(?!\d)", re.I)

SOUND_LABELS = {
    "kick": ("kick", "bd", "bassdrum"),
    "snare": ("snare", "sd"),
    "clap": ("clap",),
    "closed hat": ("closedhat", "closed hat", "chh", "hihat closed"),
    "open hat": ("openhat", "open hat", "ohh", "hihat open"),
    "hat": ("hat", "hihat", "hi hat"),
    "cymbal": ("cymbal", "crash", "ride"),
    "percussion": ("perc", "percussion", "shaker", "tamb"),
    "bass": ("bass", "sub", "808"),
    "vocal": ("vocal", "vox", "acapella", "choir"),
    "piano": ("piano", "keys", "rhodes"),
    "guitar": ("guitar", "gtr"),
    "strings": ("strings", "violin", "cello", "viola"),
    "brass": ("brass", "trumpet", "trombone", "horn"),
    "woodwind": ("flute", "clarinet", "sax", "woodwind"),
    "synth lead": ("synth lead", "lead"),
    "synth pad": ("synth pad", "pad"),
    "synth": ("synth", "arp"),
    "fx": ("fx", "riser", "downlifter", "impact", "sweep"),
    "ambience": ("ambience", "ambient", "atmo", "field"),
}

GENRE_LABELS = (
    "hip hop",
    "trap",
    "house",
    "techno",
    "drum and bass",
    "garage",
    "dubstep",
    "pop",
    "rock",
    "jazz",
    "soul",
    "funk",
    "cinematic",
    "ambient",
)


@dataclass
class AudioFeatures:
    duration: float | None = None
    sample_rate: int | None = None
    channels: int | None = None
    bit_depth: int | None = None
    loudness: float | None = None
    peak: float | None = None
    spectral_centroid: float | None = None
    onset_density: float | None = None
    bpm: float | None = None
    bpm_confidence: float | None = None
    musical_key: str | None = None
    key_confidence: float | None = None
    sound_type: str | None = None
    instruments: list[str] = field(default_factory=list)
    genres: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    waveform: list[float] = field(default_factory=list)
    analysis_version: str = "core-2"
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass(frozen=True)
class AnalyzedAudio:
    content_hash: str
    features: AudioFeatures
    clap_audio: object | None
    timings: dict[str, float]


def normalize_search_text(value: str) -> str:
    value = value.replace("_", " ").replace("-", " ")
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
    value = re.sub(r"[^a-zA-Z0-9#b]+", " ", value)
    return " ".join(value.lower().split())


def infer_from_name(path: Path, duration: float | None = None) -> dict:
    normalized = normalize_search_text(path.stem)
    collapsed = normalized.replace(" ", "")
    sound_type = None
    instruments: list[str] = []
    tags: list[str] = []
    for label, aliases in SOUND_LABELS.items():
        if any(alias.replace(" ", "") in collapsed for alias in aliases):
            instruments.append(label)
            if sound_type is None:
                sound_type = label
    if duration is not None:
        tags.append("one-shot" if duration <= 2.5 else "loop")
    if "loop" in normalized:
        tags.append("loop")
    if any(token in normalized for token in ("one shot", "oneshot", "one-shot")):
        tags.append("one-shot")
    bpm = None
    for match in BPM_PATTERN.finditer(normalized):
        candidate = float(match.group("bpm"))
        if 40 <= candidate <= 300:
            bpm = candidate
            break
    key = None
    for match in KEY_PATTERN.finditer(normalized):
        note = match.group("note").upper() + (match.group("accidental") or "")
        mode = (match.group("mode") or "").lower()
        key = f"{note}{'m' if mode in {'m', 'min', 'minor'} else ''}"
        break
    genres = [genre for genre in GENRE_LABELS if genre in normalized]
    return {
        "bpm": bpm,
        "bpm_confidence": 0.58 if bpm else None,
        "musical_key": key,
        "key_confidence": 0.52 if key else None,
        "sound_type": sound_type,
        "instruments": sorted(set(instruments)),
        "genres": genres,
        "tags": sorted(set(tags)),
    }


def _ffprobe(path: Path) -> dict | None:
    executable = shutil.which("ffprobe")
    if not executable:
        return None
    command = [
        executable,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=sample_rate,channels,bits_per_sample",
        "-select_streams",
        "a:0",
        "-of",
        "json",
        *_LOCAL_INPUT_OPTIONS,
        _ffmpeg_path(path),
    ]
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=30,
            text=True,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
        return None


def _basic_metadata(path: Path) -> tuple[float | None, int | None, int | None, int | None]:
    probed = _ffprobe(path)
    if probed:
        stream = (probed.get("streams") or [{}])[0]
        format_info = probed.get("format") or {}
        try:
            duration = float(format_info.get("duration"))
        except (TypeError, ValueError):
            duration = None
        return (
            duration,
            int(stream.get("sample_rate") or 0) or None,
            int(stream.get("channels") or 0) or None,
            int(stream.get("bits_per_sample") or 0) or None,
        )
    opener = aifc.open if path.suffix.lower() in {".aif", ".aiff"} else wave.open
    try:
        with opener(str(path), "rb") as handle:
            rate = handle.getframerate()
            frames = handle.getnframes()
            return (
                frames / rate if rate else None,
                rate,
                handle.getnchannels(),
                handle.getsampwidth() * 8,
            )
    except (OSError, EOFError, wave.Error, aifc.Error):
        return None, None, None, None


def _decode_preview(path: Path, max_seconds: float = 120.0) -> tuple[list[float], int]:
    max_seconds = min(120.0, max_seconds)
    executable = shutil.which("ffmpeg")
    if executable:
        command = [
            executable,
            "-v",
            "error",
            *_LOCAL_INPUT_OPTIONS,
            "-i",
            _ffmpeg_path(path),
            "-t",
            str(max_seconds),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-f",
            "f32le",
            "pipe:1",
        ]
        try:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
                timeout=max(45, int(max_seconds * 2)),
            )
            samples = array("f")
            samples.frombytes(result.stdout)
            return list(samples), 24000
        except (OSError, subprocess.SubprocessError):
            pass
    if path.suffix.lower() not in {".wav", ".wave"}:
        return [], 0
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            count = min(
                handle.getnframes(), int(rate * max_seconds),
                _MAX_PREVIEW_BYTES // (width * channels),
            )
            raw = handle.readframes(count)
        if width != 2:
            return [], 0
        values = array("h")
        values.frombytes(raw)
        if channels > 1:
            mono = [
                sum(values[index : index + channels]) / channels / 32768
                for index in range(0, len(values), channels)
            ]
        else:
            mono = [value / 32768 for value in values]
        return mono, rate
    except (OSError, EOFError, ValueError, wave.Error):
        return [], 0


def _waveform(samples, points: int = 160) -> list[float]:
    if len(samples) == 0:
        return []
    try:
        import numpy as np

        audio = np.abs(np.asarray(samples, dtype=np.float32))
        stride = max(1, len(audio) // points)
        usable = min(len(audio), stride * points)
        peaks = np.max(audio[:usable].reshape(-1, stride), axis=1)
        maximum = float(np.max(peaks)) or 1
        return [round(float(value / maximum), 4) for value in peaks[:points]]
    except Exception:
        pass
    stride = max(1, len(samples) // points)
    peaks = [
        max(abs(value) for value in samples[start : start + stride])
        for start in range(0, len(samples), stride)
    ][:points]
    maximum = max(peaks, default=1) or 1
    return [round(float(value / maximum), 4) for value in peaks]


def _signal_features(samples, rate: int, duration: float | None) -> dict:
    if len(samples) == 0 or not rate:
        return {}
    try:
        import numpy as np

        audio = np.asarray(samples, dtype=np.float32)
        absolute = np.abs(audio)
        peak = float(np.max(absolute))
        rms = float(np.sqrt(np.mean(audio * audio)))
        zero_crossings = int(np.count_nonzero(np.signbit(audio[:-1]) != np.signbit(audio[1:])))
        envelope_stride = max(1, rate // 100)
        padded = np.pad(absolute, (0, (-len(absolute)) % envelope_stride))
        envelope = np.max(padded.reshape(-1, envelope_stride), axis=1)
        threshold = max(0.05, peak * 0.45)
        onsets = int(np.count_nonzero((envelope[1:] >= threshold) & (envelope[1:] > envelope[:-1] * 1.8)))
    except Exception:
        peak = max(abs(value) for value in samples)
        rms = math.sqrt(sum(value * value for value in samples) / len(samples))
        zero_crossings = sum(
            1
            for previous, current in zip(samples, samples[1:])
            if (previous < 0 <= current) or (previous >= 0 > current)
        )
        threshold = max(0.05, peak * 0.45)
        envelope_stride = max(1, rate // 100)
        envelope = [
            max(abs(v) for v in samples[i : i + envelope_stride])
            for i in range(0, len(samples), envelope_stride)
        ]
        onsets = sum(
            1
            for previous, current in zip(envelope, envelope[1:])
            if current >= threshold and current > previous * 1.8
        )
    loudness = 20 * math.log10(max(rms, 1e-9))
    centroid_proxy = zero_crossings * rate / (2 * max(1, len(samples)))
    measured_duration = duration or len(samples) / rate
    return {
        "peak": round(peak, 6),
        "loudness": round(loudness, 3),
        "spectral_centroid": round(centroid_proxy, 2),
        "onset_density": round(onsets / max(measured_duration, 0.01), 3),
    }


def _analyze_samples(
    path: Path,
    metadata: tuple[float | None, int | None, int | None, int | None],
    samples,
    preview_rate: int,
) -> AudioFeatures:
    if preview_rate <= 0 or not len(samples):
        raise AudioDecodeError(f"No decodable audio frames in {path.name}")
    duration, sample_rate, channels, bit_depth = metadata
    inferred = infer_from_name(path, duration)
    features = AudioFeatures(
        duration=duration,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=bit_depth,
        waveform=_waveform(samples),
        **inferred,
    )
    for key, value in _signal_features(samples, preview_rate, duration).items():
        setattr(features, key, value)
    if len(samples) >= preview_rate:
        try:
            import librosa
            import numpy as np

            audio = np.asarray(samples, dtype=np.float32)
            tempo, beat_frames = librosa.beat.beat_track(y=audio, sr=preview_rate)
            tempo_value = float(np.asarray(tempo).reshape(-1)[0])
            if 40 <= tempo_value <= 300 and len(beat_frames) >= 3:
                features.bpm = round(tempo_value, 2)
                features.bpm_confidence = min(0.95, 0.55 + len(beat_frames) / 80)
            chroma = key_chroma(audio, preview_rate)
            profile = np.mean(chroma, axis=1)
            major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
            minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
            names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
            candidates: list[tuple[float, str]] = []
            for index, name in enumerate(names):
                candidates.append((float(np.corrcoef(profile, np.roll(major, index))[0, 1]), name))
                candidates.append((float(np.corrcoef(profile, np.roll(minor, index))[0, 1]), f"{name}m"))
            candidates.sort(reverse=True)
            if candidates and candidates[0][0] >= 0.35:
                features.musical_key = candidates[0][1]
                features.key_confidence = round(min(0.95, max(0.0, candidates[0][0])), 3)
        except Exception as exc:
            features.warnings.append(f"advanced analysis unavailable: {type(exc).__name__}")
    return features


def analyze_audio(path: Path) -> AudioFeatures:
    metadata = _basic_metadata(path)
    samples, preview_rate = _decode_preview(path)
    return _analyze_samples(path, metadata, samples, preview_rate)


def _s24le_mono(raw: bytes | bytearray, channels: int):
    import numpy as np

    usable = len(raw) - (len(raw) % 3)
    packed = np.frombuffer(raw, dtype=np.uint8, count=usable).reshape(-1, 3)
    values = (
        packed[:, 0].astype(np.int32)
        | (packed[:, 1].astype(np.int32) << 8)
        | (packed[:, 2].astype(np.int32) << 16)
    )
    values = (values ^ 0x800000) - 0x800000
    if channels > 1:
        values = values[: len(values) - (len(values) % channels)]
        values = values.reshape(-1, channels).mean(axis=1)
    return values.astype(np.float32) / 8388608.0


def _mono_48k(samples, rate: int):
    import numpy as np

    if not len(samples) or rate <= 0:
        raise AudioDecodeError("No decodable audio frames")
    if rate != 48000:
        import soxr

        size = math.ceil(len(samples) * (48000.0 / rate))
        samples = soxr.resample(samples, rate, 48000, quality="HQ")[:size]
        if len(samples) < size:
            samples = np.pad(samples, (0, size - len(samples)))
    return np.asarray(samples, dtype=np.float32)


def _soundfile_preview(path: Path, max_seconds: float, *, update_hash=None):
    import numpy as np
    import soundfile as sf

    metadata_started = time.monotonic()
    with sf.SoundFile(str(path)) as source:
        if source.subtype not in {"PCM_16", "PCM_24"}:
            return None
        metadata = (
            len(source) / source.samplerate, source.samplerate, source.channels,
            int(source.subtype.removeprefix("PCM_")),
        )
        metadata_seconds = time.monotonic() - metadata_started
        preview: list[object] = []
        preview_frames = min(len(source), int(source.samplerate * max_seconds))
        if preview_frames * 4 > _MAX_PREVIEW_BYTES:
            return None
        read_frames = min(65536, max(1, 1024**2 // (source.channels * 4)))
        while preview_frames or update_hash is not None:
            count = read_frames if update_hash is not None else min(read_frames, preview_frames)
            block = source.read(count, dtype="int32", always_2d=True)
            if not len(block):
                break
            pcm24 = block >> 8
            if update_hash is not None:
                packed = (
                    pcm24.reshape(-1)
                    .astype("<i4", copy=False)
                    .view(np.uint8)
                    .reshape(-1, 4)[:, :3]
                )
                update_hash(packed.tobytes())
            if preview_frames:
                take = pcm24[:preview_frames]
                mono = take.mean(axis=1) if source.channels > 1 else take[:, 0]
                preview.append(mono.astype(np.float32, copy=False) / 8388608.0)
                preview_frames -= len(take)
    if not preview:
        return None
    return metadata, metadata_seconds, _mono_48k(np.concatenate(preview), metadata[1])


def _analyze_with_soundfile(
    path: Path,
    max_seconds: float,
) -> AnalyzedAudio | None:
    try:
        digest = hashlib.sha256()
        started = time.monotonic()
        decoded = _soundfile_preview(path, max_seconds, update_hash=digest.update)
        if decoded is None:
            return None
        metadata, metadata_seconds, clap_audio = decoded
        decode_seconds = time.monotonic() - started - metadata_seconds
        feature_started = time.monotonic()
        features = _analyze_samples(path, metadata, clap_audio[::2], 24000)
        return AnalyzedAudio(
            content_hash=pcm_content_hash(digest.hexdigest(), metadata[1], metadata[2]),
            features=features,
            clap_audio=clap_audio,
            timings={
                "metadata": metadata_seconds,
                "decode_hash": decode_seconds,
                "features": time.monotonic() - feature_started,
            },
        )
    except Exception:
        return None


def _ffmpeg_pcm(
    ffmpeg: str, path: Path, channels: int, preview_limit: int,
    *, preview_seconds: float | None = None,
) -> tuple[str | None, bytearray]:
    clip = [] if preview_seconds is None else ["-t", str(preview_seconds)]
    command = [
        ffmpeg, "-v", "error", *_LOCAL_INPUT_OPTIONS, "-i", _ffmpeg_path(path),
        "-map", "0:a:0", *clip, "-f", "s24le", "-acodec", "pcm_s24le", "pipe:1",
    ]
    digest = hashlib.sha256() if preview_seconds is None else None
    preview = bytearray()
    frame_size = 3 * channels
    limit = min(preview_limit, _MAX_PREVIEW_BYTES)
    limit -= limit % frame_size
    decoded_bytes = 0
    expired = threading.Event()
    with subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    ) as process:
        def expire() -> None:
            expired.set()
            process.kill()

        timer = threading.Timer(_HASH_TIMEOUT_SECONDS, expire)
        timer.daemon = True
        timer.start()
        try:
            assert process.stdout is not None
            for chunk in iter(lambda: process.stdout.read(1024 * 1024), b""):
                if digest is not None:
                    digest.update(chunk)
                decoded_bytes += len(chunk)
                if len(preview) < limit:
                    preview.extend(chunk[: limit - len(preview)])
            returncode = process.wait()
        finally:
            timer.cancel()
            timer.join()
            if process.poll() is None:
                process.kill()
                process.wait()
    if expired.is_set():
        raise subprocess.TimeoutExpired(command, _HASH_TIMEOUT_SECONDS)
    if returncode or not decoded_bytes or decoded_bytes % frame_size:
        return None, bytearray()
    if decoded_bytes > limit and limit < preview_limit:
        preview.clear()
    return digest.hexdigest() if digest is not None else None, preview


def _hash_pcm(
    ffmpeg: str, path: Path, channels: int, preview_limit: int = 0
) -> tuple[str | None, bytearray]:
    return _ffmpeg_pcm(ffmpeg, path, channels, preview_limit)


def decode_mono_48k(path: Path, max_seconds: float = 120.0):
    import numpy as np

    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise AudioDecodeError("Invalid audio duration")
    seconds = min(120.0, max_seconds)
    try:
        decoded = _soundfile_preview(path, seconds)
    except (OSError, RuntimeError, ValueError):
        decoded = None
    if decoded is not None:
        return decoded[2]
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        try:
            _, rate, channels, _ = _basic_metadata(path)
            if rate and channels and rate > 0 and channels > 0:
                limit = int(rate * seconds) * channels * 3
                if limit <= _MAX_PREVIEW_BYTES:
                    _, preview = _ffmpeg_pcm(
                        ffmpeg, path, channels, limit, preview_seconds=seconds
                    )
                    if preview:
                        return _mono_48k(_s24le_mono(preview, channels), rate)
                    raise AudioDecodeError(f"No decodable audio frames in {path.name}")
            result = subprocess.run(
                [ffmpeg, "-v", "error", *_LOCAL_INPUT_OPTIONS, "-i", _ffmpeg_path(path),
                 "-map", "0:a:0", "-t", str(seconds), "-ac", "1", "-ar", "48000",
                 "-f", "f32le", "pipe:1"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=_HASH_TIMEOUT_SECONDS, check=True,
            )
            if result.stdout and len(result.stdout) % 4 == 0:
                return np.frombuffer(result.stdout, dtype="<f4")
        except (OSError, subprocess.SubprocessError) as exc:
            raise AudioDecodeError(f"Could not decode {path.name}") from exc
    raise AudioDecodeError(f"No decodable audio frames in {path.name}")


def analyze_and_hash_audio(path: Path, max_seconds: float = 120.0) -> AnalyzedAudio:
    max_seconds = min(120.0, max_seconds)
    soundfile_result = _analyze_with_soundfile(path, max_seconds)
    if soundfile_result is not None:
        return soundfile_result
    started = time.monotonic()
    metadata = _basic_metadata(path)
    metadata_seconds = time.monotonic() - started
    duration, sample_rate, channels, _ = metadata
    ffmpeg = shutil.which("ffmpeg")
    identity = None
    if ffmpeg and sample_rate and channels:
        preview_limit = int(sample_rate * channels * 3 * max_seconds)
        decode_started = time.monotonic()
        digest, preview = _hash_pcm(ffmpeg, path, channels, preview_limit)
        if digest is not None:
            identity = pcm_content_hash(digest, sample_rate, channels)
        if identity and preview:
            try:
                clap_audio = _mono_48k(_s24le_mono(preview, channels), sample_rate)
                samples = clap_audio[::2]
                decode_seconds = time.monotonic() - decode_started
                feature_started = time.monotonic()
                features = _analyze_samples(path, metadata, samples, 24000)
                feature_seconds = time.monotonic() - feature_started
                return AnalyzedAudio(
                    content_hash=identity,
                    features=features,
                    clap_audio=clap_audio,
                    timings={
                        "metadata": metadata_seconds,
                        "decode_hash": decode_seconds,
                        "features": feature_seconds,
                    },
                )
            except Exception:
                pass

    fallback_started = time.monotonic()
    features = analyze_audio(path)
    return AnalyzedAudio(
        content_hash=identity or content_hash(path),
        features=features,
        clap_audio=None,
        timings={
            "metadata": metadata_seconds,
            "fallback": time.monotonic() - fallback_started,
        },
    )


def content_hash(path: Path) -> str:
    ffmpeg = shutil.which("ffmpeg")
    _, sample_rate, channels, _ = _basic_metadata(path) if ffmpeg else (None,) * 4
    if ffmpeg and sample_rate and channels:
        digest_hex, _ = _hash_pcm(ffmpeg, path, channels)
        if digest_hex is not None:
            return pcm_content_hash(digest_hex, sample_rate, channels)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"file:{digest.hexdigest()}"


def acoustic_fingerprint(
    path: Path, dimensions: int = 512, *, pcm_48k=None,
) -> list[float]:
    import numpy as np
    import soxr

    if pcm_48k is None:
        pcm_48k = decode_mono_48k(path, max_seconds=31)
    prefix = np.asarray(pcm_48k[:30 * 48000], dtype=np.float32)
    if prefix.ndim != 1 or not prefix.size or not np.isfinite(prefix).all():
        raise AudioDecodeError(f"Invalid audio samples in {path.name}")
    samples = soxr.resample(prefix, 48000, 24000, quality="HQ")
    if len(samples) < dimensions:
        samples = np.pad(samples, (0, dimensions - len(samples)))
    width = len(samples) // dimensions
    frames = samples[:width * dimensions].astype(np.float64).reshape(dimensions, width)
    signs = frames < 0
    crossing = np.count_nonzero(signs[:, 1:] != signs[:, :-1], axis=1) / width
    energy = np.sqrt(np.mean(frames * frames, axis=1))
    values = energy * 0.8 + crossing * 0.2
    norm = float(np.linalg.norm(values)) or 1
    if not math.isfinite(norm):
        raise AudioDecodeError(f"Invalid audio samples in {path.name}")
    return (values / norm).tolist()


def legacy_acoustic_fingerprint(path: Path, dimensions: int = 512) -> list[float]:
    samples, rate = _decode_preview(path, max_seconds=30)
    if not samples or not rate:
        raise AudioDecodeError(f"No decodable audio frames in {path.name}")
    bucket = max(1, len(samples) // dimensions)
    values = []
    for index in range(dimensions):
        section = samples[index * bucket : (index + 1) * bucket]
        if not section:
            values.append(0.0)
        else:
            energy = math.sqrt(sum(v * v for v in section) / len(section))
            crossing = sum(
                1 for a, b in zip(section, section[1:]) if (a < 0 <= b) or (a >= 0 > b)
            ) / max(1, len(section))
            values.append(energy * 0.8 + crossing * 0.2)
    norm = math.sqrt(sum(value * value for value in values)) or 1
    if not math.isfinite(norm):
        raise AudioDecodeError(f"Invalid audio samples in {path.name}")
    return [float(value / norm) for value in values]


def iter_audio_files(
    root: Path, *, on_error: Callable[[Path], None] | None = None
) -> Iterable[Path]:
    stack = [root]
    reparse_flag = 0x400
    while stack:
        current = stack.pop()
        try:
            with _scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        stat = entry.stat(follow_symlinks=False)
                        if getattr(stat, "st_file_attributes", 0) & reparse_flag:
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        elif Path(entry.name).suffix.lower() in SUPPORTED_EXTENSIONS:
                            yield Path(entry.path)
                    except OSError:
                        if on_error is None:
                            raise
                        on_error(Path(entry.path))
        except OSError:
            if on_error is None:
                raise
            on_error(current)


def _scandir(path: Path):
    return os.scandir(path)
