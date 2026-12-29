import aifc
import os
from pathlib import Path
import shutil
from unittest.mock import patch
import wave

import pytest

from backend import audio
from backend.stems import StemService


@pytest.mark.skipif(os.name != "nt", reason="Windows local and UNC paths")
def test_extended_paths_are_length_aware_and_idempotent():
    for path in (Path(r"C:\library\file.wav"), Path(r"\\server\share\file.wav")):
        assert audio._ffmpeg_path(path) == str(path)
    long_name = "🎧" * 120 + ".wav"
    local = Path(r"C:\long sample folder\subfolder") / long_name
    share = Path(r"\\server\share\long sample folder") / long_name
    assert len(str(local)) < 260
    assert audio._ffmpeg_path(local) == "\\\\?\\" + str(local)
    assert audio._ffmpeg_path(share) == "\\\\?\\UNC\\" + str(share)[2:]
    for path in (local, share):
        extended = audio._ffmpeg_path(path)
        assert audio._ffmpeg_path(Path(extended)) == extended


@pytest.mark.skipif(os.name != "nt" or not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
                    reason="Windows FFmpeg and FFprobe")
def test_real_long_paths_cover_probe_ingestion_stems_and_playback(tmp_path):
    folder = tmp_path
    while len(str(folder)) < 265:
        folder /= "long folder with spaces " + "s" * 40
    folder.mkdir(parents=True)
    path = folder / "take [1].wav"
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, 48000, 0, "NONE", ""))
        target.writeframes(b"\x00\x10" * 4800)
    assert audio._ffprobe(path)["streams"][0]["channels"] == 1
    indexed = audio.analyze_and_hash_audio(path)
    with patch.object(audio, "_soundfile_preview", return_value=None):
        fallback = audio.analyze_and_hash_audio(path)
        assert fallback.content_hash == indexed.content_hash
        assert fallback.content_hash.startswith("pcm-v2:")
        assert len(fallback.clap_audio) == 4800
        with patch.object(audio, "_basic_metadata", return_value=(None,) * 4):
            assert len(audio.decode_mono_48k(path)) == 4800
    assert len(StemService._clip(path, 0)) == 4410 * 2 * 4
    assert audio._decode_preview(path)[1] == 24000

    aiff = folder / "preview.aiff"
    with aifc.open(str(aiff), "wb") as target:
        target.setparams((1, 2, 48000, 0, b"NONE", b"not compressed"))
        target.writeframes(b"\x10\x00" * 4800)
    preview = audio.browser_audio_path(aiff, folder / "cache", "fixture")
    assert preview == folder / "cache" / "playback" / "fixture.wav"
    with wave.open(str(preview), "rb") as source:
        assert source.getnframes() == 4800
