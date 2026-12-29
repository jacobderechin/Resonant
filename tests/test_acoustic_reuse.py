from pathlib import Path
import shutil
from unittest.mock import Mock, patch

import numpy as np
import pytest
import soundfile as sf

from backend import audio
from backend.catalog import Catalog, EmbeddingWork
from backend.database import Database, utcnow
from backend.schemas import SearchPlan
from backend.search import SearchService
from backend.vector_store import (
    ACOUSTIC_MODEL_VERSION, LEGACY_ACOUSTIC_MODEL_VERSION, MODEL_VERSION, VectorStore,
)


@pytest.mark.parametrize("rate,channels,subtype", [
    (44100, 2, "PCM_24"), (48000, 1, "PCM_16"), (96000, 2, "PCM_16"),
    (22050, 1, "PCM_24"),
    pytest.param(44100, 2, "FLOAT", marks=pytest.mark.skipif(
        not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="Needs FFmpeg")),
])
def test_query_and_index_use_identical_pcm_and_fingerprint(tmp_path, rate, channels, subtype):
    path = tmp_path / "noise.wav"
    samples = np.random.default_rng(387).normal(0, 0.04, (rate // 4 + 3, channels))
    sf.write(path, samples, rate, subtype=subtype)
    result = audio.analyze_and_hash_audio(path)
    assert result.clap_audio is not None
    with (
        patch.object(audio, "_analyze_samples", side_effect=AssertionError("metadata recomputed")),
        patch.object(audio, "content_hash", side_effect=AssertionError("rehash")),
    ):
        decoded = audio.decode_mono_48k(path)
        np.testing.assert_array_equal(decoded, result.clap_audio)
        actual = audio.acoustic_fingerprint(path)
    with patch.object(audio, "decode_mono_48k", side_effect=AssertionError("second decode")):
        cached = audio.acoustic_fingerprint(path, pcm_48k=result.clap_audio)
    assert actual == cached
    assert len(actual) == 512
    assert np.linalg.norm(actual) == pytest.approx(1)


def test_soxr_conversion_matches_previous_librosa_for_fractional_frames():
    import librosa

    pcm = np.random.default_rng(204).normal(0, 0.04, 8821).astype(np.float32)
    for rate in (8000, 22050, 44100, 48000, 96000):
        previous = librosa.resample(pcm, orig_sr=rate, target_sr=48000)
        np.testing.assert_array_equal(audio._mono_48k(pcm, rate), previous)


def test_long_preview_hashes_whole_file_but_fingerprints_only_first_30_seconds(tmp_path):
    path = tmp_path / "long.wav"
    samples = np.random.default_rng(712).normal(0, .04, 48000 * 32).astype(np.float32)
    sf.write(path, samples, 48000, subtype="PCM_16")
    with patch.object(audio, "_analyze_samples", return_value=audio.AudioFeatures(duration=32)):
        first = audio.analyze_and_hash_audio(path)
        samples[48000 * 31:] *= -1
        sf.write(path, samples, 48000, subtype="PCM_16")
        second = audio.analyze_and_hash_audio(path)
    assert first.content_hash != second.content_hash
    assert len(audio.decode_mono_48k(path, 10)) == 480000
    assert audio.acoustic_fingerprint(path, pcm_48k=first.clap_audio) == audio.acoustic_fingerprint(path)


@pytest.mark.parametrize("invalid", [[], [np.nan], [np.inf], [[0.1, 0.2]]])
def test_bad_pcm_is_rejected(invalid):
    with pytest.raises(audio.AudioDecodeError):
        audio.acoustic_fingerprint(Path("unused.wav"), pcm_48k=invalid)


def test_silence_and_short_previews_have_finite_output():
    for size in (1, 17, 512, 1025):
        assert audio.acoustic_fingerprint(Path("unused.wav"), pcm_48k=np.zeros(size)) == [0.0] * 512


def test_mixed_clap_batch_decodes_only_missing_windows_and_preserves_order(tmp_path):
    embedder = Mock(spec=["audio_batch", "audio_arrays_batch", "_load"])
    embedder._load.return_value = True
    embedder.audio_arrays_batch.return_value = [[n] * 512 for n in (1, 2, 3, 4)]
    embedder.audio_batch.return_value = [[-1] * 512]
    catalog = Catalog(None, None, embedder, None)
    voice = np.ones(48000 * 16, dtype=np.float32)
    source = tmp_path / "uncached.wav"
    cached_feature = [1.0] + [0.] * 511
    works = [
        EmbeddingWork("A", tmp_path / "A.wav", audio.AudioFeatures(duration=16), "", voice),
        EmbeddingWork("B", source, audio.AudioFeatures(duration=4), "", acoustic_vector=cached_feature),
        EmbeddingWork("C", tmp_path / "C.wav", audio.AudioFeatures(duration=.25), "", voice[:12000]),
    ]
    with patch.object(audio, "decode_mono_48k", side_effect=AssertionError("redundant fingerprint decode")):
        result = catalog._infer_embedding_batch(works)
    embedder.audio_batch.assert_called_once_with([(source, 0, 10)], decode_workers=1)
    arrays = embedder.audio_arrays_batch.call_args.args[0]
    assert [len(x) for x in arrays] == [480000] * 3 + [12000]
    summaries = [(r["sample_id"], r["vector"][0]) for r in result.vector_rows
                 if r["kind"] == "summary" and r["model_version"] == MODEL_VERSION]
    assert summaries == [("A", 2), ("B", -1), ("C", 4)]
    assert [r["start_seconds"] for r in result.vector_rows if r["kind"] == "segment"] == [0, 5, 6]
    assert [r["vector"] for r in result.vector_rows if r["sample_id"] == "B"
            and r["model_version"] == ACOUSTIC_MODEL_VERSION] == [cached_feature]
    assert all(w.clap_audio is None and w.acoustic_vector is None for w in result.works)
    assert result.timings["clap_inference"] > 0 and result.timings["acoustic_fingerprint"] > 0
    embedder.audio_batch.return_value = []
    with pytest.raises(ValueError, match="incomplete"):
        catalog._infer_embedding_batch(works)


def test_legacy_search_queries_each_stored_version_with_its_own_reference(tmp_path):
    db = Database(tmp_path / "db.sqlite3")
    with patch.object(VectorStore, "_connect_lance"):
        vectors = VectorStore(tmp_path / "vectors", db)
    embedder = Mock(spec=["_load"])
    embedder._load.return_value = False
    service = SearchService(db, Catalog(db, vectors, embedder, None), vectors, embedder)
    path = tmp_path / "cache" / "reference.wav"
    path.parent.mkdir()
    path.touch()
    now = utcnow()

    def add(name, version, vector):
        db.execute("INSERT INTO samples(id,content_hash,name,extension,created_at,updated_at) "
                   "VALUES(?,?,?,?,?,?)", (name, name, name, ".wav", now, now))
        db.execute("INSERT INTO embedding_segments VALUES(?,?,?,?,?,?,?,?)",
                   (name, name, name, 0, 1, "summary", version, now))
        vectors.upsert(vector_id=name, sample_id=name, vector=vector, start_seconds=0,
                       end_seconds=1, kind="summary", model_version=version)

    with (
        patch("backend.search.legacy_acoustic_fingerprint", return_value=[1.0, 0.0]) as legacy,
        patch("backend.search.acoustic_fingerprint", return_value=[0.0, 1.0]) as current,
    ):
        add("old", LEGACY_ACOUSTIC_MODEL_VERSION, [1, 0])
        result = service.search(SearchPlan(audio_path=str(path)))
        current.assert_not_called()
        assert [row.id for row in result.results] == ["old"]
        add("new", ACOUSTIC_MODEL_VERSION, [0, 1])
        result = service.search(SearchPlan(audio_path=str(path)))
        assert {row.id: row.signals.semantic_score for row in result.results} == {"old": 1, "new": 1}
        db.execute("DELETE FROM samples WHERE id='old'")
        legacy.reset_mock()
        result = service.search(SearchPlan(audio_path=str(path)))
        legacy.assert_not_called()
        assert [row.id for row in result.results] == ["new"]
