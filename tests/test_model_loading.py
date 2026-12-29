import hashlib
from unittest.mock import patch

import pytest
import torch
from transformers import ClapConfig, ClapModel, ClapProcessor

from backend import clap_files
from backend.vector_store import Embedder, _clap_embeddings


def test_clap_loads_local_verified_checkpoint_with_minimal_runtime_dependencies(tmp_path):
    config = ClapConfig(
        text_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "max_position_embeddings": 16,
        },
        audio_config={
            "window_size": 4,
            "spec_size": 32,
            "num_mel_bins": 16,
            "hidden_size": 16,
            "patch_embeds_hidden_size": 8,
            "depths": [1, 1],
            "num_attention_heads": [1, 2],
            "num_hidden_layers": 2,
        },
        projection_dim=8,
    )
    original = ClapModel(config).eval()
    config.save_pretrained(tmp_path)
    torch.save(original.state_dict(), tmp_path / "pytorch_model.bin")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    embedder = Embedder(clap_files.MODEL_ID, "cpu")
    with (
        patch.object(clap_files, "FILES", manifest),
        patch("huggingface_hub.try_to_load_from_cache", return_value=str(tmp_path / "config.json")),
        patch.object(ClapProcessor, "from_pretrained") as processor,
    ):
        assert embedder._load(), embedder.error
        processor.assert_called_once_with(tmp_path, local_files_only=True)
    loaded = embedder._model
    inputs = {
        "input_ids": torch.tensor([[0, 3, 4, 2]]),
        "attention_mask": torch.ones((1, 4), dtype=torch.long),
    }
    with torch.inference_mode():
        expected = _clap_embeddings(original.get_text_features(**inputs))
        actual = _clap_embeddings(loaded.get_text_features(**inputs))
    assert tuple(actual.shape) == (1, 8)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("filename", ["config.json", "pytorch_model.bin"])
def test_damaged_snapshot_is_rejected_before_loading(tmp_path, filename):
    manifest = {name: hashlib.sha256(b"fixture").hexdigest() for name in clap_files.FILES}
    for name in manifest:
        (tmp_path / name).write_bytes(b"changed" if name == filename else b"fixture")
    with (
        patch.object(clap_files, "FILES", manifest),
        patch("huggingface_hub.try_to_load_from_cache", return_value=str(tmp_path / "config.json")),
        patch.object(ClapProcessor, "from_pretrained") as processor,
        patch.object(ClapModel, "from_pretrained") as model,
    ):
        embedder = Embedder(clap_files.MODEL_ID, "cpu")
        assert not embedder._load() and filename in embedder.error
        processor.assert_not_called()
        model.assert_not_called()


def test_download_uses_only_reviewed_public_files():
    with patch("huggingface_hub.snapshot_download") as fetch:
        with pytest.raises(ValueError):
            clap_files.download_snapshot("someone/other")
        clap_files.download_snapshot(clap_files.MODEL_ID)
        fetch.assert_called_once_with(
            clap_files.MODEL_ID, revision=clap_files.REVISION,
            allow_patterns=list(clap_files.FILES), token=False,
        )
