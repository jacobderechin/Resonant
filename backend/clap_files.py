from __future__ import annotations

import hashlib
from pathlib import Path

MODEL_ID = "laion/clap-htsat-unfused"
REVISION = "8fa0f1c6d0433df6e97c127f64b2a1d6c0dcda8a"
FILES = {
    "config.json": "9efb9557bc804f2ca6e394486af2e45dfed0b18554909735a99c6220b84e4288",
    "merges.txt": "fe36cab26d4f4421ed725e10a2e9ddb7f799449c603a96e7f29b5a3c82a95862",
    "preprocessor_config.json": "9739f58296aa6f9ac18008fd0150fb2649bc554985fbde86d0a4041c882ac753",
    "special_tokens_map.json": "06e405a36dfe4b9604f484f6a1e619af1a7f7d09e34a8555eb0b77b66318067f",
    "tokenizer.json": "77ef92283d67f0d97e1454909a964afcbfa2019f0fb9f18f8e88d5c25c3ba729",
    "tokenizer_config.json": "377f91458f7729a4574a84c77bdce67dbc3c58c1a345a29bbf8c4eb1307948a3",
    "vocab.json": "ed19656ea1707df69134c4af35c8ceda2cc9860bf2c3495026153a133670ab5e",
    "pytorch_model.bin": "1cd3c601bc4afe0fa87be3de4c13dd2cfadd249fac1e29acf74a9b296c3219bb"
}


def _check_source(model_id: str) -> None:
    if model_id != MODEL_ID:
        raise ValueError("Only the reviewed LAION CLAP model is supported")


def cached_snapshot(model_id: str) -> Path | None:
    from huggingface_hub import try_to_load_from_cache

    _check_source(model_id)
    path = try_to_load_from_cache(MODEL_ID, "config.json", revision=REVISION)
    if isinstance(path, str):
        directory = Path(path).parent
        if all((directory / name).is_file() for name in FILES):
            return directory
    return None


def verify_snapshot(directory: Path) -> None:
    for name, digest in FILES.items():
        with (directory / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"CLAP verification failed for {name}. Check the cached snapshot.")


def download_snapshot(model_id: str) -> None:
    from huggingface_hub import snapshot_download

    _check_source(model_id)
    snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=list(FILES), token=False)
