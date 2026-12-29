from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
from pathlib import Path
import sys


REVISION = "cbc8a9b1a87023b7fd74e7b3412e6321c0eab003"
WEIGHT_NAME = "955717e8.safetensors"
WEIGHT_SIZE = 84_025_440
WEIGHT_SHA256 = "d9fa14133cfcc034a6758923bb3a8ca9f8dfd0b582134643bbf83f72c17576dd"
RATE = 44100
CLIP_BYTES = RATE * 10 * 2 * 4
SOURCES = ("drums", "bass", "other", "vocals")


def weights_path(data_dir: Path) -> Path:
    return data_dir / "models" / "htdemucs" / REVISION / WEIGHT_NAME


def dependencies_installed() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("demucs", "safetensors"))


def verify_bytes(data: bytes) -> bytes:
    if len(data) != WEIGHT_SIZE or hashlib.sha256(data).hexdigest() != WEIGHT_SHA256:
        raise RuntimeError(
            "HTDemucs verification failed. Move the damaged model file aside and rerun desktop setup."
        )
    return data


def verified_weights(path: Path) -> bytes:
    if path.is_symlink():
        raise RuntimeError("Refusing a linked stem model")
    try:
        with path.open("rb") as handle:
            return verify_bytes(handle.read(WEIGHT_SIZE + 1))
    except FileNotFoundError:
        raise RuntimeError("The required HTDemucs model is missing. Rerun desktop setup.") from None


def build_model(blob: bytes):
    from demucs.htdemucs import HTDemucs
    from safetensors.torch import load

    state = load(blob)
    model = HTDemucs(
        sources=list(SOURCES), segment=Fraction(39, 5), multi_freqs=[],
        dconv_mode=3, bottom_channels=512, t_dropout=0.02, t_sparse_attn_window=400,
    )
    model.load_state_dict(state, strict=True)
    return model.eval()


def separate(raw: bytes, weights: Path, output: Path, device: str):
    import torch
    import soundfile as sf
    from demucs.apply import apply_model

    if not raw or len(raw) > CLIP_BYTES or len(raw) % 8:
        raise ValueError("Expected up to 10 seconds of stereo audio")
    wav = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(-1, 2).T.contiguous()
    if not torch.isfinite(wav).all() or wav.shape[1] < 2:
        raise ValueError("Invalid audio for stem separation")
    blob = verified_weights(weights)
    model = build_model(blob)
    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.inference_mode():
        audio = ((wav - mean) / std)[None]
        try:
            stems = apply_model(model, audio, device=device, shifts=0)[0].cpu()
        except (RuntimeError, AssertionError, OSError):
            if device not in {"cuda", "xpu"}:
                raise
            model = None
        if model is None:
            stems = apply_model(build_model(blob), audio, device="cpu", shifts=0)[0].cpu()
        stems = stems * std + mean
    if not torch.isfinite(stems).all():
        raise ValueError("Invalid stem output")
    for name, stem in zip(SOURCES, stems, strict=True):
        sf.write(output / f"{name}.wav", stem.T.numpy(), RATE, subtype="FLOAT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    separate(sys.stdin.buffer.read(CLIP_BYTES + 1), args.weights, args.output, args.device)
