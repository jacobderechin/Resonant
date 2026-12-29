import asyncio
import importlib.util
import json
import tempfile
from unittest.mock import patch

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from starlette import formparsers

from backend.upload_limit import MultipartBodyLimit
from backend.vector_store import VectorStore


PART = b'--fixture\r\nContent-Disposition: form-data; name="file"; filename="test.wav"\r\n\r\n'
END = b"\r\n--fixture--\r\n"
CONTENT_TYPE = b"multipart/form-data; boundary=fixture"


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_LIBRARY_DATA", str(tmp_path))
    monkeypatch.setenv("ML_DEVICE", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = importlib.util.find_spec("backend.app")
    module = importlib.util.module_from_spec(spec)
    with patch.object(VectorStore, "_connect_lance"), patch("backend.catalog.JobRunner"):
        spec.loader.exec_module(module)
    instance = module.app
    limit = next(item for item in instance.user_middleware if item.cls is MultipartBodyLimit)
    assert module.MAX_AUDIO_UPLOAD_BYTES < limit.kwargs["max_bytes"] <= module.MAX_AUDIO_UPLOAD_BYTES + 1024 * 1024
    limit.kwargs["max_bytes"] = len(PART + b"123" + END)

    @instance.post("/fixture")
    async def echo(file: UploadFile):
        return {"length": len(await file.read())}

    return instance


def post(app, chunks, lengths=()):
    messages = []
    reads = 0
    scope = {
        "type": "http", "method": "POST", "scheme": "http", "path": "/fixture",
        "query_string": b"", "http_version": "1.1", "asgi": {"spec_version": "2.4"},
        "headers": [
            (b"host", b"127.0.0.1:8765"), (b"content-type", CONTENT_TYPE),
            *((b"content-length", value) for value in lengths),
        ],
    }

    async def receive():
        nonlocal reads
        chunk = chunks[reads]
        reads += 1
        return {"type": "http.request", "body": chunk, "more_body": reads < len(chunks)}

    async def send(message):
        messages.append(message)

    asyncio.run(app(scope, receive, send))
    body = b"".join(msg.get("body", b"") for msg in messages)
    return messages[0]["status"], json.loads(body), reads


@pytest.mark.parametrize("lengths, status", [([b"999"], 413), ([b"-1"], 400), ([b"4", b"4"], 400)])
def test_large_or_ambiguous_lengths_rejected_before_reading(app, lengths, status):
    code, _, reads = post(app, [], lengths)
    assert (code, reads) == (status, 0)


@pytest.mark.parametrize("lengths", [[], [b"1"]])
def test_count_stream_before_spooling_even_when_length_absent_or_too_small(app, monkeypatch, lengths):
    files = []
    writes = []

    class RecordingFile(tempfile.SpooledTemporaryFile):
        def __init__(self, **kwargs):
            super().__init__(max_size=1)
            files.append(self)

        def write(self, data):
            writes.append(data)
            return super().write(data)

    monkeypatch.setattr(formparsers, "SpooledTemporaryFile", RecordingFile)
    code, body, reads = post(app, [PART + b"123", b"x" * (len(END) + 1), END], lengths)
    assert (code, reads) == (413, 2)
    assert "limit" in body["detail"]
    assert writes == [b"123"]
    assert len(files) == 1 and files[0].closed


def test_valid_upload_at_limit_and_unrelated_parser_errors(app):
    code, body, reads = post(app, [PART, b"123", END])
    assert (code, body, reads) == (200, {"length": 3}, 3)
    code, _, _ = post(app, [b"--fixture\r\nContent-Disposition: form-data\r\n\r\n" + END])
    assert code == 400


def test_documentation_pages_disabled_and_all_upload_routes_guarded(app):
    client = TestClient(app, base_url="http://127.0.0.1:8765")
    try:
        for path in ["/api/docs", "/docs", "/redoc", "/docs/oauth2-redirect"]:
            assert client.get(path).status_code == 404
        assert client.get("/api/openapi.json").status_code == 200
        for path in [
            "/api/search/reference", "/api/collections/from-reference", "/api/uploads/audio",
            "/api/samples/import", "/api/stems/upload",
        ]:
            response = client.post(path, files={"file": ("test.wav", b"x" * 256, "audio/wav")})
            assert response.status_code == 413
    finally:
        client.close()
