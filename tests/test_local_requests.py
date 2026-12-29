import io
import urllib.error
import urllib.request
from email.message import Message
from urllib.response import addinfourl

import pytest

from backend.llm import OllamaBackend
from scripts.benchmark_llms import request_json


BASE = "http://127.0.0.1:11434"


@pytest.fixture
def requests(monkeypatch):
    seen = []
    monkeypatch.setattr(urllib.request, "_opener", None)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"http": "http://proxy.invalid:8080"})
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: False)

    def install(code=200, location=None):
        def respond(handler, request):
            seen.append((request.host, request.selector, request.has_proxy()))
            headers = Message()
            if location and len(seen) == 1:
                headers["Location"] = location
            body = io.BytesIO(b'{"status":"ready"}\n')
            response = addinfourl(body, headers, request.full_url, code if len(seen) == 1 else 200)
            response.msg = "Synthetic response"
            return response

        monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", respond)
        monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", respond)
        return seen

    return install


def test_local_json_and_streaming_requests_ignore_system_proxy(requests):
    seen = requests()
    backend = OllamaBackend(BASE, "fixture")
    assert backend._request("POST", "/api/chat", {"test": True}) == {"status": "ready"}
    assert backend.pull("fixture") == {"status": "ready"}
    assert request_json("http://[::1]:8765", "/api/search") == {"status": "ready"}
    assert seen == [
        ("127.0.0.1:11434", "/api/chat", False),
        ("127.0.0.1:11434", "/api/pull", False),
        ("[::1]:8765", "/api/search", False),
    ]


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
@pytest.mark.parametrize("route", ["health", "chat", "pull", "benchmark"])
def test_redirects_never_make_a_second_request(requests, route, code):
    seen = requests(code, "http://redirect.invalid/elsewhere")
    backend = OllamaBackend(BASE, "fixture")
    if route == "health":
        assert not backend.health()["available"]
    elif route == "benchmark":
        with pytest.raises(RuntimeError, match=str(code)):
            request_json(BASE, "/api/search")
    else:
        with pytest.raises(urllib.error.HTTPError) as rejected:
            if route == "chat":
                backend._request("POST", "/api/chat", {"test": True})
            else:
                backend.pull("fixture")
        assert rejected.value.code == code
        rejected.value.close()
    assert len(seen) == 1


def test_rejects_relative_redirects_and_nonlocal_initial_destinations(requests):
    seen = requests(302, "/different-path")
    assert not OllamaBackend(BASE, "fixture").health()["available"]
    with pytest.raises(ValueError, match="loopback"):
        request_json("http://remote.invalid:8765", "/api/search")
    with pytest.raises(ValueError, match="loopback"):
        OllamaBackend("http://remote.invalid:11434", "fixture").pull("fixture")
    assert len(seen) == 1
