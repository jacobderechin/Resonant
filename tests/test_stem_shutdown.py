import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import venv

import psutil
import pytest

from backend.stem_process import run_stem_command
from backend.stems import StemService


def test_stem_payload_keeps_per_stem_audio_warnings(tmp_path):
    updates = []
    jobs = SimpleNamespace(update=lambda *args, **kw: updates.append(kw))
    search = SimpleNamespace(search=lambda plan: SimpleNamespace(
        results=[], degraded=["Silent clip"] if Path(plan.audio_path).stem == "other" else [],
    ))
    service = StemService(tmp_path, jobs, search, None)
    paths = {name: tmp_path / f"{name}.wav" for name in ("drums", "bass", "other", "vocals")}
    service._match("fixture", paths, None, "similar", 0)
    assert "degraded" not in updates[0]["payload"]
    assert updates[-1]["payload"]["degraded"] == {"other": ["Silent clip"]}


@pytest.mark.skipif(os.name != "nt", reason="Windows job object")
def test_stem_worker_timeout_releases_all_inherited_pipes():
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_stem_command(
            [sys.executable, "-I", "-B", "-c", "import time; time.sleep(30)"],
            input=b"fixture", timeout=1, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    assert time.monotonic() - start < 10


@pytest.mark.skipif(os.name != "nt", reason="Windows desktop shutdown")
def test_stop_during_stem_worker_terminates_tree_and_cleans_only_this_session(tmp_path):
    workspace = Path(__file__).resolve().parents[1]
    fixture = tmp_path / "Windows test copy"
    data = fixture / ".data"
    data.mkdir(parents=True)
    for name in ("desktop/processes.ps1", "stop.ps1", "backend/temporary_audio.py"):
        target = fixture / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(workspace / name, target)
    env = fixture / ".venv"
    venv.EnvBuilder(with_pip=False).create(env)
    (env / "Lib/site-packages/test-dependencies.pth").write_text(
        str(Path(psutil.__file__).resolve().parents[1]), encoding="utf-8",
    )
    original = fixture / "original.wav"
    original.write_bytes(b"keep me")
    unrelated = data / "cache" / "temporary-audio" / ("987654-" + "b" * 32)
    unrelated.mkdir(parents=True)
    unrelated_file = unrelated / ("a" * 32 + ".wav")
    unrelated_file.write_bytes(b"other session")

    worker = """
from pathlib import Path
import os, sys, time
assert sys.stdin.buffer.read() == b"pcm"
with Path(sys.argv[1]).open("wb") as f:
    f.write(b"output")
    Path("worker.pid").write_text(str(os.getpid()))
    time.sleep(30)
"""
    owner = """
from pathlib import Path
import json, os, subprocess, sys, tempfile
sys.path.insert(0, sys.argv[1])
from backend.__main__ import windows_process_identity
from backend.stem_process import run_stem_command
from backend.temporary_audio import session_dir
state = {"api": windows_process_identity(), "launch_token": "a" * 32}
Path(".data/processes.json").write_text(json.dumps(state))
scratch = session_dir(Path(".data/cache"))
(scratch / ("c" * 32 + ".wav")).write_bytes(b"private upload")
stem = Path(tempfile.mkdtemp(prefix="stems-", dir=scratch)) / "drums.wav"
p = run_stem_command([sys.executable, "-I", "-B", "-c", sys.argv[2], str(stem)],
    input=b"pcm", timeout=40, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
raise AssertionError(p)
"""
    flags = subprocess.CREATE_NO_WINDOW
    api = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", owner, str(workspace), worker],
        cwd=fixture, creationflags=flags, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        ready = fixture / "worker.pid"
        deadline = time.monotonic() + 15
        while not ready.exists() or not ready.stat().st_size:
            if api.poll() is not None:
                pytest.fail(str(api.communicate()))
            assert time.monotonic() < deadline
            time.sleep(0.05)
        worker_process = psutil.Process(int(ready.read_text()))
        assert worker_process.is_running()
        current = next(p for p in unrelated.parent.iterdir() if p != unrelated)
        assert len(list(current.iterdir())) == 2
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
             "-File", str(fixture / "stop.ps1"), "-ExpectedLaunchToken", "a" * 32],
            cwd=fixture, creationflags=flags, timeout=15, capture_output=True, text=True,
        )
        assert result.returncode == 0, (result.stdout, result.stderr)
        api.wait(timeout=5)
        assert not worker_process.is_running()
        assert not current.exists(), (result.stdout, result.stderr)
        assert original.read_bytes() == b"keep me"
        assert unrelated_file.read_bytes() == b"other session"
    finally:
        if api.poll() is None:
            api.kill()
        api.communicate(timeout=45)
