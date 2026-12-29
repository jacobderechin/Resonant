import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest

from backend import stem_process


def test_process_job_close_is_idempotent():
    group = stem_process.ProcessJob()
    try:
        if os.name == "nt":
            assert group.name
            with pytest.raises(ValueError):
                stem_process.join_process_job(None)
        else:
            assert group.name is None
            stem_process.join_process_job(group.name)
    finally:
        group.close()
        group.close()


@pytest.mark.skipif(os.name != "nt", reason="Windows job object")
def test_forced_owner_exit_stops_busy_spawned_worker_and_its_child(tmp_path):
    owner_code = """
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from backend.stem_process import ProcessJob, join_process_job
job = ProcessJob()
with ProcessPoolExecutor(1, mp_context=get_context("spawn"),
        initializer=join_process_job, initargs=(job.name,)) as pool:
    worker_pid = pool.submit(os.getpid).result(timeout=10)
    Path("owner-worker").write_text(f"{os.getpid()} {worker_pid}")
    pool.submit(subprocess.run, [sys.executable, "-I", "-B", "-c", sys.argv[2]],
                creationflags=subprocess.CREATE_NO_WINDOW, check=True).result()
"""
    child_code = """
from pathlib import Path
import os, time
Path("child").write_text(str(os.getpid()))
time.sleep(30)
"""
    workspace = Path(__file__).resolve().parents[1]
    launcher = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", owner_code, str(workspace), child_code],
        cwd=tmp_path, creationflags=subprocess.CREATE_NO_WINDOW,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        ready = tmp_path / "child"
        deadline = time.monotonic() + 15
        while not ready.exists() or not ready.stat().st_size:
            if launcher.poll() is not None:
                pytest.fail(str(launcher.communicate()))
            assert time.monotonic() < deadline
            time.sleep(0.05)
        owner_pid, worker_pid = (tmp_path / "owner-worker").read_text().split()
        owner = psutil.Process(int(owner_pid))
        worker = psutil.Process(int(worker_pid))
        child = psutil.Process(int(ready.read_text()))
        assert launcher.pid in (owner.pid, owner.ppid())
        assert worker.is_running() and child.is_running()
        owner.kill()
        launcher.wait(timeout=5)
        _, survivors = psutil.wait_procs([worker, child], timeout=5)
        assert not survivors
    finally:
        if launcher.poll() is None:
            for process in psutil.Process(launcher.pid).children(recursive=True):
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
            launcher.kill()
        launcher.communicate(timeout=35)
