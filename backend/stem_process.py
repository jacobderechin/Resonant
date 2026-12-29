from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import threading
import uuid


class _BasicLimits(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_longlong),
        ("PerJobUserTimeLimit", ctypes.c_longlong),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _BasicLimits),
        ("IoInfo", ctypes.c_ulonglong * 6),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def _kernel():
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.OpenJobObjectW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    api.OpenJobObjectW.restype = wintypes.HANDLE
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD,
    ]
    api.CloseHandle.argtypes = [wintypes.HANDLE]
    return api


class ProcessJob:
    def __init__(self) -> None:
        self.name: str | None = None
        self._handle: int | None = None
        self._lock = threading.Lock()
        if os.name != "nt":
            return
        self._api = _kernel()
        self.name = "Local\\Resonant-" + uuid.uuid4().hex
        handle = self._api.CreateJobObjectW(None, self.name)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        self._handle = handle
        try:
            limits = _ExtendedLimits()
            limits.BasicLimitInformation.LimitFlags = 0x2000
            if not self._api.SetInformationJobObject(
                handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._api.CloseHandle(self._handle)
                self._handle = None


def join_process_job(name: str | None) -> None:
    if os.name != "nt":
        return
    if not name:
        raise ValueError("Windows workers require a process job name")
    api = _kernel()
    job = api.OpenJobObjectW(0x0001, False, name)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not api.AssignProcessToJobObject(job, api.GetCurrentProcess()):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        api.CloseHandle(job)


def run_stem_command(command: list[str], *, timeout: float, input: bytes | None = None,
                     stdout: int, stderr: int) -> subprocess.CompletedProcess:
    if os.name != "nt":
        return subprocess.run(command, input=input, stdout=stdout, stderr=stderr, timeout=timeout)

    job = ProcessJob()
    try:
        assert job.name is not None
        helper = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), job.name, *command]
        with subprocess.Popen(
            helper, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
            stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW,
        ) as process:
            try:
                out, err = process.communicate(input, timeout=timeout)
            except BaseException:
                job.close()
                process.kill()
                process.communicate()
                raise
            return subprocess.CompletedProcess(command, process.returncode, out, err)
    finally:
        job.close()


if __name__ == "__main__":
    join_process_job(sys.argv[1])
    sys.exit(subprocess.call(
        sys.argv[2:], stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ))
