from __future__ import annotations

import json
import os
from pathlib import Path


def windows_process_identity() -> dict:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
    if not kernel32.GetProcessTimes(
        kernel32.GetCurrentProcess(),
        ctypes.byref(created), ctypes.byref(exited), ctypes.byref(kernel), ctypes.byref(user),
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    filetime_ticks = (created.dwHighDateTime << 32) | created.dwLowDateTime
    return {"id": os.getpid(), "started_at_ticks": str(filetime_ticks + 504911232000000000)}


def main() -> None:
    identity_setting = os.environ.get("RESONANT_PROCESS_IDENTITY_FILE")
    identity_path = Path(identity_setting) if os.name == "nt" and identity_setting else None
    identity = windows_process_identity() if identity_path else None
    if identity_path:
        identity_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = identity_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(identity), encoding="utf-8")
        temporary.replace(identity_path)
    pid_path = None
    try:
        import uvicorn
        from .config import get_settings

        settings = get_settings()
        pid_path = settings.data_dir / "api.pid"
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()), encoding="ascii")
        uvicorn.run(
            "backend.app:app",
            host=settings.host,
            port=settings.port,
            reload=False,
            log_level="info",
        )
    finally:
        if pid_path and pid_path.exists() and pid_path.read_text(encoding="ascii").strip() == str(os.getpid()):
            pid_path.unlink()
        if identity_path and identity_path.exists():
            if json.loads(identity_path.read_text(encoding="utf-8")) == identity:
                identity_path.unlink()


if __name__ == "__main__":
    main()
