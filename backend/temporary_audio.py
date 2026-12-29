from __future__ import annotations

import os
from pathlib import Path
import re
import stat
from uuid import uuid4

import psutil

_SESSION = f"{os.getpid()}-{uuid4().hex}"


def session_dir(cache: Path) -> Path:
    root = cache.resolve() / "temporary-audio"
    root.mkdir(parents=True, exist_ok=True)
    if not _ordinary(root):
        raise ValueError("Unexpected temporary audio location")
    directory = root / _SESSION
    directory.mkdir(exist_ok=True)
    if not _ordinary(directory) or directory.resolve() != directory:
        raise ValueError("Unexpected temporary audio location")
    return directory


def _ordinary(path: Path) -> bool:
    return not path.is_symlink() and not (
        getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def clear_abandoned_audio(cache: Path, *, owner_pid: int | None = None) -> None:
    root = cache / "temporary-audio"
    if not root.is_dir() or not _ordinary(root):
        return
    for directory in root.iterdir():
        match = re.fullmatch(r"([1-9][0-9]{0,9})-[a-f0-9]{32}", directory.name)
        if not match or int(match[1]) > 2**31 - 1:
            continue
        pid = int(match[1])
        if (owner_pid is not None and pid != owner_pid) or psutil.pid_exists(pid):
            continue
        try:
            if not directory.is_dir() or not _ordinary(directory):
                continue
            for path in directory.iterdir():
                if not _ordinary(path):
                    continue
                if path.is_file() and re.fullmatch(
                    r"(?:[a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})\.[a-z0-9]{3,4}",
                    path.name,
                ):
                    path.unlink()
                elif path.is_dir() and re.fullmatch(r"stems-[a-z0-9_]+", path.name):
                    for stem in ("drums", "vocals", "bass", "other"):
                        (path / f"{stem}.wav").unlink(missing_ok=True)
                    path.rmdir()
            directory.rmdir()
        except OSError:
            continue


if __name__ == "__main__":
    import sys
    import time

    owner = int(sys.argv[1])
    cache = Path(__file__).resolve().parents[1] / ".data" / "cache"
    root = cache / "temporary-audio"
    if all(path.is_dir() and _ordinary(path) for path in (cache.parent, cache, root)):
        for attempt in range(6):
            clear_abandoned_audio(cache, owner_pid=owner)
            if not any(root.glob(f"{owner}-*")):
                break
            if attempt < 5:
                time.sleep(0.15)
