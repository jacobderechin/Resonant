from unittest.mock import Mock, call, patch

import pytest
from watchfiles import Change

from backend.catalog import WatchManager
from backend.database import Database, utcnow


@pytest.fixture
def watcher(tmp_path):
    root = tmp_path / "library"
    root.mkdir()
    database = Database(tmp_path / "watch.sqlite")
    database.execute(
        "INSERT INTO library_roots(id,path,name,created_at) VALUES('root',?,'Library',?)",
        (str(root), utcnow()),
    )
    return WatchManager(Mock(), database, reconcile_minutes=30), root


def run_watch(manager, events):
    with patch("watchfiles.watch", return_value=iter(events)) as watch:
        manager._watch_root("root")
    options = watch.call_args.kwargs
    assert options["yield_on_timeout"] and options["rust_timeout"] > 0
    assert options["recursive"] and options["watch_filter"] is None


def test_writes_include_only_audio_and_ignore_matching_parent_timestamps(watcher):
    manager, root = watcher
    folder = root / "folder" / "nested"
    folder.mkdir(parents=True)
    audio, other = folder / "hats.WAV", root / "notes.txt"
    audio.touch()
    other.touch()
    run_watch(manager, [
        set(),
        {(Change.modified, str(other)), (Change.modified, str(root))},
        {(Change.added, str(audio)), (Change.modified, str(audio)),
         (Change.modified, str(root)), (Change.modified, str(other))},
        {(Change.modified, str(folder))},
        {(Change.modified, str(folder.parent))},
        set(),
    ])
    manager.catalog.enqueue_scan.assert_called_once_with("root", changed_paths=(audio,))


def test_busy_roots_coalesce_across_job_states_and_flush_once_on_timeout(watcher):
    manager, root = watcher
    a, b = root / "a.wav", root / "b.flac"
    a.touch()
    b.touch()
    manager.database.execute(
        """INSERT INTO jobs(id,kind,root_id,status,created_at,updated_at)
           VALUES('job','scan','root','queued',?,?)""",
        (utcnow(), utcnow()),
    )

    def events():
        yield {(Change.added, str(b))}
        for status in ("running", "pausing", "paused"):
            manager.catalog.enqueue_scan.assert_not_called()
            manager.database.execute("UPDATE jobs SET status=?", (status,))
            yield {(Change.modified, str(b)), (Change.modified, str(a))}
        yield set()
        manager.catalog.enqueue_scan.assert_not_called()
        manager.database.execute("UPDATE jobs SET status='completed'")
        yield set()
        yield set()

    run_watch(manager, events())
    manager.catalog.enqueue_scan.assert_called_once_with("root", changed_paths=(a, b))


def test_ambiguous_events_trigger_full_reconciliation_then_reset(watcher):
    manager, root = watcher
    audio, folder = root / "new.wav", root / "incoming"
    audio.touch()
    folder.mkdir()
    run_watch(manager, [
        {(Change.added, str(folder))},
        {(Change.modified, str(folder))},
        {(Change.deleted, str(root / "old.wav")), (Change.added, str(audio))},
        {(Change.deleted, str(root / "old folder"))},
        {(Change.modified, str(root / "vanished.wav"))},
        {(Change.modified, str(root.parent / "other.wav"))},
        {(Change.modified, str(audio))},
    ])
    assert manager.catalog.enqueue_scan.call_args_list == [
        *([call("root")] * 6), call("root", changed_paths=(audio,)),
    ]


def test_overflow_while_busy_stays_full_until_dispatch(watcher):
    manager, root = watcher
    paths = [root / f"{n}.wav" for n in range(3)]
    for path in paths:
        path.touch()
    manager.database.execute(
        """INSERT INTO jobs(id,kind,root_id,status,created_at,updated_at)
           VALUES('job','scan','root','running',?,?)""",
        (utcnow(), utcnow()),
    )

    def events():
        for path in paths:
            yield {(Change.added, str(path))}
        manager.catalog.enqueue_scan.assert_not_called()
        manager.database.execute("UPDATE jobs SET status='completed'")
        yield {(Change.modified, str(paths[0]))}
        yield set()

    with patch("backend.catalog._MAX_CHANGED_PATHS", 2):
        run_watch(manager, events())
    manager.catalog.enqueue_scan.assert_called_once_with("root")


def test_deleted_root_releases_idle_watcher(watcher):
    manager, _root = watcher
    manager._watched.add("root")

    def events():
        manager.database.execute("DELETE FROM library_roots")
        yield set()
        pytest.fail("Watcher continued after root deletion")

    with patch("backend.catalog.time.monotonic", side_effect=[0, 61]):
        run_watch(manager, events())
    manager.catalog.enqueue_scan.assert_not_called()
    assert not manager._watched
