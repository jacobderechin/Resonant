from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.config import get_settings, is_loopback_authority


class RequestSecurityTest(unittest.TestCase):
    def test_host_authority_accepts_localhost_and_loopback_literals(self):
        for authority in ("localhost", "LOCALHOST:8765", "127.0.0.1:8765", "127.10.20.30", "[::1]", "[0:0:0:0:0:0:0:1]:8765"):
            with self.subTest(authority=authority):
                self.assertTrue(is_loopback_authority(authority))

    def test_host_authority_rejects_ambiguous_and_nonlocal_values(self):
        for authority in (
            "", "evil.example:8765", "localhost.evil.example", "0.0.0.0:8765",
            "192.168.1.10", "[2001:db8::1]", "::1", "[::1", "localhost:",
            "localhost:bad", "localhost:65536", "localhost:0", "user@localhost",
            "localhost/evil", "localhost?x", "localhost#x", "localhost,evil.example",
            " localhost", "localhost\t", "localhost\\evil", "127.0.0.1%00.evil.example",
        ):
            with self.subTest(authority=authority):
                self.assertFalse(is_loopback_authority(authority))

    def test_relative_data_setting_is_resolved_before_derived_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            relative = os.path.relpath(directory)
            with patch.dict(os.environ, {"SAMPLE_LIBRARY_DATA": relative}):
                settings = get_settings()
            self.assertEqual(settings.data_dir, Path(directory).resolve())
            self.assertEqual(settings.database_path, settings.data_dir / "catalog.sqlite3")
            self.assertEqual(settings.cache_dir, settings.data_dir / "cache")


if __name__ == "__main__":
    unittest.main()
