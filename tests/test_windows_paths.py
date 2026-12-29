from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import system


class WindowsPathTests(unittest.TestCase):
    @patch("backend.system.subprocess.run")
    def test_copy_keeps_sample_path_in_one_argument(self, run):
        sample = Path("Zoë’s ‘kit’ [🎧]") / "Drum's “take” & $mix.wav"
        run.return_value = subprocess.CompletedProcess([], 0, "", "")
        system.copy_windows_sample(sample)
        argv = run.call_args.args[0]
        self.assertNotIn("-Command", argv)
        self.assertEqual(argv[-4], "-File")
        self.assertEqual(Path(argv[-3]).name, "copy_sample.ps1")
        self.assertEqual(argv[-2:], ["-SamplePath", str(sample)])

    @patch("backend.system.subprocess.run")
    def test_copy_reports_powershell_failures(self, run):
        run.return_value = subprocess.CompletedProcess([], 1, "", "Clipboard busy")
        with self.assertRaisesRegex(RuntimeError, "Clipboard busy"):
            system.copy_windows_sample(Path("sample.wav"))

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell argument binding")
    @patch("backend.system.ctypes.windll.user32.GetForegroundWindow", return_value=123)
    def test_real_powershell_preserves_unicode_paths_with_inert_helpers(self, _foreground):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "Zoë’s ‘音楽’ & DJ's “studio”"
            root.mkdir()
            sample = root / "🎧 [v2] ‘take’ $mix.wav"
            (root / "copy_sample.ps1").write_text(
                'param([string]$SamplePath)\n'
                '[IO.File]::WriteAllText("$PSScriptRoot\\received.txt", $SamplePath)\n',
                encoding="ascii",
            )
            (root / "folder_picker.ps1").write_text(
                'param([long]$OwnerHandle)\n'
                'if ($OwnerHandle -ne 123) { exit 1 }\n'
                '[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n'
                '[Console]::Write($PSScriptRoot)\n',
                encoding="ascii",
            )
            with patch.object(system, "__file__", str(root / "system.py")):
                system.copy_windows_sample(sample)
                self.assertEqual((root / "received.txt").read_text(encoding="utf-8-sig"), str(sample))
                self.assertEqual(system.choose_windows_folder(), str(root))
