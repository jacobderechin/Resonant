import json
import os
from pathlib import Path
import subprocess
import unittest

from backend.__main__ import windows_process_identity


class ProcessIdentityTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows process identity uses native FILETIME")
    def test_native_creation_time_matches_powershell_exactly(self):
        helper = Path(__file__).resolve().parents[1] / "desktop" / "processes.ps1"
        quoted_helper = str(helper).replace("'", "''")
        result = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
                f". '{quoted_helper}'; Get-ResonantProcessIdentity {os.getpid()} | ConvertTo-Json -Compress",
            ],
            capture_output=True, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(windows_process_identity(), json.loads(result.stdout))


if __name__ == "__main__":
    unittest.main()
