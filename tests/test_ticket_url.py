"""The ticket tool address is private config: not in tracked code, and a clear error when unset."""
import os
import pathlib
import subprocess
import sys
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import serve_reports as S

PRIVATE = "tail4b4" + "f99"


class TicketUrl(unittest.TestCase):
    def test_unset_points_at_local_route(self):
        with mock.patch.dict(os.environ, {}, clear=False), \
                mock.patch.object(S, "TICKET_URL_FILE", "/nonexistent/ticket_url.txt"):
            os.environ.pop("NFLFORECAST_TICKET_URL", None)
            self.assertEqual(S.ticket_url(), S.TICKET_UNSET_PATH)

    def test_env_wins(self):
        with mock.patch.dict(os.environ, {"NFLFORECAST_TICKET_URL": " https://x.example/api/tickets "}):
            self.assertEqual(S.ticket_url(), "https://x.example/api/tickets")

    def test_file_used_when_no_env(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = pathlib.Path(d) / "ticket_url.txt"
            f.write_text("https://y.example/api/tickets\nignored\n")
            with mock.patch.dict(os.environ, {}), mock.patch.object(S, "TICKET_URL_FILE", str(f)):
                os.environ.pop("NFLFORECAST_TICKET_URL", None)
                self.assertEqual(S.ticket_url(), "https://y.example/api/tickets")

    def test_no_tracked_file_outside_docs_names_the_machine(self):
        try:
            out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                                 text=True, check=True).stdout.split("\n")
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("git not available")
        hits = []
        for rel in filter(None, out):
            if rel.startswith("docs/"):
                continue
            try:
                if PRIVATE in (ROOT / rel).read_text(errors="ignore"):
                    hits.append(rel)
            except OSError:
                pass
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
