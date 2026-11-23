"""A game with a fresh saved board is not paid for twice (2026-11-22).
No network: urlopen is mocked and must not be called."""
import json
import pathlib
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from nflforecast import config as C, credits as CR, report as RP

PAYLOAD = {"bookmakers": [{"markets": [{"key": "player_pass_yds_alternate", "outcomes": [
    {"name": "Over", "description": "A Player", "point": 200.5, "price": -150}]}]}]}


class BoardReuse(unittest.TestCase):
    def setUp(self):
        self.d = pathlib.Path(tempfile.mkdtemp())
        (self.d / "boards").mkdir()
        self.p = [mock.patch.object(C, "DATA_DIR", self.d),
                  mock.patch.object(CR, "STATE", self.d / "credits.json"),
                  mock.patch.object(CR, "LOG", self.d / "credit_log.csv")]
        for p in self.p:
            p.start()
        CR.context = "S1"

    def tearDown(self):
        for p in self.p:
            p.stop()

    def save(self, minutes_ago, payload=PAYLOAD):
        ts = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y%m%d-%H%M%S")
        (self.d / "boards" / f"2026_w10_CAR-NO_{ts}.json").write_text(json.dumps(payload))

    def test_fresh_board_is_reused_with_no_call(self):
        self.save(70)
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("paid call")):
            lines, _ = RP.event_lines("abc", season=2026, week=10, teams=["CAR", "NO"])
        self.assertEqual(len(lines), 1)
        self.assertIn("reused", (self.d / "credit_log.csv").read_text())

    def test_old_board_is_not_reused(self):
        self.save(180)
        self.assertIsNone(C.latest_board(2026, 10, ["CAR", "NO"]))

    def test_other_game_is_not_reused(self):
        self.save(10)
        self.assertIsNone(C.latest_board(2026, 10, ["KC", "ATL"]))

    def test_board_with_no_lines_is_not_reused(self):
        self.save(10, {"bookmakers": []})
        with mock.patch("nflforecast.report.require", return_value="k"), \
             mock.patch("nflforecast.credits.fetch", return_value=(None, 100)) as f:
            RP.event_lines("abc", season=2026, week=10, teams=["CAR", "NO"])
        f.assert_called_once()


if __name__ == "__main__":
    unittest.main()
