"""The team names come from a saved copy, so a GitHub fault cannot stop a report
run (approved 2026-11-28). Temp data folder and database, network blocked."""
import contextlib
import io
import json
import pathlib
import socket
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_reports
from nflforecast import credits as CR, db as DB, report as RP

PAIRS = [["Los Angeles Rams", "LA"], ["Los Angeles Rams", "LAR"],
         ["Green Bay Packers", "GB"]]


class Frame:
    """Stands in for the polars frame that nflreadpy returns."""
    def __init__(self, pairs):
        self.df = pd.DataFrame(pairs, columns=["team_name", "team_abbr"])

    def to_pandas(self):
        return self.df


class Base(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.copy = self.tmp / DB.TEAMS_FILE
        self.record = self.tmp / DB.TEAMS_ALERT_FILE
        day = (pd.Timestamp.now(tz="America/New_York") + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
        with contextlib.closing(sqlite3.connect(self.tmp / "t.db")) as con, con:
            con.execute("CREATE TABLE schedules (game_id TEXT, gameday TEXT, gametime TEXT, "
                        "away_team TEXT, home_team TEXT)")
            con.execute("INSERT INTO schedules VALUES ('g1', ?, '13:00', 'GB', 'LA')", (day,))
        # No test here may reach the network.
        refuse = OSError("network blocked by the test")
        # run_reports.main() sets the save flag; the patch puts it back.
        for p in (mock.patch.object(DB, "SAVE_TEAM_COPY", True),
                  mock.patch.object(DB, "DB_PATH", self.tmp / "t.db"),
                  mock.patch.object(DB, "DATA_DIR", self.tmp),
                  mock.patch("socket.getaddrinfo", side_effect=refuse),
                  mock.patch.object(socket.socket, "connect", side_effect=refuse)):
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("nflreadpy.load_teams", side_effect=ConnectionError("504 Gateway Time-out"))
        self.load = p.start()
        self.addCleanup(p.stop)

    def save(self, pairs):
        self.copy.write_text(json.dumps(pairs))


class TeamNames(Base):
    def test_good_copy_makes_no_download(self):
        self.save(PAIRS)
        self.assertEqual(DB.team_abbr_map(),
                         {"Los Angeles Rams": "LA", "Green Bay Packers": "GB"})
        self.load.assert_not_called()

    def test_first_download_is_saved_and_lar_is_dropped(self):
        self.load.side_effect = None
        self.load.return_value = Frame(PAIRS)
        self.record.write_text("{}")
        self.assertEqual(DB.team_abbr_map()["Los Angeles Rams"], "LA")
        self.assertEqual(json.loads(self.copy.read_text()), PAIRS)
        self.assertFalse(self.record.exists())
        DB.team_abbr_map()
        self.assertEqual(self.load.call_count, 1)

    def test_dry_run_flag_saves_and_removes_nothing(self):
        DB.SAVE_TEAM_COPY = False
        self.load.side_effect = None
        self.load.return_value = Frame(PAIRS)
        self.record.write_text("{}")
        self.assertIn("Los Angeles Rams", DB.team_abbr_map())
        self.assertFalse(self.copy.exists())
        self.assertTrue(self.record.exists())

    def test_copy_without_an_upcoming_team_downloads_again(self):
        self.save([["Green Bay Packers", "GB"]])
        self.load.side_effect = None
        self.load.return_value = Frame(PAIRS)
        self.assertIn("Los Angeles Rams", DB.team_abbr_map())
        self.assertEqual(json.loads(self.copy.read_text()), PAIRS)

    def test_older_copy_is_used_when_the_download_fails(self):
        self.save([["Green Bay Packers", "GB"]])
        self.assertEqual(DB.team_abbr_map(), {"Green Bay Packers": "GB"})
        self.load.assert_called_once()

    def test_bad_copy_is_replaced(self):
        self.copy.write_text("{not json")
        self.load.side_effect = None
        self.load.return_value = Frame(PAIRS)
        DB.team_abbr_map()
        self.assertEqual(json.loads(self.copy.read_text()), PAIRS)

    def test_incomplete_download_is_not_saved(self):
        self.load.side_effect = None
        self.load.return_value = Frame([["Green Bay Packers", "GB"]])
        self.assertEqual(DB.team_abbr_map(), {"Green Bay Packers": "GB"})
        self.assertFalse(self.copy.exists())

    def test_two_live_abbrs_for_one_name_still_raise(self):
        self.load.side_effect = None
        self.load.return_value = Frame([["Same", "GB"], ["Same", "LA"]])
        with self.assertRaises(ValueError):
            DB.team_abbr_map()
        self.assertFalse(self.copy.exists())

    def test_no_copy_and_no_download_raises_named_error(self):
        with self.assertRaisesRegex(DB.TeamNamesError, "504 Gateway Time-out"):
            DB.team_abbr_map()

    def test_failed_odds_event_call_still_gets_the_games(self):
        """Network blocked, odds event call fails: the real team_abbr_map reads
        the copy and the games come from the schedules table."""
        self.save(PAIRS)
        with mock.patch.object(RP, "require", return_value="k"), \
             mock.patch.object(CR, "STATE", self.tmp / "credits.json"), \
             mock.patch.object(CR, "EVENTS_CACHE", self.tmp / "events.json"), \
             contextlib.redirect_stdout(io.StringIO()):
            ev = RP.upcoming_events()
        self.assertEqual(list(ev.id), ["sched:g1"])
        self.assertEqual(list(ev.away_team), ["Green Bay Packers"])
        self.assertEqual(list(ev.home_team), ["Los Angeles Rams"])
        self.assertIn("odds API event list failed", RP.fallback_reason)
        self.load.assert_not_called()


class Alert(Base):
    def setUp(self):
        super().setUp()
        p = mock.patch("nflforecast.slack.post", return_value="ok")
        self.post = p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(run_reports, "check_missed")
        self.missed = p.start()
        self.addCleanup(p.stop)
        p = mock.patch.object(run_reports, "save_td_chances")
        p.start()
        self.addCleanup(p.stop)

    def run_job(self, *flags):
        """One scheduled pass with the odds event call failing (network blocked)."""
        with mock.patch.object(sys, "argv", ["run_reports.py", "auto", *flags]), \
             mock.patch.object(RP, "require", return_value="k"), \
             mock.patch.object(CR, "STATE", self.tmp / "credits.json"), \
             mock.patch.object(CR, "EVENTS_CACHE", self.tmp / "events.json"), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(DB.TeamNamesError):
                run_reports.main()

    def test_one_alert_for_many_runs(self):
        self.run_job()
        self.run_job()
        self.post.assert_called_once()
        self.assertIn("504 Gateway Time-out", self.post.call_args.kwargs["text"])
        self.assertEqual(self.missed.call_count, 2)

    def test_refused_alert_is_tried_again(self):
        self.post.side_effect = [RuntimeError("slack 500"), "ok"]
        self.run_job()
        self.assertFalse(self.record.exists())
        self.run_job()
        self.assertEqual(self.post.call_count, 2)
        self.assertTrue(self.record.exists())

    def test_new_outage_alerts_again(self):
        self.run_job()
        self.save(PAIRS)
        DB.team_abbr_map()
        self.copy.unlink()
        self.run_job()
        self.assertEqual(self.post.call_count, 2)

    def test_dry_run_sends_nothing(self):
        self.run_job("--dry")
        self.post.assert_not_called()
        self.assertFalse(self.record.exists())


if __name__ == "__main__":
    unittest.main()
