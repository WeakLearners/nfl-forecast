"""A game that starts in 30 minutes or less with no recorded post gets one alert
(Sean, approved 2026-11-27). No network, no real database, no real state file."""
import contextlib
import json
import pathlib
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
from nflforecast import report as RP, schedule as SC

# Sunday 2026-11-29, 12:40 ET. WAS@NYG starts in 20 minutes.
NOW = pd.Timestamp("2026-11-29 17:40", tz="UTC")
TK = "2026:12:WAS@NYG"


class MissedPosts(unittest.TestCase):
    def _due(self, minutes, state=None, alerted=()):
        games = pd.DataFrame([{"tk": TK, "ct": NOW + pd.Timedelta(minutes=minutes)}])
        return list(SC.missed_posts(games, NOW, NOW, state or {}, alerted).tk)

    def test_window(self):
        self.assertEqual(self._due(30), [TK])
        self.assertEqual(self._due(1), [TK])
        self.assertEqual(self._due(31), [])
        self.assertEqual(self._due(0), [])
        self.assertEqual(self._due(-5), [])

    def test_kickoff_during_the_pass_counts(self):
        games = pd.DataFrame([{"tk": TK, "ct": NOW - pd.Timedelta(minutes=1)}])
        start = NOW - pd.Timedelta(minutes=3)
        self.assertEqual(list(SC.missed_posts(games, start, NOW, {}, ()).tk), [TK])

    def test_recorded_post_or_earlier_alert_stops_it(self):
        self.assertEqual(self._due(20, {"posted_games": {TK: "t"}}), [])
        self.assertEqual(self._due(20, alerted={TK: "t"}), [])

    def test_state_from_before_the_record(self):
        built = {"games": {"e1": {"tk": TK}}, "posted_ids": {"e1": "k"}}
        self.assertEqual(self._due(20, built), [])
        # In a posted sitting but never built: not posted.
        self.assertEqual(self._due(20, {"games": {}, "posted_ids": {"e1": "k"}}), [TK])
        # Built, sitting still waits: not posted.
        self.assertEqual(self._due(20, {"games": {"e1": {"tk": TK}}, "posted_ids": {}}), [TK])


class CheckMissed(unittest.TestCase):
    def setUp(self):
        tmp = pathlib.Path(tempfile.mkdtemp())
        self.state, self.record = tmp / "report_state.json", tmp / "missed_alerts.json"
        db = tmp / "t.db"
        with contextlib.closing(sqlite3.connect(db)) as con, con:
            con.execute("CREATE TABLE schedules (season, week, gameday, gametime, away_team, home_team)")
            con.executemany("INSERT INTO schedules VALUES (?,?,?,?,?,?)", [
                (2026, 12, "2026-11-29", "13:00", "WAS", "NYG"),
                (2026, 12, "2026-11-29", "16:25", "GB", "LA")])

        @contextlib.contextmanager
        def connect():
            with contextlib.closing(sqlite3.connect(db)) as con:
                yield con

        for p in (mock.patch.object(run_reports, "STATE", self.state),
                  mock.patch("nflforecast.db.connect", connect),
                  mock.patch("nflforecast.db.team_abbr_map", side_effect=OSError("no GitHub"))):
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch("nflforecast.slack.post", return_value="ok")
        self.post = p.start()
        self.addCleanup(p.stop)

    def check(self, dry=False):
        run_reports.check_missed(dry, NOW, now=NOW)

    def test_one_alert_names_game_and_kickoff(self):
        self.check()
        self.check()
        self.post.assert_called_once()
        text = self.post.call_args.kwargs["text"]
        self.assertIn("WAS@NYG", text)
        self.assertIn("Sun 1:00 PM ET", text)
        self.assertEqual(list(json.loads(self.record.read_text())), [TK])
        self.assertFalse(self.state.exists())  # the post state is never written

    def test_posted_game_gets_no_alert(self):
        self.state.write_text(json.dumps({"posted": {}, "games": {}, "posted_games": {TK: "t"}}))
        self.check()
        self.post.assert_not_called()

    def test_dry_sends_and_writes_nothing(self):
        self.check(dry=True)
        self.post.assert_not_called()
        self.assertFalse(self.record.exists())

    def test_refused_alert_does_not_raise_and_is_tried_again(self):
        self.post.side_effect = [RuntimeError("slack 500"), "ok"]
        self.check()
        self.assertFalse(self.record.exists())
        self.check()
        self.assertEqual(self.post.call_count, 2)
        self.assertTrue(self.record.exists())

    def test_check_failure_does_not_raise(self):
        with mock.patch.object(run_reports, "games_near", side_effect=sqlite3.OperationalError("locked")):
            self.check()
        self.post.assert_not_called()


class AutoRunsTheCheck(unittest.TestCase):
    def _main(self, argv, **auto):
        with mock.patch.object(sys, "argv", ["run_reports.py"] + argv), \
             mock.patch.object(run_reports, "auto", **auto), \
             mock.patch.object(run_reports, "save_td_chances"), \
             mock.patch.object(run_reports, "check_missed") as check:
            try:
                run_reports.main()
            finally:
                self.check = check

    def test_after_a_normal_pass(self):
        self._main(["auto"], return_value=None)
        self.check.assert_called_once()
        self.assertFalse(self.check.call_args[0][0])

    def test_after_a_failed_pass_and_the_error_stays(self):
        with self.assertRaises(RuntimeError):
            self._main(["auto"], side_effect=RuntimeError("slack 400"))
        self.check.assert_called_once()

    def test_dry_flag_reaches_the_check(self):
        self._main(["auto", "--dry"], return_value=None)
        self.assertTrue(self.check.call_args[0][0])


class PostIsRecorded(unittest.TestCase):
    """auto() writes posted_games for the games in a post, and only for them."""

    def _auto(self, state, build, post_exc=None):
        tmp = pathlib.Path(tempfile.mkdtemp())
        path = self.path = tmp / "report_state.json"
        path.write_text(json.dumps(state))
        kick = pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=40)
        ev = pd.DataFrame([{"id": i, "away_team": a, "home_team": h, "ct": kick,
                            "et": kick.tz_convert("America/New_York")}
                           for i, a, h in (("e1", "A", "B"), ("e2", "C", "D"))])

        def fake_build(RP_, e, season, week, a, h, *x, **k):
            if e.id not in build:
                return None, "9"
            return dict(away=a, home=h, when="w", n=0, pay=None, joint=None, lines=""), "9"

        with mock.patch.object(run_reports, "STATE", path), \
             mock.patch.object(run_reports, "build_game", side_effect=fake_build), \
             mock.patch.object(run_reports, "game_week", return_value=(2026, 12)), \
             mock.patch.object(RP, "upcoming_events", return_value=ev), \
             mock.patch.object(RP, "report_path", return_value=tmp / "none.html"), \
             mock.patch("nflforecast.db.team_abbr_map", return_value={x: x for x in "ABCD"}), \
             mock.patch("nflforecast.rating.write_rankings", return_value=tmp / "rk.html"), \
             mock.patch("nflforecast.slack.post", return_value="ok", side_effect=post_exc):
            run_reports.auto(6, False)
        return json.loads(path.read_text())

    def test_partial_sitting_records_only_the_built_game(self):
        st = self._auto({"posted": {}, "games": {}}, build={"e1"})
        self.assertEqual(SC.posted_games(st), {"2026:12:A@B"})
        self.assertEqual(list(st["posted_games"]), ["2026:12:A@B"])

    def test_late_post_is_recorded(self):
        first = self._auto({"posted": {}, "games": {}}, build={"e1"})
        st = self._auto(first, build={"e2"})
        self.assertEqual(set(st["posted_games"]), {"2026:12:A@B", "2026:12:C@D"})

    def test_failed_post_records_nothing(self):
        with self.assertRaises(RuntimeError):
            self._auto({"posted": {}, "games": {}}, build={"e1", "e2"},
                       post_exc=RuntimeError("slack 500"))
        st = json.loads(self.path.read_text())
        self.assertNotIn("posted_games", st)
        self.assertEqual(st["posted"], {})


if __name__ == "__main__":
    unittest.main()
