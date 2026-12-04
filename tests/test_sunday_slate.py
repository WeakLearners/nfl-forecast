"""The Sunday slate page (NFL-0002) and the touchdown-chance save step."""
import ast
import json
import pathlib
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "td"))

import serve_reports as SR
import run_reports
import save_chances as SC

ET = ZoneInfo("America/New_York")


def leg(p, s, mp, pick=True, tm="AAA", line=10.5, bp=None):
    return {"p": p, "tm": tm, "s": s, "mp": mp, "pick": 1 if pick else None, "line": line,
            "price": -120, "bp": mp - 0.05 if bp is None else bp, "role": "WR1", "vs": "BBB", "game": "AAA @ BBB",
            "kick": "2026-12-06 13:00", "file": "x.html"}


class SundayFilter(unittest.TestCase):
    def test_only_sunday_games(self):
        k = {(2026, 13, "T", "H"): "2026-12-03 20:15",   # Thursday
             (2026, 13, "F", "H"): "2026-12-04 20:00",   # Friday
             (2026, 13, "S", "H"): "2026-12-05 20:00",   # Saturday
             (2026, 13, "L", "J"): "2026-12-06 09:30",   # London morning
             (2026, 13, "N", "H"): "2026-12-06 20:20",   # Sunday night
             (2026, 13, "M", "H"): "2026-12-07 20:15",   # Monday
             (2026, 12, "O", "H"): "2026-11-29 13:00"}   # other week
        with mock.patch.object(SR, "kickoffs", return_value=k):
            keys = [g["key"] for g in SR.sunday_games(2026, 13)]
        self.assertEqual(keys, ["L-J", "N-H"])

    def test_legs_from_other_days_are_not_on_the_board(self):
        with tempfile.TemporaryDirectory() as d:
            for n in ("report_2026_w13_AAA-BBB.html", "report_2026_w13_TTT-HHH.html"):
                pathlib.Path(d, n).write_text("x")
            legs = [leg("Sun Guy", "rushing_yards", .6),
                    dict(leg("Thu Guy", "rushing_yards", .9), game="TTT @ HHH")]
            k = {(2026, 13, "AAA", "BBB"): "2026-12-06 13:00",
                 (2026, 13, "TTT", "HHH"): "2026-12-03 20:15"}
            with mock.patch.object(SR, "kickoffs", return_value=k), \
                 mock.patch.object(SR, "ROOT", d), \
                 mock.patch.object(SR, "lined", return_value=legs), \
                 mock.patch.object(SR, "outcomes", return_value=({}, set())), \
                 mock.patch.object(SR, "td_chances", return_value={}):
                body, n = SR.sunday_panel(2026, 13)
        self.assertEqual(n, 1)
        self.assertIn("Sun Guy", body)
        self.assertNotIn("Thu Guy", body)


class Tables(unittest.TestCase):
    def test_one_row_per_player_keep_highest_average(self):
        # Higher model chance (.70) but a poor book chance: the average picks the .60/.66 leg.
        legs = [leg("A", "rushing_yards", .70, line=20.5, bp=.40),
                leg("A", "rushing_yards", .60, bp=.66),
                leg("B", "rushing_yards", .60, bp=.60)]
        rows = SR.board_tables(legs)["rushing"]
        self.assertEqual([r["p"] for r in rows], ["A", "B"])
        self.assertEqual(rows[0]["mp"], .60)
        self.assertAlmostEqual(rows[0]["avg"], .63)
        self.assertEqual(len({r["p"] for r in rows}), len(rows))

    def test_order_is_by_average_with_extras_interleaved(self):
        legs = [leg("Pick", "passing_yards", .52, bp=.50),
                leg("Easy", "passing_yards", .90, pick=False, bp=.88),
                leg("Mid", "passing_yards", .60, bp=.60)]
        rows = SR.board_tables(legs)["passing"]
        self.assertEqual([(r["p"], r["extra"]) for r in rows],
                         [("Easy", True), ("Mid", False), ("Pick", False)])
        self.assertEqual([round(r["avg"], 3) for r in rows], [.89, .60, .51])

    def test_average_decides_rank_not_model_alone(self):
        legs = [leg("HighModel", "rushing_yards", .70, bp=.40),   # avg .55
                leg("HighBook", "rushing_yards", .55, bp=.65)]    # avg .60
        rows = SR.board_tables(legs)["rushing"]
        self.assertEqual([r["p"] for r in rows], ["HighBook", "HighModel"])

    def test_fill_to_five_with_extras_and_no_more(self):
        legs = [leg(f"P{i}", "rushing_yards", .5 + i / 100, pick=i < 2) for i in range(9)]
        rows = SR.board_tables(legs)["rushing"]
        self.assertEqual(len(rows), 5)
        # Shortlisted players P0, P1 get in first. Extras P8, P7, P6 fill. Shown by average.
        self.assertEqual({r["p"] for r in rows if not r["extra"]}, {"P0", "P1"})
        self.assertEqual({r["p"] for r in rows if r["extra"]}, {"P8", "P7", "P6"})
        self.assertEqual([r["p"] for r in rows], ["P8", "P7", "P6", "P1", "P0"])

    def test_shortlisted_player_keeps_pick_leg_not_easier_unpicked_leg(self):
        legs = [leg("A", "receiving_yards", .55), leg("A", "receptions", .80, pick=False, line=2.5)]
        rows = SR.board_tables(legs)["receiving"]
        self.assertEqual(rows[0]["s"], "receiving_yards")
        self.assertFalse(rows[0]["extra"])

    def test_overall_is_shortlist_only_top_ten_no_completions(self):
        legs = [leg(f"P{i}", "receiving_yards", .5 + i / 100) for i in range(12)]
        legs += [leg("Comp", "completions", .99), leg("Easy", "rushing_yards", .98, pick=False)]
        rows = SR.board_tables(legs)["overall"]
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["p"], "P11")
        self.assertEqual([r["avg"] for r in rows], sorted((r["avg"] for r in rows), reverse=True))
        self.assertNotIn("Comp", [r["p"] for r in rows])
        self.assertNotIn("Easy", [r["p"] for r in rows])

    def test_receiving_takes_receptions_but_not_completions(self):
        legs = [leg("R", "receptions", .6), leg("Q", "completions", .9)]
        t = SR.board_tables(legs)
        self.assertEqual([r["p"] for r in t["receiving"]], ["R"])


class TdRows(unittest.TestCase):
    def test_top5_one_row_per_player_reported_games_only(self):
        saved = {"A-B": {"players": [{"p": f"P{i}", "tm": "A", "pos": "RB", "mp": i / 10} for i in range(1, 8)]
                         + [{"p": "P7", "tm": "A", "pos": "RB", "mp": .1}]},
                 "C-D": {"players": [{"p": "NoReport", "tm": "C", "pos": "RB", "mp": .99}]}}
        games = [{"key": "A-B", "game": "A @ B", "kick": "2026-12-06 13:00"},
                 {"key": "C-D", "game": "C @ D", "kick": "2026-12-06 13:00"}]
        with mock.patch.object(SR, "td_chances", return_value=saved), \
             mock.patch.object(SR, "report_games", return_value={"A-B": "r.html"}):
            rows = SR.td_rows(2026, 13, games)
        self.assertEqual([r["p"] for r in rows], ["P7", "P6", "P5", "P4", "P3"])

    def test_touchdowns_ranked_by_model_alone(self):
        saved = {"A-B": {"players": [{"p": "Low", "tm": "A", "pos": "RB", "mp": .2},
                                     {"p": "High", "tm": "A", "pos": "RB", "mp": .6}]}}
        games = [{"key": "A-B", "game": "A @ B", "kick": "2026-12-06 13:00"}]
        with mock.patch.object(SR, "td_chances", return_value=saved), \
             mock.patch.object(SR, "report_games", return_value={"A-B": "r.html"}):
            rows = SR.td_rows(2026, 13, games)
        self.assertEqual([r["p"] for r in rows], ["High", "Low"])
        self.assertNotIn("avg", rows[0])

    def test_grading_hit_miss_and_dnp(self):
        with tempfile.TemporaryDirectory() as d:
            db = pathlib.Path(d, "t.db")
            con = sqlite3.connect(db)
            con.execute("create table player_games(player_display_name, rushing_tds, receiving_tds,"
                        " season, week, season_type)")
            con.executemany("insert into player_games values (?,?,?,?,?,?)",
                            [("Scorer One", 1, 1, 2026, 13, "REG"), ("Blank Two", 0, 0, 2026, 13, "REG")])
            con.commit(); con.close()
            rows = [{"p": "Scorer One", "game": "A @ B"}, {"p": "Blank Two", "game": "A @ B"},
                    {"p": "Ghost Three", "game": "A @ B"}, {"p": "Later Four", "game": "C @ D"}]
            with mock.patch.object(SR, "DB", str(db)), \
                 mock.patch.object(SR, "outcomes", return_value=({}, {"A@B"})):
                SR.grade_td_rows(2026, 13, rows)
        self.assertEqual([(r["hit"], r["dnp"]) for r in rows],
                         [(True, False), (False, False), (None, True), (None, False)])
        self.assertEqual(rows[0]["actual"], 2)


class SaveStep(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = pathlib.Path(self.tmp.name)
        (d / "data").mkdir(); (d / "reports").mkdir()
        self.db = d / "data" / "nflprops.db"
        con = sqlite3.connect(self.db)
        con.execute("create table schedules(season, week, away_team, home_team, gameday, gametime)")
        con.executemany("insert into schedules values (2026,13,?,?,?,?)", [
            ("DET", "ATL", "2026-12-06", "13:00"),    # Sunday
            ("HOU", "PIT", "2026-12-06", "20:20"),    # Sunday night
            ("KC", "LA", "2026-12-03", "20:15"),      # Thursday
            ("DAL", "SEA", "2026-12-07", "20:15"),    # Monday
        ])
        con.commit(); con.close()
        for k in ("DET-ATL", "HOU-PIT", "KC-LA", "DAL-SEA"):
            (d / "reports" / f"report_2026_w13_{k}.html").write_text("x")
        self.env = mock.patch.dict("os.environ", {"NFLFORECAST_DATA_DIR": str(d / "data"),
                                                  "NFLFORECAST_REPORTS_DIR": str(d / "reports")})
        self.env.start()

    def tearDown(self):
        self.env.stop(); self.tmp.cleanup()

    def now(self, s):
        return datetime.strptime(s, "%Y-%m-%d %H:%M").replace(tzinfo=ET)

    def test_only_sunday_games_are_due(self):
        due = SC.due_games(self.now("2026-12-02 06:00"))
        self.assertEqual(sorted(k for _, _, k in due), ["DET-ATL", "HOU-PIT"])

    def test_saved_once_and_never_recomputed(self):
        t = self.now("2026-12-06 10:00")
        SC.save(2026, 13, {"DET-ATL": {"trained_on": 1, "players": [{"p": "A", "tm": "DET", "pos": "RB", "mp": .5}]}}, t)
        self.assertEqual([k for _, _, k in SC.due_games(t)], ["HOU-PIT"])
        SC.save(2026, 13, {"DET-ATL": {"trained_on": 2, "players": []}}, t)
        kept = SC.load(2026, 13)["DET-ATL"]
        self.assertEqual(kept["trained_on"], 1)
        self.assertEqual(len(kept["players"]), 1)

    def test_nothing_due_after_kickoff(self):
        due = SC.due_games(self.now("2026-12-06 13:01"))
        self.assertEqual([k for _, _, k in due], ["HOU-PIT"])
        self.assertEqual(SC.due_games(self.now("2026-12-06 21:00")), [])

    def test_game_without_report_is_not_due(self):
        (pathlib.Path(self.tmp.name) / "reports" / "report_2026_w13_HOU-PIT.html").unlink()
        due = SC.due_games(self.now("2026-12-06 10:00"))
        self.assertEqual([k for _, _, k in due], ["DET-ATL"])

    def test_run_trains_nothing_when_nothing_due(self):
        with mock.patch.object(SC, "compute", side_effect=AssertionError("trained")):
            self.assertEqual(SC.run(self.now("2026-12-06 21:00")), 0)

    def test_run_saves_due_games_then_stops(self):
        t = self.now("2026-12-06 10:00")
        fake = lambda s, w, keys: {k: {"trained_on": 1, "players": []} for k in keys}
        with mock.patch.object(SC, "compute", side_effect=fake) as c:
            self.assertEqual(SC.run(t), 2)
            self.assertEqual(SC.run(t), 0)
        self.assertEqual(c.call_count, 1)


class Hook(unittest.TestCase):
    def test_no_process_when_nothing_due(self):
        run = mock.Mock()
        self.assertFalse(run_reports.save_td_chances(run=run, due=[]))
        run.assert_not_called()

    def test_failure_does_not_raise(self):
        bad = lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="boom")
        boom = mock.Mock(side_effect=OSError("spawn failed"))
        for run in (bad, boom):
            with mock.patch("sys.stderr"), mock.patch("builtins.print"):
                self.assertFalse(run_reports.save_td_chances(run=run, due=[(2026, 13, "A-B")]))

    def test_timeout_does_not_raise(self):
        import subprocess
        run = mock.Mock(side_effect=subprocess.TimeoutExpired("x", 300))
        with mock.patch("sys.stderr"), mock.patch("builtins.print"):
            self.assertFalse(run_reports.save_td_chances(run=run, due=[(2026, 13, "A-B")]))

    def test_success(self):
        ok = lambda *a, **k: SimpleNamespace(returncode=0, stdout="td chances: saved\n", stderr="")
        with mock.patch("builtins.print"):
            self.assertTrue(run_reports.save_td_chances(run=ok, due=[(2026, 13, "A-B")]))

    def test_hook_runs_after_alerts_and_only_outside_dry_runs(self):
        src = (ROOT / "scripts" / "run_reports.py").read_text()
        i = src.index("check_missed(DRY, start)  # also after")
        self.assertIn("save_td_chances()", src[i:i + 300])
        self.assertIn("if not DRY:", src[i:i + 200])


class NoOddsCall(unittest.TestCase):
    def test_td_step_imports_nothing_from_odds(self):
        for f in (ROOT / "scripts" / "td" / "save_chances.py",):
            tree = ast.parse(f.read_text())
            names = set()
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    names.add(n.module or "")
                    names.update(a.name for a in n.names)
                elif isinstance(n, ast.Import):
                    names.update(a.name for a in n.names)
                elif isinstance(n, ast.Attribute):
                    names.add(n.attr)
                elif isinstance(n, ast.Name):
                    names.add(n.id)
            for bad in ("event_props", "events", "book_probs", "devig_yesno", "upcoming_events",
                        "nflforecast.odds", "requests", "urllib"):
                self.assertNotIn(bad, names, bad)


if __name__ == "__main__":
    unittest.main()
