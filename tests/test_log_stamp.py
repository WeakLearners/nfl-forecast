"""In the scheduled mode each log line has its time, each pass has one start and
one end line, and no secret reaches a log (Sean, approved 2026-11-30).
No network, no real database, no real secret."""
import contextlib
import io
import os
import pathlib
import re
import subprocess
import sys
import traceback
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_reports

STAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d E[SD]T ")
KEY = "fakeoddskey0123456789"
HOOK = "https://hooks.slack.com/services/T000FAKE/B000FAKE/fakehooksecret"
FAKE = {"ODDS_API_KEY": KEY, "SLACK_WEBHOOK_URL": HOOK}


class Stamped(unittest.TestCase):
    def setUp(self):
        self.out = io.StringIO()
        self.s = run_reports._Stamped(self.out)

    def lines(self):
        return self.out.getvalue().splitlines()

    def test_each_line_gets_one_stamp(self):
        print("one", "two", file=self.s)
        self.s.write("three\n\nfour\n")
        self.assertEqual([STAMP.sub("", x) for x in self.lines()], ["one two", "three", "", "four"])
        self.assertTrue(all(STAMP.match(x) for x in self.lines()), self.lines())

    def test_part_line_waits_then_finish_writes_it(self):
        self.s.write("half")
        self.s.flush()
        self.assertEqual(self.out.getvalue(), "")
        self.s.finish()
        self.s.finish()
        self.assertEqual([STAMP.sub("", x) for x in self.lines()], ["half"])

    def test_error_trace_is_stamped_on_each_line(self):
        try:
            raise ValueError("first\nsecond")
        except ValueError:
            traceback.print_exc(file=self.s)
        self.assertGreater(len(self.lines()), 3)
        self.assertTrue(all(STAMP.match(x) for x in self.lines()), self.lines())

    def test_secrets_are_hidden(self):
        with mock.patch.dict(os.environ, FAKE):
            print(f"bad url https://x.test/odds?apiKey={KEY}&regions=us", file=self.s)
            print(f"key {KEY} hook {HOOK}", file=self.s)
            self.s.write(KEY[:8])  # split across two writes
            self.s.write(KEY[8:] + "\n")
        text = self.out.getvalue()
        self.assertNotIn(KEY, text)
        self.assertNotIn("fakehooksecret", text)
        self.assertIn("regions=us", text)

    def test_secrets_are_hidden_without_the_environment_values(self):
        with mock.patch.dict(os.environ, {"ODDS_API_KEY": "", "SLACK_WEBHOOK_URL": ""}):
            print(f"?apiKey={KEY}&x=1 {HOOK}", file=self.s)
            print("Max retries exceeded with url: /services/T000FAKE/B000FAKE/fakehooksecret", file=self.s)
        self.assertNotIn(KEY, self.out.getvalue())
        self.assertNotIn("fakehooksecret", self.out.getvalue())


class RealProcess(unittest.TestCase):
    """The trace Python prints for an uncaught error goes through the stamps."""

    def test_uncaught_error(self):
        code = (
            "import sys; sys.path[:0] = ['scripts', '.']\n"
            "import run_reports, os\n"
            "run_reports.log_stamp()\n"
            "def boom():\n"
            "    raise RuntimeError('no answer from /odds?apiKey=' + os.environ['ODDS_API_KEY'])\n"
            "sys.stdout.write('part line')\n"
            "run_reports.timed_pass(boom)\n")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                           text=True, timeout=60, env={**os.environ, **FAKE})
        self.assertEqual(r.returncode, 1)
        out, err = r.stdout.splitlines(), r.stderr.splitlines()
        self.assertTrue(all(STAMP.match(x) for x in out + err), out + err)
        self.assertIn("Traceback (most recent call last):", r.stderr)
        self.assertIn("RuntimeError: no answer", r.stderr)
        self.assertNotIn(KEY, r.stdout + r.stderr)
        self.assertIn("pass end: failed", r.stdout)


class ScriptEntry(unittest.TestCase):
    """The script itself, started as the scheduled job starts it. One module is
    blocked, so the pass stops at an import and does nothing."""

    def _blocked(self, module):
        code = (
            "import sys, runpy; sys.path.insert(0, '.')\n"
            f"sys.modules['{module}'] = None\n"
            "sys.argv = ['run_reports.py', 'auto', '--picks', '6']\n"
            "runpy.run_path('scripts/run_reports.py', run_name='__main__')\n")
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                           text=True, timeout=60)
        self.assertEqual(r.returncode, 1, r.stderr)
        out, err = r.stdout.splitlines(), r.stderr.splitlines()
        self.assertTrue(err)
        self.assertTrue(all(STAMP.match(x) for x in out + err), out + err)
        self.assertEqual([STAMP.sub("", x).split(",")[0] for x in out],
                         ["pass start", "pass end: failed"])

    def test_import_error_inside_the_pass(self):
        self._blocked("nflforecast.report")

    def test_import_error_at_the_top_of_the_script(self):
        self._blocked("nflforecast.credits")


class PassLines(unittest.TestCase):
    def _main(self, argv=("auto",), check=None, **auto):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["run_reports.py", *argv]), \
             mock.patch.object(run_reports, "auto", **auto), \
             mock.patch.object(run_reports, "check_missed", side_effect=check), \
             mock.patch.object(run_reports, "save_td_chances"), \
             contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            try:
                run_reports.main()
            finally:
                self.text = out.getvalue()
        return self.text

    def assert_pass(self, status):
        lines = self.text.splitlines()
        self.assertEqual(lines.count("pass start"), 1)
        ends = [x for x in lines if x.startswith("pass end:")]
        self.assertEqual(len(ends), 1)
        self.assertRegex(ends[0], rf"^pass end: {status}, took \d+\.\d s$")
        self.assertEqual(lines[-1], ends[0])

    def test_good_pass(self):
        self._main(return_value=None)
        self.assert_pass("ok")

    def test_error_gives_failed_and_stays(self):
        with self.assertRaises(RuntimeError):
            self._main(side_effect=RuntimeError("slack 400"))
        self.assert_pass("failed")

    def test_failed_build_gives_failed(self):
        def auto(*_):
            with mock.patch("nflforecast.slack.post", return_value="ok"):
                run_reports.step_failed("A", "B", "build raised")
        self._main(side_effect=auto)
        self.assert_pass("failed")
        # the next pass starts clean
        self._main(return_value=None)
        self.assert_pass("ok")

    def test_failed_missed_post_check_gives_failed(self):
        self._main(return_value=None,
                   check=lambda *a: run_reports.FAILURES.append("missed-post check"))
        self.assert_pass("failed")


if __name__ == "__main__":
    unittest.main()
