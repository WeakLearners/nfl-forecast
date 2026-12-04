#!/usr/bin/env python
"""Build a production-ranges report for every game on a slate, post to Slack.

Usage: run_reports.py [thursday|sunday|snf|mnf|auto] [--picks 6] [--dry]
       run_reports.py backfill EVENT_ID ISO_UTC_SNAPSHOT   (no Slack post)

`auto` is the scheduled mode (launchd, every 30 minutes). It builds a report
for every game whose sitting kicks off within 3 hours and has no report yet,
whatever the weekday or hour, and posts one Slack message per sitting. At the
end of each pass, also a pass that failed, it sends one Slack alert for each
game that starts in 30 minutes or less and has no recorded post.
The fixed slate names stay for manual runs.

One HTML report per game lands in reports/ (--dry writes nothing: no HTML, no
saved board, no saved team names, no Slack post). Slack gets a single digest with
each game's shortlist -- one message per slate, not one per game, because a
13-game Sunday would otherwise bury the channel.

Note: a scheduled job cannot publish to claude.ai. The HTML is written to disk;
publishing it as an artifact is a manual step.

In `auto` mode each line of both logs starts with the Eastern date and time, and
each pass writes one start line and one end line (log_stamp, timed_pass).
"""
import sys, pathlib, json, atexit, os, re, time
from datetime import datetime
from html import escape as html_escape
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
SECRET_NAMES = ("ODDS_API_KEY", "SLACK_WEBHOOK_URL")
SECRET_PATTERNS = (
    (re.compile(r"(apiKey=)[^&\s\"']+", re.I), r"\1<hidden>"),
    (re.compile(r"(hooks\.slack\.com/services/)[^\s\"']+"), r"\1<hidden>"),
    # a Slack error from urllib3 or requests names the path without the host
    (re.compile(r"(/services/)T[A-Z0-9]+/[^\s\"']+"), r"\1<hidden>"),
)


def hide_secrets(text):
    """The text with the odds API key and the Slack webhook taken out."""
    for name in SECRET_NAMES:
        val = os.environ.get(name, "").strip()
        if val:
            text = text.replace(val, "<hidden>")
    for pattern, repl in SECRET_PATTERNS:
        text = pattern.sub(repl, text)
    return text


class _Stamped:
    """A text stream that writes whole lines, each with its time in front.

    A part line waits for its newline, so that a secret split across two
    writes is still found. flush() leaves the part line in place."""

    def __init__(self, stream):
        self._stream, self._part = stream, ""

    def write(self, text):
        *lines, self._part = (self._part + text).split("\n")
        for line in lines:
            self._emit(line)
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def _emit(self, line):
        now = datetime.now(ET)
        self._stream.write(f"{now:%Y-%m-%d %H:%M:%S %Z} {hide_secrets(line)}\n")
        self._stream.flush()  # a job that hangs or is killed keeps its lines

    def flush(self):
        self._stream.flush()

    def finish(self):
        """Write a last line that never got its newline."""
        if self._part:
            line, self._part = self._part, ""
            self._emit(line)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def log_stamp():
    """Stamp every later line on stdout and stderr, also an uncaught error trace.

    Never undone in a real run: Python prints the trace of a failed pass after
    all of our code has ended, and it must go through the same streams."""
    sys.stdout, sys.stderr = _Stamped(sys.stdout), _Stamped(sys.stderr)
    atexit.register(sys.stdout.finish)
    atexit.register(sys.stderr.finish)


_pass_began = None  # set while a scheduled pass has a start line and no end line


def start_pass():
    global _pass_began
    _pass_began = time.monotonic()
    print("pass start")


def end_pass(ok):
    """Write the end line once. Does nothing when no pass is open."""
    global _pass_began
    if _pass_began is None:
        return
    took, _pass_began = time.monotonic() - _pass_began, None
    print(f"pass end: {'ok' if ok else 'failed'}, took {took:.1f} s")


# Before the imports below, so that an import error also has a time on it and a
# start and end line. The exit hook ends a pass that never reached timed_pass.
if __name__ == "__main__" and sys.argv[1:2] and sys.argv[1].lower() == "auto":
    log_stamp()
    start_pass()
    atexit.register(end_pass, False)

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import pandas as pd
from nflforecast import credits as CR

# Failures that a pass reports and then goes past. Any one makes it "failed".
FAILURES = []


def timed_pass(run):
    """Run one scheduled pass between a start line and an end line."""
    FAILURES.clear()
    ok = False
    if _pass_began is None:  # the script itself starts its pass before the imports
        start_pass()
    try:
        result = run()
        ok = not FAILURES
        return result
    finally:
        end_pass(ok)


def current_week(connect):
    with connect() as con:
        s = pd.read_sql_query(
            "SELECT season, week FROM schedules WHERE gameday >= date('now') "
            "ORDER BY gameday LIMIT 1", con)
    if s.empty:
        sys.exit("no upcoming games -- run build_db.py")
    return int(s.season[0]), int(s.week[0])


def pick_games(ev, slate):
    """Which games this slate covers, by weekday and kickoff hour."""
    if slate == "thursday":
        return ev[ev.et.dt.dayofweek == 3].sort_values("ct").head(1)
    if slate == "mnf":
        return ev[ev.et.dt.dayofweek == 0].sort_values("ct").head(1)
    if slate == "snf":
        return ev[(ev.et.dt.dayofweek == 6) & (ev.et.dt.hour >= 19)].sort_values("ct").head(1)
    return ev[(ev.et.dt.dayofweek == 6) & (ev.et.dt.hour < 19)].sort_values("ct")


def game_week(con_fn, e, a, h):
    """(season, week) of one event from the schedules table, by ET date and teams."""
    with con_fn() as con:
        r = pd.read_sql_query(
            "SELECT season, week FROM schedules WHERE gameday=? AND away_team=? AND home_team=?",
            con, params=(f"{e.et:%Y-%m-%d}", a, h))
    return (int(r.season[0]), int(r.week[0])) if not r.empty else None


def dec(a):
    return 1 + (100 / (-a) if a < 0 else a / 100)


def step_failed(a, h, why):
    """A real projection failure: loud on stdout and stderr, and a Slack alert."""
    msg = f"STEP FAILED: report for {a}@{h}: {why}"
    FAILURES.append(msg)
    print(f"!!! {msg}")
    sys.stderr.write(f"!!! {msg}\n")
    try:
        from nflforecast.slack import post
        post(text=f":rotating_light: nfl-props {msg}")
    except Exception as ex:  # noqa: BLE001
        sys.stderr.write(f"!!! Slack alert for {a}@{h} also failed: {ex}\n")
    return None


def game_key(season, week, a, h):
    """Same game, same key, whichever id the event list gave it."""
    return f"{season}:{week}:{a}@{h}"


def prev_game(st, event_id, tk):
    """The saved item for a game. Found by id, or by teams and week when the
    id changed (a `sched:` id from the schedules table, then the API id)."""
    g = st["games"].get(event_id)
    if g:
        return g
    return next((v for v in st["games"].values() if v.get("tk") == tk), {})


def build_game(RP, e, season, week, a, h, n_picks, dry, lines=None, rem=None, banner=None):
    """Build and write one game's report. Returns (item, rem) or (None, rem).
    item holds the Slack text so a later run can post it without refetching."""
    if str(e.id).startswith("sched:") and not banner:
        # Built from the schedules table: say so on the page.
        why = RP.fallback_reason or "the odds API event list failed"
        banner = ('<div style="background:#fff3cd;color:#664d03;padding:10px 16px;font:14px sans-serif">'
                  f"Schedule fallback: {html_escape(why)}. No book lines were fetched for this game.</div>")
    if lines is None:
        save = {} if dry else dict(season=season, week=week, teams=[a, h])
        lines, rem = RP.event_lines(e.id, **save)
    if lines.empty:
        # Never a reason to skip the file: build from projections only.
        print(f"  ! no alternate lines yet: {a}@{h} (projection-only report)")
        lines = pd.DataFrame()
    try:
        rows, short, qb_notes = RP.build(season, week, [a, h], lines, n_picks=n_picks)
    except Exception as ex:  # noqa: BLE001
        return step_failed(a, h, f"build raised {type(ex).__name__}: {ex}"), rem
    if not rows:
        return step_failed(a, h, "no players matched, projection is empty"), rem
    if short.empty:
        print(f"  ! nothing cleared the screens: {a}@{h} (report written with an empty slip)")
    html = RP.render(rows, e.away_team, e.home_team, a, week, season,
                     kick=e.et, same_game=True, qb_notes=qb_notes,
                     screens=short.attrs.get("screens"))
    if banner:
        marker = '<div class="wrap"'
        html = html.replace(marker, banner + marker, 1) if marker in html else banner + html
    out = RP.report_path(season, week, a, h)
    if not dry:
        out.write_text(html)
    if short.empty:
        pay, joint = None, None
        print(f"  {a} @ {h}: empty slip -> {out.name}")
        lines_txt = []
    else:
        pay = short.price.map(dec).prod()
        joint = short.conf.prod()
        print(f"  {a} @ {h}: {len(short)} legs, pays {pay-1:.2f}x -> {out.name}")
        lines_txt = [
            f"`{i}.` *{r.player}* — {r.stat.replace('_',' ')} over {r.line:g}  "
            f"`{int(r.price)}`  *{r.conf*100:.0f}%*"
            for i, r in enumerate(short.itertuples(), 1)]
    return dict(file=out.name, away=e.away_team, home=e.home_team,
                when=f"{e.et:%a %-I:%M %p ET}", n=len(short), pay=pay, joint=joint,
                nolines=bool(lines.empty),
                lines="\n".join(lines_txt)), rem


def digest_blocks(items, title, rem):
    """The Slack digest for a set of built games (same layout as always)."""
    from nflforecast.slack import section, header, divider
    blocks = [header(title)]
    for it in items:
        if not it["n"]:
            blocks += [
                section(f"*{it['away']} at {it['home']}* · {it['when']}"),
                section("_Slip is empty: no leg passed the screens"
                        + (" (no lines yet)" if it.get("nolines") else "") + ". Report is written._"),
                divider()]
            continue
        blocks += [
            section(f"*{it['away']} at {it['home']}* · {it['when']}"),
            section(it["lines"]),
            section(f"_All {it['n']} straight: {it['pay']-1:.2f}× · naive joint chance "
                    f"{it['joint']*100:.0f}%. Same-game legs move together, so the true joint "
                    f"chance is higher and FanDuel will pay less than {it['pay']-1:.2f}× as an SGP._"),
            divider(),
        ]
    blocks.append(section(
        "_Confidence is the lower of the card engine's and FanDuel's own number, so it is never "
        "the more optimistic of the two. It measures how likely a leg is to *happen* — not "
        "that it is mispriced. Tested against real lines, the old engine was the less accurate "
        "of the two. The new model has not been tested against lines._"))
    blocks.append(section(f"_{len(items)} report(s) written to `reports/`. "
                          f"Credits remaining: {rem}._"))
    return blocks


STATE = pathlib.Path(__file__).resolve().parent.parent / "data" / "report_state.json"


def load_state():
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {"posted": {}, "games": {}}


def save_state(st):
    STATE.parent.mkdir(exist_ok=True)
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


MARKERS = pathlib.Path(__file__).resolve().parent / "td" / "write_markers.py"


def write_td_markers(season, week, run=None):
    """NOT CALLED since 2026-11-13: Sean dropped the TD markers. Kept only because
    tests/test_td_markers_hook.py imports it. Delete both together.

    Write reports/td_markers_{season}_w{week}.json via scripts/td/write_markers.py.

    Idempotent: the writer overwrites the same week file, and keeps the
    entries of games that have already started. A failure is logged loudly
    to stderr (launchd: logs/auto.err) and returned as False. It never
    raises, so report generation goes on. Returns True on success."""
    import subprocess
    run = run or subprocess.run
    try:
        r = run([sys.executable, str(MARKERS), str(season), str(week)],
                capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"exit {r.returncode}: {(r.stderr or r.stdout or '').strip()[-500:]}")
        print((r.stdout or "").strip().splitlines()[0] if r.stdout else "td markers written")
        return True
    except Exception as e:  # noqa: BLE001 -- must not break report generation
        sys.stderr.write(f"!!! TD MARKERS FAILED for {season} W{week}: {e}\n")
        print(f"!!! TD MARKERS FAILED for {season} W{week}: {e}")
        return False


SAVE_CHANCES = pathlib.Path(__file__).resolve().parent / "td" / "save_chances.py"


def save_td_chances(run=None, due=None):
    """Save model-only touchdown chances for Sunday games about to kick off.

    Feeds the Sunday slate page. Model only: no odds call, no credits. The
    cheap check (due_games, one local query) runs every pass. The training
    step runs only when a game is due, in its own process with a time limit,
    so a crash or a slow fit cannot stop or delay a report. Called after the
    report pass and the missed-post check. A failure is logged to stderr and
    returned as False. It never raises. Returns True when a save ran.
    """
    import subprocess
    run = run or subprocess.run
    try:
        if due is None:
            sys.path.insert(0, str(SAVE_CHANCES.parent))
            import save_chances
            due = save_chances.due_games()
        if not due:
            return False
        r = run([sys.executable, str(SAVE_CHANCES)], capture_output=True, text=True,
                timeout=300)
        if r.returncode != 0:
            raise RuntimeError(f"exit {r.returncode}: {(r.stderr or r.stdout or '').strip()[-500:]}")
        print((r.stdout or "").strip().splitlines()[-1] if r.stdout else "td chances saved")
        return True
    except Exception as e:  # noqa: BLE001 -- must not break report generation
        sys.stderr.write(f"!!! TD CHANCES FAILED: {e}\n")
        print(f"!!! TD CHANCES FAILED: {e}")
        return False


def record_posted(st, items, now):
    """Note which games went into a Slack post (read by the missed-post check)."""
    st.setdefault("posted_games", {}).update(
        {it["tk"]: now.isoformat() for it in items if it.get("tk")})


def games_near(con_fn, now):
    """Games from the schedules table around `now`: tk, away, home, ct (UTC).
    Uses no network, so it works when the odds API or a download fails."""
    day = now.tz_convert("America/New_York").normalize()
    span = [f"{day + pd.Timedelta(days=d):%Y-%m-%d}" for d in (-1, 1)]
    with con_fn() as con:
        s = pd.read_sql_query(
            "SELECT season, week, gameday, gametime, away_team, home_team FROM schedules "
            "WHERE gameday BETWEEN ? AND ? AND gametime IS NOT NULL", con, params=span)
    rows = [dict(tk=game_key(int(r.season), int(r.week), r.away_team, r.home_team),
                 away=r.away_team, home=r.home_team,
                 ct=pd.Timestamp(f"{r.gameday} {r.gametime}",
                                 tz="America/New_York").tz_convert("UTC"))
            for r in s.itertuples()]
    return pd.DataFrame(rows, columns=["tk", "away", "home", "ct"])


def check_missed(dry, start, now=None):
    """Send one Slack alert for each game that starts soon with no recorded post.

    Never raises, so it cannot hide the error of the pass that ran before it.
    An alert is recorded only after Slack accepts it, so a refused alert is
    tried again on the next pass. A dry run sends and writes nothing."""
    try:
        from nflforecast import schedule as SC
        from nflforecast.db import connect
        from nflforecast.slack import post
        now = now if now is not None else pd.Timestamp.now(tz="UTC")
        record = STATE.with_name("missed_alerts.json")
        try:
            alerted = json.loads(record.read_text())
        except FileNotFoundError:
            alerted = {}
        except ValueError as ex:
            sys.stderr.write(f"!!! missed-post record unreadable, starting again: {ex}\n")
            alerted = {}
        due = SC.missed_posts(games_near(connect, now), start, now, load_state(), alerted)
        for g in due.itertuples():
            et = g.ct.tz_convert("America/New_York")
            msg = (f"NOT POSTED: {g.away}@{g.home}, kickoff {et:%a %-I:%M %p ET}. "
                   "There is no recorded Slack post for this report.")
            if dry:
                print(f"[dry] would alert: {msg}")
                continue
            try:
                post(text=f":rotating_light: nfl-props {msg}")
            except Exception as ex:  # noqa: BLE001 -- try the other games too
                FAILURES.append(f"missed-post alert: {ex}")
                sys.stderr.write(f"!!! missed-post alert for {g.away}@{g.home} failed: {ex}\n")
                continue
            print(f"!!! alert sent: {msg}")
            alerted[g.tk] = now.isoformat()
            record.parent.mkdir(exist_ok=True)
            tmp = record.with_suffix(".tmp")
            tmp.write_text(json.dumps(alerted, indent=1))
            tmp.replace(record)
    except Exception as ex:  # noqa: BLE001
        FAILURES.append(f"missed-post check: {ex}")
        sys.stderr.write(f"!!! MISSED-POST CHECK FAILED: {type(ex).__name__}: {ex}\n")


def alert_team_names(why, dry, now=None):
    """One Slack alert for each outage: no saved team names and no download.

    The record is written only after Slack accepts the alert. A later pass that
    gets the team names removes it (nflforecast/db.py). Never raises, so the
    real error still reaches the log."""
    try:
        from nflforecast import db
        from nflforecast.slack import post
        record = db.DATA_DIR / db.TEAMS_ALERT_FILE
        if record.exists():
            return
        msg = f"STEP FAILED: the report job cannot run: {why}"
        if dry:
            print(f"[dry] would alert: {msg}")
            return
        post(text=f":rotating_light: nfl-props {msg}")
        print(f"!!! alert sent: {msg}")
        now = now if now is not None else pd.Timestamp.now(tz="UTC")
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"alerted": now.isoformat(), "why": str(why)}))
    except Exception as ex:  # noqa: BLE001
        sys.stderr.write(f"!!! team names alert failed: {type(ex).__name__}: {ex}\n")


def auto(N_PICKS, DRY):
    """One scheduled pass. Quiet (and free) when nothing is due."""
    from nflforecast import report as RP, schedule as SC
    from nflforecast.db import connect, team_abbr_map
    from nflforecast.slack import post

    ev = RP.upcoming_events()
    if ev.empty:
        print("auto: no pre-game events"); return
    now = pd.Timestamp.now(tz="UTC")
    abbr = team_abbr_map()
    st = load_state()

    # Resolve season/week/abbr per event once. A game with a report file, or
    # one built by an earlier auto pass, is handled and is never refetched.
    meta, handled = {}, set()
    for e in ev.itertuples():
        a, h = abbr.get(e.away_team), abbr.get(e.home_team)
        sw = game_week(connect, e, a, h) if a and h else None
        if not sw:
            print(f"  ! cannot place {e.away_team} @ {e.home_team}"); continue
        meta[e.id] = (a, h, *sw)
        tk = game_key(sw[0], sw[1], a, h)
        # A projection-only report (no lines yet) is rebuilt on a later pass,
        # once FanDuel posts lines. Each try costs credits, so a game is tried
        # again only when its kickoff is within 3 h and the last try was 2 h
        # or more ago (nflforecast/credits.py retry_due). Any other built game
        # is handled.
        prev = prev_game(st, e.id, tk)
        if prev.get("nolines"):
            if CR.retry_due(prev.get("tried_at"), e.ct, pd.Timestamp.now(tz="UTC")):
                continue
            handled.add(e.id)
            continue
        if RP.report_path(sw[0], sw[1], a, h).exists() or prev:
            handled.add(e.id)

    pids = st.setdefault("posted_ids", {})
    due = SC.plan(ev, now, set(st["posted"]), handled, posted_ids=pids)
    if not due:
        print("auto: nothing due"); return
    rem, wrote = None, False
    for key, sit, todo in due:
        # A posted sitting keeps the key it was posted under, even when the
        # API has moved the first kickoff since (that made a second post).
        pkey = SC.posted_key(sit, set(st["posted"]), pids)
        key = pkey or key
        fresh = []
        CR.context = key
        for e in todo.itertuples():
            if e.id not in meta:
                continue
            a, h, season, week = meta[e.id]
            item, rem = build_game(RP, e, season, week, a, h, N_PICKS, DRY)
            if item:
                item["tk"] = game_key(season, week, a, h)
                if item.get("nolines"):
                    item["tried_at"] = now.isoformat()
                st["games"][e.id] = item
                fresh.append(item)
                wrote = True
        if pkey:
            # Sitting already posted without these games (lines came late).
            # Post only the new ones; the sitting key stays as it is.
            if fresh and not DRY:
                season, week = next((meta[i][2:] for i in sit.id if i in meta), (None, None))
                title = f"Production ranges (late) — {season} W{week} · {sit.et.min():%a %-I:%M %p} ET".upper()
                print(post(blocks=digest_blocks(fresh, title, rem),
                           text=f"Production ranges — W{week} {key} late"))
                record_posted(st, fresh, now)
            if wrote and not DRY:
                save_state(st)
            continue
        ready = [st["games"][i] for i in sit.id if i in st["games"]]
        if SC.should_post(len(sit), len(ready), sit.ct.min(), now):
            season, week = next((meta[i][2:] for i in sit.id if i in meta), (None, None))
            title = f"Production ranges — {season} W{week} · {sit.et.min():%a %-I:%M %p} ET".upper()
            if DRY:
                print(f"[dry] would post sitting {key}: {len(ready)} game(s)")
            else:
                print(post(blocks=digest_blocks(ready, title, rem),
                           text=f"Production ranges — W{week} {key}"))
                st["posted"][key] = now.isoformat()
                pids.update({i: key for i in sit.id})
                record_posted(st, ready, now)
        else:
            print(f"sitting {key}: {len(ready)}/{len(sit)} ready, waiting")
        if not DRY:
            save_state(st)
        # The anytime-TD marker step was removed 2026-11-13 (Sean). Nothing in
        # this pass fetches anytime-TD odds. The alt-line fetch is the only
        # Odds API spend left, and it goes through nflforecast/credits.py.
        used, by = CR.totals()
        print(f"credits: sitting {key} used {by.get(key, 0)}, cycle total {used}, "
              f"remaining {CR.remaining()}")
    if wrote and not DRY:
        from nflforecast.rating import write_rankings
        print(f"rankings -> {write_rankings().name}")


def backfill(event_id, asof, N_PICKS):
    """Report from a historical pre-kickoff odds snapshot. Never posts to Slack.
    The page carries a banner saying it was built after the game."""
    import types, urllib.request
    from nflforecast import report as RP
    from nflforecast.config import require, save_board
    from nflforecast.db import connect, team_abbr_map
    k = require("ODDS_API_KEY")
    u = (f"https://api.the-odds-api.com/v4/historical/sports/americanfootball_nfl/events/{event_id}/odds"
         f"?apiKey={k}&date={asof}&bookmakers=fanduel&markets={','.join(RP.ALT)}&oddsFormat=american")
    with urllib.request.urlopen(u, timeout=30) as r:
        snap = json.load(r)
        rem, last = r.headers.get("x-requests-remaining"), r.headers.get("x-requests-last")
    d = snap["data"]
    print(f"snapshot {snap.get('timestamp')} (asked {asof}); cost {last}, remaining {rem}")
    ct = pd.Timestamp(d["commence_time"])
    if pd.Timestamp(snap["timestamp"]) >= ct:
        sys.exit("snapshot is not pre-kickoff; no report")
    e = types.SimpleNamespace(id=event_id, away_team=d["away_team"], home_team=d["home_team"],
                              et=ct.tz_convert("America/New_York"))
    abbr = team_abbr_map()
    a, h = abbr[d["away_team"]], abbr[d["home_team"]]
    season, week = game_week(connect, e, a, h)
    save_board(season, week, [a, h], d)
    banner = ('<div style="background:#fff3cd;color:#664d03;padding:10px 16px;font:14px sans-serif">'
              f'Built after the game from FanDuel lines taken at {snap["timestamp"]}, before kickoff. '
              'Not posted to Slack. Kept for complete data.</div>')
    item, _ = build_game(RP, e, season, week, a, h, N_PICKS, False,
                         lines=RP.parse_lines(d), rem=rem, banner=banner)
    print("backfill done" if item else "backfill: no report")


def backfill_board(path, N_PICKS):
    """Report from a saved pre-kickoff board file (data/boards/). No API call, no
    Slack post. The banner says the data now includes the game itself."""
    import types
    from nflforecast import report as RP
    from nflforecast.db import connect, team_abbr_map
    p = pathlib.Path(path)
    d = json.loads(p.read_text())
    ct = pd.Timestamp(d["commence_time"])
    stamp = p.stem.rsplit("_", 1)[-1]
    e = types.SimpleNamespace(id=d["id"], away_team=d["away_team"], home_team=d["home_team"],
                              et=ct.tz_convert("America/New_York"))
    abbr = team_abbr_map()
    a, h = abbr[d["away_team"]], abbr[d["home_team"]]
    season, week = game_week(connect, e, a, h)
    with connect() as con:
        last = pd.read_sql_query(
            "SELECT MAX(gameday) g FROM schedules WHERE game_id IN "
            "(SELECT DISTINCT game_id FROM player_games)", con).g[0]
    banner = ('<div style="background:#fff3cd;color:#664d03;padding:10px 16px;font:14px sans-serif">'
              f'Built after the game from the FanDuel board saved before kickoff ({stamp}). '
              f'The player data includes games through {last}, so the screens can use this game itself. '
              'Not posted to Slack. Kept for complete data.</div>')
    item, _ = build_game(RP, e, season, week, a, h, N_PICKS, False,
                         lines=RP.parse_lines(d), rem=None, banner=banner)
    print("backfill done" if item else "backfill: no report")


def main():
    if sys.argv[1:2] and sys.argv[1].lower() == "auto":
        return timed_pass(run_slate)  # the imports are inside the pass
    return run_slate()


def run_slate():
    from nflforecast import report as RP
    from nflforecast.db import connect, team_abbr_map
    from nflforecast.slack import post

    SLATE = (sys.argv[1] if len(sys.argv) > 1 else "sunday").lower()
    def arg(f, d):
        return type(d)(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
    N_PICKS, DRY = arg("--picks", 6), "--dry" in sys.argv
    from nflforecast import db as DB
    DB.SAVE_TEAM_COPY = not DRY
    if SLATE == "auto":
        from nflforecast.db import TeamNamesError
        start = pd.Timestamp.now(tz="UTC")
        try:
            return auto(N_PICKS, DRY)
        except TeamNamesError as ex:
            alert_team_names(ex, DRY)
            raise
        finally:
            check_missed(DRY, start)  # also after a failed build or post
            if not DRY:
                save_td_chances()  # after the reports and the alerts; never raises
    if SLATE == "backfill-board":
        return backfill_board(sys.argv[2], N_PICKS)
    if SLATE == "backfill":
        return backfill(sys.argv[2], sys.argv[3], N_PICKS)

    season, week = current_week(connect)
    ev = RP.upcoming_events()
    if ev.empty:
        sys.exit("no pre-game events on the board")
    games = pick_games(ev, SLATE)
    if games.empty:
        sys.exit(f"no {SLATE.upper()} game found")

    abbr = team_abbr_map()

    print(f"{SLATE.upper()}: {len(games)} game(s), {season} W{week}")
    if not DRY:
        from nflforecast.rating import write_rankings
        print(f"rankings -> {write_rankings().name}")  # refreshed with every report build
    items, rem = [], None
    for e in games.itertuples():
        a, h = abbr.get(e.away_team), abbr.get(e.home_team)
        if not a or not h:
            print(f"  ! unknown team abbr for {e.away_team} @ {e.home_team}"); continue
        item, rem = build_game(RP, e, season, week, a, h, N_PICKS, DRY)
        if item:
            items.append(item)

    if not items:
        sys.exit("nothing to post")
    blocks = digest_blocks(items, f"Production ranges — {season} W{week} · {SLATE.upper()}", rem)

    if DRY:
        print(f"\n[dry] would post {len(blocks)} blocks and write {len(items)} reports; nothing written")
    else:
        print(post(blocks=blocks, text=f"Production ranges — W{week} {SLATE}"))
        print(f"posted; credits remaining {rem}")


if __name__ == "__main__":
    main()
