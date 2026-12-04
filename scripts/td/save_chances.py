#!/usr/bin/env python
"""Save the model's touchdown chance for every player in a Sunday game.

This feeds the Sunday slate page (Top 5 touchdowns). Rules:

* Model only. No Odds API call of any kind, so it costs no credits. The
  anytime-TD book call stays out of scheduled code (Sean, 2026-11-13).
* One save per game, before kickoff. A game that is already in the file is
  never recomputed, and a game that has kicked off is never added, so a
  saved chance can never learn from the game it describes.
* Players who are out, doubtful or inactive are not in the model's player
  list (nflforecast.base._roster), so they are not saved.

Output: data/td_chances_{season}_w{week}.json, keyed by AWAY-HOME:
    {"TEN-JAX": {"saved_at": "...", "trained_on": 52066,
                 "players": [{"p": name, "tm": team, "pos": pos, "mp": 0.153}]}}

due_games() is cheap (one local query, no model imports). The training step
runs only when it finds a game that is due. The hook in run_reports.py calls
this script as a separate process so that a crash or a slow fit cannot stop a
report.
"""
import json
import os
import pathlib
import sqlite3
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = pathlib.Path(__file__).resolve().parents[2]
ET = ZoneInfo("America/New_York")


def data_dir():
    return pathlib.Path(os.environ.get("NFLFORECAST_DATA_DIR", ROOT / "data"))


def reports_dir():
    return pathlib.Path(os.environ.get("NFLFORECAST_REPORTS_DIR", ROOT / "reports"))


def db_path():
    return pathlib.Path(os.environ.get("NFLFORECAST_DB", data_dir() / "nflprops.db"))


def chances_path(season, week):
    return data_dir() / f"td_chances_{season}_w{week}.json"


def load(season, week):
    try:
        return json.loads(chances_path(season, week).read_text())
    except (OSError, ValueError):
        return {}


def due_games(now=None, db=None, reports=None):
    """[(season, week, "AWAY-HOME")] for Sunday games that need a save now.

    A game is due when: its gameday is a Sunday, its kickoff (ET) is still
    ahead, its report file exists, and it has no saved chances yet.
    """
    now = (now or datetime.now(ET)).astimezone(ET)
    db = db or db_path()
    reports = pathlib.Path(reports) if reports else reports_dir()
    out = []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT season, week, away_team, home_team, gameday, gametime FROM schedules "
            "WHERE gameday >= ?", (f"{now:%Y-%m-%d}",)).fetchall()
    finally:
        con.close()
    saved = {}
    for season, week, away, home, day, t in rows:
        if not day or not t:
            continue
        d = datetime.strptime(day, "%Y-%m-%d")
        if d.weekday() != 6:
            continue
        kick = datetime.strptime(f"{day} {t}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
        if kick <= now:
            continue
        key = f"{away}-{home}"
        if not (reports / f"report_{season}_w{week}_{key}.html").exists():
            continue
        if (season, week) not in saved:
            saved[(season, week)] = load(season, week)
        if key in saved[(season, week)]:
            continue
        out.append((int(season), int(week), key))
    return out


def compute(season, week, keys):
    """Model chance for every available player in the given games. Slow part."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts" / "td"))
    from nflforecast.tdmodel import design_matrix, features
    from predict import train_through

    model, n_train = train_through(season, week)
    f = features(season, week)
    if f.empty:
        raise RuntimeError(f"no roster rows for {season} W{week}")
    f["mp"] = model.predict_proba(design_matrix(f))[:, 1]
    out = {}
    for gid, g in f.dropna(subset=["game_id", "mp"]).groupby("game_id"):
        parts = str(gid).split("_")
        key = f"{parts[2]}-{parts[3]}" if len(parts) >= 4 else None
        if key not in keys:
            continue
        g = g.sort_values("mp", ascending=False)
        out[key] = {"trained_on": int(n_train),
                    "players": [{"p": r.full_name, "tm": r.team, "pos": r.position,
                                 "mp": round(float(r.mp), 4)} for r in g.itertuples()]}
    return out


def save(season, week, new, now=None):
    """Add games to the week's file. A game already in the file is kept as it is."""
    now = now or datetime.now(ET)
    cur = load(season, week)
    for key, v in new.items():
        if key in cur:
            continue
        cur[key] = {"saved_at": now.isoformat(timespec="seconds"), **v}
    path = chances_path(season, week)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=1, sort_keys=True))
    tmp.replace(path)
    return cur


def run(now=None):
    """Save every due game. Returns the number of games saved."""
    due = due_games(now)
    if not due:
        print("td chances: nothing due")
        return 0
    n = 0
    for (season, week) in sorted({(s, w) for s, w, _ in due}):
        keys = {k for s, w, k in due if (s, w) == (season, week)}
        new = compute(season, week, keys)
        save(season, week, new, now)
        n += len(new)
        print(f"td chances: {season} W{week} saved {len(new)} game(s): {', '.join(sorted(new))}")
    return n


if __name__ == "__main__":
    run()
