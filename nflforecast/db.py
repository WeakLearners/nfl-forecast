"""SQLite store. One file, no server, trivially backed up and inspected."""
import json
import sqlite3
from contextlib import contextmanager

from .config import DB_PATH, DATA_DIR

# Indexes matter here: every model lookup is "this player, seasons before now"
# or "this defense, seasons before now". Without them the projection loop does
# full scans on a ~100k row table for every prop.
INDEXES = {
    "player_games": [
        ("ix_pg_player", "player_id, season, week"),
        ("ix_pg_opp", "opponent_team, season, week"),
        ("ix_pg_game", "game_id"),
    ],
    "schedules": [("ix_sch_week", "season, week")],
    "injuries": [("ix_inj_player", "gsis_id, season, week")],
    "snap_counts": [("ix_snap_player", "pfr_player_id, season, week")],
    "rz_usage": [("ix_rz_player", "player_id, season, week")],
    "rosters": [("ix_ros", "season, week, team"), ("ix_ros_p", "gsis_id, season, week")],
}


def _has_table(con, name):
    return con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone() is not None


@contextmanager
def connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def write_table(df, name, con, seasons=None):
    """Write a table.

    With `seasons`, only those seasons are replaced and the rest of the history
    is left alone. Without it, the whole table is replaced. This distinction is
    not cosmetic: an earlier version always replaced, so refreshing a single
    current season silently deleted every prior year -- and the reliability
    ranker, which reads 17 games of history, went quietly empty rather than
    erroring.
    """
    if seasons and _has_table(con, name) and "season" in df.columns:
        con.execute(f"DELETE FROM {name} WHERE season IN "
                    f"({','.join('?' * len(seasons))})", list(seasons))
        df.to_sql(name, con, if_exists="append", index=False)
    else:
        df.to_sql(name, con, if_exists="replace", index=False)
    for ix_name, cols in INDEXES.get(name, []):
        con.execute(f"CREATE INDEX IF NOT EXISTS {ix_name} ON {name} ({cols})")
    return len(df)


# Local copy of the team names, so that a GitHub fault cannot stop a report run.
# File names inside DATA_DIR (both gitignored).
TEAMS_FILE = "team_names.json"
# Written by scripts/run_reports.py after its "no team names" Slack alert.
TEAMS_ALERT_FILE = "team_names_alert.json"
# A --dry run sets this False: it then saves no copy and removes no alert record.
SAVE_TEAM_COPY = True


class TeamNamesError(RuntimeError):
    """No saved copy of the team names, and the download failed.

    Not an OSError on purpose: report.upcoming_events() treats an OSError as
    an odds API fault and would try the schedules table again."""


def _read_team_copy():
    """Saved [team_name, team_abbr] pairs, or [] when there is no readable copy."""
    try:
        pairs = json.loads((DATA_DIR / TEAMS_FILE).read_text())
        return [(n, a) for n, a in pairs if isinstance(n, str) and isinstance(a, str)]
    except FileNotFoundError:
        return []
    except (OSError, ValueError, TypeError) as ex:
        print(f"  ! saved team names unreadable: {ex}")
        return []


def _save_team_copy(pairs):
    """Never raises: a report run matters more than the copy."""
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        path = DATA_DIR / TEAMS_FILE
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(pairs, indent=1))
        tmp.replace(path)
    except OSError as ex:
        print(f"  ! could not save the team names: {ex}")


def _download_team_pairs():
    import nflreadpy as nfl
    t = nfl.load_teams().to_pandas()
    return [(str(n), str(a)) for n, a in zip(t.team_name, t.team_abbr)]


def _live_rows(pairs, live):
    return [(n, a) for n, a in pairs if a in live]


def _duplicates(rows):
    names = [n for n, _ in rows]
    return sorted({n for n in names if names.count(n) > 1})


def _is_good(pairs, live, needed):
    """Usable without a download: one abbr for each name, and a name for every
    team that has a game still to play."""
    rows = _live_rows(pairs, live)
    return bool(rows) and not _duplicates(rows) and needed <= {a for _, a in rows}


def team_abbr_map():
    """Full team name -> the abbreviation this database actually uses.

    nflverse's teams table carries one row per franchise *era*, so a club that
    moved appears more than once. The Rams appear twice under the identical
    current name, "Los Angeles Rams": once as LA and once as LAR. Building the
    lookup with a plain dict(zip(...)) lets the later row win, which silently
    hands back LAR -- a code that appears zero times in player_games, rosters
    or schedules. Every Rams player then fails the team filter and the game's
    report comes out half empty, with a filename the listing page cannot match
    to its schedule row. That happened to 2026 W2 NYG @ LA on 2026-09-21.

    So the schedules table decides, not the teams table. Any abbreviation the
    schedule has never used is dropped before the dict is built. That kills
    LAR, STL and SD on its own and needs no hand-kept alias list.

    The names come from a saved copy (data/team_names.json). They are
    downloaded only when there is no good copy, and a good download is saved.
    The copy holds every downloaded row; the schedule filter runs on each read.
    If the download fails, an older copy is still used. With no copy at all,
    TeamNamesError is raised.
    """
    with connect() as con:
        live = {r[0] for r in con.execute(
            "SELECT away_team FROM schedules UNION SELECT home_team FROM schedules")}
        needed = {r[0] for r in con.execute(
            "SELECT away_team FROM schedules WHERE gameday >= date('now', '-1 day') "
            "UNION SELECT home_team FROM schedules WHERE gameday >= date('now', '-1 day')")}
    pairs = _read_team_copy()
    if not _is_good(pairs, live, needed):
        try:
            pairs_new = _download_team_pairs()
        except Exception as ex:  # noqa: BLE001 -- network, server or format fault
            if not _live_rows(pairs, live):
                raise TeamNamesError(
                    "no saved copy of the team names, and the download failed "
                    f"({type(ex).__name__}: {ex})") from ex
            print(f"  ! team names download failed, using the older saved copy: {ex}")
        else:
            pairs = pairs_new
            if SAVE_TEAM_COPY and _is_good(pairs, live, needed):
                _save_team_copy(pairs)
    rows = _live_rows(pairs, live)
    dupes = _duplicates(rows)
    if dupes:
        # Loud on purpose. A silent last-row-wins is exactly what caused the
        # bug this function exists to prevent, and it cost a whole report.
        raise ValueError(f"team name maps to more than one live abbr: {dupes}")
    if rows and SAVE_TEAM_COPY:
        # The names are available again, so a later outage alerts again.
        try:
            (DATA_DIR / TEAMS_ALERT_FILE).unlink(missing_ok=True)
        except OSError:
            pass
    return dict(rows)
