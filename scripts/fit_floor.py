#!/usr/bin/env python
"""Fit the floor (nflforecast/floors.py) on every graded row of the season, and backtest the three methods.

Tuesday step (scripts/run_week.sh, after fit_sd_scale). For each finished week, on the player-stats that have a card:
mu and sd as the card shows them (the rescored path, with the rushing fix on weeks the rescore holds), the direct
25th-percentile prediction (floor 2) from the same pre-season model the report uses, and the actual.

Backtest, per stat, on three floors (displayed, whole numbers):
  a       Normal: mu - 0.6745 x sd
  b       floor 2 alone
  recipe  average of the linear 25th-percentile floor and floor 2, plus the shift
Forward test: each week from --from-week (default 4) is scored with parameters fitted on the weeks before it only.
Leave-one-week-out is printed beside it as a cross-check. The method that ships for a stat is the one with the lowest
forward pinball loss at 0.25. Writes data/floor_params.json (the shipped methods and the recipe fitted on all
weeks) unless --dry. --md PATH writes the backtest table as markdown.

usage: fit_floor.py [--season 2026] [--from-week 4] [--dry] [--md PATH] [--cache PICKLE]
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from nflforecast import calibration as CAL, floors as FL, model_quality as MQ, rescored as RS, spread as SP  # noqa: E402
from nflforecast.config import CURRENT_SEASON  # noqa: E402
from nflforecast.odds import name_key  # noqa: E402
import grade_game as G  # noqa: E402
import grade_week as W  # noqa: E402
from vol_predict import phase3_vol  # noqa: E402


def graded(season, weeks):
    """One row per card player-stat in finished games: week, player, stat, position, mu, sd, actual, q25."""
    rs_ix = RS.index(season).index
    out = []
    for w in weeks:
        mq = MQ.collect(season, [w])
        if mq.empty:
            continue
        sl = SP.slate_rows(season, w)[["player", "player_id", "position", "stat"]].copy()
        sl["pk"] = sl.player.map(name_key)
        sl = sl.drop_duplicates(["pk", "stat"])
        p3 = phase3_vol(season, w)
        p3 = p3.drop_duplicates("player_id").set_index("player_id")
        d = mq[["week", "player", "stat", "mu", "sd", "actual"]].copy()
        d["pk"] = d.player.map(name_key)
        d = d.merge(sl[["pk", "stat", "player_id", "position"]], on=["pk", "stat"], how="left")
        d["q25"] = [p3[f"q25_{s}"].get(pid, np.nan) if (pd.notna(pid) and pid in p3.index and f"q25_{s}" in p3.columns) else np.nan
                    for s, pid in zip(d.stat, d.player_id)]
        # Rows from data/rescored.csv carry no rushing fix; the cards of the weeks after it do.
        fixed = [RS.key(w, p, s) in rs_ix for p, s in zip(d.player, d.stat)]
        d["mu"] = [CAL.rush_fix(pos, st, m) if f else m for pos, st, m, f in zip(d.position, d.stat, d.mu, fixed)]
        out.append(d.drop(columns=["pk"]))
    return pd.concat(out, ignore_index=True)


def backtest(df, from_week):
    """{stat: {"forward": {method: summary}, "lowo": {...}}}. df has all weeks."""
    res = {}
    for stat in FL.STATS:
        d = df[df.stat == stat].reset_index(drop=True)
        if d.empty:
            continue
        fw = {m: np.full(len(d), np.nan) for m in "abr"}
        lo = {m: np.full(len(d), np.nan) for m in "abr"}
        for w in sorted(d.week.unique()):
            te = d.week == w
            for tag, tr, store in (("fwd", d[d.week < w], fw), ("lowo", d[d.week != w], lo)):
                if tag == "fwd" and (w < from_week or len(tr) < 50):
                    continue
                a, b, r = FL.three_floors(d[te], tr)
                for m, v in zip("abr", (a, b, r)):
                    store[m][te.to_numpy()] = v
        res[stat] = {}
        for name, store in (("forward", fw), ("lowo", lo)):
            ok = ~np.isnan(store["a"])
            sub = d[ok]
            res[stat][name] = {m: FL.score(sub, store[m][ok]) for m in "abr"}
    return res


def pick(res):
    """The method per stat: lowest forward pinball. Ties go to the simpler method (a, then b, then recipe)."""
    out = {}
    for stat, r in res.items():
        f = r["forward"]
        out[stat] = min("abr", key=lambda m: (round(f[m]["pinball"], 6), "abr".index(m)))
    return {s: {"a": "a", "b": "b", "r": "recipe"}[m] for s, m in out.items()}


def markdown(res, shipped, season, weeks, from_week):
    names = {"a": "(a) Normal", "b": "(b) floor 2 alone", "r": "recipe"}
    L = [f"# Floor backtest, {season} weeks 1-{max(weeks)}\n",
         "Source: `scripts/fit_floor.py`. Rows are the card player-stats of finished games with an actual. "
         "A floor is the displayed whole number, not below 0. Reached means actual is at least that number. "
         "Hit rate, share with no floor and average floor use shown floors only (a floor of 0 is no floor). "
         "Pinball loss at 0.25 uses every row at its displayed floor, so a floor of 0 counts. Lower is better.\n",
         f"Forward test: each week from week {from_week} on is scored with parameters fitted on earlier weeks only. "
         "Leave-one-week-out is the cross-check (parameters fitted on the other weeks). Floor 2 is trained on 2019-2025, "
         "so every 2026 row is out of sample for it.\n"]
    for key, title in (("forward", f"Forward test (weeks {from_week}-{max(weeks)})"), ("lowo", f"Leave-one-week-out (weeks 1-{max(weeks)})")):
        L.append(f"## {title}\n")
        L.append("| Stat | Method | n | n shown | Hit on shown floors | No floor | Avg floor | Pinball | vs (a) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for stat, r in res.items():
            base = r[key]["a"]["pinball"]
            for m in "abr":
                s = r[key][m]
                mark = " **ships**" if key == "forward" and shipped[stat] == {"a": "a", "b": "b", "r": "recipe"}[m] else ""
                L.append(f"| {stat} | {names[m]}{mark} | {s['n']} | {s['n_shown']} | {s['hit_shown']*100:.1f}% | "
                         f"{s['share_none']*100:.1f}% | {s['avg_floor']:.2f} | {s['pinball']:.4f} | "
                         f"{100 * (s['pinball'] - base) / base:+.1f}% |")
        L.append("")
    L.append("## Method that ships, per stat\n")
    L.append("| Stat | Ships | Why |")
    L.append("|---|---|---|")
    for stat, r in res.items():
        f, l = r["forward"], r["lowo"]
        best_l = min("abr", key=lambda m: l[m]["pinball"])
        agree = "agrees" if {"a": "a", "b": "b", "recipe": "r"}[shipped[stat]] == best_l else f"differs (lowest is {names[best_l]})"
        L.append(f"| {stat} | {shipped[stat]} | lowest forward pinball ({f['a']['pinball']:.4f} a, {f['b']['pinball']:.4f} b, "
                 f"{f['r']['pinball']:.4f} recipe). Leave-one-week-out {agree}. |")
    L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, default=CURRENT_SEASON)
    ap.add_argument("--from-week", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--md")
    ap.add_argument("--cache", help="pickle of the graded frame: read if present, else written")
    a = ap.parse_args()
    weeks = W.finished_weeks(a.season)
    cache = pathlib.Path(a.cache) if a.cache else None
    if cache and cache.exists():
        df = pd.read_pickle(cache)
    else:
        df = graded(a.season, weeks)
        if cache:
            df.to_pickle(cache)
    if not a.dry:
        df.to_csv(FL.GRADED_PATH, index=False)
    res = backtest(df, a.from_week)
    shipped = pick(res)
    stats = {}
    for stat in res:
        fit = FL.fit_recipe(df[df.stat == stat])
        f = res[stat]["forward"]
        stats[stat] = {"method": shipped[stat], **fit,
                       "forward_pinball": {m: round(f[m]["pinball"], 5) for m in "abr"}}
        print(f"{stat:16s} ships {shipped[stat]:7s} forward pinball a={f['a']['pinball']:.4f} b={f['b']['pinball']:.4f} "
              f"recipe={f['r']['pinball']:.4f}  n={f['a']['n']}")
    if a.md:
        pathlib.Path(a.md).write_text(markdown(res, shipped, a.season, weeks, a.from_week))
        print("wrote", a.md)
    if not a.dry:
        FL.PATH.write_text(json.dumps({"season": a.season, "fitted_through_week": int(max(weeks)),
                                       "from_week": a.from_week, "stats": stats}, indent=1))
        print("wrote", FL.PATH)
