"""The floor: the amount a player reaches at least 3 games in 4. The headline number on the cards.

Sean, 2026-11-19: "predict the most likely minimum for each applicable step instead of the mean". Level: 75% sure.
A floor is the 25th percentile of the stat, as a whole number. Method (data science report A6, floor story):

  a       Normal: mu - 0.6745 x sd, rounded.
  b       floor 2 alone: the direct 25th-percentile LightGBM (scripts/retrain_floor_models.py), rounded.
  recipe  floor 1 = a linear 25th-percentile regression of the actual on mu and sd, refitted each Tuesday
          on all graded rows. Floor 2 as in b. Average the two, add the shift (the 25th percentile of the past
          residuals of the average), round to a whole number, not below 0.

data/floor_params.json holds, per stat, the method that ships and the fitted numbers. scripts/fit_floor.py writes
it (Tuesday run, and the backtest that picked the methods). Without the file or without a stat's entry, the
method is a. A floor of 0 is "no floor": it cannot miss, so it is not shown and not counted as a hit.

Displayed floor = round(floor), not below 0. A floor is reached when actual >= the displayed floor. The grade and the
build use this one rule.
"""
import json

import numpy as np
import pandas as pd

from .config import DATA_DIR

STATS = ("passing_yards", "completions", "rushing_yards", "receiving_yards", "receptions")
TAU = 0.25
Z25 = 0.6744897501960817   # the 25th percentile of the Normal curve, as a multiple of sd
PATH = DATA_DIR / "floor_params.json"
GRADED_PATH = DATA_DIR / "floor_graded.csv"   # the graded frame the last fit used (regenerable, not tracked)


def disp(x):
    """The displayed (whole number) floor: round half up, not below 0."""
    return np.maximum(0.0, np.floor(np.asarray(x, float) + 0.5))


def pinball(y, q, tau=TAU):
    d = np.asarray(y, float) - np.asarray(q, float)
    return np.maximum(tau * d, (tau - 1) * d)


def normal_floor(mu, sd):
    """Method a, displayed."""
    return disp(np.asarray(mu, float) - Z25 * np.asarray(sd, float))


def recipe_raw(coef, shift, mu, sd, q25):
    """Recipe before rounding: average of floor 1 (linear quantile) and floor 2 (q25), plus the shift."""
    f1 = coef[0] + coef[1] * np.asarray(mu, float) + coef[2] * np.asarray(sd, float)
    return (f1 + np.asarray(q25, float)) / 2 + shift


def load_params():
    try:
        return json.loads(PATH.read_text())
    except (OSError, ValueError):
        return {}


def method_for(stat, params=None):
    p = (params if params is not None else load_params()).get("stats", {}).get(stat, {})
    return p.get("method", "a")


def floor_values(stat, mu, sd, q25=None, params=None):
    """Displayed floors (array, 0 where there is no floor) by the method that ships for the stat.
    A row with no q25 value falls back to method a."""
    params = params if params is not None else load_params()
    p = params.get("stats", {}).get(stat, {})
    method = p.get("method", "a")
    mu, sd = np.asarray(mu, float), np.asarray(sd, float)
    a = normal_floor(mu, sd)
    if method == "a" or q25 is None:
        return a
    q = np.asarray(q25, float)
    if method == "b":
        out = disp(q)
    else:
        out = disp(recipe_raw(p["coef"], p["shift"], mu, sd, q))
    return np.where(np.isnan(q), a, out)


def shown(f):
    """The floor to display, or None for 'no floor' (a floor under 1)."""
    return None if f is None or pd.isna(f) or f < 1 else int(f)


def fit_recipe(d):
    """Fit the recipe on a frame with mu, sd, q25, actual (one stat). Returns {"coef", "shift", "n"}.
    Floor 1 is the linear 25th-percentile regression on (mu, sd). The shift is the 25th percentile of the
    residuals (actual minus the average) on the same rows."""
    from sklearn.linear_model import QuantileRegressor
    d = d.dropna(subset=["mu", "sd", "actual"])
    qr = QuantileRegressor(quantile=TAU, alpha=0, solver="highs").fit(d[["mu", "sd"]].to_numpy(float), d.actual.to_numpy(float))
    coef = [float(qr.intercept_), float(qr.coef_[0]), float(qr.coef_[1])]
    dq = d.dropna(subset=["q25"])
    avg = recipe_raw(coef, 0.0, dq.mu, dq.sd, dq.q25)
    shift = float(np.quantile(dq.actual.to_numpy(float) - avg, TAU)) if len(dq) else 0.0
    return {"coef": coef, "shift": shift, "n": int(len(dq))}


def score(d, f):
    """Per-stat summary of displayed floors f on frame d (needs actual). Hit rate and average floor are over
    the shown floors (f >= 1). Pinball loss is over all rows, at the displayed floor (a floor of 0 counts)."""
    f = np.asarray(f, float)
    y = d.actual.to_numpy(float)
    s = f >= 1
    return {"n": int(len(d)), "n_shown": int(s.sum()),
            "hit_shown": float((y[s] >= f[s]).mean()) if s.any() else np.nan,
            "share_none": float((~s).mean()) if len(d) else np.nan,
            "avg_floor": float(f[s].mean()) if s.any() else np.nan,
            "pinball": float(pinball(y, f).mean()) if len(d) else np.nan}


def three_floors(d, train):
    """Displayed floors (a, b, recipe) for the rows of d, with the recipe fitted on frame train."""
    a = normal_floor(d.mu, d.sd)
    b = np.where(d.q25.isna(), a, disp(d.q25))
    fit = fit_recipe(train)
    r = np.where(d.q25.isna(), a, disp(recipe_raw(fit["coef"], fit["shift"], d.mu, d.sd, d.q25)))
    return a, b, r


def forward_floors(df, methods, min_rows=50):
    """For a graded frame (week, stat, mu, sd, q25, actual): the old floor (a) and the shipped method's floor, each
    week with parameters fitted on the earlier weeks only. A week with fewer than min_rows earlier rows uses (a).
    Returns df with columns f_old, f_new."""
    out = []
    for stat, d in df.groupby("stat"):
        d = d.copy()
        d["f_old"], d["f_new"] = np.nan, np.nan
        for w in sorted(d.week.unique()):
            te = d.week == w
            tr = d[d.week < w]
            a, b, r = three_floors(d[te], tr) if len(tr) >= min_rows else (None, None, None)
            if a is None:
                a = normal_floor(d[te].mu, d[te].sd)
                b = r = a
            d.loc[te, "f_old"] = a
            d.loc[te, "f_new"] = {"a": a, "b": b, "recipe": r}[methods.get(stat, "a")]
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else df.assign(f_old=np.nan, f_new=np.nan)
