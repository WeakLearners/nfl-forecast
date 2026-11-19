#!/usr/bin/env python
"""Train the direct 25th-percentile models behind the floor (floor 2 of the recipe), one per stat.

Floor story, 2026-11-19 (data science report A6). A LightGBM with the quantile objective at 0.25, fitted on the
same pre-season training table and the same features as the engine (the include_passing design matrix), 2019-2025
only. 2026 never enters, so every 2026 row is out of sample. Screens and labels follow retrain_vol_models.py.
Writes data/shipping/floor_q25.pkl (one file, all five stats). Read-only against features.db and nflprops.db.
The report reads the file through vol_predict.phase3_vol. A checkout without the file shows floors from the
Normal method (a).

usage: retrain_floor_models.py
"""
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rung2_ridge import add_derived, build_design, load  # noqa: E402
from retrain_vol_models import OUT_DIR, TRAIN_SEASONS, load_completions_label  # noqa: E402

# stat -> (label column, screen). Same pairs as the data science test.
STATS = {"passing_yards": ("y_passing_yards", "qual_attempts"), "completions": ("y_completions", "qual_attempts"),
         "rushing_yards": ("y_rushing_yards", "qual_carries"), "receiving_yards": ("y_receiving_yards", "qual_targets"),
         "receptions": ("y_receptions", "qual_targets")}
PARAMS = dict(objective="quantile", alpha=0.25, n_estimators=350, learning_rate=0.03, num_leaves=15,
              min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
              verbose=-1, n_jobs=4)


def main():
    df = add_derived(load())
    df = df[df.season.between(2019, 2025)].reset_index(drop=True)
    df = load_completions_label(df)
    X, _ = build_design(df.drop(columns=["y_completions"]), include_passing=True)
    X = X.astype(float)
    in_tr = df.season.isin(TRAIN_SEASONS).to_numpy()
    models = {}
    for stat, (ycol, screen) in STATS.items():
        tr = in_tr & df[screen].to_numpy() & df[ycol].notna().to_numpy()
        m = lgb.LGBMRegressor(**PARAMS).fit(X[tr].to_numpy(float), df.loc[tr, ycol].to_numpy(float))
        share = float((df.loc[tr, ycol].to_numpy(float) >= m.predict(X[tr].to_numpy(float))).mean())
        models[stat] = m
        print(f"{stat:<16} n={int(tr.sum()):,}  share of train rows at or above the q25 line={share:.3f}")
    path = OUT_DIR / "floor_q25.pkl"
    joblib.dump({"columns": list(X.columns), "models": models, "tau": 0.25, "train_seasons": TRAIN_SEASONS}, path)
    print("wrote", path)


if __name__ == "__main__":
    main()
