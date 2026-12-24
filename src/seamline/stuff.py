"""Stuff: how good a pitch is from its flight alone, before anyone swings.

The model never sees where the pitch went or what happened to this pitcher. Each
pitcher is always scored by a model that was trained on other pitchers, so a lucky
season cannot leak into his own grade.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb

FEATURES = ["velo", "hb_arm", "ivb", "rel_side", "rel_z", "extension", "spin_rate",
            "vaa_shape", "axis_gap", "velo_gap", "hb_gap", "ivb_gap", "same_side", "is_fastball"]
FASTBALLS = ["FF", "SI", "FC"]


def shape(d: pd.DataFrame) -> pd.DataFrame:
    """Turn metrics into features. Left-handers are mirrored so one model fits all."""
    d = d.copy()
    side = np.where(d["pitcher_hand"] == "R", 1.0, -1.0)
    d["hb_arm"] = -d["hb"] * side                 # positive: moves to the arm side
    d["rel_side"] = -d["rel_x"] * side
    d["axis_gap"] = d["axis_gap"] * side
    d["same_side"] = (d["stand"] == d["pitcher_hand"]).astype(float)
    d["is_fastball"] = d["pitch_type"].isin(FASTBALLS).astype(float)
    # Approach angle depends mostly on pitch height; keep only what height does not explain
    b = np.polyfit(d["plate_z"], d["vaa"], 1)
    d["vaa_shape"] = d["vaa"] - np.polyval(b, d["plate_z"])
    # The gap from the pitcher's own main fastball that season
    fb = d[d["pitch_type"].isin(FASTBALLS)]
    n = fb.groupby(["pitcher_id", "season", "pitch_type"]).agg(
        n=("velo", "size"), v=("velo", "mean"), h=("hb_arm", "mean"), i=("ivb", "mean")).reset_index()
    main = n.sort_values("n").drop_duplicates(["pitcher_id", "season"], keep="last")
    d = d.merge(main[["pitcher_id", "season", "v", "h", "i"]], on=["pitcher_id", "season"], how="left")
    d["velo_gap"], d["hb_gap"], d["ivb_gap"] = d["velo"] - d.v, d["hb_arm"] - d.h, d["ivb"] - d.i
    return d.drop(columns=["v", "h", "i"])


def fold_of(pitcher_id, folds=5):
    """A stable fold for each pitcher, the same on every machine."""
    x = np.asarray(pitcher_id, dtype=np.uint64)
    return ((x * np.uint64(2654435761)) % np.uint64(2**32) // np.uint64(2**32 // folds + 1)).astype(int)


def fit_folds(d, target, train_seasons, folds=5):
    f = fold_of(d["pitcher_id"], folds)
    use = d["season"].isin(train_seasons).to_numpy() & d[target].notna().to_numpy()
    models = []
    for k in range(folds):
        t = use & (f != k)
        m = xgb.XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.06, min_child_weight=800,
                             subsample=0.6, colsample_bytree=0.8, reg_lambda=20, tree_method="hist",
                             max_bin=128, n_jobs=2, random_state=k)
        models.append(m.fit(d.loc[t, FEATURES].to_numpy(np.float32), d.loc[t, target].to_numpy(np.float32)))
    return models


def score(models, d):
    f = fold_of(d["pitcher_id"], len(models))
    out = np.empty(len(d))
    for k, m in enumerate(models):
        w = f == k
        out[w] = m.predict(d.loc[w, FEATURES].to_numpy(np.float32))
    return out
