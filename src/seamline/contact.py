"""What a batted ball is usually worth, from how hard and how high it was hit."""
from __future__ import annotations

import numpy as np
import xgboost as xgb

COLS = ["launch_speed", "launch_angle"]


def usable(d):
    return d["is_in_play"].astype(bool) & d["launch_speed"].between(20, 125) & d["launch_angle"].notna() & d["pa_runs"].notna()


def fit(d):
    b = d[usable(d)]
    m = xgb.XGBRegressor(n_estimators=250, max_depth=6, learning_rate=0.06, min_child_weight=150,
                         subsample=0.7, tree_method="hist", max_bin=128, n_jobs=2, random_state=0)
    return m.fit(b[COLS], b["pa_runs"])


def expected(m, d):
    """Expected runs for each ball in play; NaN elsewhere."""
    out = np.full(len(d), np.nan)
    k = usable(d).to_numpy()
    out[k] = m.predict(d.loc[k, COLS])
    return out
