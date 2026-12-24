"""How players change with age, and how long they last."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from .shrink import fit_prior, posterior

SIGMA_WOBA = 0.53


def shrink_seasons(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["woba"] = d.woba_sum / d.woba_pa
    d = d[d.woba_pa >= 20].copy()
    # Remove the scoring level of each season
    lg = d.groupby("season")[["woba_sum", "woba_pa"]].sum()
    d["rel"] = d.woba - d.season.map(lg.woba_sum / lg.woba_pa)
    reg = d[d.pa >= 100]
    prior = fit_prior(reg.rel, reg.woba_pa, SIGMA_WOBA, x=np.log(reg.pa))
    d["level"], d["level_sd"] = posterior(prior, d.rel, d.woba_pa, x=np.log(d.pa))
    return d


def yearly_change(d: pd.DataFrame, value: str, min_pa=1) -> pd.DataFrame:
    """Average change from one age to the next among players seen at both."""
    nxt = d.assign(season=d.season - 1)[["player", "season", value, "pa"]]
    p = d.merge(nxt, on=["player", "season"], suffixes=("", "_next"))
    p = p[(p.pa >= min_pa) & (p.pa_next >= min_pa)]
    p["w"] = 2 / (1 / p.pa + 1 / p.pa_next)
    p["dw"] = p.w * (p[value + "_next"] - p[value])
    g = p.groupby("age")[["dw", "w"]].sum()
    return pd.DataFrame({"change": g.dw / g.w, "pairs": p.groupby("age").size()})


def curve(change: pd.Series, ages=range(21, 39), peak_zero=True) -> pd.Series:
    c = change.reindex(ages[:-1]).cumsum()
    out = pd.Series(np.r_[0, c.to_numpy()], index=list(ages))
    return out - out.max() if peak_zero else out


def within_player(d: pd.DataFrame, value="rel", ages=range(21, 39), knots=6) -> pd.Series:
    """A smooth age curve fitted inside each player: how he differs from his own average.

    Comparing a player with himself stops the curve being bent by who is still playing.
    """
    d = d[d.age.between(ages[0], ages[-1])].dropna(subset=[value])
    sp = SplineTransformer(n_knots=knots, degree=3, include_bias=False).fit(np.array([[ages[0]], [ages[-1]]]))
    X, w = sp.transform(d[["age"]].to_numpy(float)), d.pa.to_numpy(float)
    who, y = pd.factorize(d.player)[0], d[value].to_numpy(float)
    total = np.bincount(who, w)

    def centred(c):
        return c - (np.bincount(who, w * c) / total)[who]

    Xc = np.column_stack([centred(X[:, j]) for j in range(X.shape[1])])
    # Without a player average to lean on, a constant cannot be told apart: a tiny ridge settles it
    A = Xc.T @ (w[:, None] * Xc)
    beta = np.linalg.solve(A + 1e-8 * np.trace(A) * np.eye(len(A)), Xc.T @ (w * centred(y)))
    out = pd.Series(sp.transform(np.array(list(ages), float)[:, None]) @ beta, index=list(ages))
    return out - out.max()


def simulate_careers(players=3000, seed=0):
    """Careers with a known age curve, where playing time follows recent results."""
    rng = np.random.default_rng(seed)
    truth = pd.Series({a: -0.00030 * (a - 27) ** 2 for a in range(21, 39)})
    rows = []
    for i in range(players):
        talent, belief, trust = rng.normal(0, 0.030), 0.0, 300.0
        for a in range(int(rng.integers(21, 26)), 39):
            guess = belief + truth[a]
            pa = int(np.clip(350 + guess * 7000 + rng.normal(0, 80), 0, 680))
            if pa < 40:
                break
            seen = talent + truth[a] + rng.normal(0, SIGMA_WOBA / np.sqrt(pa))
            belief = (belief * trust + (seen - truth[a]) * pa) / (trust + pa)
            trust += pa
            rows.append((i, a, a, pa, seen))
    return pd.DataFrame(rows, columns=["player", "season", "age", "pa", "rel"]), truth


def career_table(d: pd.DataFrame, regular=300) -> pd.DataFrame:
    """One row per regular season: is he still a regular the year after?"""
    reg = d[d.pa >= regular]
    keep = set(zip(reg.player, reg.season))
    t = reg[reg.season < d.season.max()].copy()
    t["stays"] = [(p, s + 1) in keep for p, s in zip(t.player, t.season)]
    return t


def fit_hazard(t: pd.DataFrame):
    """Chance of staying a regular one more year, from age, level and playing time."""
    m = make_pipeline(SplineTransformer(n_knots=5, degree=3), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
    return m.fit(t[["age", "level", "pa"]], t["stays"])


def still_regular(model, age, level, pa, years=3, yearly=None):
    """Chance of being a regular in each of the next years, letting level age as it goes."""
    alive, out = 1.0, []
    for k in range(years):
        alive *= model.predict_proba(pd.DataFrame({"age": [age + k], "level": [level], "pa": [pa]}))[0, 1]
        out.append(alive)
        if yearly is not None:
            level += float(yearly.get(age + k, 0))
    return out
