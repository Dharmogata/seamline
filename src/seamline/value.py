"""What is this pitcher worth next year, and whose results are hiding it?

All runs are per 100 pitches, from the pitcher's side (higher is better).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .shrink import drift_sd, fit_prior, interval, posterior


def weighted_r(a, b, w):
    a, b, w = (np.asarray(x, float) for x in (a, b, w))
    a, b = a - np.average(a, weights=w), b - np.average(b, weights=w)
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def pairs(t, year, min_pitches=300):
    a = t[t.season == year].merge(t[t.season == year + 1], on="pitcher_id", suffixes=("", "_next"))
    a = a[(a.pitches >= min_pitches) & (a.pitches_next >= min_pitches)].copy()
    a["w"] = np.sqrt(a.pitches * a.pitches_next)
    return a


class Projector:
    def __init__(self, t, seasons, sigma, sigma_results, min_pitches=100):
        """sigma: noise of one pitch in expected runs; sigma_results: in actual runs."""
        self.sigma, self.sigma_results = sigma, sigma_results
        r = t[t.season.isin(seasons) & (t.pitches >= min_pitches)]
        self.plain = fit_prior(r.expected, r.pitches, sigma)
        self.prior = fit_prior(r.expected, r.pitches, sigma, x=r.stuff_runs)
        gaps = [pairs(t, y) for y in seasons if y + 1 in seasons]
        if gaps:
            g = pd.concat(gaps)
            est, sd = posterior(self.prior, g.expected, g.pitches, x=g.stuff_runs)
            self.drift = drift_sd(est, sd, g.results_next, g.pitches_next, sigma_results)
        else:
            self.drift = 0.0

    def __call__(self, t):
        out = t.copy()
        out["projection"], out["sd"] = posterior(self.prior, t.expected, t.pitches, x=t.stuff_runs)
        out["no_stuff"], _ = posterior(self.plain, t.expected, t.pitches)
        out["sd_ahead"] = np.sqrt(out.sd**2 + self.drift**2)
        out["low"], out["high"] = interval(out.projection, out.sd_ahead)
        return out


def undervalued(p, top=40, min_pitches=300):
    """Pitchers whose results were poor but whose pitches say otherwise."""
    q = p[(p.pitches >= min_pitches) & (p.results < p.results.median())].copy()
    q["gap"] = q.projection - q.results
    q["pick"] = q.projection.rank(ascending=False) <= top
    return q


def matched_check(q, nxt, seed=0, boot=2000):
    """Did the picks beat other pitchers with the same poor results the year before?

    Everyone with bad results tends to improve, so beating last year proves nothing.
    Each pick is compared with the three unpicked pitchers whose results were closest.
    """
    m = q.merge(nxt[["pitcher_id", "results", "pitches"]], on="pitcher_id", suffixes=("", "_next"))
    m = m[m.pitches_next >= 300]
    a, b = m[m.pick], m[~m.pick]
    near = np.argsort(np.abs(a.results.to_numpy()[:, None] - b.results.to_numpy()[None]), 1)[:, :3]
    twin = b.results_next.to_numpy()[near].mean(1)
    gap = a.results_next.to_numpy() - twin
    rng = np.random.default_rng(seed)
    draws = gap[rng.integers(0, len(gap), (boot, len(gap)))].mean(1)
    return {"picked": len(q[q.pick]), "seen_next_year": len(a), "before_picks": float(a.results.mean()),
            "before_twins": float(b.results.to_numpy()[near].mean()), "after_picks": float(a.results_next.mean()),
            "after_twins": float(twin.mean()), "gap": float(gap.mean()),
            "low": float(np.quantile(draws, .025)), "high": float(np.quantile(draws, .975)),
            "returned_picks": float(np.isin(q[q.pick].pitcher_id, nxt[nxt.pitches >= 300].pitcher_id).mean()),
            "returned_rest": float(np.isin(q[~q.pick].pitcher_id, nxt[nxt.pitches >= 300].pitcher_id).mean())}
