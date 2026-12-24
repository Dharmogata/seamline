"""Moving a number from one league to another.

The usual method compares the same players in both leagues. It is biased, because clubs
sign players after good, partly lucky seasons, so the drop looks bigger than it is.
Here every season is shrunk towards its league first, which removes most of that.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .shrink import fit_prior, posterior


@dataclass
class Translation:
    shift: float
    se: float
    movers: int

    def apply(self, level):
        return level + self.shift


def naive_shift(movers: pd.DataFrame) -> float:
    w = 2 / (1 / movers.n_from + 1 / movers.n_to)
    return float(np.average(movers.rate_to - movers.rate_from, weights=w))


def league_shift(league: pd.DataFrame, movers: pd.DataFrame, sigma: float, boot=400, seed=0) -> Translation:
    """league: rate and n for everyone in the old league. movers: rate_from, n_from, rate_to, n_to."""
    prior = fit_prior(league.rate, league.n, sigma)
    before, sd = posterior(prior, movers.rate_from, movers.n_from)
    gap = movers.rate_to.to_numpy() - before
    w = 1 / (sd**2 + sigma**2 / movers.n_to.to_numpy())
    rng, k = np.random.default_rng(seed), len(gap)
    pick = rng.integers(0, k, (boot, k))
    draws = (gap[pick] * w[pick]).sum(1) / w[pick].sum(1)
    return Translation(float(np.average(gap, weights=w)), float(draws.std(ddof=1)), k)


def simulate(true_shift=-0.030, league_size=600, signed=80, sigma=0.53, talent=0.030, seed=0):
    """Two leagues with a known gap. Clubs sign the best-looking season, luck included."""
    rng = np.random.default_rng(seed)
    level = rng.normal(0.320, talent, league_size)
    n = rng.integers(100, 600, league_size)
    seen = level + rng.normal(0, sigma / np.sqrt(n))
    old = pd.DataFrame({"rate": seen, "n": n})
    pick = np.argsort(-(seen + rng.normal(0, 0.01, league_size)))[:signed]
    n_to = rng.integers(100, 550, signed)
    to = level[pick] + true_shift + rng.normal(0, sigma / np.sqrt(n_to))
    return old, pd.DataFrame({"rate_from": seen[pick], "n_from": n[pick], "rate_to": to, "n_to": n_to})
