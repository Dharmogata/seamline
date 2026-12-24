"""Small samples: how much to believe what we have seen so far.

One model does the work. A player's true level is drawn from a group whose centre can
depend on what we know about him (for pitchers, his stuff). Results move the estimate
away from that centre only as fast as the sample earns it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


@dataclass
class Prior:
    coef: np.ndarray      # centre of the group: coef[0] + coef[1:] @ x
    tau: float            # spread of true levels around that centre
    sigma: float          # noise of one pitch (or plate appearance)

    @property
    def half_point(self):
        """Sample size at which results count as much as the prior."""
        return self.sigma**2 / self.tau**2

    def centre(self, x=None):
        c = self.coef[0]
        return c if x is None else c + np.atleast_2d(np.asarray(x, float).T).T @ self.coef[1:]


def fit_prior(mean, n, sigma, x=None):
    """Marginal maximum likelihood for the group centre and spread."""
    mean, n = np.asarray(mean, float), np.asarray(n, float)
    X = np.ones((len(mean), 1))
    if x is not None:
        X = np.column_stack([X, np.asarray(x, float).reshape(len(mean), -1)])

    def solve(tau2):
        w = 1 / (tau2 + sigma**2 / n)
        coef = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * mean))
        return coef, w

    def loss(p):
        coef, w = solve(np.exp(p[0]))
        return 0.5 * np.sum(w * (mean - X @ coef) ** 2 - np.log(w))

    start = np.log(max(np.var(mean) / 2, 1e-10))
    best = min((minimize(loss, [start + s], method="Nelder-Mead") for s in (-2, 0, 1)), key=lambda r: r.fun)
    tau2 = float(np.exp(best.x[0]))
    return Prior(solve(tau2)[0], np.sqrt(tau2), float(sigma))


def posterior(prior: Prior, mean, n, x=None):
    """Best estimate of true level and its standard deviation. n = 0 is allowed."""
    n = np.asarray(n, float)
    trust = n / (n + prior.half_point)
    mean = np.where(n > 0, mean, 0.0)
    est = trust * mean + (1 - trust) * prior.centre(x)
    return est, np.sqrt(prior.tau**2 * (1 - trust))


def interval(est, sd, level=0.8):
    z = norm.ppf(0.5 + level / 2)
    return est - z * sd, est + z * sd


def drift_sd(est1, sd1, mean2, n2, sigma2):
    """How much true level moves from one season to the next, beyond sampling noise."""
    gap = np.asarray(mean2) - np.asarray(est1)
    extra = np.average((gap - np.average(gap, weights=n2)) ** 2 - np.asarray(sd1) ** 2 - sigma2**2 / np.asarray(n2), weights=n2)
    return float(np.sqrt(max(extra, 0)))
