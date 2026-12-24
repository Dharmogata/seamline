"""What would a pitch he does not throw yet look like in this pitcher's hand?

A pitcher's arsenal is read like a sentence. During training one pitch is hidden and a
small transformer has to describe it from the others, so it learns how one arm's pitches
hang together. Asked about a pitch he has never thrown, it answers the same way.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch
from torch import nn

TYPES = ["FF", "SI", "FC", "SL", "ST", "CU", "CH", "FS"]
SAME = {"KC": "CU", "CS": "CU", "SV": "SL", "FO": "FS"}
SHAPE = ["velo", "hb_arm", "ivb", "spin_rate", "axis_gap", "vaa_shape", "rel_side", "rel_z", "extension"]
K, S = len(TYPES), len(SHAPE)


def table(con, scored) -> pd.DataFrame:
    """Average shape of every pitch type for every pitcher season, rare names folded in."""
    d = con.sql(f"""SELECT pitcher_id, season, CAST(pitch_type AS VARCHAR) t, count(*) n, {", ".join(f"avg({c}) {c}" for c in SHAPE)},
        -100 * avg(stuff_rv) stuff, -100 * avg(run_value) results, 100 * avg(whiff::INT) / nullif(avg(swing::INT), 0) whiff
        FROM read_parquet('{scored}') GROUP BY ALL""").df()
    d["t"] = d.t.replace(SAME); d = d[d.t.isin(TYPES)]
    cols = SHAPE + ["stuff", "results", "whiff"]
    d[cols] = d[cols].mul(d.n, axis=0)
    g = d.groupby(["pitcher_id", "season", "t"])[["n"] + cols].sum().reset_index()
    g[cols] = g[cols].div(g.n, axis=0)
    g["total"] = g.groupby(["pitcher_id", "season"]).n.transform("sum")
    return g


def truly_added(g: pd.DataFrame, year: int, least=50) -> pd.DataFrame:
    """Pitchers who began throwing a new pitch in `year`.

    Not enough that the label is new: a slider renamed a sweeper is not a new pitch. It must
    also move or fly differently from everything he threw the season before.
    """
    past, out = g[g.season < year], []
    for r in g[(g.season == year) & (g.n >= least)].itertuples():
        p = past[past.pitcher_id == r.pitcher_id]
        if p.empty or p[p.t == r.t].n.sum() >= 15:
            continue
        last = p[p.season == p.season.max()]
        if last.total.iloc[0] < 300:
            continue
        q = last[last.n >= 20]
        far = np.hypot((q.velo - r.velo) / 2.5, np.hypot(q.hb_arm - r.hb_arm, q.ivb - r.ivb) / 5)
        if (far >= 1).all():
            out.append({**r._asdict(), "last": int(last.season.iloc[0])})
    return pd.DataFrame(out).drop(columns="Index", errors="ignore")


def arsenals(g: pd.DataFrame, least=30):
    """Rows of (pitcher, season, t, n, SHAPE...) to arrays: values (N, K, S), counts (N, K), keys."""
    g = g[g.t.isin(TYPES) & (g.n >= least)]
    keys = pd.MultiIndex.from_frame(g[["pitcher_id", "season"]]).unique()
    i = keys.get_indexer(pd.MultiIndex.from_frame(g[["pitcher_id", "season"]]))
    j = g.t.map({t: k for k, t in enumerate(TYPES)}).to_numpy()
    x, n = np.full((len(keys), K, S), np.nan, np.float32), np.zeros((len(keys), K), np.float32)
    x[i, j], n[i, j] = g[SHAPE].to_numpy(np.float32), g.n
    return x, n, keys


class ArsenalNet(nn.Module):
    """Tokens: one per pitch he throws, plus one question token naming the pitch asked about."""

    def __init__(self, width=64, layers=2, heads=4, drop=0.1):
        super().__init__()
        self.kind = nn.Embedding(K, width)
        self.value = nn.Sequential(nn.Linear(S + 1, width), nn.GELU(), nn.Linear(width, width))
        self.ask = nn.Parameter(torch.zeros(width))
        block = nn.TransformerEncoderLayer(width, heads, 2 * width, drop, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.mean, self.chol = nn.Linear(width, S), nn.Parameter(torch.zeros(K, S, S))
        nn.init.zeros_(self.mean.weight); nn.init.zeros_(self.mean.bias)

    def forward(self, x, use, seen, target):
        """x (B, K, S) scaled values, use (B, K) share, seen (B, K) bool, target (B,) type index."""
        ids = torch.arange(K)
        tok = self.kind(ids) + self.value(torch.cat([torch.where(seen[..., None], x, 0.0), use[..., None]], -1))
        q = self.kind(target) + self.ask
        h = self.body(torch.cat([q[:, None], tok], 1), src_key_padding_mask=torch.cat([torch.zeros(len(x), 1, dtype=torch.bool), ~seen], 1))
        return self.mean(h[:, 0])

    def spread(self, target):
        """Lower-triangular factor of the error covariance for each pitch type."""
        c = self.chol[target]
        return torch.tril(c, -1) + torch.diag_embed(torch.exp(torch.diagonal(c, dim1=-2, dim2=-1)))


def _train(job):
    z, have, cnt, row, col, w, width, epochs, lr, seed = job
    torch.set_num_threads(1); torch.manual_seed(seed)
    net = ArsenalNet(width); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * -(-len(row) // 256))
    net.train()
    for _ in range(epochs):
        for b in torch.randperm(len(row)).split(256):
            r, c = row[b], col[b]; seen = have[r].clone(); seen[torch.arange(len(b)), c] = False
            # Sometimes hide more, so it copes with pitchers who throw only two pitches
            keep = seen & (torch.rand(seen.shape) > 0.2); seen = torch.where(keep.any(1, keepdim=True), keep, seen)
            use = torch.where(seen, cnt[r], 0.0); use = use / use.sum(1, keepdim=True)
            gap = z[r, c] - net(z[r] + 0.03 * torch.randn(len(b), K, S), use, seen, c); L = net.spread(c)
            e = torch.linalg.solve_triangular(L, gap[..., None], upper=False)[..., 0]
            loss = (w[b] * (0.5 * (e**2).sum(1) + torch.log(torch.diagonal(L, dim1=1, dim2=2)).sum(1))).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); plan.step()
    return {k: v.numpy() for k, v in net.state_dict().items()}


class NewPitch:
    """An ensemble of ArsenalNets that predicts how far a pitch sits from the usual one."""

    def __init__(self, members=5, epochs=80, width=64, lr=2e-3, seed=0):
        self.members, self.epochs, self.width, self.lr, self.seed = members, epochs, width, lr, seed

    def _z(self, x):
        return (x - self.mid) / self.scale

    def fit(self, x, n):
        self.mid = np.stack([np.nanmean(x[:, k], 0) for k in range(K)])
        self.scale = np.nanstd(x - self.mid, axis=(0, 1))
        have = torch.tensor(n > 0); z = torch.tensor(np.nan_to_num(self._z(x)), dtype=torch.float32)
        cnt = torch.tensor(n, dtype=torch.float32)
        row, col = torch.nonzero(have & (have.sum(1, keepdim=True) > 1), as_tuple=True)
        w = torch.sqrt(torch.clamp(cnt[row, col], max=400) / 400)
        jobs = [(z, have, cnt, row, col, w, self.width, self.epochs, self.lr, self.seed + m) for m in range(self.members)]
        # Networks this small gain nothing from two threads each; train two side by side instead
        with ProcessPoolExecutor(min(os.cpu_count() or 1, self.members), mp_context=get_context("spawn")) as pool:
            states = list(pool.map(_train, jobs))
        self.nets = []
        for state in states:
            net = ArsenalNet(self.width); net.load_state_dict({k: torch.tensor(v) for k, v in state.items()}); self.nets.append(net.eval())
        return self

    @torch.no_grad()
    def predict(self, x, n, target):
        """Mean (B, S) and covariance (B, S, S) in real units for pitch `target` (indices)."""
        t = torch.tensor(np.asarray(target)); n = np.array(n, np.float32); n[np.arange(len(n)), np.asarray(target)] = 0
        seen = torch.tensor(n > 0); use = torch.tensor(n / n.sum(1, keepdims=True), dtype=torch.float32)
        z = torch.tensor(np.nan_to_num(self._z(x)), dtype=torch.float32)
        m = np.stack([net(z, use, seen, t).numpy() for net in self.nets])
        L = [net.spread(t) for net in self.nets]; cov = np.mean([(a @ a.mT).numpy() for a in L], 0)
        d = m - m.mean(0); cov = cov + np.einsum("mbi,mbj->bij", d, d) / max(len(d), 1)
        return m.mean(0) * self.scale + self.mid[np.asarray(target)], cov * self.scale[:, None] * self.scale[None]


def grade(models, folds, shape, target, fastball, draws=None, rng=None):
    """Stuff (runs saved per 100 pitches) of imagined pitches.

    shape (B, S) in SHAPE order, fastball (B, 3) = his main fastball's velo, hb_arm, ivb.
    With draws = (covariances, how many) it returns one column per possible version.
    """
    from .stuff import FEATURES
    shape, B = np.asarray(shape, float), len(shape)
    if draws is not None:
        cov, m = draws
        L = np.linalg.cholesky(cov + 1e-9 * np.eye(S) * np.trace(cov, axis1=1, axis2=2)[:, None, None])
        shape = shape[:, None] + np.einsum("bij,bmj->bmi", L, rng.standard_normal((B, m, S)))
    else:
        shape = shape[:, None]
    m = shape.shape[1]; v = {c: shape[..., k].ravel() for k, c in enumerate(SHAPE)}
    fb = np.repeat(np.asarray(fastball, float), m, 0)
    v["velo_gap"], v["hb_gap"], v["ivb_gap"] = v["velo"] - fb[:, 0], v["hb_arm"] - fb[:, 1], v["ivb"] - fb[:, 2]
    v["is_fastball"] = np.repeat(np.isin(np.asarray(TYPES)[np.asarray(target)], ["FF", "SI", "FC"]), m).astype(float)
    f, out = np.repeat(np.asarray(folds), m), np.zeros(B * m)
    for side in (0.0, 1.0):
        v["same_side"] = np.full(B * m, side); X = np.column_stack([v[c] for c in FEATURES]).astype(np.float32)
        for k in np.unique(f):
            out[f == k] += -50 * models[k].predict(X[f == k])
    return out.reshape(B, m)


def clock(hb_arm, ivb, axis_gap, side):
    """Spin axis as a clock face from the pitcher's view: 12:00 is pure backspin."""
    axis = np.degrees(np.arctan2(ivb, -hb_arm * side)) + 90 - axis_gap * side
    minutes = int(round((((axis - 180) / 30) % 12) * 60 / 15) * 15) % 720
    return f"{(minutes // 60) or 12}:{minutes % 60:02d}"
