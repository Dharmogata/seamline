"""Test the new-pitch model on pitchers who really added one, then ask it about everyone.

Trains three times: up to 2024 (test 2025), up to 2025 (test 2026), and on everything.
"""
import json, sys
from pathlib import Path
import duckdb, numpy as np, pandas as pd, xgboost as xgb
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from seamline import newpitch as N, stuff

TYPE = {t: i for i, t in enumerate(N.TYPES)}


def ridge(x, n, xt, nt, target, mid, scale):
    """The strong simple rival: one linear model per pitch type, on the whole arsenal."""
    def look(x, n, t):
        z = np.nan_to_num((x - mid) / scale); z[:, t] = 0; h = (n > 0).astype(float); h[:, t] = 0
        w = n * h / np.maximum((n * h).sum(1, keepdims=True), 1)
        return np.hstack([z.reshape(len(z), -1), h, (z * w[..., None]).sum(1)])
    out = np.empty((len(target), N.S))
    for t in np.unique(target):
        m, q = (n[:, t] > 0) & ((n > 0).sum(1) > 1), target == t
        out[q] = RidgeCV(np.logspace(0, 4, 13)).fit(look(x[m], n[m], t), (x[m, t] - mid[t]) / scale).predict(look(xt[q], nt[q], t)) * scale + mid[t]
    return out


def fastball(x, n):
    j = n[:, :3].argmax(1); return x[np.arange(len(x)), j][:, :3], n[:, :3].max(1) > 0


def on_scale(g, seasons):
    b = g[g.season.isin(seasons) & (g.n >= 50)].groupby("t").stuff.agg(["mean", "std"])
    return lambda t, stuff: 50 + 10 * (stuff - b["mean"].reindex(t).to_numpy()) / b["std"].reindex(t).to_numpy()


def finish(root, g, out):
    """Bring forecasts down to earth.

    A pitch in its first year grades below what its forecast shape deserves, and the best
    forecasts fall furthest. The size of that drop is learned from pitches really added.
    """
    a = pd.read_parquet(root / "results/new_pitches_tested.parquet"); s = on_scale(g, [2023, 2024, 2025])
    a["raw"], a["real"] = s(a.t, a.foreseen), s(a.t, a.stuff)
    learn, check = a[a.year == 2025], a[a.year == 2026]; line = np.polyfit(learn.raw, learn.real, 1); sd = np.std(learn.real - np.polyval(line, learn.raw), ddof=2)
    fixed = np.polyval(line, check.raw); chance = 1 - norm.cdf((55 - fixed) / sd); top = fixed >= np.quantile(fixed, 2 / 3)
    out["first_year_drop"] = {"forecast_2026": round(float(check.raw.mean()), 1), "after_correction": round(float(fixed.mean()), 1), "real_2026": round(float(check.real.mean()), 1),
        "top_third_corrected": round(float(fixed[top].mean()), 1), "top_third_real": round(float(check.real[top].mean()), 1),
        "bottom_third_real": round(float(check.real[fixed <= np.quantile(fixed, 1 / 3)].mean()), 1),
        "top_third_chance_55": round(float(chance[top].mean()), 2), "top_third_reached_55": round(float((check.real[top] >= 55).mean()), 2)}
    check.assign(fixed=fixed)[["pitcher_id", "t", "n", "raw", "fixed", "real"]].to_parquet(root / "results/new_pitches_2026.parquet")
    out["2026"]["grade_r"] = round(float(np.corrcoef(fixed, check.real)[0, 1]), 3)
    line = np.polyfit(a.raw, a.real, 1); sd = np.std(a.real - np.polyval(line, a.raw), ddof=2)
    r = pd.read_parquet(root / "results/next_pitch.parquet")
    if "raw" not in r: r["raw"] = r.grade
    r["grade"] = np.polyval(line, r.raw); r["chance"] = 1 - norm.cdf((55 - r.grade) / sd); r.to_parquet(root / "results/next_pitch.parquet")
    (root / "results/next_pitch.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out["first_year_drop"]))


def main():
    root = Path(__file__).resolve().parents[1]; g = N.table(duckdb, root / "data/scored.parquet")
    if "--finish" in sys.argv:       # redo the correction without training again
        return finish(root, g, json.loads((root / "results/next_pitch.json").read_text()))
    M = [xgb.XGBRegressor() for _ in range(5)]
    for k, m in enumerate(M):
        m.load_model(root / f"data/stuff_{k}.json")
    out, tested = {}, []
    for y in (2025, 2026):
        a = N.truly_added(g, y); x, n, keys = N.arsenals(g[g.season < y])
        pos = keys.get_indexer(pd.MultiIndex.from_arrays([a.pitcher_id, a["last"]])); a, pos = a[pos >= 0].reset_index(drop=True), pos[pos >= 0]
        f0, ok = fastball(x[pos], n[pos]); a, pos, f0 = a[ok].reset_index(drop=True), pos[ok], f0[ok]
        t = a.t.map(TYPE).to_numpy(); net = N.NewPitch().fit(x, n); mu, cov = net.predict(x[pos], n[pos], t); Y = a[N.SHAPE].to_numpy(float)
        rows = {"league_average": net.mid[t], "linear_model": ridge(x, n, x[pos], n[pos], t, net.mid, net.scale), "arsenal_transformer": mu}
        out[str(y)] = {"pitchers": len(a)}
        for k, p in rows.items():
            e = p - Y
            out[str(y)][k] = {"movement_in": round(float(np.hypot(e[:, 1], e[:, 2]).mean()), 2), "speed_mph": round(float(np.abs(e[:, 0]).mean()), 2),
                              "spin_rpm": round(float(np.abs(e[:, 3]).mean())), "error": round(float(np.sqrt(((e / net.scale) ** 2).mean())), 3)}
        sd = np.sqrt(np.diagonal(cov, axis1=1, axis2=2)); out[str(y)]["inside_80pct"] = round(float((np.abs((mu - Y) / sd) < 1.2816)[:, :4].mean()), 3)
        G = N.grade(M, stuff.fold_of(a.pitcher_id), mu, t, f0, (cov, 300), np.random.default_rng(0)); a["foreseen"] = G.mean(1); a["year"] = y
        within = lambda c: c - c.groupby(a.t).transform("mean")
        out[str(y)]["stuff_r"] = round(float(np.corrcoef(a.foreseen, a.stuff)[0, 1]), 3)
        out[str(y)]["stuff_r_same_type"] = round(float(np.corrcoef(within(a.foreseen), within(a.stuff))[0, 1]), 3)
        usual = a.t.map(g[(g.season < y) & (g.n >= 50)].groupby("t").stuff.mean()); out[str(y)]["stuff_r_type_only"] = round(float(np.corrcoef(usual, a.stuff)[0, 1]), 3)
        for c in N.SHAPE[:3]: a["p_" + c] = mu[:, N.SHAPE.index(c)]
        a["cxx"], a["cxy"], a["cyy"] = cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]; tested.append(a)
        print(y, json.dumps(out[str(y)]))
    pd.concat(tested).to_parquet(root / "results/new_pitches_tested.parquet")

    # Everyone who threw 300 pitches in 2026: every pitch he does not throw yet
    x, n, keys = N.arsenals(g); net = N.NewPitch().fit(x, n); last = (keys.get_level_values(1) == 2026)
    now = g[(g.season == 2026) & (g.total >= 300)]; mine = now.groupby("pitcher_id").apply(lambda q: np.average(q.stuff, weights=q.n), include_groups=False)
    used = now.pivot(index="pitcher_id", columns="t", values="n").fillna(0); base = g[(g.season == 2026) & (g.n >= 50)].groupby("t").stuff.agg(["mean", "std"])
    where = {p: i for i, p in enumerate(keys.get_level_values(0)) if last[i]}; ask = [(p, where[p], t) for p in mine.index if p in where for t in N.TYPES if used.loc[p].get(t, 0) < 30]
    who, i, t = np.array([a[0] for a in ask]), np.array([a[1] for a in ask]), np.array([TYPE[a[2]] for a in ask])
    fb, ok = fastball(x[i], n[i]); who, i, t, fb = who[ok], i[ok], t[ok], fb[ok]; mu, cov = net.predict(x[i], n[i], t)
    G = N.grade(M, stuff.fold_of(who), mu, t, fb, (cov, 200), np.random.default_rng(0)); names = np.array(N.TYPES)[t]
    b, s = base["mean"].reindex(names).to_numpy(), base["std"].reindex(names).to_numpy(); twenty_eighty = 50 + 10 * (G - b[:, None]) / s[:, None]
    r = pd.DataFrame({"pitcher_id": who, "t": names, "grade": twenty_eighty.mean(1).clip(20, 80), "chance": (twenty_eighty >= 55).mean(1), "gain": G.mean(1) - mine.reindex(who).to_numpy()})
    for k, c in enumerate(N.SHAPE): r[c] = mu[:, k]
    r["cxx"], r["cxy"], r["cyy"] = cov[:, 1, 1], cov[:, 1, 2], cov[:, 2, 2]
    # A pitch he effectively has already is no use to him
    z = x[i]; near = (np.hypot((z[..., 0] - mu[:, None, 0]) / 2.5, np.hypot(z[..., 1] - mu[:, None, 1], z[..., 2] - mu[:, None, 2]) / 5) < 1).any(1)
    r = r[~near]; r.to_parquet(root / "results/next_pitch.parquet"); out["asked_about"] = {"pitchers": int(r.pitcher_id.nunique()), "pitches": len(r)}
    print(json.dumps(out["asked_about"])); finish(root, g, out)


if __name__ == "__main__":
    main()
