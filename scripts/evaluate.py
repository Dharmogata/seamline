"""Every number quoted in the README, from the scored pitches. About a minute."""
import argparse, json
from pathlib import Path
import duckdb, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from seamline import aging, physics, translate, value
from seamline.shrink import drift_sd, fit_prior, posterior

ap = argparse.ArgumentParser(); ap.add_argument("--lahman"); args = ap.parse_args()
root = Path(__file__).resolve().parents[1]; scored = root / "data/scored.parquet"
sql = lambda name, **k: (root / "sql" / name).read_text().format(**k)
out = {}

# 1. Raw frames to metrics, where the true flight is known
rng = np.random.default_rng(0)
s = duckdb.sql(f"""SELECT * FROM (SELECT * FROM '{scored}' WHERE season = 2026
    AND pitch_type IN ('FF','SI','SL','CU','CH','ST','FS')) USING SAMPLE reservoir(1500 ROWS) REPEATABLE (1)""").df()
speed = s.velo / physics.MPH
aim = np.radians(np.column_stack([s.haa.clip(-6, 6), s.vaa / 2.2]))
v0 = np.column_stack([speed * np.tan(aim[:, 0]), -speed, speed * np.tan(aim[:, 1])])
p0 = np.column_stack([s.rel_x, 60.5 - s.extension, s.rel_z])
t, path = physics.fly(p0, v0, s.spin_direction, s.spin_rate * s.spin_efficiency, drag=s.drag_coef.clip(.2, .45))


def summary(paths):
    rows = []
    for i in range(len(paths)):
        f = physics.fit_track(t, paths[i])
        rows.append(np.r_[f["p"][[0, 2]], f["v"], f["a"]])
    c = np.array(rows).T
    return pd.DataFrame(physics.metrics(*c, s.extension))


clean, noisy = summary(path), summary(physics.spoil(path, rng))
out["raw_frames"] = {"pitches": len(s), "speed_mph": round(float((noisy.velo - np.linalg.norm(v0, axis=1) * physics.MPH).abs().median()), 3),
    "ivb_in": round(float((noisy.ivb - clean.ivb).abs().median()), 3), "hb_in": round(float((noisy.hb - clean.hb).abs().median()), 3),
    "plate_in": round(float((12 * np.hypot(noisy.plate_x - clean.plate_x, noisy.plate_z - clean.plate_z)).median()), 3)}

# 2. Pitchers: projection, intervals, undervalued picks
P = duckdb.sql(sql("pitcher_seasons.sql", scored=scored)).df()
sig = duckdb.sql(f"SELECT 100*stddev(target) e, 100*stddev(run_value) r FROM '{scored}' WHERE season < 2026").df().iloc[0]
proj = value.Projector(P, [2023, 2024, 2025], sig.e, sig.r)
Q = proj(P)
out["prior"] = {"half_point_pitches": round(proj.prior.half_point), "half_point_without_stuff": round(proj.plain.half_point),
                "stuff_weight": round(float(proj.prior.coef[1]), 3), "drift": round(proj.drift, 3)}
out["next_year"], out["undervalued"] = {}, {}
for y in (2023, 2024, 2025):
    a = value.pairs(Q, y)
    z = (a.results_next - a.projection) / np.sqrt(a.sd_ahead**2 + sig.r**2 / a.pitches_next)
    out["next_year"][f"{y}-{y+1}"] = {"pitchers": len(a), **{k: round(value.weighted_r(a[k], a.results_next, a.w), 3)
        for k in ("results", "expected", "stuff_runs", "no_stuff", "projection")}, "inside_80pct": round(float((z.abs() < 1.2816).mean()), 3)}
    out["undervalued"][f"{y}-{y+1}"] = {k: round(v, 3) for k, v in value.matched_check(
        value.undervalued(Q[Q.season == y]), P[P.season == y + 1]).items()}
Q.to_parquet(root / "results/pitchers.parquet")

# 3. How soon can we tell? First n pitches of 2026 against the rest of 2026
x = duckdb.sql(f"""SELECT pitcher_id, run_value, target, stuff_rv, row_number() OVER (PARTITION BY pitcher_id
    ORDER BY game_pk, at_bat_number, pitch_number) i FROM '{scored}' WHERE season = 2026 AND run_value IS NOT NULL""").df()
rows = []
for n in (50, 100, 150, 200, 300, 400, 600, 800, 1000, 1200):
    a = -100 * x[x.i <= n].groupby("pitcher_id")[["run_value", "target", "stuff_rv"]].mean()
    b = x[x.i > n].groupby("pitcher_id").run_value.agg(["mean", "size"])
    a = a.join(-100 * b.loc[b["size"] >= 500, "mean"], how="inner")
    est, _ = posterior(proj.prior, a.target, np.full(len(a), n), x=a.stuff_rv)
    r = lambda c: round(float(np.corrcoef(c, a["mean"])[0, 1]), 3)
    rows.append({"pitches": n, "pitchers": len(a), "results": r(a.run_value), "stuff": r(a.stuff_rv), "both": r(est)})
out["early"] = rows

# 4. Hitters: contact quality against results
H = duckdb.sql(sql("hitter_seasons.sql", scored=scored)).df()
hs = duckdb.sql(f"SELECT 100*stddev(coalesce(x_runs, pa_runs)) FROM '{scored}' WHERE ends_pa AND pa_runs IS NOT NULL AND season < 2026").fetchall()[0][0]
r = H[(H.season < 2026) & (H.pa >= 50)]
hp = fit_prior(r.expected, r.pa, hs)
H["projection"], H["sd"] = posterior(hp, H.expected, H.pa)
hr = 100 * duckdb.sql(f"SELECT stddev(pa_runs) FROM '{scored}' WHERE ends_pa AND season < 2026").fetchall()[0][0]
back = pd.concat([H[(H.season == y) & (H.pa >= 150)].merge(H[(H.season == y + 1) & (H.pa >= 150)], on="batter_id", suffixes=("", "_next")) for y in (2023, 2024)])
H["sd"] = np.sqrt(H.sd**2 + drift_sd(back.projection, back.sd, back.results_next, back.pa_next, hr)**2)
H.to_parquet(root / "results/hitters.parquet")
out["hitters"] = {"half_point_pa": round(hp.half_point)}
for y in (2023, 2024, 2025):
    a = H[(H.season == y) & (H.pa >= 150)].merge(H[(H.season == y + 1) & (H.pa >= 150)], on="batter_id", suffixes=("", "_next"))
    w = np.sqrt(a.pa * a.pa_next)
    z = (a.results_next - a.projection) / np.sqrt(a.sd**2 + hr**2 / a.pa_next)
    out["hitters"][f"{y}-{y+1}"] = {"n": len(a), **{k: round(value.weighted_r(a[k], a.results_next, w), 3) for k in ("results", "expected", "projection")}, "inside_80pct": round(float((z.abs() < 1.2816).mean()), 3)}

# 5. League translation, on simulated leagues with a known answer
sims = []
for k in range(300):
    old, mv = translate.simulate(seed=k)
    a = translate.league_shift(old, mv, 0.53, boot=200, seed=k)
    sims.append((translate.naive_shift(mv), a.shift, abs(a.shift + .030) < 1.645 * a.se))
sims = np.array(sims, float)
out["translation"] = {"truth": -0.030, "usual_method": round(sims[:, 0].mean(), 4), "ours": round(sims[:, 1].mean(), 4),
                      "inside_90pct": round(sims[:, 2].mean(), 3), "simulated_leagues": 300}
np.save(root / "results/translation.npy", sims)

# 6. Ageing and staying power, on real MLB hitters since 1974
if args.lahman:
    e = aging.shrink_seasons(duckdb.sql(sql("batting_by_age.sql", lahman=args.lahman)).df())
    sim = [aging.simulate_careers(2500, k) for k in range(12)]
    age = pd.DataFrame({"truth": sim[0][1], "sim_pairs": pd.concat([aging.curve(aging.yearly_change(d, "rel").change) for d, _ in sim], axis=1).mean(axis=1),
        "sim_within": pd.concat([aging.within_player(d) for d, _ in sim], axis=1).mean(axis=1),
        "mlb_pairs": aging.curve(aging.yearly_change(e, "rel").change), "mlb_within": aging.within_player(e)})
    age.to_csv(root / "results/ageing.csv")
    c = aging.career_table(e); train, test = c[c.season < 2005], c[c.season >= 2005]
    m = aging.fit_hazard(train); p = m.predict_proba(test[["age", "level", "pa"]])[:, 1]
    b = pd.DataFrame({"p": p, "y": test.stays.to_numpy(float)}); b["bin"] = pd.qcut(b.p, 8, labels=False)
    cal = b.groupby("bin").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")); cal.to_csv(root / "results/staying.csv")
    centre = lambda s: s - s.loc[24:32].mean()
    out["ageing"] = {"player_seasons": len(e), "peak_age": int(age.mlb_within.idxmax()),
        "sim_error_usual": round(float((centre(age.sim_pairs) - centre(age.truth)).abs().max()), 4),
        "sim_error_ours": round(float((centre(age.sim_within) - centre(age.truth)).abs().max()), 4),
        "staying_auc": round(float(roc_auc_score(test.stays, p)), 3), "staying_tested_on": len(test),
        "largest_calibration_gap": round(float((cal.p - cal.y).abs().max()), 3)}
(root / "results/evaluation.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
