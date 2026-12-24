"""Raw files to scored pitches. About five minutes on two cores."""
import argparse, json, time
from pathlib import Path
import duckdb, numpy as np, pandas as pd
from seamline import contact, physics, runs, stuff

a = argparse.ArgumentParser(); a.add_argument("--source", required=True); a = a.parse_args()
root = Path(__file__).resolve().parents[1]; t0 = time.time()
con = duckdb.connect(str(root / "data/seamline.duckdb"))
con.execute((root / "sql/pitches.sql").read_text().replace("{source}", a.source))
TEXT = ["pitcher_name", "pitcher_hand", "batter_name", "stand", "pitch_type", "call_description", "event"]


def one_season(year):
    """A season at a time, in 32-bit, so the whole build fits in a few GB."""
    d = con.execute("SELECT * EXCLUDE (sz_top, sz_bottom, call_code, game_date) FROM pitches WHERE season = ?", [year]).df()
    m = pd.DataFrame(physics.metrics(d.x50, d.z50, d.vx0, d.vy0, d.vz0, d.ax, d.ay, d.az, d.extension, d.spin_rate))
    gaps = {k: ((m[k] - t).abs() * c).to_numpy(np.float32) for k, t, c in [
        ("velo", d.start_speed, 1), ("plate_x", d.plate_x, 12), ("plate_z", d.plate_z, 12),
        ("hb", d.pfx_x * 12, 1), ("ivb", d.pfx_z * 12, 1)]}
    m["axis_gap"] = physics.angle_gap(m.axis_from_movement, d.spin_direction)
    d = pd.concat([d.drop(columns=["plate_x", "plate_z", "pfx_x", "pfx_z", "start_speed", "x50", "z50",
                                   "vx0", "vy0", "vz0", "ax", "ay", "az"]), m], axis=1)
    d = runs.value_pitches(d)
    d = stuff.shape(d)
    num = d.select_dtypes("float64").columns
    return d.astype({c: "float32" for c in num} | {"season": "int16"}), gaps


parts, gaps = zip(*[one_season(y) for y in (2023, 2024, 2025, 2026)])
con.close()
d = pd.concat(parts, ignore_index=True); del parts
for c in TEXT:
    d[c] = d[c].astype("category")
check = {"pitches": len(d)}
for k in gaps[0]:
    g = np.concatenate([x[k] for x in gaps])
    check[k] = {"median_gap": round(float(np.median(g)), 4), "p99_gap": round(float(np.quantile(g, .99)), 4)}
print("metrics", round(time.time() - t0), round(d.memory_usage().sum() / 1e6), "MB")
cm = contact.fit(d[d.season <= 2024]); d["x_runs"] = contact.expected(cm, d)
cm.save_model(root / "results/contact_model.json")
# For balls in play, learn from the expected value: same signal, much less luck
d["target"] = np.where(d.is_in_play & d.x_runs.notna(), d.x_runs - d.count_value, d.run_value)
models = stuff.fit_folds(d, "target", [2023, 2024, 2025])
for k, b in enumerate(models):
    b.save_model(root / f"data/stuff_{k}.json")
d["stuff_rv"] = stuff.score(models, d)
print("stuff", round(time.time() - t0))
imp = np.mean([x.feature_importances_ for x in models], 0)
check["stuff_importance"] = {k: round(float(v), 3) for k, v in sorted(zip(stuff.FEATURES, imp), key=lambda z: -z[1])}
t = d[(d.season == 2026) & d.pa_runs.notna()]
bb = t[t.x_runs.notna()]
bat = bb.groupby("batter_id").agg(n=("x_runs", "size"), x=("x_runs", "mean"), y=("pa_runs", "mean")).query("n>=150")
check["contact_2026"] = {"balls": len(bb), "r_ball": round(float(np.corrcoef(bb.x_runs, bb.pa_runs)[0, 1]), 3),
                         "r_hitters": round(float(np.corrcoef(bat.x, bat.y)[0, 1]), 3), "hitters": len(bat)}
d.to_parquet(root / "data/scored.parquet")
(root / "results/build.json").write_text(json.dumps(check, indent=1)); print(json.dumps(check, indent=1), round(time.time() - t0))
