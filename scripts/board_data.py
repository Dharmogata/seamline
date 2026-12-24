"""Collect what the scouting board shows into one small JSON file."""
import json
from pathlib import Path
import duckdb, numpy as np, pandas as pd
from seamline.newpitch import clock
from seamline.similar import Comparer, fingerprint
from seamline.value import undervalued

root = Path(__file__).resolve().parents[1]; scored = root / "data/scored.parquet"; YEAR = 2026
q = lambda s: duckdb.sql(s).df()
P = pd.read_parquet(root / "results/pitchers.parquet"); H = pd.read_parquet(root / "results/hitters.parquet")
now = P[(P.season == YEAR) & (P.pitches >= 300)].copy()
pick = undervalued(P[P.season == YEAR]).query("pick").pitcher_id
ids = ",".join(map(str, now.pitcher_id))

# Scouting grades: 50 is average for that pitch type, 10 is one standard deviation
kinds = q(f"""SELECT pitcher_id, CAST(pitch_type AS VARCHAR) t, count(*) n, -100*avg(stuff_rv) s, avg(velo) v, avg(hb) h, avg(ivb) i,
    avg(spin_rate) sp, avg(whiff::INT)/nullif(avg(swing::INT),0) w FROM '{scored}' WHERE season={YEAR} GROUP BY ALL""")
base = kinds[kinds.n >= 50].groupby("t").s.agg(["mean", "std"])
kinds = kinds.join(base, on="t"); kinds["g"] = (50 + 10 * (kinds.s - kinds["mean"]) / kinds["std"]).clip(20, 80)
kinds = kinds.dropna(subset=["g"])
league = q(f"""SELECT CAST(pitch_type AS VARCHAR) t, CAST(pitcher_hand AS VARCHAR) hand, avg(hb) h, avg(ivb) i, avg(velo) v
    FROM '{scored}' WHERE season={YEAR} GROUP BY ALL HAVING count(*) > 500""")
con = duckdb.connect(str(root / "data/seamline.duckdb"), read_only=True)
path = con.execute(f"""SELECT pitcher_id, pitch_type t, avg(x50) x, avg(z50) z, avg(vx0) vx, avg(vy0) vy, avg(vz0) vz, avg(ax) ax, avg(ay) ay,
    avg(az) az, avg(extension) e FROM pitches WHERE season={YEAR} GROUP BY ALL""").df().set_index(["pitcher_id", "t"])
dots = q(f"""SELECT pitcher_id, CAST(pitch_type AS VARCHAR) t, hb, ivb, plate_x, plate_z FROM '{scored}' WHERE season={YEAR} AND pitcher_id IN ({ids})
    QUALIFY row_number() OVER (PARTITION BY pitcher_id ORDER BY hash(game_pk, at_bat_number, pitch_number)) <= 110""")
fp = fingerprint(q(f"SELECT pitcher_id, season, pitch_type, velo, hb_arm, ivb, spin_rate, rel_side, rel_z, extension FROM '{scored}' WHERE season={YEAR}"), 300)
comp, name = Comparer(fp), now.set_index("pitcher_id").name
new = pd.read_parquet(root / "results/next_pitch.parquet"); has = {(p, {"KC": "CU", "CS": "CU", "SV": "SL", "FO": "FS"}.get(t, t)) for p, t, k in zip(kinds.pitcher_id, kinds.t, kinds.n) if k >= 15}
new = new[[(p, t) not in has for p, t in zip(new.pitcher_id, new.t)]]
new = {k: v.nlargest(3, "grade") for k, v in new[new.grade >= 50].groupby("pitcher_id")}
rank = now.projection.rank(pct=True)
r2 = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 2)
out = {"year": YEAR, "league": {f"{a.t}{a.hand}": [r2(a.h), r2(a.i), round(a.v, 1)] for a in league.itertuples()}, "pitchers": [], "hitters": []}
past, gd = P.set_index(["pitcher_id", "season"]), dict(list(dots.groupby("pitcher_id")))
for a, pct in zip(now.itertuples(), rank):
    k = kinds[(kinds.pitcher_id == a.pitcher_id) & (kinds.n >= max(15, .03 * a.pitches))].sort_values("n", ascending=False)
    d = gd[a.pitcher_id]; d = d[d.t.isin(k.t)]
    out["pitchers"].append({"id": a.pitcher_id, "n": a.name if isinstance(a.name, str) else name[a.pitcher_id], "h": a.hand, "p": a.pitches, "g": a.games,
        "r": r2(a.results), "x": r2(a.projection), "lo": r2(a.low), "hi": r2(a.high), "pct": round(100 * pct), "u": int(a.pitcher_id in set(pick)),
        "k": r2(100 * a.k_rate), "b": r2(100 * a.bb_rate), "w": r2(100 * a.whiff_rate), "v": r2(a.fastball_velo),
        "yr": [[y, r2(past.loc[(a.pitcher_id, y)].results), r2(past.loc[(a.pitcher_id, y)].projection), int(past.loc[(a.pitcher_id, y)].pitches)]
               for y in range(2023, YEAR + 1) if (a.pitcher_id, y) in past.index],
        "t": [{"t": c.t, "u": round(100 * c.n / a.pitches), "v": round(c.v, 1), "h": round(c.h, 1), "i": round(c.i, 1), "s": round(c.sp) if np.isfinite(c.sp) else None,
               "w": round(100 * c.w) if np.isfinite(c.w) else None, "g": round(c.g), "f": [round(float(z), 3) for z in path.loc[(a.pitcher_id, c.t)]]} for c in k.itertuples()],
        "np": [{"t": c.t, "g": round(c.grade), "c": round(100 * c.chance), "v": round(c.velo, 1), "h": round(-c.hb_arm * (1 if a.hand == "R" else -1), 1), "i": round(c.ivb, 1),
                "s": round(c.spin_rate / 10) * 10, "k": clock(c.hb_arm, c.ivb, c.axis_gap, 1 if a.hand == "R" else -1),
                "e": [round(c.cxx, 1), round(-c.cxy * (1 if a.hand == "R" else -1), 1), round(c.cyy, 1)]} for c in new[a.pitcher_id].itertuples()] if a.pitcher_id in new else [],
        "d": [[c.t, round(c.hb, 1), round(c.ivb, 1), round(c.plate_x, 2), round(c.plate_z, 2)] for c in d.itertuples()],
        "sim": [name[i[0]] for i, _ in comp.nearest((a.pitcher_id, YEAR), 4) if i[0] in name.index] if (a.pitcher_id, YEAR) in comp.index else []})
nh = H[(H.season == YEAR) & (H.pa >= 100)].copy(); hp = H.set_index(["batter_id", "season"])
balls = q(f"""SELECT batter_id, launch_speed ev, launch_angle la, x_runs x FROM '{scored}' WHERE season={YEAR} AND x_runs IS NOT NULL AND batter_id IN ({",".join(map(str, nh.batter_id))})
    QUALIFY row_number() OVER (PARTITION BY batter_id ORDER BY hash(game_pk, at_bat_number)) <= 130""")
gb = dict(list(balls.groupby("batter_id"))); med = nh[nh.pa >= 200].results.median()
nh["pct"] = nh.projection.rank(pct=True); nh["gap"] = nh.projection - nh.results
flag = set(nh[(nh.results < med) & (nh.pa >= 200)].nlargest(40, "projection").batter_id)
for a in nh.itertuples():
    b = gb.get(a.batter_id); lo, hi = a.projection - 1.2816 * a.sd, a.projection + 1.2816 * a.sd
    out["hitters"].append({"id": a.batter_id, "n": a.name, "p": a.pa, "r": r2(a.results), "x": r2(a.projection), "lo": r2(lo), "hi": r2(hi), "pct": round(100 * a.pct),
        "u": int(a.batter_id in flag), "k": r2(100 * a.k_rate), "b": r2(100 * a.bb_rate), "ev": r2(a.exit_velo), "e9": r2(a.ev90), "hh": r2(100 * a.hard_hit),
        "yr": [[y, r2(hp.loc[(a.batter_id, y)].results), r2(hp.loc[(a.batter_id, y)].projection), int(hp.loc[(a.batter_id, y)].pa)] for y in range(2023, YEAR + 1) if (a.batter_id, y) in hp.index],
        "d": [[round(c.ev), round(c.la), round(c.x, 2)] for c in b.itertuples()] if b is not None else []})
s = json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=int); (root / "data/board.json").write_text(s)
print(len(out["pitchers"]), len(out["hitters"]), round(len(s) / 1e6, 2), "MB")
page = (root / "docs/board.template.html").read_text().replace("__DATA__", s.replace("</", "<\\/"))
(root / "docs/index.html").write_text(page); print("docs/index.html", round(len(page) / 1e6, 2), "MB")
