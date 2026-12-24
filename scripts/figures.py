"""The README charts, drawn from results/ and the scored pitches."""
import json
from pathlib import Path
import duckdb, matplotlib, numpy as np, pandas as pd
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from seamline import contact
import xgboost as xgb

root = Path(__file__).resolve().parents[1]; out = root / "docs/figures"; E = json.loads((root / "results/evaluation.json").read_text())
scored = root / "data/scored.parquet"
INK, MUTE, GRID, BLUE, ORANGE, AQUA, DOT, RED = "#17201c", "#5c6762", "#e6eae8", "#257de0", "#f47230", "#00b894", "#a9b4af", "#c8321f"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK, "figure.dpi": 160, "savefig.dpi": 160})


def head(fig, title, sub, x=0.02, h=None):
    H = fig.get_figheight()
    fig.text(x, 1 - .28 / H, title, fontsize=16, weight="bold", va="center"); fig.text(x, 1 - .60 / H, sub, fontsize=11, color=MUTE, va="center")


# 1. How soon can we tell?
d = pd.DataFrame(E["early"]); fig, ax = plt.subplots(figsize=(8.6, 4.9)); fig.subplots_adjust(.085, .13, .80, .82)
for k, c, l in [("both", BLUE, "Both, combined"), ("results", ORANGE, "Results only"), ("stuff", AQUA, "Flight of the ball only")]:
    ax.plot(d.pitches, d[k], color=c, lw=2.4, marker="o", ms=6, mec="white", mew=1.2)
ends = {"both": d.both.iloc[-1], "results": d.results.iloc[-1], "stuff": d.stuff.iloc[-1]}
for k, c, l in [("both", BLUE, "Both, combined"), ("results", ORANGE, "Results only"), ("stuff", AQUA, "Ball flight only")]:
    ax.annotate(l, (1200, ends[k]), (10, 0), textcoords="offset points", va="center", weight="bold", color=INK)
ax.set(xlabel="Pitches seen so far in 2026", ylabel="Match with the rest of the season (correlation)", ylim=(0, .45), xlim=(0, 1230)); ax.grid(axis="x", visible=False)
head(fig, "After 100 pitches, the ball says more than the scoreboard", "How well each signal predicts the rest of a pitcher's 2026, a season the model never saw"); fig.savefig(out / "early.png"); plt.close()

# 2. Undervalued picks against pitchers with the same results
fig, axs = plt.subplots(1, 3, figsize=(9.6, 4.5), sharey=True); fig.subplots_adjust(.075, .17, .97, .74, .12)
for ax, (y, u) in zip(axs, E["undervalued"].items()):
    a, b = y.split("-")
    for lo, hi, c, l in [(u["before_twins"], u["after_twins"], DOT, "Same results,\nnot picked"), (u["before_picks"], u["after_picks"], RED, "Picked")]:
        ax.plot([0, 1], [lo, hi], color=c, lw=3, marker="o", ms=9, mec="white", mew=1.5)
        ax.annotate(f"{hi:+.2f}".replace("-", "−"), (1, hi), (9, 0), textcoords="offset points", va="center", weight="bold", color=INK)
    ax.set(xlim=(-.2, 1.42), xticks=[0, 1], xticklabels=[a, b], ylim=(-.6, .95)); ax.grid(axis="x", visible=False)
    ax.set_title(f"Gap {u['gap']:.2f} runs  (95%: {u['low']:.2f} to {u['high']:.2f})".replace("-", "−"), fontsize=10.5, color=INK, loc="left")
axs[0].set_ylabel("Runs saved per 100 pitches")
axs[0].annotate("Picked", (.40, .42), color=RED, weight="bold", ha="right"); axs[0].annotate("Same results, not picked", (.05, -.16), color=MUTE, weight="bold")
fig.text(.075, .035, "40 picks a year from pitchers with below-median results; 24 to 30 of them threw 300+ pitches the next year. 2026 was never used in training.", color=MUTE, fontsize=9.5)
head(fig, "The pitchers it called undervalued got better the next year", "Each pick is compared with the three unpicked pitchers whose results were closest"); fig.savefig(out / "undervalued.png"); plt.close()

# 3. Ageing
a = pd.read_csv(root / "results/ageing.csv", index_col=0); st = pd.read_csv(root / "results/staying.csv"); mid = lambda s: s - s.max()
fig, axs = plt.subplots(1, 3, figsize=(11.4, 4.5)); fig.subplots_adjust(.065, .14, .98, .76, .27)
axs[0].plot(a.index, 1000 * (a.truth), color=INK, lw=2, ls=(0, (2, 2))); axs[0].plot(a.index, 1000 * mid(a.sim_pairs), color=ORANGE, lw=2.4); axs[0].plot(a.index, 1000 * mid(a.sim_within), color=BLUE, lw=2.4)
axs[0].text(21.2, -31, "Truth (dashed)", weight="bold"); axs[0].text(21.2, -36, "This project", color=BLUE, weight="bold"); axs[0].text(21.2, -41, "Usual method", color="#c4541b", weight="bold")
axs[0].set_title("Simulated careers, known answer", loc="left", fontsize=11.5)
axs[1].plot(a.index, 1000 * a.mlb_pairs, color=ORANGE, lw=2.4); axs[1].plot(a.index, 1000 * a.mlb_within, color=BLUE, lw=2.4); axs[1].set_title("Real MLB hitters, 1974 to 2019", loc="left", fontsize=11.5)
for ax in axs[:2]: ax.set(xlabel="Age", ylabel="wOBA points below peak"); ax.grid(axis="x", visible=False)
axs[2].plot([0, 1], [0, 1], color=DOT, ls=(0, (3, 3))); axs[2].scatter(st.p, st.y, s=60, color=BLUE, ec="white", zorder=3)
axs[2].set(xlabel="Predicted chance", ylabel="Share who stayed", xlim=(0.1, 1), ylim=(0.1, 1)); axs[2].set_title("Still a regular next year? 2005 to 2018", loc="left", fontsize=11.5)
head(fig, "Ageing is gentler than the usual method says", "Comparing a player with himself removes the bias from who gets to keep playing"); fig.savefig(out / "ageing.png"); plt.close()

# 4. Contact value
m = xgb.XGBRegressor(); m.load_model(root / "results/contact_model.json"); ev, la = np.meshgrid(np.arange(60, 116, .5), np.arange(-30, 61, .5))
z = m.predict(pd.DataFrame({"launch_speed": ev.ravel(), "launch_angle": la.ravel()})).reshape(ev.shape)
fig, ax = plt.subplots(figsize=(7.6, 5.2)); fig.subplots_adjust(.09, .12, 1.0, .83); ax.grid(False)
im = ax.pcolormesh(ev, la, z, cmap=LinearSegmentedColormap.from_list("d", ["#dc3c3d", "#f3a9a5", "#efefef", "#84b9f3", "#0f4a96"]), norm=TwoSlopeNorm(0, -.3, 1.4), shading="gouraud", rasterized=True)
cb = fig.colorbar(im, ax=ax, pad=.02, ticks=[-.25, 0, .5, 1, 1.4]); cb.outline.set_visible(False); cb.set_label("Expected runs", color=MUTE)
for t, x, y, c in [("Home runs", 107.5, 28, "white"), ("Line drives", 92, 13, INK), ("Bloops", 74, 27, INK), ("Routine flies", 84, 45, INK), ("Ground balls", 78, -16, INK)]: ax.text(x, y, t, ha="center", va="center", color=c, weight="bold")
ax.set(xlabel="Exit velocity (mph)", ylabel="Launch angle (degrees)"); B = json.loads((root / "results/build.json").read_text())["contact_2026"]
head(fig, "What a batted ball is usually worth", f"Learned from 2023 and 2024. On 2026, r = {B['r_hitters']:.2f} between expected and actual runs across {B['hitters']} hitters"); fig.savefig(out / "contact.png"); plt.close()

# 5. Seam effects: the axis the ball spins on against the axis its movement implies
q = duckdb.sql(f"""SELECT CAST(pitch_type AS VARCHAR) t, quantile_cont(axis_gap, [.1,.25,.5,.75,.9]) q, count(*) n FROM '{scored}' WHERE spin_rate IS NOT NULL
    AND pitch_type IN ('FF','SI','FC','SL','ST','CU','CH','FS') GROUP BY 1""").df()
N = {"FF": "Four-seamer", "SI": "Sinker", "FC": "Cutter", "SL": "Slider", "ST": "Sweeper", "CU": "Curveball", "CH": "Changeup", "FS": "Splitter"}
q["m"] = [x[2] for x in q.q]; q = q.sort_values("m").reset_index(drop=True); fig, ax = plt.subplots(figsize=(8.2, 4.7)); fig.subplots_adjust(.15, .13, .95, .82)
for i, r in q.iterrows():
    ax.plot([r.q[0], r.q[4]], [i, i], color="#b6d5f8", lw=3, solid_capstyle="round"); ax.plot([r.q[1], r.q[3]], [i, i], color="#519ced", lw=8, solid_capstyle="round"); ax.scatter(r.m, i, s=70, color=BLUE, ec="white", lw=1.5, zorder=3)
    ax.text(r.m, i + .32, f"{r.m:+.0f}°".replace("-", "−"), ha="center", fontsize=10, weight="bold")
ax.axvline(0, color=MUTE, lw=1); ax.set(yticks=range(len(q)), yticklabels=[N[t] for t in q.t], xlabel="Degrees between spin axis and movement axis (dot: median, bars: middle 50% and 80%)", ylim=(-.6, len(q) - .3)); ax.grid(axis="y", visible=False)
head(fig, "Some pitches move off their spin axis", "Spin axis nearly explains a four-seamer. For a sinker, splitter or sweeper the seams push it somewhere else"); fig.savefig(out / "seams.png"); plt.close()

# 6. League translation
s = np.load(root / "results/translation.npy"); fig, ax = plt.subplots(figsize=(8.2, 3.9)); fig.subplots_adjust(.04, .16, .97, .76); b = np.linspace(-.080, -.012, 60)
ax.hist(s[:, 0], b, color=ORANGE); ax.hist(s[:, 1], b, color=BLUE); ax.axvline(-.030, color=INK, lw=2, ls=(0, (3, 2))); ax.set(yticks=[], xlabel="Estimated drop in wOBA when moving league"); ax.grid(False); ax.spines["left"].set_visible(False)
top = ax.get_ylim()[1]; ax.set_ylim(0, top * 1.12)
for x, t, c in [(-.0641, "Usual method", "#c4541b"), (-.0405, "This project", BLUE), (-.0205, "True drop", INK)]: ax.text(x, top * 1.04, t, color=c, weight="bold", ha="center")
head(fig, "Clubs sign lucky seasons, so the usual league factor is too harsh", "300 simulated pairs of leagues with a known answer (simulation, not KBO data)"); fig.savefig(out / "translation.png"); plt.close()
