"""Did the model see the new pitch coming? Real pitches added in 2026, forecast from 2025."""
from pathlib import Path
import duckdb, matplotlib, numpy as np, pandas as pd; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Ellipse
from seamline import newpitch as N
root = Path(__file__).resolve().parents[1]; g = N.table(duckdb, root / "data/scored.parquet")
INK, MUTE, GRID, BLUE, RED, DOT = "#17201c", "#5c6762", "#e6eae8", "#257de0", "#c8321f", "#a9b4af"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 11.5, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK})
a = pd.read_parquet(root / "results/new_pitches_tested.parquet"); a = a[a.year == 2026]
name = pd.read_parquet(root / "results/pitchers.parquet").drop_duplicates("pitcher_id", keep="last").set_index("pitcher_id").name
W = {"FF": "four-seamer", "SI": "sinker", "FC": "cutter", "SL": "slider", "ST": "sweeper", "CU": "curveball", "CH": "changeup", "FS": "splitter"}
# No hand-picking: the most-thrown new pitch of each kind
show = a.sort_values("n", ascending=False).drop_duplicates("t")
d = np.stack([a.hb_arm - a.p_hb_arm, a.ivb - a.p_ivb], 1); C = np.stack([[a.cxx, a.cxy], [a.cxy, a.cyy]]).transpose(2, 0, 1)
inside = (np.einsum("bi,bij,bj->b", d, np.linalg.inv(C), d) < 3.219).mean()
fig, axs = plt.subplots(2, 4, figsize=(12.4, 8.0), sharey=True, sharex=True); fig.subplots_adjust(.052, .075, .99, .80, .09, .32); axs = axs.ravel()
for ax, r in zip(axs, show.itertuples()):
    old = g[(g.pitcher_id == r.pitcher_id) & (g.season == r.last) & (g.n >= 30)]
    ax.scatter(old.hb_arm, old.ivb, s=80, color=DOT, ec="white", zorder=3)
    for o in old.itertuples(): ax.annotate(W[o.t], (o.hb_arm, o.ivb), (0, 9), textcoords="offset points", ha="center", fontsize=9.5, color=MUTE, zorder=9, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
    c = np.array([[r.cxx, r.cxy], [r.cxy, r.cyy]]); v, e = np.linalg.eigh(c); w = 2 * np.sqrt(v * 3.219)
    ax.add_patch(Ellipse((r.p_hb_arm, r.p_ivb), w[1], w[0], angle=np.degrees(np.arctan2(e[1, 1], e[0, 1])), fc=BLUE, alpha=.14)); ax.scatter(r.p_hb_arm, r.p_ivb, s=70, color=BLUE, ec="white", zorder=4)
    ax.scatter(r.hb_arm, r.ivb, s=190, marker="*", color=RED, ec="white", zorder=12)
    ax.set_title(f"{name[r.pitcher_id]}\nadded a {W[r.t]}", loc="left", fontsize=12, weight="bold", color=INK); ax.axhline(0, color=DOT, lw=.8); ax.axvline(0, color=DOT, lw=.8)
    ax.set(xlim=(-23, 23), ylim=(-19, 24), xlabel="Break to arm side (in)" if ax in axs[4:] else "")
[x.set_ylabel("Induced rise (in)") for x in axs[::4]]
fig.text(.015, .965, "Forecasting a pitch he has never thrown", fontsize=16.5, weight="bold")
fig.text(.015, .928, f"Of {len(a)} pitchers who added a new pitch in 2026, {inside:.0%} landed inside the range. Shown: the most-thrown addition of each kind.", color=MUTE, fontsize=12)
x = .015
for c, t in [(DOT, "● pitches he threw in 2025"), (BLUE, "● forecast, with 80% range"), (RED, "★ the pitch he really added in 2026")]:
    fig.text(x, .89, t, color=c if c != DOT else MUTE, fontsize=11.5, weight="bold"); x += .19 if c != BLUE else .195
fig.savefig(root / "docs/figures/new_pitch.png", dpi=170)
print(round(inside, 3))
