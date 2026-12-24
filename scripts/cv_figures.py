"""Two pictures sized for an A4 page: the board, and the two main findings side by side."""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
root = Path(__file__).resolve().parents[1]; E = json.loads((root / "results/evaluation.json").read_text())
INK, MUTE, GRID, BLUE, ORANGE, DOT, RED = "#17201c", "#5c6762", "#e6eae8", "#257de0", "#f47230", "#a9b4af", "#c8321f"
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 12.5, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0, "text.color": INK})
fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.5)); fig.subplots_adjust(.07, .155, .965, .79, .30)
d = pd.read_parquet(root / "results/new_pitches_2026.parquet"); a.plot([22, 78], [22, 78], color=DOT, ls=(0, (4, 3)), lw=1.5); a.scatter(d.fixed, d.real, s=42, color=BLUE, alpha=.75, ec="white", lw=.8)
r = np.corrcoef(d.fixed, d.real)[0, 1]; a.text(24, 73, f"r = {r:.2f}, 99 pitchers", color=BLUE, weight="bold")
a.set(xlim=(22, 78), ylim=(20, 80), xticks=[30, 40, 50, 60, 70], yticks=[20, 40, 60, 80], xlabel="Grade forecast before he had thrown it", ylabel="Real grade in 2026")
u = E["undervalued"]["2025-2026"]
for lo, hi, c in [(u["before_twins"], u["after_twins"], DOT), (u["before_picks"], u["after_picks"], RED)]:
    b.plot([0, 1], [lo, hi], color=c, lw=3.2, marker="o", ms=10, mec="white", mew=1.5); b.annotate(f"{hi:+.2f}".replace("-", "\u2212"), (1, hi), (11, 0), textcoords="offset points", va="center", weight="bold")
b.text(.50, .19, "My picks", color=RED, weight="bold", ha="right"); b.text(.46, -.375, "Same 2025 results, not picked", color=MUTE, weight="bold", ha="center")
b.set(xlim=(-.15, 1.28), ylim=(-.5, .5), xticks=[0, 1], xticklabels=["2025", "2026"], ylabel="Runs saved per 100 pitches")
for x, t, s in [(.012, "Forecasting a pitch he has never thrown", "Pitchers who added a new pitch in 2026"), (.527, "Undervalued picks improved, others did not", "Tested on a season the model never saw")]:
    fig.text(x, .94, t, fontsize=14.5, weight="bold"); fig.text(x, .868, s, color=MUTE)
fig.savefig(root / "docs/figures/cv_findings.png", dpi=200)
