"""Put a run value on every pitch.

Value is from the hitter's side: positive helps the offence. A pitch is worth the change
in the average outcome it causes, so a strike at 3-2 matters more than one at 0-0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Runs above an average plate appearance: standard linear weights, rounded.
EVENT_RUNS = {
    "home_run": 1.40, "triple": 1.05, "double": 0.77, "single": 0.47,
    "field_error": 0.47, "walk": 0.32, "hit_by_pitch": 0.35, "strikeout": -0.27,
    "strikeout_double_play": -0.27, "field_out": -0.26, "force_out": -0.26,
    "grounded_into_double_play": -0.26, "double_play": -0.26, "triple_play": -0.26,
    "sac_fly": -0.26, "sac_fly_double_play": -0.26, "fielders_choice": -0.26,
    "fielders_choice_out": -0.26,
}
BALLS = {"ball", "blocked_ball"}
STRIKES = {"called_strike", "swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"}


def value_pitches(d: pd.DataFrame) -> pd.DataFrame:
    """Add pa_runs, run_value and swing/whiff flags. d has the columns of table `pitches`."""
    d = d.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    end = d["event"].map(EVENT_RUNS)
    key = [d.game_pk, d.at_bat_number]
    d["pa_runs"] = end.groupby(key).transform("max")
    # The value of a count is the average ending of plate appearances that reach it
    reached = d.dropna(subset=["pa_runs"]).drop_duplicates(
        ["game_pk", "at_bat_number", "balls", "strikes"])
    value = reached.groupby(["balls", "strikes"])["pa_runs"].mean()

    call, b, s = d["call_description"], d["balls"], d["strikes"]
    nb = b + call.isin(BALLS)
    ns = np.where(call.isin(STRIKES), s + 1, np.where(call.str.startswith("foul"), np.minimum(s + 1, 2), s))
    table = np.full((5, 4), np.nan)
    for (i, j), v in value.items():
        table[i, j] = v
    table[4, :] = EVENT_RUNS["walk"]
    table[:4, 3] = EVENT_RUNS["strikeout"]
    before, after = table[b, s], table[nb, ns.astype(int)]
    ends = d["is_in_play"].astype(bool) | (call == "hit_by_pitch")
    d["run_value"] = np.where(ends, end, after) - before
    d["count_value"] = before
    d["whiff"] = call.isin(["swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"])
    d["swing"] = d["whiff"] | call.str.startswith("foul") | d["is_in_play"].astype(bool)
    return d
