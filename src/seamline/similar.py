"""Which pitchers does this one look like?"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

GROUPS = {"fastball": ["FF", "SI"], "cutter": ["FC"], "slider": ["SL", "ST", "SV"],
          "curve": ["CU", "KC", "CS"], "offspeed": ["CH", "FS", "FO"]}
SHAPE = ["velo", "hb_arm", "ivb", "spin_rate"]


def fingerprint(d: pd.DataFrame, min_pitches=200) -> pd.DataFrame:
    """One row per pitcher season: release point, plus how each pitch group moves and is used."""
    names = {t: g for g, ts in GROUPS.items() for t in ts}
    d = d.assign(group=d.pitch_type.astype(str).map(names)).dropna(subset=["group"])
    key = ["pitcher_id", "season"]
    base = d.groupby(key).agg(n=("velo", "size"), rel_side=("rel_side", "mean"), rel_z=("rel_z", "mean"),
                              extension=("extension", "mean"))
    by = d.groupby(key + ["group"]).agg(k=("velo", "size"), **{s: (s, "mean") for s in SHAPE}).reset_index()
    by = by.merge(base["n"].reset_index(), on=key)
    by["use"] = by.k / by.n
    by.loc[by.use < 0.04, SHAPE] = np.nan
    wide = by.pivot(index=key, columns="group", values=SHAPE + ["use"])
    wide.columns = [f"{g}_{s}" for s, g in wide.columns]
    for g in GROUPS:
        if f"{g}_use" in wide:           # a small league may not throw every pitch
            wide[f"{g}_use"] = wide[f"{g}_use"].fillna(0)
    out = base.join(wide)
    return out[out.n >= min_pitches]


class Comparer:
    """PCA on the fingerprint; missing pitches sit at the average so they add no distance,
    while the usage columns still say the pitch is not thrown."""

    def __init__(self, table: pd.DataFrame, parts=8):
        parts = min(parts, table.shape[1] - 1, len(table))
        self.index = table.index
        x = table.drop(columns="n")
        self.columns, self.mean = x.columns, x.mean()
        self.scale = StandardScaler().fit(x.fillna(self.mean))
        self.pca = PCA(parts, random_state=0).fit(self._z(table))
        self.space = self.pca.transform(self._z(table))

    def _z(self, table):
        return self.scale.transform(table[self.columns].fillna(self.mean))

    def nearest(self, key, k=5, season=None):
        i = self.index.get_loc(key)
        gap = np.linalg.norm(self.space - self.space[i], axis=1)
        order = [j for j in np.argsort(gap) if self.index[j][0] != key[0] and (season is None or self.index[j][1] == season)]
        return [(self.index[j], float(gap[j])) for j in order[:k]]
