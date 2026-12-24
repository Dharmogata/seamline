from pathlib import Path
import duckdb, numpy as np, pandas as pd, pytest
from seamline import aging, runs, shrink, stuff, translate, value
from seamline.similar import Comparer, fingerprint

ROOT = Path(__file__).resolve().parents[1]


def pa(gid, calls, event):
    b = s = 0; out = []
    for i, c in enumerate(calls):
        out.append(dict(game_pk=gid, at_bat_number=1, pitch_number=i + 1, balls=b, strikes=s, call_description=c,
                        is_in_play=c.startswith("hit_into"), event=event if i == len(calls) - 1 else None))
        if c in runs.BALLS: b += 1
        elif c in runs.STRIKES: s += 1
        elif c.startswith("foul"): s = min(2, s + 1)
    return out


@pytest.fixture
def valued():
    rows = pa(1, ["ball", "called_strike", "hit_into_play"], "single") + pa(2, ["ball"] * 4, "walk") + \
        pa(3, ["called_strike", "foul", "foul", "swinging_strike"], "strikeout") + pa(4, ["called_strike", "hit_into_play"], "field_out")
    return runs.value_pitches(pd.DataFrame(rows))


def test_pitch_values_add_up_to_the_plate_appearance(valued):
    start = valued[(valued.balls == 0) & (valued.strikes == 0)].count_value.iloc[0]
    for _, g in valued.groupby("game_pk"):
        assert g.run_value.sum() == pytest.approx(g.pa_runs.iloc[0] - start)


def test_two_strike_foul_is_worth_nothing(valued):
    assert valued[(valued.call_description == "foul") & (valued.strikes == 2)].run_value.abs().max() < 1e-12


def test_swings_and_whiffs(valued):
    assert valued.swing.sum() == 5 and valued.whiff.sum() == 1


def test_folds_are_stable_and_balanced():
    ids = np.arange(400000, 405000); f = stuff.fold_of(ids)
    assert set(f) == {0, 1, 2, 3, 4} and np.bincount(f).min() > 800 and (f == stuff.fold_of(ids)).all()


def fake_pitches(n=6000, seed=0):
    r = np.random.default_rng(seed); who = r.integers(1, 41, n); t = r.choice(["FF", "SL", "CH"], n)
    d = pd.DataFrame({"pitcher_id": who, "season": 2025, "pitch_type": t, "pitcher_hand": np.where(who % 3, "R", "L"), "stand": r.choice(["R", "L"], n),
        "velo": r.normal(92, 3, n), "ivb": r.normal(10, 5, n), "rel_z": r.normal(5.8, .3, n), "extension": 6.3, "spin_rate": 2300.0,
        "axis_gap": r.normal(0, 10, n), "plate_z": r.normal(2.4, .7, n)})
    side = np.where(d.pitcher_hand == "R", 1, -1); d["hb"] = -side * r.normal(8, 3, n); d["rel_x"] = -side * 1.8
    d["vaa"] = -5 + d.plate_z * .8 + r.normal(0, .3, n); d["target"] = -.02 * (d.velo - 92) + r.normal(0, .1, n)
    return d


def test_left_handers_are_mirrored():
    d = stuff.shape(fake_pitches()); g = d.groupby("pitcher_hand")[["hb_arm", "rel_side"]].mean()
    assert (g.rel_side > 0).all() and abs(g.hb_arm["R"] - g.hb_arm["L"]) < .5


def test_approach_angle_loses_its_link_to_height():
    d = stuff.shape(fake_pitches()); assert abs(np.corrcoef(d.vaa_shape, d.plate_z)[0, 1]) < 1e-6


def test_no_pitcher_is_scored_by_a_model_that_saw_him(monkeypatch):
    d = stuff.shape(fake_pitches()); seen = []
    class Spy:
        def __init__(self, **k): pass
        def fit(self, X, y): self.n = len(X); seen.append(len(X)); return self
        def predict(self, X): return np.full(len(X), float(self.n))
    monkeypatch.setattr(stuff.xgb, "XGBRegressor", Spy)
    s = stuff.score(stuff.fit_folds(d, "target", [2025]), d); f = stuff.fold_of(d.pitcher_id)
    for k in range(5): assert np.allclose(s[f == k], (f != k).sum())


def test_stuff_finds_that_speed_helps():
    d = stuff.shape(fake_pitches(20000)); s = stuff.score(stuff.fit_folds(d, "target", [2025]), d)
    assert np.corrcoef(s, d.velo)[0, 1] < -.6


def test_features_hold_no_location_or_result():
    assert not {"plate_x", "plate_z", "event", "whiff", "run_value", "pitcher_id", "vaa"} & set(stuff.FEATURES)


def test_prior_recovers_a_known_group():
    r = np.random.default_rng(0); n = r.integers(50, 800, 4000); x = r.normal(size=4000)
    level = .1 + .3 * x + r.normal(0, .2, 4000); p = shrink.fit_prior(level + r.normal(0, 5 / np.sqrt(n)), n, 5.0, x=x)
    assert p.coef == pytest.approx([.1, .3], abs=.03) and p.tau == pytest.approx(.2, abs=.03) and p.half_point == pytest.approx(625, rel=.3)


def test_posterior_limits():
    p = shrink.Prior(np.array([1.0]), .5, 5.0); est, sd = shrink.posterior(p, [9., 9., 9.], [0, 100, 10**9])
    assert est[0] == 1 and est[1] == pytest.approx(5) and est[2] == pytest.approx(9, abs=1e-3) and sd[0] == .5 and sd[2] < 1e-3


def test_intervals_cover_as_promised():
    r = np.random.default_rng(1); n = r.integers(20, 500, 5000); lv = r.normal(0, .3, 5000); y = lv + r.normal(0, 4 / np.sqrt(n))
    est, sd = shrink.posterior(shrink.fit_prior(y, n, 4.0), y, n); lo, hi = shrink.interval(est, sd)
    assert np.mean((lv > lo) & (lv < hi)) == pytest.approx(.8, abs=.02)


def test_translation_beats_the_naive_factor():
    a = [(translate.naive_shift(m), translate.league_shift(o, m, .53, boot=50).shift) for o, m in (translate.simulate(seed=s) for s in range(25))]
    naive, ours = np.mean(a, 0); assert naive < -.055 and ours == pytest.approx(-.030, abs=.003)


def test_ageing_recovers_a_known_curve():
    d, truth = aging.simulate_careers(2500, 3); est = aging.within_player(d); c = lambda s: s - s.loc[24:32].mean()
    assert (c(est) - c(truth)).abs().loc[23:36].max() < .006 and 24 <= est.idxmax() <= 29


def test_matched_check_ignores_plain_regression_to_the_mean():
    r = np.random.default_rng(2); k = 3000; lv = r.normal(0, .5, k); ids = np.arange(k)
    a = pd.DataFrame({"pitcher_id": ids, "pitches": 500, "results": lv + r.normal(0, 1, k)}); a["projection"] = r.normal(size=k)
    b = pd.DataFrame({"pitcher_id": ids, "pitches": 500, "results": lv + r.normal(0, 1, k)})
    m = value.matched_check(value.undervalued(a, top=300), b)
    assert m["after_picks"] > m["before_picks"] + .3 and m["low"] < 0 < m["high"]


def test_similar_pitchers():
    d = fake_pitches(20000); d.loc[d.pitcher_id == 1, "velo"] = 99.5; d.loc[d.pitcher_id == 2, "velo"] = 99.5
    t = fingerprint(stuff.shape(d), 100); near = [k[0] for k, _ in Comparer(t).nearest((1, 2025), 3)]
    assert near[0] == 2 and 1 not in near


def test_sql_cleans_the_raw_files(tmp_path):
    row = dict(game_pk=1, game_date="2025-05-01", at_bat_number=1, pitch_number=1, pitcher_id=1, pitcher_name="A", pitcher_hand="R", batter_id=2, batter_name="B",
        stand="L", balls=0, strikes=0, pitch_type="FF", start_speed=95., plate_x=0., plate_z=2.5, sz_top=3.4, sz_bottom=1.6, release_x=-1., release_z=6., extension=6.3,
        pfx_x=-.5, pfx_z=1.3, vx0=4., vy0=-138., vz0=-4., ax=-8., ay=30., az=-15., spin_rate=2300., spin_direction=200., call_code="B", call_description="ball",
        is_in_play=False, events="walk", launch_speed=None, launch_angle=None, hit_x=None, hit_y=None)
    f = tmp_path / "data/raw/2025/monthly"; f.mkdir(parents=True)
    pd.DataFrame([row, row, {**row, "pitch_number": 2}, {**row, "pitch_number": 3, "start_speed": 40.}, {**row, "at_bat_number": 2, "game_date": "2025-10-05"}]).astype({"launch_speed": float}).to_parquet(f / "05.parquet")
    c = duckdb.connect(); c.execute((ROOT / "sql/pitches.sql").read_text().replace("{source}", str(tmp_path)))
    d = c.sql("SELECT * FROM pitches ORDER BY pitch_number").df()
    assert list(d.pitch_number) == [1, 2]            # duplicate, impossible speed and postseason gone
    assert d.event.isna().all()                      # the real last pitch was dropped, so no result is claimed
