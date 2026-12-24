import numpy as np, pandas as pd, pytest
from seamline import newpitch as N


def league(k=260, seed=0):
    """Arms with one hidden trait that shapes every pitch, so one pitch tells about another."""
    r = np.random.default_rng(seed); arm = r.normal(size=k); rows = []
    for p in range(k):
        for j, t in enumerate(N.TYPES):
            if r.random() < .6 or t == "FF":
                rows.append([p, 2025, t, 300] + list(j + np.linspace(1, 2, N.S) * arm[p] + r.normal(0, .15, N.S)))
    return pd.DataFrame(rows, columns=["pitcher_id", "season", "t", "n"] + N.SHAPE), arm


@pytest.fixture(scope="module")
def fitted():
    g, arm = league(); x, n, keys = N.arsenals(g)
    return N.NewPitch(members=1, epochs=25, width=32).fit(x[:200], n[:200]), x, n, arm


def test_it_learns_the_hand_from_the_other_pitches(fitted):
    net, x, n, _ = fitted; t = N.TYPES.index("CU"); q = np.where((n[:, t] > 0) & (np.arange(len(n)) >= 200))[0]
    mu, cov = net.predict(x[q], n[q], np.full(len(q), t)); usual = np.abs(net.mid[t] - x[q, t]).mean()
    assert np.abs(mu - x[q, t]).mean() < .5 * usual
    assert np.linalg.eigvalsh(cov).min() > 0


def test_the_hidden_pitch_cannot_leak(fitted):
    net, x, n, _ = fitted; t = np.full(5, 0); a = x[:5].copy(); a[:, 0] = 999
    assert np.allclose(net.predict(x[:5], n[:5], t)[0], net.predict(a, n[:5], t)[0])


def test_a_renamed_pitch_is_not_a_new_pitch():
    s = dict(zip(N.SHAPE, [85, -5, 2, 2400, 0, 0, 1.8, 5.8, 6.3])); f = {**s, "velo": 95, "hb_arm": 8, "ivb": 16}; c = {**s, "velo": 88, "hb_arm": 14, "ivb": 6}
    row = lambda p, y, t, d: dict(pitcher_id=p, season=y, t=t, n=200, total=600, **d)
    g = pd.DataFrame([row(1, 2025, "FF", f), row(1, 2025, "SL", s), row(1, 2026, "FF", f), row(1, 2026, "ST", s), row(1, 2026, "CH", c)])
    assert list(N.truly_added(g, 2026).t) == ["CH"]


def test_clock():
    assert N.clock(0, 16, 0, 1) == "12:00" and N.clock(16, 0, 0, 1) == "3:00" and N.clock(16, 0, 0, -1) == "9:00" and N.clock(0, -10, 0, 1) == "6:00"


def test_grade_rises_when_the_model_likes_speed():
    class Speed:
        def predict(self, X): return -X[:, 0] / 100
    base = np.zeros((2, N.S)); base[:, 0] = [90, 95]
    g = N.grade([Speed()] * 5, [0, 3], base, [0, 0], np.zeros((2, 3))); assert g[:, 0] == pytest.approx([90, 95])
    d = N.grade([Speed()] * 5, [0, 3], base, [0, 0], np.zeros((2, 3)), (np.stack([np.eye(N.S)] * 2), 4000), np.random.default_rng(0)); assert d.mean(1) == pytest.approx([90, 95], abs=.1)
