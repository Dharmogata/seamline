import numpy as np, pytest
from seamline import physics as P

P0, V0 = np.array([[-1.8, 54.0, 6.0]]), np.array([[6.0, -139.0, -5.0]])


def nine(path, t):
    f = P.fit_track(t, path)
    return f["p"][0], f["p"][2], *f["v"], *f["a"]


def test_no_spin_no_drag_means_no_movement():
    m = P.metrics(-1.0, 6.0, 5.0, -130.0, -4.0, 0.0, 1e-6, -P.G, 6.3)
    assert abs(m["hb"]) < 1e-3 and abs(m["ivb"]) < 1e-3


def test_a_spinless_ball_has_no_lift_but_the_usual_small_rise():
    t, path = P.fly(P0, V0, [180.0], [0.0])
    m = P.metrics(*nine(path[0], t), 6.5)
    assert m["lift_coef"] < 0.001 and abs(m["hb"]) < 0.01
    assert 1.0 < m["ivb"] < 1.8        # the published definition does this too
    assert m["drag_coef"] == pytest.approx(0.33, abs=0.01)


def test_backspin_rises_and_topspin_drops():
    t, up = P.fly(P0, V0, [180.0], [2300.0]); t, down = P.fly(P0, V0, [0.0], [2300.0])
    assert P.metrics(*nine(up[0], t), 6.5)["ivb"] > 12
    assert P.metrics(*nine(down[0], t), 6.5)["ivb"] < -12


@pytest.mark.parametrize("axis", [150.0, 180.0, 215.0, 330.0])
def test_axis_and_efficiency_come_back(axis):
    t, path = P.fly(P0, V0, [axis], [1800.0])
    m = P.metrics(*nine(path[0], t), 6.5, spin_rate=2400.0)
    assert abs(P.angle_gap(m["axis_from_movement"], axis)) < 2
    assert m["spin_efficiency"] == pytest.approx(0.75, abs=0.02)


def test_speed_and_plate_match_the_true_flight():
    t, path = P.fly(P0, V0, [200.0], [2000.0])
    m = P.metrics(*nine(path[0], t), 6.5)
    assert m["velo"] == pytest.approx(np.linalg.norm(V0) * P.MPH, abs=0.25)   # constant acceleration reads 0.17 low
    last = path[0][np.isfinite(path[0, :, 1])][-1]
    assert abs(m["plate_x"] - last[0]) < 0.05 and abs(m["plate_z"] - last[2]) < 0.08


def test_bad_frames_are_ignored():
    rng = np.random.default_rng(1)
    t, path = P.fly(P0, V0, [200.0], [2000.0])
    clean = P.metrics(*nine(path[0], t), 6.5)
    dirty = P.spoil(path, rng, noise_in=0.1, lost=0.2, wild=0.10)
    m = P.metrics(*nine(dirty[0], t), 6.5)
    assert abs(m["velo"] - clean["velo"]) < 0.4 and abs(m["ivb"] - clean["ivb"]) < 0.8


def test_too_few_frames_is_an_error():
    with pytest.raises(ValueError):
        P.fit_track(np.arange(5) / 300, np.zeros((5, 3)))


def test_angle_gap_wraps():
    assert P.angle_gap(350, 10) == -20 and P.angle_gap(10, 350) == 20
