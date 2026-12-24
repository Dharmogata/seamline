"""Pitch metrics from ball positions.

The KBO gives clubs raw tracking, not finished metrics. This module starts from what a
camera system sees (time, x, y, z) and works up to speed, movement, spin axis and
spin efficiency.

Axes follow the usual convention: x to the catcher's right, y from the plate to the
mound, z up. Feet and seconds throughout.
"""
from __future__ import annotations

import numpy as np

G = 32.174            # ft/s^2
MPH = 0.6818182       # ft/s to mph
PLATE_Y = 17 / 12     # front edge of the plate
RUBBER_Y = 60.5
RADIUS = 0.1208       # ball radius, ft
K_SEA_LEVEL = 5.44e-3  # 0.5 * air density * area / mass, per foot, at about 70F


def _time_to_y(y0, vy, ay, y):
    """Time until the ball, starting at y0, reaches y (first crossing)."""
    disc = np.sqrt(np.maximum(vy**2 - 2 * ay * (y0 - y), 0))
    return (-vy - disc) / ay


def fit_track(t, xyz, y_ref=50.0, rounds=4, cut=4.0):
    """Fit constant acceleration to one tracked pitch, ignoring bad frames.

    t: (n,), xyz: (n, 3), NaN where the ball was lost. Returns the nine numbers used
    across the game: position and velocity at y_ref, and acceleration.
    """
    t, xyz = np.asarray(t, float), np.asarray(xyz, float)
    ok = np.isfinite(xyz).all(1) & np.isfinite(t)
    if ok.sum() < 6:
        raise ValueError("a pitch needs at least 6 usable frames")
    t, xyz = t[ok], xyz[ok]
    mid = t.mean()
    basis = np.stack([np.ones_like(t), t - mid, 0.5 * (t - mid) ** 2], 1)
    weight = np.ones(len(t))
    for _ in range(rounds):
        w = np.sqrt(weight)[:, None]
        coef, *_ = np.linalg.lstsq(basis * w, xyz * w, rcond=None)
        miss = np.linalg.norm(xyz - basis @ coef, axis=1)
        scale = max(1.4826 * np.median(miss), 1e-4)
        # Tukey weights: a frame far from the path counts for nothing
        weight = np.where(miss < cut * scale, (1 - (miss / (cut * scale)) ** 2) ** 2, 0)
        if (weight > 0).sum() < 6:
            raise ValueError("too few frames agree on one path")
    p, v, a = coef
    s = _time_to_y(p[1], v[1], a[1], y_ref)
    return {"p": p + v * s + 0.5 * a * s**2, "v": v + a * s, "a": a,
            "frames_used": int((weight > 0).sum())}


def metrics(x50, z50, vx0, vy0, vz0, ax, ay, az, extension, spin_rate=None, k=K_SEA_LEVEL):
    """Every pitch-shape metric from the nine-number fit. Works on whole columns."""
    x50, z50, vx0, vy0, vz0, ax, ay, az, extension = (
        np.asarray(c, float) for c in (x50, z50, vx0, vy0, vz0, ax, ay, az, extension))
    y_rel = RUBBER_Y - extension
    t_rel = _time_to_y(50.0, vy0, ay, y_rel)      # negative: before y = 50
    t_plate = _time_to_y(50.0, vy0, ay, PLATE_Y)
    flight = t_plate - t_rel

    vr = np.stack([vx0 + ax * t_rel, vy0 + ay * t_rel, vz0 + az * t_rel])
    vp = np.stack([vx0 + ax * t_plate, vy0 + ay * t_plate, vz0 + az * t_plate])
    out = {
        "velo": np.linalg.norm(vr, axis=0) * MPH,
        "velo_plate": np.linalg.norm(vp, axis=0) * MPH,
        "rel_x": x50 + vx0 * t_rel + 0.5 * ax * t_rel**2,
        "rel_z": z50 + vz0 * t_rel + 0.5 * az * t_rel**2,
        "plate_x": x50 + vx0 * t_plate + 0.5 * ax * t_plate**2,
        "plate_z": z50 + vz0 * t_plate + 0.5 * az * t_plate**2,
        "vaa": np.degrees(np.arctan2(vp[2], -vp[1])),   # approach angle, up/down
        "haa": np.degrees(np.arctan2(vp[0], -vp[1])),   # approach angle, side to side
        "flight": flight,
    }

    # Movement: how far the ball ends from the straight line it left the hand on, once
    # gravity is taken out. Using "half a t squared" instead is off by about an inch,
    # because part of the drag on a rising or falling pitch gets counted as movement.
    # This matches the published numbers, including their quirk: a ball with no spin still
    # shows about 1.4 inches of "rise", as drag tilts while gravity bends the path.
    # lift_coef below is free of that and reads zero for such a pitch.
    go = [v0 * flight + 0.5 * a * flight**2 for v0, a in zip(vr, (ax, ay, az + G))]
    out["hb"] = 12 * (go[0] - vr[0] / vr[1] * go[1])
    out["ivb"] = 12 * (go[2] - vr[2] / vr[1] * go[1])

    # Split what is left after gravity into drag (against the flight) and lift (across it)
    v = np.stack([vx0, vy0, vz0]) + np.stack([ax, ay, az]) * (t_rel + flight / 2)
    speed = np.linalg.norm(v, axis=0)
    unit = v / speed
    force = np.stack([ax, ay, az + G])
    along = (force * unit).sum(0)
    lift = force - along * unit
    size = np.linalg.norm(lift, axis=0)
    out["drag_coef"] = -along / (k * speed**2)
    out["lift_coef"] = size / (k * speed**2)
    # The axis the movement implies, on the clock-face scale clubs use (180 = backspin)
    out["axis_from_movement"] = (np.degrees(np.arctan2(lift[2], lift[0])) + 90) % 360
    if spin_rate is not None:
        # Nathan's lift curve, turned round to ask how much spin the movement needed.
        # Good for comparing pitches; the absolute level depends on the curve chosen.
        room = np.clip(1 - out["lift_coef"] / 0.336, 1e-3, 1)
        need = -np.log(room) / 6.041 * speed / RADIUS * 60 / (2 * np.pi)
        out["spin_efficiency"] = np.clip(need / np.asarray(spin_rate, float), 0, 1)
    return out


def angle_gap(a, b):
    """Signed gap between two directions in degrees, in (-180, 180]."""
    return (np.asarray(a) - np.asarray(b) + 180) % 360 - 180


def fly(p0, v0, spin_axis, spin_eff_rpm, drag=0.33, k=K_SEA_LEVEL, fps=300, steps=4):
    """Fly pitches with real drag and lift, which change as the ball slows.

    Used only to test the fit: the true path here is not constant acceleration.
    Returns frame times (m,), positions (n, m, 3), and NaN after the ball crosses the plate.
    """
    p, v = np.array(p0, float), np.array(v0, float)
    ang = np.radians(np.asarray(spin_axis, float) - 90)
    push = np.stack([np.cos(ang), np.zeros_like(ang), np.sin(ang)], 1)
    omega = np.asarray(spin_eff_rpm, float) * 2 * np.pi / 60
    drag = np.broadcast_to(drag, omega.shape)

    def acc(vel):
        s = np.linalg.norm(vel, axis=1, keepdims=True)
        u = vel / s
        d = push - (push * u).sum(1, keepdims=True) * u
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        cl = 0.336 * (1 - np.exp(-6.041 * RADIUS * omega / s[:, 0]))
        a = k * s**2 * (cl[:, None] * d - drag[:, None] * u)
        a[:, 2] -= G
        return a

    h, frames = 1 / fps / steps, [p.copy()]
    for _ in range(int(0.65 * fps)):
        for _ in range(steps):
            a1 = acc(v); a2 = acc(v + h / 2 * a1); a3 = acc(v + h / 2 * a2); a4 = acc(v + h * a3)
            p = p + h * v + h * h / 6 * (a1 + a2 + a3)
            v = v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        frames.append(p.copy())
    path = np.stack(frames, 1)
    path[path[:, :, 1] < PLATE_Y] = np.nan
    return np.arange(path.shape[1]) / fps, path


def spoil(path, rng, noise_in=0.25, lost=0.08, wild=0.03):
    """Make clean frames look like camera output: jitter, lost frames, wrong objects."""
    x = path + rng.normal(0, noise_in / 12, path.shape)
    bad = rng.random(path.shape[:2]) < wild
    x[bad] += rng.normal(0, 1.0, (bad.sum(), 3))
    x[rng.random(path.shape[:2]) < lost] = np.nan
    return x
