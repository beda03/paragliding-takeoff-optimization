"""Point-mass take-off simulator, Badem Agaci (slope 13 deg, fall line 25 deg south of east)."""
import json, os
import numpy as np
RHO, G = 1.1, 9.81
BETA = np.radians(13.0); PSI_F = 25.0          # fall-line heading, deg from east (+ = south)
L_RUN = 10.0                                   # usable runway (default start distance from the edge), m
L_SPEEDUP = 10.0                               # terrain: wind speeds up 2%/m closer than this to the edge, m
P = dict(kw=0.202, a_leg=2.58, CL=1.62, tau=1.31, vmax=7.01, CD=0.12, speedup=0.02)
_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params.json')
if os.path.exists(_PARAMS):                    # written by calibrate.py
    with open(_PARAMS) as _f:
        P.update(json.load(_f)['params'])

def slope_along(theta_deg):
    return np.arctan(np.tan(BETA) * np.cos(np.radians(theta_deg - PSI_F)))

def run(theta, s0, W, phi, S=21.0, m=82.0, p=P, dt=0.05):
    """theta: run heading (deg from east, + south); s0: start distance from edge (m);
    W: wind speed (m/s, may be an array in time); phi: wind-from heading (deg).
    returns d (run length to lift-off, nan if not before edge), v_rel at lift-off"""
    bu = slope_along(theta); d = 0.0; v = 0.0; t = 0.0
    Wf = (lambda t: W) if np.isscalar(W) else W
    while t < 8.0:
        x = s0 - d
        w = p['kw'] * Wf(t) * (1 + p["speedup"] * max(0.0, L_SPEEDUP - x))
        delta = np.radians(phi - theta)
        vh = v + w * np.cos(delta); vc = w * np.sin(delta)
        vrel = np.hypot(vh, vc)
        f = min(1.0, t / (p["tau"] * (1 + 0.15 * abs(vc))))
        lift = 0.5 * RHO * S * p["CL"] * f * vrel**2
        if lift >= m * G * np.cos(bu):
            return d, vrel
        drag = 0.5 * RHO * S * p["CD"] * f * vrel**2 * (vh / max(vrel, 1e-6))
        a = G * np.sin(bu) + p["a_leg"] * max(0.0, 1 - v / p["vmax"]) - drag / m
        v = max(0.0, v + a * dt); d += v * dt; t += dt
    return np.nan, 0.0
