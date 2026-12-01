"""Vectorised SE3 trajectory helpers: gap-aware interpolation and finite-difference speeds."""
import numpy as np
from scipy.spatial.transform import Rotation


def interp(ts, Ps, q, max_gap=0.05):
    ts = np.asarray(ts, float)
    q = np.atleast_1d(np.asarray(q, float))
    out = np.full((len(q), 4, 4), np.nan)
    if len(ts) < 2:
        return np.zeros(len(q), bool), out
    j = np.clip(np.searchsorted(ts, q, side="right"), 1, len(ts) - 1)
    t0, t1 = ts[j - 1], ts[j]
    valid = (q >= ts[0]) & (q <= ts[-1]) & ((t1 - t0) <= max_gap)
    if not valid.any():
        return valid, out
    jv = j[valid]
    u = ((q[valid] - t0[valid]) / (t1[valid] - t0[valid]))[:, None]
    P0, P1 = Ps[jv - 1], Ps[jv]
    R0 = Rotation.from_matrix(P0[:, :3, :3])
    dR = (R0.inv() * Rotation.from_matrix(P1[:, :3, :3])).as_rotvec()
    R = R0 * Rotation.from_rotvec(dR * u)
    P = np.tile(np.eye(4), (int(valid.sum()), 1, 1))
    P[:, :3, :3] = R.as_matrix()
    P[:, :3, 3] = (1 - u) * P0[:, :3, 3] + u * P1[:, :3, 3]
    out[valid] = P
    return valid, out


def speeds(ts, Ps, q, h=1.0 / 30, max_gap=0.05):
    
    q = np.atleast_1d(np.asarray(q, float))
    va, Pa = interp(ts, Ps, q - h, max_gap)
    vb, Pb = interp(ts, Ps, q + h, max_gap)
    v = va & vb
    ang = np.full(len(q), np.nan)
    lin = np.full(len(q), np.nan)
    if v.any():
        Ra = Rotation.from_matrix(Pa[v, :3, :3])
        Rb = Rotation.from_matrix(Pb[v, :3, :3])
        ang[v] = np.linalg.norm((Ra.inv() * Rb).as_rotvec(), axis=1) / (2 * h)
        lin[v] = np.linalg.norm(Pb[v, :3, 3] - Pa[v, :3, 3], axis=1) / (2 * h)
    return v, ang, lin


def mean_pose(Ps):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_matrix(Ps[:, :3, :3]).mean().as_matrix()
    T[:3, 3] = Ps[:, :3, 3].mean(0)
    return T


def rot_deg(T):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(T[:3, :3]).as_rotvec())))
