import numpy as np

from . import traj


def _pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else -np.inf


def estimate_td_xcorr(t_mocap, P_mocap, t_cam, P_cam, max_td=0.1, dt=0.002,
                      h=1.0 / 30, max_gap_mocap=0.05, max_gap_cam=0.15,
                      min_overlap_s=5.0):
    t0 = max(t_mocap[0], t_cam[0]) + h
    t1 = min(t_mocap[-1], t_cam[-1]) - h
    if t1 - t0 < min_overlap_s:
        return dict(td=None, ncc=None, n=0, reason="overlap %.1f s too short" % max(0, t1 - t0))
    grid = np.arange(t0 - max_td, t1 + max_td, dt)
    vm, wm, _ = traj.speeds(t_mocap, P_mocap, grid, h, max_gap_mocap)
    vc, wc, _ = traj.speeds(t_cam, P_cam, grid, h, max_gap_cam)
    K = int(round(max_td / dt))
    lags = np.arange(-K, K + 1)
    ncc = np.full(len(lags), -np.inf)
    nmin = int(min_overlap_s / dt)
    best_n = 0
    for k, L in enumerate(lags):
        if L >= 0:
            a, va, b, vb = wm[:len(grid) - L], vm[:len(grid) - L], wc[L:], vc[L:]
        else:
            a, va, b, vb = wm[-L:], vm[-L:], wc[:len(grid) + L], vc[:len(grid) + L]
        m = va & vb
        if m.sum() < nmin:
            continue
        ncc[k] = _pearson(a[m], b[m])
        best_n = max(best_n, int(m.sum()))
    if not np.isfinite(ncc).any():
        return dict(td=None, ncc=None, n=0, reason="no lag with enough valid overlap")
    i = int(np.argmax(ncc))
    td = lags[i] * dt
    if 0 < i < len(lags) - 1 and np.isfinite(ncc[i - 1]) and np.isfinite(ncc[i + 1]):
        y0, y1, y2 = ncc[i - 1], ncc[i], ncc[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            td += 0.5 * (y0 - y2) / den * dt
    at_edge = i in (0, len(lags) - 1)
    return dict(td=float(td), ncc=float(ncc[i]), n=best_n, at_edge=bool(at_edge),
                curve=(lags * dt, ncc))
