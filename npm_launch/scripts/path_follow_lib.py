"""Path logic for path_replay_node.py: orbit generation and progress tracking (library, no ROS).
"""
import math

import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def sensor_geometry(T_body_sensor, forward_axis=2):
    T = np.asarray(T_body_sensor, dtype=float)
    f = T[:3, forward_axis]
    if math.hypot(f[0], f[1]) < 1e-6:
        raise ValueError("sensor looks straight up or down; no horizontal heading")
    return float(T[0, 3]), float(T[1, 3]), math.atan2(f[1], f[0])


def orbit_body_pose(center, theta, rho, sensor_xy, sensor_heading):
    yaw = theta + math.pi - sensor_heading
    c, s = math.cos(yaw), math.sin(yaw)
    sx, sy = sensor_xy
    px = center[0] + rho * math.cos(theta)
    py = center[1] + rho * math.sin(theta)
    return px - (c * sx - s * sy), py - (s * sx + c * sy), yaw


def trapezoid_times(s, vmax, ramp_time):
    s = np.asarray(s, dtype=float)
    total = float(s[-1])
    if total <= 0.0 or vmax <= 0.0:
        raise ValueError("need a positive distance and speed")
    if ramp_time <= 0.0:
        return s / vmax
    acc = vmax / ramp_time
    vpeak = min(vmax, math.sqrt(acc * total))
    t_acc = vpeak / acc
    s_acc = 0.5 * acc * t_acc * t_acc
    t_total = 2.0 * t_acc + (total - 2.0 * s_acc) / vpeak
    out = np.empty_like(s)
    for i, si in enumerate(s):
        if si <= s_acc:
            out[i] = math.sqrt(2.0 * si / acc)
        elif si <= total - s_acc:
            out[i] = t_acc + (si - s_acc) / vpeak
        else:
            out[i] = t_total - math.sqrt(2.0 * max(total - si, 0.0) / acc)
    return out


def make_orbit(center, radius, standoff, sensor_xy, sensor_heading, body_xy,
               sweep_deg=380.0, direction="ccw", speed=0.2, ramp_time=2.0, step_deg=5.0):
    if direction not in ("ccw", "cw"):
        raise ValueError("direction must be ccw or cw")
    rho = float(radius) + float(standoff)
    sign = 1.0 if direction == "ccw" else -1.0
    bx0, by0, _ = orbit_body_pose(center, 0.0, rho, sensor_xy, sensor_heading)
    beta = math.atan2(by0 - center[1], bx0 - center[0])
    body_rho = math.hypot(bx0 - center[0], by0 - center[1])
    theta0 = math.atan2(body_xy[1] - center[1], body_xy[0] - center[0]) - beta

    sweep = math.radians(float(sweep_deg))
    n = max(2, int(math.ceil(sweep / math.radians(float(step_deg)))) + 1)
    dtheta = np.linspace(0.0, sweep, n)
    poses = [orbit_body_pose(center, theta0 + sign * d, rho, sensor_xy, sensor_heading)
             for d in dtheta]
    x, y, yaw = (np.array(v) for v in zip(*poses))
    yaw = np.unwrap(yaw)
    t = trapezoid_times(body_rho * dtheta, speed, ramp_time)
    info = {"center": [float(center[0]), float(center[1])], "sensor_rho": rho,
            "body_rho": body_rho, "theta0": wrap(theta0), "sweep_deg": float(sweep_deg),
            "direction": direction}
    return t, x, y, yaw, info


def point_segment_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    u = 0.0 if L2 <= 0.0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + u * dx), py - (ay + u * dy))


class ProgressTracker(object):

    def __init__(self, t, x, y, yaw, window=3.0, yaw_weight=0.3, stall_timeout=3.0,
                 skip_step=0.5, tie_eps=0.01):
        self.t, self.x, self.y, self.yaw = (np.asarray(a, dtype=float) for a in (t, x, y, yaw))
        self.n = len(self.t)
        self.s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(self.x), np.diff(self.y)))])
        self.window = window
        self.yaw_weight = yaw_weight
        self.stall_timeout = stall_timeout
        self.skip_step = skip_step
        self.tie_eps = tie_eps
        self.k = 0
        self.m = 0
        self.skips = 0
        self.cross_err = 0.0
        self.last_progress = None

    @property
    def at_end(self):
        return self.k >= self.n - 1

    @property
    def lag(self):
        return float(self.s[self.k] - self.s[self.m]) + \
            self.yaw_weight * abs(float(self.yaw[self.k] - self.yaw[self.m]))

    def _hi(self, k):
        hi = int(np.searchsorted(self.t, self.t[k] + self.window, side="right"))
        return min(self.n, max(hi, k + 2))

    def update(self, px, py, pyaw, now):
        if self.last_progress is None:
            self.last_progress = now
        m, hi = self.m, self._hi(self.k)
        idx = np.arange(m, hi)
        dyaw = np.abs(np.arctan2(np.sin(self.yaw[idx] - pyaw), np.cos(self.yaw[idx] - pyaw)))
        d = np.hypot(self.x[idx] - px, self.y[idx] - py) + self.yaw_weight * dyaw
        j = int(idx[int(np.argmin(d))])
        while j + 1 < hi and math.hypot(self.x[j + 1] - self.x[j], self.y[j + 1] - self.y[j]) \
                <= self.tie_eps and abs(self.yaw[j + 1] - self.yaw[j]) <= self.tie_eps:
            j += 1
        skipped = False
        if j > m:
            self.m = j
            self.k = max(self.k, j)
            self.last_progress = now
        elif not self.at_end and now - self.last_progress >= self.stall_timeout:
            k = self.k
            nxt = int(np.searchsorted(self.t, self.t[k] + self.skip_step, side="left"))
            self.k = min(self.n - 1, max(nxt, k + 1))
            self.skips += 1
            self.last_progress = now
            skipped = True
        m, hi = max(0, self.m - 1), min(self.n, max(self._hi(self.m), self.k + 1))
        if hi - m < 2:
            self.cross_err = math.hypot(self.x[m] - px, self.y[m] - py)
        else:
            self.cross_err = min(
                point_segment_dist(px, py, self.x[i], self.y[i], self.x[i + 1], self.y[i + 1])
                for i in range(m, hi - 1))
        return skipped

    def horizon(self, horizon_s):
        if self.at_end:
            return [self.n - 1]
        hi = int(np.searchsorted(self.t, self.t[self.k] + horizon_s, side="right"))
        return list(range(self.k + 1, min(self.n, max(hi, self.k + 2))))


def command_times(t, idx, k, min_dt=0.1):
    out, prev = [], 0.0
    for i in idx:
        ti = max(float(t[i] - t[k]), prev + min_dt)
        out.append(ti)
        prev = ti
    return out


def continuous_yaws(yaws, current):
    y = np.unwrap(np.asarray(yaws, dtype=float))
    return y - 2.0 * math.pi * round((y[0] - current) / (2.0 * math.pi))
