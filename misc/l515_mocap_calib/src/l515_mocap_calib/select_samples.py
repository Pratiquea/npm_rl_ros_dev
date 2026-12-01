import numpy as np

from . import traj
from spot_calib import calib_lib as cl


def stillness(t_mocap, P_mocap, t_query, h=0.05, max_gap=0.05):
    v, ang, lin = traj.speeds(t_mocap, P_mocap, t_query, h, max_gap)
    return v, np.degrees(ang), lin


def find_stations(t_img, A, B, still, max_frame_gap=0.25, max_drift_deg=0.5,
                  max_drift_m=0.003, min_frames=5):
    idx = np.flatnonzero(still)
    stations, cur = [], []
    for i in idx:
        if cur:
            j0, jl = cur[0], cur[-1]
            drift = cl.se3_inv(A[j0]) @ A[i]
            if (t_img[i] - t_img[jl] > max_frame_gap or traj.rot_deg(drift) > max_drift_deg
                    or np.linalg.norm(drift[:3, 3]) > max_drift_m):
                if len(cur) >= min_frames:
                    stations.append(np.array(cur))
                cur = []
        cur.append(i)
    if len(cur) >= min_frames:
        stations.append(np.array(cur))
    return stations


def station_means(stations, A, B):
    return ([traj.mean_pose(A[s]) for s in stations],
            [traj.mean_pose(B[s]) for s in stations])


def thin(station, k):
    if len(station) <= k:
        return station
    return station[np.linspace(0, len(station) - 1, k).round().astype(int)]


def drop_duplicate_stations(stations, A, min_rot_deg=1.0, min_trans_m=0.01):
    kept, means = [], []
    for s in stations:
        m = traj.mean_pose(A[s])
        dup = any(traj.rot_deg(cl.se3_inv(k) @ m) < min_rot_deg
                  and np.linalg.norm(k[:3, 3] - m[:3, 3]) < min_trans_m for k in means)
        if not dup:
            kept.append(s)
            means.append(m)
    return kept
