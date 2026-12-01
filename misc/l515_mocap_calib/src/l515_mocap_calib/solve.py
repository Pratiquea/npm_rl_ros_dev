
import numpy as np
import cv2
from scipy.optimize import least_squares, minimize_scalar
from scipy.spatial.transform import Rotation

from spot_calib import calib_lib as cl
from . import traj


def _pack(X, Y):
    return np.r_[Rotation.from_matrix(X[:3, :3]).as_rotvec(), X[:3, 3],
                 Rotation.from_matrix(Y[:3, :3]).as_rotvec(), Y[:3, 3]]


def _se3(rv, t):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(rv).as_matrix()
    T[:3, 3] = t
    return T


def _unpack(x):
    return _se3(x[0:3], x[3:6]), _se3(x[6:9], x[9:12])


def predict_cam_grid(X, Y, A):
    Xi = cl.se3_inv(X)
    return np.einsum("ij,njk,kl->nil", Xi, np.linalg.inv(A), Y)


def reproject(T_cam_grid, fidx, obj, K, D):
    R = T_cam_grid[fidx, :3, :3]
    t = T_cam_grid[fidx, :3, 3]
    pc = np.einsum("mij,mj->mi", R, obj) + t
    px, _ = cv2.projectPoints(pc.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    return px.reshape(-1, 2), pc[:, 2]


def reproj_errors(X, Y, A, fidx, obj, img, K, D):
    px, z = reproject(predict_cam_grid(X, Y, A), fidx, obj, K, D)
    e = np.linalg.norm(px - img, axis=1)
    e[z <= 0] = 1e3
    return e


def error_stats(e):
    if len(e) == 0:
        return dict(rms_px=None, median_px=None, p95_px=None, n=0)
    return dict(rms_px=round(float(np.sqrt(np.mean(e ** 2))), 4),
                median_px=round(float(np.median(e)), 4),
                p95_px=round(float(np.percentile(e, 95)), 4), n=int(len(e)))


def solve_linear(A_list, B_list):
    return cl.solve_robot_world(list(A_list), list(B_list))


def refine(X0, Y0, A, fidx, obj, img, K, D, loss="huber", f_scale=1.0):

    def fun(x):
        X, Y = _unpack(x)
        px, _ = reproject(predict_cam_grid(X, Y, A), fidx, obj, K, D)
        return (px - img).ravel()

    res = least_squares(fun, _pack(X0, Y0), loss=loss, f_scale=f_scale,
                        x_scale="jac", method="trf", max_nfev=200)
    X, Y = _unpack(res.x)
    return X, Y, res


def refine_td(X, Y, t_img, t_mocap, P_mocap, fidx, obj, img, K, D, td0,
              search=0.01, max_gap=0.05):

    lo, hi = td0 - search, td0 + search
    v1, _ = traj.interp(t_mocap, P_mocap, t_img - lo, max_gap)
    v2, _ = traj.interp(t_mocap, P_mocap, t_img - hi, max_gap)
    ok = v1 & v2
    if ok.sum() < 20:
        return None
    frames = np.flatnonzero(ok)
    remap = -np.ones(len(t_img), int)
    remap[frames] = np.arange(len(frames))
    m = remap[fidx] >= 0
    f2, o2, i2 = remap[fidx[m]], obj[m], img[m]

    def cost(td):
        _, A = traj.interp(t_mocap, P_mocap, t_img[frames] - td, max_gap)
        return float(np.median(reproj_errors(X, Y, A, f2, o2, i2, K, D)))

    r = minimize_scalar(cost, bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-4))
    return dict(td=float(r.x), median_px=float(r.fun), median_px_at_td0=cost(td0),
                n_frames=int(len(frames)))


def pose_disagreement(T1, T2):
    D = cl.se3_inv(T1) @ T2
    return traj.rot_deg(D), float(np.linalg.norm(D[:3, 3]))


def kfold(stations, A, B, fidx, obj, img, K, D, X_full, k=5, per_station=5):

    from .select_samples import thin, station_means
    if len(stations) < 2 * k:
        k = max(2, len(stations) // 3)
    if len(stations) < 6:
        return None
    order = np.random.default_rng(0).permutation(len(stations))
    folds = np.array_split(order, k)
    held_err, dX = [], []
    for f in folds:
        train = [stations[i] for i in range(len(stations)) if i not in set(f)]
        test = [stations[i] for i in f]
        Am, Bm = station_means(train, A, B)
        X0, Y0 = solve_linear(Am, Bm)
        tr_frames = np.concatenate([thin(s, per_station) for s in train])
        te_frames = np.concatenate([thin(s, per_station) for s in test])
        Xf, Yf, _ = refine(X0, Y0, *_gather(tr_frames, A, fidx, obj, img), K, D)
        held_err.append(reproj_errors(Xf, Yf, *_gather(te_frames, A, fidx, obj, img), K, D))
        dX.append(pose_disagreement(X_full, Xf))
    dX = np.array(dX)
    e = np.concatenate(held_err)
    return dict(folds=int(k), heldout=error_stats(e),
                X_spread_deg_max=round(float(dX[:, 0].max()), 4),
                X_spread_m_max=round(float(dX[:, 1].max()), 5))


def _gather(frames, A, fidx, obj, img):
    frames = np.asarray(frames)
    remap = -np.ones(len(A), int)
    remap[frames] = np.arange(len(frames))
    m = remap[fidx] >= 0
    return A[frames], remap[fidx[m]], obj[m], img[m]


gather = _gather
