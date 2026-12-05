#!/usr/bin/env python3
"""Association maths: place the CAD link frame on a segmented scan by ICP (library).
"""
import math
import os
import re
import subprocess

import numpy as np

import map_segment_lib as seg
import object_close_lib as ocl

CALIB_KEY = "object_extrinsic"


def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T, p):
    return np.asarray(p, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


def rot_axis_angle(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def rot_between(u, v):
    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    v = np.asarray(v, dtype=np.float64) / np.linalg.norm(v)
    c = float(np.clip(u @ v, -1.0, 1.0))
    axis = np.cross(u, v)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        perp = np.cross(u, [1.0, 0, 0])
        if np.linalg.norm(perp) < 1e-6:
            perp = np.cross(u, [0, 1.0, 0])
        return rot_axis_angle(perp, math.pi)
    return rot_axis_angle(axis / s, math.atan2(s, c))


def rot_angle(R):
    return float(math.acos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)))


def T_from_pose(xyz, q_wxyz):
    q = np.asarray(q_wxyz, dtype=np.float64)
    return make_T(seg.quat_wxyz_to_R(q / np.linalg.norm(q)), np.asarray(xyz, dtype=np.float64))


def pose_of(T):
    return {"xyz": [float(v) for v in T[:3, 3]],
            "quat_wxyz": [float(v) for v in seg.R_to_quat_wxyz(T[:3, :3])]}


def T_of(d):
    return T_from_pose(d["xyz"], d["quat_wxyz"])


def body_pose_from_samples(samples, max_m=0.01, max_deg=1.0):
    S = np.asarray(samples, dtype=np.float64).reshape(-1, 7)
    if len(S) == 0:
        raise ValueError("no mocap body pose samples")
    Rs = [seg.quat_wxyz_to_R(s[3:] / np.linalg.norm(s[3:])) for s in S]
    t, R, dm, dd = ocl.mean_pose(S[:, :3], Rs)
    info = {"n": int(len(S)), "spread_m": dm, "spread_deg": dd}
    if dm > max_m or dd > max_deg:
        raise ValueError("the object moved while its pose was sampled: spread %.1f mm / %.2f "
                         "deg (max %.1f mm / %.2f deg)" % (1000 * dm, dd, 1000 * max_m, max_deg))
    return make_T(R, t), info


def load_calib(path):
    import yaml
    with open(os.path.expanduser(path)) as f:
        doc = yaml.safe_load(f) or {}
    block = doc.get(CALIB_KEY)
    if not block:
        raise ValueError("%s has no %r block" % (path, CALIB_KEY))
    t = block["translation"]
    t = [t["x"], t["y"], t["z"]] if isinstance(t, dict) else t
    T = T_from_pose(t, block["rotation_wxyz"])
    meta = {k: v for k, v in block.items() if k not in ("translation", "rotation_wxyz")}
    return T, meta


def save_calib(path, T, parent, child="object_link", **meta):
    import yaml
    block = {"parent_frame": parent, "child_frame": child,
             "translation": [float(v) for v in T[:3, 3]],
             "rotation_wxyz": [float(v) for v in seg.R_to_quat_wxyz(T[:3, :3])]}
    block.update({k: v for k, v in meta.items() if v is not None})
    tmp = path + ".part"
    with open(tmp, "w") as f:
        yaml.safe_dump({CALIB_KEY: block}, f, default_flow_style=False, sort_keys=False)
    os.replace(tmp, path)
    return block


_ENV = re.compile(r"\$\(env ([A-Za-z_][A-Za-z0-9_]*)\)")
_FIND = re.compile(r"\$\(find ([A-Za-z0-9_]+)\)")


def resolve_path(text):
    if not text:
        return text
    text = _ENV.sub(lambda m: os.environ.get(m.group(1), ""), str(text))

    def find(m):
        try:
            return subprocess.check_output(["rospack", "find", m.group(1)],
                                           universal_newlines=True).strip()
        except (OSError, subprocess.CalledProcessError):
            raise ValueError("cannot resolve $(find %s): rospack failed" % m.group(1))
    return os.path.expanduser(_FIND.sub(find, text))


def voxel_down(p, voxel):
    p = np.asarray(p, dtype=np.float64)
    if voxel <= 0 or len(p) == 0:
        return p
    keys = np.floor(p / voxel).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((counts.size, 3))
    np.add.at(out, inv, p)
    return out / counts[:, None]


def sample_surface(V, F, spacing=0.005, rng=None, n_min=2000, n_max=200000):
    rng = np.random.default_rng(0) if rng is None else rng
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    keep = area > 1e-12
    a, b, c, cr, area = a[keep], b[keep], c[keep], cr[keep], area[keep]
    n = int(np.clip(area.sum() / spacing ** 2, n_min, n_max))
    idx = rng.choice(len(area), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    p = a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])
    nrm = cr[idx] / (2 * area[idx])[:, None]
    return p, nrm


def gauge_about_axis(T_new, T_ref, axis, centre):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    R_new, R_ref = T_new[:3, :3], T_ref[:3, :3]
    R_fix = rot_between(R_ref @ a, R_new @ a) @ R_ref
    G_rot = R_new.T @ R_fix
    c = np.asarray(centre, dtype=np.float64)
    return T_new @ make_T(G_rot, c - G_rot @ c)


class Model(object):

    def __init__(self, points, normals):
        from scipy.spatial import cKDTree
        self.points = np.asarray(points, dtype=np.float64)
        n = np.asarray(normals, dtype=np.float64)
        self.normals = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
        self.centroid = self.points.mean(axis=0)
        self.tree = cKDTree(self.points)

    @classmethod
    def from_mesh(cls, V, F, spacing=0.005):
        p, n = sample_surface(V, F, spacing)
        return cls(p, n)

    def score(self, pts, inlier):
        if len(pts) == 0:
            return 0.0, float("inf")
        dnn, idx = self.tree.query(pts)
        dpl = np.abs(np.einsum("ij,ij->i", pts - self.points[idx], self.normals[idx]))
        inl = (dnn < 3 * inlier) & (dpl < inlier)
        fit = float(inl.mean())
        rmse = float(np.sqrt(np.mean(dpl[inl] ** 2))) if inl.any() else float("inf")
        return fit, rmse


def icp(src, model, radii=(0.05, 0.02, 0.01), iters=50):
    import open3d as o3d
    reg = o3d.pipelines.registration
    s = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(src, dtype=np.float64)))
    t = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(model.points))
    t.normals = o3d.utility.Vector3dVector(model.normals)
    delta = np.eye(4)
    for r in radii:
        est = reg.TransformationEstimationPointToPlane(reg.TukeyLoss(k=r))
        delta = reg.registration_icp(s, t, r, delta, est,
                                     reg.ICPConvergenceCriteria(max_iteration=iters)).transformation
    return np.asarray(delta)


class AssocConfig(object):
    voxel = 0.005
    radii = (0.05, 0.02, 0.01)
    iters = 50
    inlier = 0.01
    min_fitness = 0.6
    max_rmse = 0.008
    max_dt = 0.02
    max_dr_deg = 5.0
    min_points = 500

    def __init__(self, **kw):
        for k, v in kw.items():
            if v is None:
                continue
            if not hasattr(AssocConfig, k):
                raise KeyError("unknown association option %r" % k)
            setattr(self, k, v)


def associate(scan_S, T_W_S, T_W_B, T_B_R, cad, symmetry_axis=None, cfg=None):
    cfg = cfg or AssocConfig()
    T_B_S = inv_T(T_W_B) @ T_W_S
    T_S_R0 = inv_T(T_B_S) @ T_B_R
    pts = voxel_down(scan_S, cfg.voxel)
    out = {"T_B_S": T_B_S, "T_S_R0": T_S_R0, "n_scan": int(len(pts))}
    fit0, rmse0 = cad.score(apply_T(inv_T(T_S_R0), pts), cfg.inlier)
    out.update(fitness_guess=fit0, rmse_guess=rmse0)
    if len(pts) < cfg.min_points:
        out.update(ok=False, reason="%d scan points < %d" % (len(pts), cfg.min_points),
                   T_S_L=T_S_R0)
    else:
        T_R_S0 = inv_T(T_S_R0)
        delta = icp(apply_T(T_R_S0, pts), cad, cfg.radii, cfg.iters)
        T_S_R = inv_T(delta @ T_R_S0)
        if symmetry_axis is not None and len(symmetry_axis):
            T_S_R = gauge_about_axis(T_S_R, T_S_R0, symmetry_axis, cad.centroid)
        out["T_S_L"] = T_S_R
    T_S_L = out["T_S_L"]
    D = inv_T(T_S_R0) @ T_S_L
    dt = float(np.linalg.norm(D[:3, 3]))
    dr = math.degrees(rot_angle(D[:3, :3]))
    fit, rmse = cad.score(apply_T(inv_T(T_S_L), pts), cfg.inlier)
    out.update(delta=D, delta_m=dt, delta_deg=dr, fitness=fit, rmse=rmse,
               T_B_L=T_B_S @ T_S_L, T_W_L=T_W_S @ T_S_L)
    if "reason" not in out:
        reason = ""
        if fit < cfg.min_fitness:
            reason = "fitness %.2f < %.2f" % (fit, cfg.min_fitness)
        elif rmse > cfg.max_rmse:
            reason = "rmse %.1f mm > %.1f mm" % (1000 * rmse, 1000 * cfg.max_rmse)
        elif dt > cfg.max_dt or dr > cfg.max_dr_deg:
            reason = ("link correction %.1f mm / %.2f deg exceeds %.0f mm / %.1f deg: check "
                      "the calibration, the rigid body, or whether the object moved"
                      % (1000 * dt, dr, 1000 * cfg.max_dt, cfg.max_dr_deg))
        out.update(ok=reason == "", reason=reason)
    return out


def report_of(res):
    keys = ("T_B_S", "T_S_R0", "T_S_L", "T_B_L", "T_W_L", "delta")
    d = {k: pose_of(res[k]) for k in keys}
    d.update({k: (None if isinstance(res[k], float) and not np.isfinite(res[k]) else res[k])
              for k in ("ok", "reason", "n_scan", "fitness", "rmse", "fitness_guess",
                        "rmse_guess", "delta_m", "delta_deg")})
    return d
