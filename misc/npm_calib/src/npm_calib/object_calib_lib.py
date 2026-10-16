#!/usr/bin/env python3
"""
Math and persistence for the <mocap body> -> object_link extrinsic. Pure
numpy/scipy, no ROS, so it is unit-testable offline and importable by the
calibration nodes.
"""
import os
import warnings

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from spot_calib.calib_lib import (make_se3, se3_inv, quat_wxyz_to_rotmat,
                                  rotmat_to_quat_wxyz)

RPY_CONVENTION = "xyz"

FLAT_TILT_LIMIT_DEG = 15.0

CUBE_COVERING_RADIUS_DEG = 62.65
RESEAT_ANGLE_DEG = 30.0

DEFAULT_PARENT = "object_1"
DEFAULT_CHILD = "object_link"
YAML_KEY = "object_extrinsic"

__all__ = ["RPY_CONVENTION", "FLAT_TILT_LIMIT_DEG", "CUBE_COVERING_RADIUS_DEG",
           "RESEAT_ANGLE_DEG", "DEFAULT_PARENT", "DEFAULT_CHILD", "YAML_KEY",
           "make_se3", "se3_inv", "quat_wxyz_to_rotmat", "rotmat_to_quat_wxyz",
           "rpy_to_quat_wxyz", "quat_wxyz_to_rpy", "se3_from_xyz_rpy",
           "xyz_rpy_from_se3", "nearest_cube_rotation", "snap_rotation_to_90",
           "residual_rpy_from_se3", "se3_from_coarse_and_residual",
           "residual_angle_deg", "format_cube_rotation", "transform_points",
           "floor_residual", "load_calib", "save_calib", "frame_mismatch",
           "format_pose"]

_AXIS_NAMES = ("x", "y", "z")


def _as_euler(R, degrees=True):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return Rotation.from_matrix(R).as_euler(RPY_CONVENTION, degrees=degrees)


def rpy_to_quat_wxyz(roll, pitch, yaw, degrees=True):
    return rotmat_to_quat_wxyz(
        Rotation.from_euler(RPY_CONVENTION, [roll, pitch, yaw],
                            degrees=degrees).as_matrix())


def quat_wxyz_to_rpy(q, degrees=True):
    return _as_euler(quat_wxyz_to_rotmat(q), degrees=degrees)


def se3_from_xyz_rpy(xyz, rpy, degrees=True):
    R = Rotation.from_euler(RPY_CONVENTION, np.asarray(rpy, dtype=np.float64),
                            degrees=degrees).as_matrix()
    return make_se3(R, np.asarray(xyz, dtype=np.float64).reshape(3))


def xyz_rpy_from_se3(T, degrees=True):
    T = np.asarray(T, dtype=np.float64)
    return T[:3, 3].copy(), _as_euler(T[:3, :3], degrees=degrees)


def _cube_group():
    mats = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for signs in np.ndindex(2, 2, 2):
            R = np.zeros((3, 3))
            for row, col in enumerate(perm):
                R[row, col] = 1.0 - 2.0 * signs[row]
            if np.isclose(np.linalg.det(R), 1.0):
                mats.append(R)
    return mats


_CUBE_GROUP = _cube_group()


def nearest_cube_rotation(R):
    R = np.asarray(R, dtype=np.float64)[:3, :3]
    # Nearest in Frobenius norm; maximizing trace(R^T C) is the same ranking.
    return max(_CUBE_GROUP, key=lambda C: float(np.trace(R.T @ C))).copy()


def snap_rotation_to_90(T):
    T = np.asarray(T, dtype=np.float64)
    return make_se3(nearest_cube_rotation(T[:3, :3]), T[:3, 3])


def residual_rpy_from_se3(T, R_coarse, degrees=True):
    """
    Split the extrinsic as R = R_coarse @ R_residual and return xyz, residual RPY.
    """
    T = np.asarray(T, dtype=np.float64)
    R_res = np.asarray(R_coarse, dtype=np.float64)[:3, :3].T @ T[:3, :3]
    return T[:3, 3].copy(), _as_euler(R_res, degrees=degrees)


def se3_from_coarse_and_residual(R_coarse, xyz, rpy, degrees=True):
    R_res = Rotation.from_euler(RPY_CONVENTION,
                                np.asarray(rpy, dtype=np.float64),
                                degrees=degrees).as_matrix()
    return make_se3(np.asarray(R_coarse, dtype=np.float64)[:3, :3] @ R_res,
                    np.asarray(xyz, dtype=np.float64).reshape(3))


def residual_angle_deg(T, R_coarse):
    R_res = np.asarray(R_coarse, dtype=np.float64)[:3, :3].T @ \
        np.asarray(T, dtype=np.float64)[:3, :3]
    cos = (float(np.trace(R_res)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def format_cube_rotation(R):
    R = np.asarray(R, dtype=np.float64)[:3, :3]
    out = []
    for col, name in enumerate(_AXIS_NAMES):
        v = R[:, col]
        row = int(np.argmax(np.abs(v)))
        out.append("%s->%s%s" % (name, "-" if v[row] < 0 else "+",
                                 _AXIS_NAMES[row]))
    return " ".join(out)


def transform_points(T, points):
    # Row-vector convention: (N,3) @ R.T + t, matching obs_lib.rotate_cloud.
    T = np.asarray(T, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


def floor_residual(link_pts, T_world_parent, T_parent_link, sunk_tol=0.005):
    """
    Objective slice of the alignment error, valid while the object rests flat.
    """
    T_world_link = np.asarray(T_world_parent, dtype=np.float64) @ np.asarray(
        T_parent_link, dtype=np.float64)
    world_pts = transform_points(T_world_link, link_pts)

    z_axis = T_world_link[:3, 2]
    cos_tilt = float(np.clip(z_axis[2] / max(np.linalg.norm(z_axis), 1e-12),
                             -1.0, 1.0))
    tilt_deg = float(np.degrees(np.arccos(cos_tilt)))
    min_z = float(world_pts[:, 2].min())
    return {"min_z": min_z,
            "tilt_deg": tilt_deg,
            "n_below": int(np.count_nonzero(world_pts[:, 2] < -sunk_tol)),
            "flat": bool(tilt_deg <= FLAT_TILT_LIMIT_DEG)}


def load_calib(path, key=YAML_KEY):
    """
    Return (T 4x4, meta dict). A missing or uncalibrated file yields identity.
    """
    if not path or not os.path.isfile(path):
        return np.eye(4), {"calibrated": False, "missing": True, "path": path}

    with open(path, "r") as fh:
        doc = yaml.safe_load(fh) or {}
    block = doc.get(key)
    if not block:
        return np.eye(4), {"calibrated": False, "missing": True, "path": path}

    t = block["translation"]
    t = [t["x"], t["y"], t["z"]] if isinstance(t, dict) else t
    T = make_se3(quat_wxyz_to_rotmat(block["rotation_wxyz"]), t)
    meta = {k: v for k, v in block.items()
            if k not in ("translation", "rotation_wxyz")}
    meta.setdefault("calibrated", False)
    meta["missing"] = False
    meta["path"] = path
    return T, meta


def frame_mismatch(meta, parent, child):
    """
    Frames the file was solved in vs the frames a node is about to publish.
    """
    if meta.get("missing"):
        return None
    bad = [(k, want, meta.get(k)) for k, want in (("parent_frame", parent),
                                                  ("child_frame", child))
           if meta.get(k) is not None and meta.get(k) != want]
    if not bad:
        return None
    return ", ".join("%s: file has %r, node wants %r" % (k, got, want)
                     for k, want, got in bad)


def save_calib(path, T, parent=DEFAULT_PARENT, child=DEFAULT_CHILD, **meta):
    T = np.asarray(T, dtype=np.float64)
    block = {"parent_frame": parent,
             "child_frame": child,
             "translation": [float(v) for v in T[:3, 3]],
             "rotation_wxyz": [float(v) for v in rotmat_to_quat_wxyz(T[:3, :3])]}
    block.update({k: v for k, v in meta.items() if v is not None})

    parent_dir = os.path.dirname(os.path.abspath(path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump({YAML_KEY: block}, fh, default_flow_style=False,
                       sort_keys=False)
    return block


def format_pose(T, R_coarse=None, degrees=True):
    xyz, rpy = xyz_rpy_from_se3(T, degrees=degrees)
    unit = "deg" if degrees else "rad"
    text = ("xyz [%.4f %.4f %.4f] m  rpy [%.2f %.2f %.2f] %s"
            % (xyz[0], xyz[1], xyz[2], rpy[0], rpy[1], rpy[2], unit))
    if R_coarse is not None:
        _, res = residual_rpy_from_se3(T, R_coarse, degrees=degrees)
        text += ("\ncoarse [%s]  residual rpy [%.2f %.2f %.2f] %s"
                 % (format_cube_rotation(R_coarse), res[0], res[1], res[2],
                    unit))
    return text
