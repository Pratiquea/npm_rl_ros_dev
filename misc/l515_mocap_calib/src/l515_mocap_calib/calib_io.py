import numpy as np
import yaml

from spot_calib import calib_lib as cl


def block(T, parent, child):
    q = cl.rotmat_to_quat_wxyz(T[:3, :3])
    if q[0] < 0:                       
        q = -q
    return dict(parent_frame=parent, child_frame=child,
                translation=[float(v) for v in T[:3, 3]],
                rotation_wxyz=[float(v) for v in q])


def block_to_se3(b):
    return cl.make_se3(cl.quat_wxyz_to_rotmat(b["rotation_wxyz"]), b["translation"])


def to_ros_xyzw(q_wxyz):
    w, x, y, z = q_wxyz
    return [x, y, z, w]


def write(path, data):
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False, default_flow_style=None)


def load_extrinsic(path, key=None):
    with open(path) as f:
        d = yaml.safe_load(f)
    if not d or not d.get("calibrated", False):
        raise ValueError("%s is not a finished calibration (calibrated != true)" % path)
    if key is None:
        key = "camera_link_extrinsic" if d.get("camera_link_extrinsic") else "camera_extrinsic"
    b = d[key]
    return block_to_se3(b), b["parent_frame"], b["child_frame"]


def load_time_offset(path):

    with open(path) as f:
        d = yaml.safe_load(f)
    return float(d["time_offset"]["td_ms"]) * 1e-3


def reparent(T_p_child, parent, path_p_new, key="body_extrinsic"):
    with open(path_p_new) as f:
        b = yaml.safe_load(f)[key]
    if b["parent_frame"] != parent:
        raise ValueError("%s:%s is %s -> %s, expected parent %s"
                         % (path_p_new, key, b["parent_frame"], b["child_frame"], parent))
    return cl.se3_inv(block_to_se3(b)) @ T_p_child, b["child_frame"]
