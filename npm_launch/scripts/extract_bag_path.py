#!/usr/bin/python3
import argparse
import datetime
import glob
import math
import os
import sys

import numpy as np
import yaml


def quat_xyzw_to_rot(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def se3(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def se3_inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def tf_to_se3(tr):
    r, t = tr.rotation, tr.translation
    return se3(quat_xyzw_to_rot(r.x, r.y, r.z, r.w), [t.x, t.y, t.z])


def pose_to_se3(p):
    o, t = p.orientation, p.position
    return se3(quat_xyzw_to_rot(o.x, o.y, o.z, o.w), [t.x, t.y, t.z])


def load_calib(path):
    with open(path) as fh:
        ext = yaml.safe_load(fh)["body_extrinsic"]
    w, x, y, z = ext["rotation_wxyz"]
    return se3(quat_xyzw_to_rot(x, y, z, w), ext["translation"]), ext["parent_frame"], ext["child_frame"]


def resolve_bags(items):
    out = []
    for item in items:
        if os.path.isdir(item):
            out.extend(sorted(glob.glob(os.path.join(item, "*.bag"))))
        else:
            out.extend(sorted(glob.glob(item)))
    if not out:
        raise SystemExit("no bags found in %s" % items)
    return out


def read_bags(bags, pose_topic, world_frame, mocap_frame, body_frame, calib_child):
    import rosbag

    statics = {}
    stamps, mats = [], []
    for path in bags:
        with rosbag.Bag(path) as bag:
            for topic, msg, _ in bag.read_messages(topics=["/tf_static", pose_topic]):
                if topic == "/tf_static":
                    for tr in msg.transforms:
                        statics[(tr.header.frame_id, tr.child_frame_id)] = tf_to_se3(tr.transform)
                else:
                    if msg.header.frame_id and msg.header.frame_id != mocap_frame:
                        raise SystemExit("pose frame %s != %s" % (msg.header.frame_id, mocap_frame))
                    stamps.append(msg.header.stamp.to_sec())
                    mats.append(pose_to_se3(msg.pose))
    if (world_frame, mocap_frame) not in statics:
        raise SystemExit("bag /tf_static has no %s -> %s" % (world_frame, mocap_frame))
    if calib_child == body_frame:
        T_body_calib = np.eye(4)
    elif (body_frame, calib_child) in statics:
        T_body_calib = statics[(body_frame, calib_child)]
    else:
        raise SystemExit("bag /tf_static has no %s -> %s" % (body_frame, calib_child))
    order = np.argsort(stamps)
    return (np.asarray(stamps)[order], [mats[i] for i in order],
            statics[(world_frame, mocap_frame)], T_body_calib)


def smooth(values, window):
    if window <= 1:
        return values.copy()
    kernel = np.ones(window) / window
    pad = window // 2
    padded = np.pad(values, (pad, window - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def motion_bounds(x, y, yaw, eps_xy, eps_yaw):
    def first_moving(xs, ys, yaws):
        d = np.hypot(xs - xs[0], ys - ys[0])
        a = np.abs(yaws - yaws[0])
        idx = np.nonzero((d > eps_xy) | (a > eps_yaw))[0]
        return int(idx[0]) if idx.size else None

    i0 = first_moving(x, y, yaw)
    i1 = first_moving(x[::-1], y[::-1], yaw[::-1])
    if i0 is None or i1 is None:
        raise SystemExit("robot never moves in these bags")
    return max(0, i0 - 1), len(x) - 1 - max(0, i1 - 1)


def resample(t, x, y, yaw, ds, dyaw, dt_max):
    keep = [0]
    for i in range(1, len(t)):
        j = keep[-1]
        if (math.hypot(x[i] - x[j], y[i] - y[j]) >= ds or abs(yaw[i] - yaw[j]) >= dyaw
                or t[i] - t[j] >= dt_max):
            keep.append(i)
    if keep[-1] != len(t) - 1:
        keep.append(len(t) - 1)
    return np.asarray(keep)


def body_rates(t, x, y, yaw):
    dt = np.diff(t)
    dx, dy, dyaw = np.diff(x) / dt, np.diff(y) / dt, np.diff(yaw) / dt
    mid = 0.5 * (yaw[1:] + yaw[:-1])
    vx = np.cos(mid) * dx + np.sin(mid) * dy
    vy = -np.sin(mid) * dx + np.cos(mid) * dy
    return np.abs(vx), np.abs(vy), np.abs(dyaw)


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("bags", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--calib", default=os.path.expanduser(
        "~/npm_rl_ws/src/npm_rl_ros/misc/spot_calib/config/spot_mocap_calib.yaml"))
    p.add_argument("--pose-topic", default="/mocap_node/spot_body/pose")
    p.add_argument("--world-frame", default="world")
    p.add_argument("--mocap-frame", default="mocap_world")
    p.add_argument("--body-frame", default="body")
    p.add_argument("--smooth-s", type=float, default=0.5)
    p.add_argument("--smooth-yaw-s", type=float, default=1.0)
    p.add_argument("--ds", type=float, default=0.05)
    p.add_argument("--dyaw-deg", type=float, default=5.0)
    p.add_argument("--dt-max", type=float, default=0.5)
    p.add_argument("--move-eps-xy", type=float, default=0.02)
    p.add_argument("--move-eps-yaw-deg", type=float, default=2.0)
    p.add_argument("--vx-max", type=float, default=0.5)
    p.add_argument("--vy-max", type=float, default=0.5)
    p.add_argument("--wmax", type=float, default=0.5)
    p.add_argument("--allow-overspeed", action="store_true")
    a = p.parse_args(argv)

    bags = resolve_bags(a.bags)
    T_sbm_calib, calib_parent, calib_child = load_calib(a.calib)
    stamps, mats, T_w_m, T_body_calib = read_bags(
        bags, a.pose_topic, a.world_frame, a.mocap_frame, a.body_frame, calib_child)
    if len(stamps) < 10:
        raise SystemExit("too few mocap samples: %d" % len(stamps))

    T_calib_body = se3_inv(T_body_calib)
    x, y, z, yaw = [], [], [], []
    for T_m_sbm in mats:
        T_w_body = T_w_m @ T_m_sbm @ T_sbm_calib @ T_calib_body
        x.append(T_w_body[0, 3])
        y.append(T_w_body[1, 3])
        z.append(T_w_body[2, 3])
        yaw.append(math.atan2(T_w_body[1, 0], T_w_body[0, 0]))
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    yaw = np.unwrap(np.asarray(yaw))

    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
    window = max(1, int(round(a.smooth_s * rate)))
    window_yaw = max(1, int(round(a.smooth_yaw_s * rate)))
    xs, ys, yaws = smooth(x, window), smooth(y, window), smooth(yaw, window_yaw)

    i0, i1 = motion_bounds(xs, ys, yaws, a.move_eps_xy, math.radians(a.move_eps_yaw_deg))
    t = stamps[i0:i1 + 1] - stamps[i0]
    xs, ys, yaws = xs[i0:i1 + 1], ys[i0:i1 + 1], yaws[i0:i1 + 1]
    xr, yr, yawr = x[i0:i1 + 1], y[i0:i1 + 1], yaw[i0:i1 + 1]

    keep = resample(t, xs, ys, yaws, a.ds, math.radians(a.dyaw_deg), a.dt_max)
    kt, kx, ky, kyaw = t[keep], xs[keep], ys[keep], yaws[keep]

    ix, iy, iyaw = np.interp(t, kt, kx), np.interp(t, kt, ky), np.interp(t, kt, kyaw)
    dev_xy = float(np.max(np.hypot(ix - xs, iy - ys)))
    dev_yaw = float(np.degrees(np.max(np.abs(iyaw - yaws))))
    sway_xy = float(np.max(np.hypot(ix - xr, iy - yr)))
    sway_yaw = float(np.degrees(np.max(np.abs(iyaw - yawr))))

    avx, avy, aw = body_rates(kt, kx, ky, kyaw)
    vx_peak, vy_peak, w_peak = float(avx.max()), float(avy.max()), float(aw.max())
    length = float(np.sum(np.hypot(np.diff(kx), np.diff(ky))))

    print("bags: %d  mocap samples: %d @ %.1f Hz  smoothing window: %d xy, %d yaw" % (
        len(bags), len(stamps), rate, window, window_yaw))
    print("motion: %.2f s .. %.2f s of %.2f s" % (
        stamps[i0] - stamps[0], stamps[i1] - stamps[0], stamps[-1] - stamps[0]))
    print("path: %d points, %.2f m, %.2f s" % (len(keep), length, kt[-1]))
    print("max deviation vs smoothed path: %.3f m, %.2f deg" % (dev_xy, dev_yaw))
    print("max deviation vs raw mocap (incl. gait sway): %.3f m, %.2f deg" % (sway_xy, sway_yaw))
    print("peak body rates: |vx| %.3f (limit %.2f)  |vy| %.3f (limit %.2f)  |wz| %.3f (limit %.2f)" % (
        vx_peak, a.vx_max, vy_peak, a.vy_max, w_peak, a.wmax))

    over = vx_peak > a.vx_max or vy_peak > a.vy_max or w_peak > a.wmax
    if over and not a.allow_overspeed:
        print("ERROR: path exceeds the velocity limits; refusing to write %s" % a.out)
        return 2

    doc = {
        "frame_id": a.world_frame,
        "body_frame": a.body_frame,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "source": {
            "bags": [{"path": b, "bytes": os.path.getsize(b),
                      "mtime": datetime.datetime.fromtimestamp(
                          os.path.getmtime(b)).isoformat(timespec="seconds")} for b in bags],
            "pose_topic": a.pose_topic,
            "calib": a.calib,
            "calib_frames": [calib_parent, calib_child],
            "bag_start_stamp": float(stamps[i0]),
        },
        "params": {"smooth_s": a.smooth_s, "smooth_yaw_s": a.smooth_yaw_s, "ds": a.ds, "dyaw_deg": a.dyaw_deg,
                   "dt_max": a.dt_max},
        "stats": {"points": int(len(keep)), "length_m": round(length, 4),
                  "duration_s": round(float(kt[-1]), 4),
                  "max_dev_xy_m": round(dev_xy, 4), "max_dev_yaw_deg": round(dev_yaw, 3),
                  "max_dev_raw_xy_m": round(sway_xy, 4), "max_dev_raw_yaw_deg": round(sway_yaw, 3),
                  "peak_vx_mps": round(vx_peak, 4), "peak_vy_mps": round(vy_peak, 4),
                  "peak_wz_rps": round(w_peak, 4),
                  "body_height_world_m": round(float(np.median(z)), 4),
                  "overspeed": bool(over)},
        "points": [[round(float(tt), 4), round(float(xx), 5), round(float(yy), 5),
                    round(float(math.atan2(math.sin(aa), math.cos(aa))), 6)]
                   for tt, xx, yy, aa in zip(kt, kx, ky, kyaw)],
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".part"
    with open(tmp, "w") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False, default_flow_style=None, width=120)
    os.replace(tmp, a.out)
    print("wrote %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
