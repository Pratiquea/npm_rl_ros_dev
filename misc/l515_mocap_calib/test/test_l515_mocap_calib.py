#!/usr/bin/env python3

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import cv2
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(PKG, "src"))
sys.path.insert(0, os.path.join(PKG, "..", "spot_calib", "src"))

from l515_mocap_calib import aprilgrid as ag, bag_io, calib_io, time_offset, traj  # noqa: E402
from spot_calib import calib_lib as cl  # noqa: E402

TARGET = os.path.join(PKG, "config", "aprilgrid_6x6_97mm.yaml")
KALIBR_PDF = "/media/ssd/rosbags/Camera_imu_calib/target.pdf"
K = np.array([[910.0, 0, 640.0], [0, 910.0, 360.0], [0, 0, 1]])
W, H = 1280, 720


def se3(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def look_at(c, target, roll=0.0):
    """T_{parent<-cam} for an optical camera at c looking at target (z fwd, y down)."""
    z = target - c
    z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.c_[x, y, z] @ Rotation.from_rotvec([0, 0, roll]).as_matrix()
    return se3(R, c)


def rot_err_deg(T1, T2):
    return traj.rot_deg(cl.se3_inv(T1) @ T2)


#1
def test_detect_render_pose():
    grid = ag.load_target(TARGET)
    assert (grid.rows, grid.cols, grid.tag_size, grid.tag_spacing) == (6, 6, 0.097, 0.309)
    tex, M = ag.render(grid, px_per_m=2500)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    det = ag.Detector(grid)
    center = np.array([2.5 * grid.pitch + grid.tag_size / 2] * 2 + [0.0])
    for i, (d, tilt, roll) in enumerate([(1.4, 0.0, 0.0), (1.7, 0.5, 0.3), (1.6, -0.6, -0.4)]):
        c = center + d * np.array([np.sin(tilt), 0.2 * np.sin(tilt), np.cos(tilt)])
        T_grid_cam = look_at(c, center, roll)
        T_cg = cl.se3_inv(T_grid_cam)
        Hc = K @ np.c_[T_cg[:3, 0], T_cg[:3, 1], T_cg[:3, 3]]
        im = cv2.warpPerspective(tex, Hc @ M, (W, H), flags=cv2.INTER_LINEAR, borderValue=128)
        ids, corners = det.detect(im)
        pose = ag.estimate_pose(grid, ids, corners, K, None)
        assert pose is not None and len(ids) >= 30, (i, len(ids))
        dr, dt = rot_err_deg(T_cg, pose["T_cam_grid"]), np.linalg.norm(T_cg[:3, 3] - pose["T_cam_grid"][:3, 3])
        assert dr < 0.1 and dt < 0.002, (i, dr, dt)
        assert pose["rms_px"] < 0.5, pose["rms_px"]
    # default OpenCV border (1 bit) must NOT find Kalibr tags -> guards the param
    assert det.params.markerBorderBits == 2


#2
def test_layout_matches_kalibr_pdf():
    if not (os.path.exists(KALIBR_PDF) and shutil.which("pdftoppm")):
        print("SKIP kalibr pdf layout (pdf or pdftoppm missing)")
        return
    tmp = tempfile.mkdtemp()
    try:
        subprocess.check_call(["pdftoppm", "-r", "100", "-png", "-singlefile", KALIBR_PDF,
                               os.path.join(tmp, "t")])
        im = cv2.imread(os.path.join(tmp, "t.png"), 0)
    finally:
        shutil.rmtree(tmp)
    grid = ag.AprilGrid(6, 6, 0.088, 0.3)              # the pdf's own (unscaled) layout
    ids, corners = ag.Detector(grid).detect(im)
    assert len(ids) == 36, len(ids)
    obj = grid.object_points_for(ids)[:, :2]
    Hh, _ = cv2.findHomography(obj, corners.reshape(-1, 2))
    err = np.abs(cv2.perspectiveTransform(obj[None], Hh)[0] - corners.reshape(-1, 2)).max()
    assert err < 1.0, err
    # and our renderer reproduces the pdf bit for bit (away from edges)
    tex, M = ag.render(grid, 3937.0)
    Wp = cv2.warpPerspective(tex, Hh @ M, im.shape[::-1], flags=cv2.INTER_NEAREST, borderValue=255)
    diff = np.abs(Wp.astype(int) - im.astype(int)) > 128
    edge = cv2.dilate(cv2.Canny(im, 50, 150), np.ones((7, 7), np.uint8)) > 0
    assert diff[~edge].mean() < 1e-4, diff[~edge].mean()


#3
def test_quaternion_boundary_and_yaml():
    R = Rotation.from_euler("xyz", [10, -20, 200], degrees=True)
    T = se3(R.as_matrix(), [0.1, 0.2, 0.3])
    b = calib_io.block(T, "spot_body_mocap", "l515_link")
    assert b["rotation_wxyz"][0] >= 0
    xyzw = calib_io.to_ros_xyzw(b["rotation_wxyz"])
    q_scipy = R.as_quat()                                  # scipy is xyzw
    assert min(np.abs(np.array(xyzw) - q_scipy).max(), np.abs(np.array(xyzw) + q_scipy).max()) < 1e-9
    assert np.allclose(calib_io.block_to_se3(b), T)
    tmp = tempfile.NamedTemporaryFile(suffix=".yaml", delete=False).name
    calib_io.write(tmp, dict(calibrated=True, camera_extrinsic=b, camera_link_extrinsic=None))
    T2, p, c = calib_io.load_extrinsic(tmp)
    assert np.allclose(T2, T) and (p, c) == ("spot_body_mocap", "l515_link")
    calib_io.write(tmp, dict(calibrated=False, camera_extrinsic=b))
    try:
        calib_io.load_extrinsic(tmp)
        raise AssertionError("uncalibrated yaml must be refused")
    except ValueError:
        pass
    os.remove(tmp)


def test_static_chain():
    rng = np.random.default_rng(1)
    A = se3(Rotation.random(random_state=1).as_matrix(), rng.normal(size=3))
    B = se3(Rotation.random(random_state=2).as_matrix(), rng.normal(size=3))
    edges = {("l515_link", "l515_color_frame"): A, ("l515_color_frame", "l515_color_optical_frame"): B}
    assert np.allclose(bag_io.chain(edges, "l515_link", "l515_color_optical_frame"), A @ B)
    assert np.allclose(bag_io.chain(edges, "l515_color_optical_frame", "l515_link"), cl.se3_inv(A @ B))
    assert bag_io.chain(edges, "l515_link", "nope") is None


def test_interp_gap():
    ts = np.array([0.0, 0.01, 0.02, 0.5, 0.51])
    Ps = np.tile(np.eye(4), (5, 1, 1))
    Ps[:, 0, 3] = ts
    v, P = traj.interp(ts, Ps, np.array([0.005, 0.3, 0.505, 0.6]), max_gap=0.05)
    assert v.tolist() == [True, False, True, False]
    assert abs(P[0, 0, 3] - 0.005) < 1e-12 and abs(P[2, 0, 3] - 0.505) < 1e-12


#synthetic recording
def synthetic_recording(td_true=0.0123, seed=0, n_stations=24, mocap_hz=240.0, cam_hz=30.0,
                        px_noise=0.15, pause=1.2, move=0.9):
    rng = np.random.default_rng(seed)
    grid = ag.load_target(TARGET)
    center = np.array([2.5 * grid.pitch + grid.tag_size / 2] * 2 + [0.0])
    # board on a wall in mocap_world, camera looking forward from the body front
    Y = se3(Rotation.from_euler("xyz", [90, 0, -90], degrees=True).as_matrix(), [2.0, 0.3, 0.4])
    X = se3(Rotation.from_euler("xyz", [-90 + 3, 1.5, -90 - 2], degrees=True).as_matrix(), [0.35, 0.02, 0.12])
    keys = []
    for _ in range(n_stations):
        d = rng.uniform(0.8, 1.4)
        az, el = rng.uniform(-0.6, 0.6), rng.uniform(-0.5, 0.5)
        c = center + d * np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
        T_grid_cam = look_at(c, center + np.r_[rng.normal(0, 0.05, 2), 0], rng.uniform(-0.8, 0.8))
        keys.append(Y @ T_grid_cam @ cl.se3_inv(X))       # mocap_world <- body
    seg = pause + move
    T_end = n_stations * seg

    def body_at(t):
        i = min(int(t // seg), n_stations - 1)
        u = t - i * seg
        if u <= pause or i == n_stations - 1:
            return keys[i]
        s = (u - pause) / move
        s = s * s * (3 - 2 * s)                            # smoothstep: zero speed at ends
        return traj.interp(np.array([0.0, 1.0]), np.stack([keys[i], keys[i + 1]]), np.array([s]), 2.0)[1][0]

    t_m = np.arange(0, T_end, 1 / mocap_hz)
    P_m = np.stack([body_at(t) for t in t_m])
    P_m[:, :3, 3] += rng.normal(0, 2e-4, (len(t_m), 3))     # mocap noise
    t_m = t_m + 100.0
    t_true = np.arange(0.02, T_end - 0.02, 1 / cam_hz)
    rec = dict(t=[], T=[], rms=[], mx=[], nt=[])
    fidx, objs, imgs = [], [], []
    for tc in t_true:
        A = body_at(tc)
        T_cg = cl.se3_inv(X) @ cl.se3_inv(A) @ Y
        ids, cs = [], []
        for tid in range(grid.n_tags):
            o = grid.object_points(tid)
            pc = (T_cg[:3, :3] @ o.T).T + T_cg[:3, 3]
            if (pc[:, 2] <= 0.1).any():
                continue
            px = (K @ pc.T).T
            px = px[:, :2] / px[:, 2:]
            if (px < 5).any() or (px[:, 0] > W - 5).any() or (px[:, 1] > H - 5).any():
                continue
            ids.append(tid)
            cs.append(px + rng.normal(0, px_noise, px.shape))
        if len(ids) < 4:
            continue
        pose = ag.estimate_pose(grid, np.array(ids), np.array(cs), K, None)
        f = len(rec["t"])
        rec["t"].append(tc + 100.0 + td_true)               # camera clock = mocap clock + td
        rec["T"].append(pose["T_cam_grid"])
        rec["rms"].append(pose["rms_px"])
        rec["mx"].append(pose["max_px"])
        rec["nt"].append(pose["n_tags"])
        fidx.append(np.full(len(pose["obj"]), f))
        objs.append(pose["obj"])
        imgs.append(pose["img"])
    T_link_opt = se3(Rotation.from_euler("xyz", [-90, 0, -90], degrees=True).as_matrix(), [0, 0.015, 0])
    meta = dict(bag="synthetic", image_topic="/l515/color/image_rect_color", info_topic="",
                camera_mode="rect", width=W, height=H, optical_frame="l515_color_optical_frame",
                link_frame="l515_link", mocap_topic="/mocap_node/spot_body/pose",
                mocap_frame="mocap_world", mocap_child_frame="spot_body_mocap",
                target=grid.as_dict(), target_file=TARGET, images_used=len(t_true),
                images_with_tags=len(rec["t"]))
    data = dict(t_img=np.array(rec["t"]), T_cam_grid=np.array(rec["T"]), pnp_rms_px=np.array(rec["rms"]),
                pnp_max_px=np.array(rec["mx"]), n_tags=np.array(rec["nt"]),
                fidx=np.concatenate(fidx), obj=np.concatenate(objs), img=np.concatenate(imgs),
                t_mocap=t_m, P_mocap=P_m, K=K, D=np.zeros(5), T_link_optical=T_link_opt,
                meta=json.dumps(meta))
    return data, X, Y, T_link_opt


#4
def test_time_offset():
    data, *_ = synthetic_recording(td_true=0.0187, n_stations=12)
    r = time_offset.estimate_td_xcorr(data["t_mocap"], data["P_mocap"], data["t_img"],
                                      np.linalg.inv(data["T_cam_grid"]))
    assert r["td"] is not None and abs(r["td"] - 0.0187) < 0.002, r["td"]


#5
def test_calibrate_end_to_end():
    td_true = 0.0123
    data, X, Y, T_lo = synthetic_recording(td_true=td_true, seed=1)  # seed 1 passes the excitation gate
    tmp = tempfile.mkdtemp()
    try:
        npz, out = os.path.join(tmp, "pairs.npz"), os.path.join(tmp, "calib.yaml")
        np.savez_compressed(npz, **data)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([os.path.join(PKG, "src"),
                                             os.path.join(PKG, "..", "spot_calib", "src"),
                                             env.get("PYTHONPATH", "")])
        p = subprocess.run([sys.executable, os.path.join(PKG, "scripts", "calibrate.py"),
                            "--pairs", npz, "--out", out], env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        print(p.stdout)
        assert p.returncode == 0, p.returncode
        import yaml
        with open(out) as f:
            d = yaml.safe_load(f)
        Xh = calib_io.block_to_se3(d["camera_extrinsic"])
        dr, dt = rot_err_deg(X, Xh), np.linalg.norm(X[:3, 3] - Xh[:3, 3])
        assert dr < 0.05 and dt < 0.001, (dr, dt)
        Lh = calib_io.block_to_se3(d["camera_link_extrinsic"])
        assert np.allclose(Lh, X @ cl.se3_inv(T_lo), atol=1e-3)
        assert d["camera_link_extrinsic"]["child_frame"] == "l515_link"
        assert abs(d["time_offset"]["td_ms"] - td_true * 1e3) < 1.0, d["time_offset"]
        assert d["calibrated"] is True
    finally:
        shutil.rmtree(tmp)


#6
def test_tf_time_shift():
    import rospy
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage
    from l515_mocap_calib.tf_shift import shift_tf_message

    def tf(child, sec):
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "mocap_world", child
        t.header.stamp = rospy.Time.from_sec(sec)
        return t
    msg = TFMessage([tf("spot_body_mocap", 100.0), tf("drum", 100.0)])
    out = shift_tf_message(msg, {"spot_body_mocap"}, -0.00641)
    assert abs(out.transforms[0].header.stamp.to_sec() - (100.0 - 0.00641)) < 1e-6
    assert out.transforms[1].header.stamp.to_sec() == 100.0
    assert msg.transforms[0].header.stamp.to_sec() == 100.0          # input untouched
    assert shift_tf_message(msg, {"spot_body_mocap"}, 0.0) is msg
    td = calib_io.load_time_offset(os.path.join(PKG, "config", "l515_mocap_calib.yaml"))
    assert -0.1 < td < 0.1, td


#7
def test_reparent_to_spot_body():
    import yaml
    rng = np.random.default_rng(3)
    T_m_cam = se3(Rotation.from_rotvec(rng.normal(size=3)).as_matrix(), rng.normal(size=3))
    T_m_base = se3(Rotation.from_rotvec(0.1 * rng.normal(size=3)).as_matrix(), rng.normal(size=3))
    tmp = tempfile.mkdtemp()
    try:
        p = os.path.join(tmp, "spot.yaml")
        with open(p, "w") as f:
            yaml.safe_dump({"body_extrinsic": calib_io.block(T_m_base, "spot_body_mocap",
                                                             "base_link")}, f)
        T_b_cam, parent = calib_io.reparent(T_m_cam, "spot_body_mocap", p)
        assert parent == "base_link"
        assert np.allclose(T_m_base @ T_b_cam, T_m_cam, atol=1e-6)   # chain closes
        try:
            calib_io.reparent(T_m_cam, "other_frame", p)
            raise AssertionError("parent mismatch not caught")
        except ValueError:
            pass
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
