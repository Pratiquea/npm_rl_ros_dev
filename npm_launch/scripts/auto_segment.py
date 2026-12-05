#!/usr/bin/env python3
"""Segment, close, associate and activate the mapped object from a map export.

    auto_segment.py --laz ~/npm_map_exports/latest.laz --name drum --profile $(rospack find npm_launch)/config/objects/drum.yaml --tf --activate ~/npm_object_models
    auto_segment.py --laz LAZ --name drum --profile PROFILE --pose-samples poses.json
    auto_segment.py --laz LAZ --name drum --profile PROFILE --object-pose "x,y,z;qw,qx,qy,qz"
    auto_segment.py --laz LAZ --name drum --profile PROFILE --orbit-db session.db
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_segment_lib as seg
import object_close_lib as ocl
import ingest_segment as ing
import associate_segment as asg
import segment_assoc_lib as sa


class AutoSegError(RuntimeError):
    pass


def log(msg):
    print(msg, flush=True)


def parse_pose(text):
    parts = [p for p in text.replace(" ", "").split(";") if p]
    if len(parts) != 2:
        raise AutoSegError("--object-pose must be 'x,y,z;qw,qx,qy,qz'")
    t = np.array([float(v) for v in parts[0].split(",")])
    q = np.array([float(v) for v in parts[1].split(",")])
    if t.shape != (3,) or q.shape != (4,):
        raise AutoSegError("--object-pose must be 'x,y,z;qw,qx,qy,qz'")
    return t, seg.quat_wxyz_to_R(q / np.linalg.norm(q))


def pose_from_samples(samples, max_m, max_deg):
    S = np.asarray(samples, dtype=np.float64).reshape(-1, 7)
    if len(S) == 0:
        raise AutoSegError("no object pose samples")
    Rs = [seg.quat_wxyz_to_R(s[3:] / np.linalg.norm(s[3:])) for s in S]
    t, R, dm, dd = ocl.mean_pose(S[:, :3], Rs)
    info = {"n": int(len(S)), "spread_m": dm, "spread_deg": dd}
    if dm > max_m or dd > max_deg:
        raise AutoSegError("the object moved during mapping: pose spread %.1f mm / %.2f deg "
                           "(max %.1f mm / %.2f deg)" % (1000 * dm, dd, 1000 * max_m, max_deg))
    return t, R, info


def load_pose_samples(path):
    with open(os.path.expanduser(path)) as f:
        doc = json.load(f)
    return doc["samples"], doc.get("child_frame_id", "")


def tf_samples(world, child, seconds, timeout):
    import rospy
    import tf2_ros
    if not rospy.core.is_initialized():
        rospy.init_node("auto_segment", anonymous=True, disable_signals=True)
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf)
    buf.lookup_transform(world, child, rospy.Time(0), rospy.Duration(timeout))
    out, last = [], None
    end = rospy.Time.now() + rospy.Duration(seconds)
    while rospy.Time.now() < end and not rospy.is_shutdown():
        tr = buf.lookup_transform(world, child, rospy.Time(0))
        if tr.header.stamp != last:
            last = tr.header.stamp
            p, r = tr.transform.translation, tr.transform.rotation
            out.append([p.x, p.y, p.z, r.w, r.x, r.y, r.z])
        rospy.sleep(0.02)
    return out


def profile_dims(prof):
    try:
        return float(prof["radius"]), float(prof["height"]), float(prof.get("crop_margin", 0.10))
    except (KeyError, TypeError):
        raise AutoSegError("the profile needs segment.radius and segment.height")


def dense_mask(P, radius=0.03, min_nb=10):
    from scipy.spatial import cKDTree
    tree = cKDTree(P)
    return np.array([len(n) >= min_nb for n in tree.query_ball_point(P, radius)], dtype=bool)


def cluster_from_pose(xyz, floor_z, cut, t, R, prof, tol=0.03):
    r, h, m = profile_dims(prof)
    ext = [2 * (r + m), 2 * (r + m), 2 * (h + m)]
    box = seg.crop_obb(xyz, t, seg.R_to_quat_wxyz(R), ext) & (xyz[:, 2] > floor_z + cut)
    idx = np.flatnonzero(box)
    if len(idx) < 100:
        raise AutoSegError("only %d map points above the floor around the object pose: the "
                           "object moved, or wrong pose / rigid body" % len(idx))
    P = xyz[idx]
    a = R[:, 2]
    d = P - t
    s = d @ a
    dl = np.linalg.norm(d - np.outer(s, a), axis=1)
    dl[np.abs(s) > h] = np.inf
    dl[~dense_mask(P)] = np.inf
    j = int(np.argmin(dl))
    if not np.isfinite(dl[j]) or dl[j] > r + m:
        raise AutoSegError("nothing near the object axis (closest %.2f m): object moved?"
                           % dl[j])
    cl = seg.grow_cluster(P, P[j], floor_z, tol=tol, max_r=2 * (r + h + m), clearance=cut)
    if len(cl) < 200:
        raise AutoSegError("the cluster at the object pose has only %d points" % len(cl))
    return idx[cl], P[j]


def cluster_from_orbit(xyz, floor_z, cut, c, prof, slack=0.3, tol=0.03):
    r = float(prof.get("radius", 0.5))
    m = float(prof.get("crop_margin", 0.10))
    search = r + slack
    above = np.flatnonzero((xyz[:, 2] > floor_z + cut)
                           & (np.hypot(xyz[:, 0] - c[0], xyz[:, 1] - c[1]) <= search))
    if len(above) == 0:
        raise AutoSegError("nothing stands within %.2f m of the orbit centre (%.2f, %.2f)"
                           % (search, c[0], c[1]))
    dxy = np.hypot(xyz[above, 0] - c[0], xyz[above, 1] - c[1])
    dxy[~dense_mask(xyz[above])] = np.inf
    j = int(np.argmin(dxy))
    if not np.isfinite(dxy[j]):
        raise AutoSegError("nothing stands within %.2f m of the orbit centre (%.2f, %.2f)"
                           % (search, c[0], c[1]))
    seed = xyz[above[j]]
    max_r = 2 * (r + m) + search
    cl = seg.grow_cluster(xyz, seed, floor_z, tol=tol, max_r=max_r, clearance=cut)
    if len(cl) < 200:
        raise AutoSegError("the cluster at the orbit centre has only %d points" % len(cl))
    reach = np.hypot(xyz[cl, 0] - seed[0], xyz[cl, 1] - seed[1]).max()
    if reach > 0.95 * max_r:
        raise AutoSegError("the cluster leaked to the search limit (%.2f m): clutter touching "
                           "the object" % reach)
    return cl, seed


def grown_hull_xy(xy, margin, n_dirs=16):
    from scipy.spatial import ConvexHull
    h = xy[ConvexHull(xy).vertices]
    a = np.linspace(0, 2 * np.pi, n_dirs, endpoint=False)
    ring = margin * np.column_stack([np.cos(a), np.sin(a)])
    g = (h[:, None, :] + ring[None]).reshape(-1, 2)
    return g[ConvexHull(g).vertices]


def tight_volume(pts, floor_z, cut, R, upright, margin=0.02, top_pct=99.9):
    if upright:
        z0 = float(floor_z) + cut
        z1 = max(float(np.percentile(pts[:, 2], top_pct)) + 0.01, z0 + 0.01)
        return {"type": "prism_z", "polygon_xy": grown_hull_xy(pts[:, :2], margin).tolist(),
                "z_min": z0, "z_max": z1}
    loc = pts @ R
    lo, hi = loc.min(axis=0) - margin, loc.max(axis=0) + margin
    vol = {"type": "obb", "center": (R @ (0.5 * (lo + hi))).tolist(),
           "quat_wxyz": [float(v) for v in seg.R_to_quat_wxyz(R)],
           "extents": (hi - lo).tolist()}
    corners = np.asarray(seg.volume_corners(vol))[:, :2]
    from scipy.spatial import ConvexHull
    hull = corners[ConvexHull(corners).vertices]
    vol["exclude"] = [{"type": "prism_z", "polygon_xy": hull.tolist(),
                       "z_min": float(floor_z) - 1.0, "z_max": float(floor_z + cut)}]
    return vol


def run(args):
    laz = os.path.realpath(os.path.expanduser(args.laz))
    export_dir = os.path.expanduser(args.export_dir) if args.export_dir else os.path.dirname(laz)
    prof = ing.load_profile(args.profile)
    tilt_max = float(prof.get("tilt_max_deg", 10.0))
    if args.calib:
        calib_guess(args.calib)

    t = R = None
    seed_info = {}
    if args.object_pose:
        t, R = parse_pose(args.object_pose)
        seed_info = {"source": "mocap", "from": "cli"}
    elif args.pose_samples or args.tf:
        if args.pose_samples:
            samples, child = load_pose_samples(args.pose_samples)
        else:
            child = args.object_frame
            samples = tf_samples(args.world_frame, child, args.tf_seconds, args.tf_timeout)
        t, R, info = pose_from_samples(samples, args.max_spread_m, args.max_spread_deg)
        seed_info = dict(info, source="mocap", frame=child)
    elif args.body_samples and args.calib:
        T_B_R = calib_guess(args.calib)
        samples, child = load_pose_samples(args.body_samples)
        tb, Rb, info = pose_from_samples(samples, args.max_spread_m, args.max_spread_deg)
        T_W_L = sa.make_T(Rb, tb) @ T_B_R
        t, R = T_W_L[:3, 3], T_W_L[:3, :3]
        seed_info = dict(info, source="mocap", frame="%s * calib" % (child or "body"))
    elif args.orbit_db:
        if not os.path.exists(os.path.expanduser(args.orbit_db)):
            raise AutoSegError("no pose source: --orbit-db %s does not exist" % args.orbit_db)
        P = ocl.read_db_poses(os.path.expanduser(args.orbit_db))
        c, info = ocl.orbit_center(P[:, :2, 3], np.arctan2(P[:, 1, 0], P[:, 0, 0]))
        seed_info = dict(info, source="orbit", center_xy=c.tolist())
    else:
        raise AutoSegError("no pose source: --object-pose, --pose-samples, --tf, "
                           "--body-samples + --calib or --orbit-db")

    log("map: %s" % laz)
    xyz, rgb = seg.load_laz(laz, with_rgb=True)
    floor_z = seg.estimate_floor(xyz[:, 2])
    cut = seg.floor_band(xyz[:, 2], floor_z)
    log("floor z %.3f m, floor cut %.3f m" % (floor_z, cut))

    if R is not None:
        tilt = ocl.axis_tilt_deg(R)
        upright = tilt <= tilt_max
        log("seed: mocap pose t=%s, axis tilt %.1f deg (%s)" % (np.round(t, 3).tolist(), tilt,
                                                              "upright" if upright else "not upright"))
        idx, seed_pt = cluster_from_pose(xyz, floor_z, cut, t, R, prof)
        seed_info["pose"] = {"xyz": t.tolist(), "quat_wxyz": seg.R_to_quat_wxyz(R).tolist()}
        seed_info["tilt_deg"] = tilt
    else:
        upright = True
        log("seed: orbit centre %s (arc %.0f deg)" % (np.round(seed_info["center_xy"], 3).tolist(),
                                                       seed_info["arc_deg"]))
        idx, seed_pt = cluster_from_orbit(xyz, floor_z, cut, np.asarray(seed_info["center_xy"]),
                                          prof)
    seed_info["seed_xyz"] = [float(v) for v in seed_pt]
    vol = tight_volume(xyz[idx], floor_z, cut, R, upright)
    m = seg.crop(xyz, vol)
    sent = xyz[m]
    log("cluster %d pts -> volume %s selects %d pts" % (len(idx), vol["type"], len(sent)))
    doc = seg.make_volume_doc(args.name, vol, seg.map_identity(laz), seg.point_stats(sent),
                              tool="auto_segment.py",
                              extra={"floor_z": floor_z, "floor_cut": round(cut, 4),
                                     "seed": seed_info,
                                     "profile": os.path.abspath(os.path.expanduser(args.profile))
                                     if args.profile else ""})
    sd = seg.write_segment(args.segments_dir, doc, sent, None if rgb is None else rgb[m])
    log("segment -> %s" % sd)

    hybrid = bool(args.calib)
    argv = [sd, "--export-dir", export_dir, "--closure", "auto", "--shape", args.shape,
            "--world-frame", args.world_frame, "--poisson-depth", str(args.poisson_depth)]
    if args.profile:
        argv += ["--profile", args.profile]
    if R is not None and not hybrid:
        q = seg.R_to_quat_wxyz(R)
        argv += ["--object-pose", "%.6f,%.6f,%.6f;%.9f,%.9f,%.9f,%.9f" % (*t, *q)]
    if args.activate and not hybrid:
        argv += ["--activate", args.activate]
    if args.ros and not hybrid:
        argv += ["--ros"]
    norm = []
    if args.normalize_python:
        norm += ["--normalize-python", args.normalize_python]
    if args.normalize_script:
        norm += ["--normalize-script", args.normalize_script]
    report = ing.ingest(ing.build_parser().parse_args(argv + norm))
    if hybrid:
        report["assoc"] = associate(args, sd, seed_info, t, R, norm)
    return report, sd


def calib_guess(path):
    if not path or not os.path.isfile(os.path.expanduser(path)):
        raise AutoSegError("--calib %s does not exist: the hybrid model needs the CAD link "
                           "calibration of this rigid body" % path)
    T, _ = sa.load_calib(path)
    return T


def associate(args, sd, seed_info, t, R, norm):
    T_B_R = calib_guess(args.calib)
    argv = [sd, "--calib", args.calib, "--max-spread-m", str(args.max_spread_m),
            "--max-spread-deg", str(args.max_spread_deg)] + norm
    if args.profile:
        argv += ["--profile", args.profile]
    if args.body_samples:
        argv += ["--body-samples", args.body_samples]
    elif R is not None and seed_info.get("source") == "mocap":
        T_W_B = sa.make_T(R, t) @ sa.inv_T(T_B_R)
        q = seg.R_to_quat_wxyz(T_W_B[:3, :3])
        log("WARNING: no --body-samples; body pose = link seed * calib^-1 (valid only if "
            "this calib was the published extrinsic while mapping)")
        argv += ["--body-pose", "%.6f,%.6f,%.6f;%.9f,%.9f,%.9f,%.9f" % (*T_W_B[:3, 3], *q)]
    else:
        raise AutoSegError("--calib needs the body pose at mapping time (--body-samples or a "
                           "mocap link seed)")
    if args.activate:
        argv += ["--activate", args.activate]
    if args.ros:
        argv += ["--ros"]
    try:
        return asg.run(asg.build_parser().parse_args(argv))
    except asg.AssocError as e:
        raise AutoSegError("association: %s" % e)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--laz", default="~/npm_map_exports/latest.laz")
    p.add_argument("--export-dir", default="", help="default: the export's own directory")
    p.add_argument("--name", default="object")
    p.add_argument("--profile", default="", help="object profile yaml (`segment:` block)")
    p.add_argument("--segments-dir", default="~/npm_map_exports/segments")
    p.add_argument("--activate", default="", metavar="DIR")
    p.add_argument("--shape", choices=["general", "cylinder"], default="general")
    p.add_argument("--ros", action="store_true", help="latch the RViz views and spin")
    p.add_argument("--poisson-depth", type=int, default=7,
                   help="7: ~8 mm cells, ~100k faces on the lab drum (8: 335k, 3x slower, "
                        "a 40 MB RViz marker)")
    src = p.add_argument_group("pose source (first given wins)")
    src.add_argument("--object-pose", default="", help="world->object 'x,y,z;qw,qx,qy,qz'")
    src.add_argument("--pose-samples", default="", help="json {samples: [[x,y,z,qw,qx,qy,qz],..]}")
    src.add_argument("--tf", action="store_true", help="sample world->--object-frame on /tf")
    src.add_argument("--body-samples", default="",
                     help="json world->rigid body samples (with --calib: seed + association)")
    src.add_argument("--orbit-db", default="", help="RTAB-Map db: orbit centre seed")
    p.add_argument("--calib", default="",
                   help="npm_calib <body> -> object_link yaml: build the hybrid model "
                        "(scan frame + association, wiki/14)")
    p.add_argument("--world-frame", default="world")
    p.add_argument("--object-frame", default="object_link")
    p.add_argument("--tf-seconds", type=float, default=2.0)
    p.add_argument("--tf-timeout", type=float, default=3.0)
    p.add_argument("--max-spread-m", type=float, default=0.01)
    p.add_argument("--max-spread-deg", type=float, default=1.0)
    p.add_argument("--normalize-python", default="")
    p.add_argument("--normalize-script", default="")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (AutoSegError, ing.IngestError, asg.AssocError, ValueError) as e:
        log("REFUSED: %s" % e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
