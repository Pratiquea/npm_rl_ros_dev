#!/usr/bin/env python3
"""Associate a segmented object model with its mocap rigid body (CAD link pose on the scan).

    associate_segment.py <segment dir> --calib $(rospack find npm_calib)/config/drum_calib.yaml --profile $(rospack find npm_launch)/config/objects/drum.yaml --body-samples <session>/object_body_samples.json --activate ~/npm_object_models --ros
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_segment_lib as seg
import segment_assoc_lib as sa
import segment_viz as sviz
import ingest_segment as ing

S_COPIES = (("init_pose.json", "init_pose_S.json"), ("mesh_labels.npz", "mesh_labels_S.npz"),
            ("object.obj", "object_S.obj"), ("object.npz", "object_S.npz"))
CALIB_FILE = "object_calib.yaml"
ASSOC_FILE = "assoc.json"


class AssocError(RuntimeError):
    pass


def log(msg):
    print(msg, flush=True)


def model_dir_of(path):
    p = os.path.abspath(os.path.expanduser(path))
    sub = os.path.join(p, "model")
    return sub if os.path.isdir(sub) else p


def keep_scan_frame_copies(md):
    if os.path.exists(os.path.join(md, "init_pose_S.json")):
        return False
    for need in ("init_pose.json", "object.obj"):
        if not os.path.exists(os.path.join(md, need)):
            raise AssocError("%s has no %s: run ingest_segment.py first" % (md, need))
    for src, dst in S_COPIES:
        if os.path.exists(os.path.join(md, src)):
            shutil.copy2(os.path.join(md, src), os.path.join(md, dst))
    return True


def load_scan_model(md):
    with open(os.path.join(md, "init_pose_S.json")) as f:
        init = json.load(f)
    T_W_S = sa.T_from_pose(init["xyz"], init["quat_wxyz"])
    labels = None
    lp = os.path.join(md, "mesh_labels_S.npz")
    if os.path.exists(lp):
        with np.load(lp) as z:
            labels = {k: z[k] for k in z.files}
        V, F = labels["V"].astype(np.float64), labels["F"].astype(np.int64)
    else:
        import open3d as o3d
        m = o3d.io.read_triangle_mesh(os.path.join(md, "object_S.obj"))
        V, F = np.asarray(m.vertices), np.asarray(m.triangles, dtype=np.int64)
    scan = None
    if labels is not None and len(labels.get("shell_world", ())):
        scan = labels["shell_world"].astype(np.float64)
    elif os.path.exists(os.path.join(md, "crop_world.laz")):
        scan = seg.load_laz(os.path.join(md, "crop_world.laz"))
    if scan is None or len(scan) == 0:
        raise AssocError("%s: no scanned points (mesh_labels shell or crop_world.laz)" % md)
    return T_W_S, init, V, F, labels, scan


def parse_pose(text):
    parts = [p for p in text.replace(" ", "").split(";") if p]
    if len(parts) != 2:
        raise AssocError("pose must be 'x,y,z;qw,qx,qy,qz'")
    t = [float(v) for v in parts[0].split(",")]
    q = [float(v) for v in parts[1].split(",")]
    if len(t) != 3 or len(q) != 4:
        raise AssocError("pose must be 'x,y,z;qw,qx,qy,qz'")
    return sa.T_from_pose(t, q)


def load_samples(path):
    with open(os.path.expanduser(path)) as f:
        doc = json.load(f)
    return doc["samples"], doc.get("child_frame_id", "")


def body_pose(args, T_B_R, body):
    if args.body_pose:
        return parse_pose(args.body_pose), {"source": "cli"}
    if args.body_samples:
        samples, child = load_samples(args.body_samples)
        if child and child != body:
            raise AssocError("--body-samples are world -> %r, the calib's body is %r"
                             % (child, body))
        T, info = sa.body_pose_from_samples(samples, args.max_spread_m, args.max_spread_deg)
        return T, dict(info, source="body samples")
    if args.link_samples:
        samples, child = load_samples(args.link_samples)
        T_W_L, info = sa.body_pose_from_samples(samples, args.max_spread_m, args.max_spread_deg)
        log("WARNING: body pose derived from %s samples and this calib (valid only if this "
            "calib was the published extrinsic while mapping)" % (child or "link"))
        return T_W_L @ sa.inv_T(T_B_R), dict(info, source="link samples * calib^-1")
    raise AssocError("no body pose: --body-pose, --body-samples or --link-samples")


def cad_mesh_path(args, prof, meta):
    p = args.cad_mesh or prof.get("cad_mesh") or ""
    if not p and meta.get("npz_path"):
        p = os.path.splitext(str(meta["npz_path"]))[0] + ".obj"
    p = sa.resolve_path(p)
    if not p or not os.path.exists(p):
        raise AssocError("no CAD mesh (--cad-mesh, profile segment.cad_mesh or the calib's "
                         "npz_path stem): %r" % p)
    return p


def symmetry_axis(args, prof):
    if args.symmetry_axis:
        a = [float(v) for v in args.symmetry_axis.split(",")]
    else:
        a = prof.get("symmetry_axis") or []
    if a and len(a) != 3:
        raise AssocError("symmetry axis must have 3 components: %r" % a)
    return a or None


def write_model_in_link(md, res, init, V_S, F, labels, args):
    import open3d as o3d
    T_L_S = sa.inv_T(res["T_S_L"])
    V = sa.apply_T(T_L_S, V_S)
    if labels is not None:
        sviz.write_labels(os.path.join(md, sviz.LABELS_FILE), V, F, labels["added"],
                          labels["rgb"], labels["dist"], labels.get("shell_world"))
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                     o3d.utility.Vector3iVector(F))
    mesh.compute_vertex_normals()
    mesh.compute_triangle_normals()
    obj = os.path.join(md, "object.obj")
    o3d.io.write_triangle_mesh(obj, mesh, write_vertex_normals=True)
    npz = os.path.join(md, "object.npz")
    ing.run_normalize(args.normalize_python, args.normalize_script, obj, npz, args.n_max,
                      args.seed)
    npz_rep = ing.check_npz(npz, args.n_max)
    new_init = dict(init)
    new_init.update(sa.pose_of(res["T_W_L"]))
    new_init.update({"source": "assoc", "frame": "object_link",
                     "scan_frame_pose": {k: init[k] for k in ("xyz", "quat_wxyz")}})
    with open(os.path.join(md, "init_pose.json"), "w") as f:
        json.dump(new_init, f, indent=2)
        f.write("\n")
    stale = os.path.join(md, "template.ply")
    if os.path.exists(stale):
        os.remove(stale)
    return npz, npz_rep


def run(args):
    md = model_dir_of(args.model)
    if keep_scan_frame_copies(md):
        log("kept the scan-frame model as *_S in %s" % md)
    T_W_S, init, V_S, F, labels, scan_W = load_scan_model(md)
    T_B_R, meta = sa.load_calib(args.calib)
    body = meta.get("parent_frame") or args.body_frame
    child = meta.get("child_frame") or "object_link"
    if not meta.get("calibrated", False) and not args.force:
        raise AssocError("%s is not calibrated: the link guess would be identity" % args.calib)
    prof = ing.load_profile(args.profile)
    cad_path = cad_mesh_path(args, prof, meta)
    axis = symmetry_axis(args, prof)
    T_W_B, body_info = body_pose(args, T_B_R, body)

    import open3d as o3d
    cm = o3d.io.read_triangle_mesh(cad_path)
    if len(cm.triangles) == 0:
        raise AssocError("CAD mesh %s has no triangles" % cad_path)
    cad = sa.Model.from_mesh(np.asarray(cm.vertices), np.asarray(cm.triangles))
    cfg = sa.AssocConfig(**dict(prof.get("assoc") or {}, **{
        k: getattr(args, k) for k in ("min_fitness", "max_rmse", "max_dt", "max_dr_deg")}))
    scan_S = sa.apply_T(sa.inv_T(T_W_S), scan_W)
    log("associate: %d scan pts, CAD %s (%d samples), body %s (%s), calib %s, axis %s"
        % (len(scan_S), cad_path, len(cad.points), body, body_info["source"], args.calib,
           axis or "none"))
    res = sa.associate(scan_S, T_W_S, T_W_B, T_B_R, cad, axis, cfg)
    rep = sa.report_of(res)
    rep.update({"model_dir": md, "calib_guess": os.path.abspath(os.path.expanduser(args.calib)),
                "body_frame": body, "child_frame": child, "body_pose": body_info,
                "T_W_B": sa.pose_of(T_W_B), "T_W_S": sa.pose_of(T_W_S),
                "T_B_R": sa.pose_of(T_B_R), "cad_mesh": cad_path, "symmetry_axis": axis,
                "thresholds": {k: getattr(cfg, k) for k in (
                    "inlier", "min_fitness", "max_rmse", "max_dt", "max_dr_deg")},
                "forced": bool(args.force and not res["ok"])})
    log("associate: fit %.2f -> %.2f, rmse %.1f -> %.1f mm; link correction %.1f mm / %.2f deg"
        % (res["fitness_guess"], res["fitness"], 1000 * res["rmse_guess"], 1000 * res["rmse"],
           1000 * res["delta_m"], res["delta_deg"]))
    with open(os.path.join(md, ASSOC_FILE), "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    if not res["ok"] and not args.force:
        raise AssocError(res["reason"])
    if not res["ok"]:
        log("WARNING: --force past: %s" % res["reason"])

    npz, npz_rep = write_model_in_link(md, res, init, V_S, F, labels, args)
    rep["npz"] = npz_rep
    sa.save_calib(os.path.join(md, CALIB_FILE), res["T_B_L"], body, child, calibrated=True,
                  note="segment association (associate_segment.py)",
                  npz_path=os.path.realpath(npz), cad_mesh=cad_path,
                  calib_guess=rep["calib_guess"],
                  link_correction_mm=round(1000 * res["delta_m"], 2),
                  link_correction_deg=round(res["delta_deg"], 3),
                  fitness=round(res["fitness"], 4))
    with open(os.path.join(md, ASSOC_FILE), "w") as f:
        json.dump(rep, f, indent=2)
        f.write("\n")
    log("T_%s_%s -> %s; model in %s -> %s" % (body, child, os.path.join(md, CALIB_FILE),
                                              child, md))
    if args.activate:
        log("activated: %s -> %s" % (ing.activate(md, args.activate), md))
    if args.ros:
        import rospy
        if not rospy.core.is_initialized():
            rospy.init_node("associate_segment", anonymous=True)
        pub = sviz.ModelPublisher()
        pub.publish(md)
        log("latched /npm/segment/{mesh,model,samples,points}; ctrl-c to exit")
        rospy.spin()
    return rep


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="segment dir (<stamp>__<name>) or its model/ dir")
    p.add_argument("--calib", required=True,
                   help="npm_calib <body> -> object_link yaml (the CAD link guess)")
    p.add_argument("--profile", default="", help="object profile yaml (`segment:` block)")
    p.add_argument("--cad-mesh", default="", help="CAD mesh in the link frame")
    p.add_argument("--symmetry-axis", default="", help="'x,y,z' in the link frame")
    p.add_argument("--body-frame", default="", help="if the calib names no parent_frame")
    src = p.add_argument_group("body pose at mapping time (first given wins)")
    src.add_argument("--body-pose", default="", help="world->body 'x,y,z;qw,qx,qy,qz'")
    src.add_argument("--body-samples", default="", help="json world->body samples")
    src.add_argument("--link-samples", default="", help="json world->object_link samples")
    p.add_argument("--max-spread-m", type=float, default=0.01)
    p.add_argument("--max-spread-deg", type=float, default=1.0)
    g = p.add_argument_group("gates (default: profile segment.assoc, else built-in)")
    g.add_argument("--min-fitness", type=float, default=None)
    g.add_argument("--max-rmse", type=float, default=None, help="m")
    g.add_argument("--max-dt", type=float, default=None, help="m, link correction")
    g.add_argument("--max-dr-deg", type=float, default=None, help="deg, link correction")
    p.add_argument("--force", action="store_true", help="write the model past a failed gate")
    p.add_argument("--normalize-script", default=ing.DEFAULT_NORMALIZE)
    p.add_argument("--normalize-python", default=ing.DEFAULT_NORMALIZE_PY)
    p.add_argument("--n-max", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--activate", default="", metavar="DIR")
    p.add_argument("--ros", action="store_true", help="latch the RViz views and spin")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (AssocError, ValueError, KeyError) as e:
        log("REFUSED: %s" % e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
