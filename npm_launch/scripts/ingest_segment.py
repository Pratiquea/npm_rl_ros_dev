#!/usr/bin/env python3
"""Turn a segment from segment_map_volume.py into an object model (closed mesh + sim-format npz).

    ingest_segment.py ~/npm_map_exports/segments/<stamp>__box_a --object-pose "x,y,z;qw,qx,qy,qz"
    ingest_segment.py SEG --tf
    ingest_segment.py SEG --tf --ros
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_segment_lib as seg
import object_close_lib as ocl
import segment_viz as sviz

DEFAULT_NORMALIZE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "normalize_mesh.py")
DEFAULT_NORMALIZE_PY = os.environ.get("NPM_NORMALIZE_PYTHON") or next(
    (p for p in [os.path.expanduser("~/miniconda3/envs/isaaclab_obj/bin/python")]
     if os.path.exists(p)), sys.executable)
NPZ_KEYS = {"pts_norm": (None, 3), "normals": (None, 3), "mask": (None,),
            "centroid": (3,), "scale": ()}


def log(msg):
    print(msg, flush=True)


class IngestError(RuntimeError):
    pass


def recrop(doc, seg_dir, export_dir, laz_override, count_tol, centroid_tol, force):
    sha = doc["map"]["sha256"]
    laz = laz_override or seg.find_export_by_sha(export_dir, sha)
    if laz is None:
        raise IngestError("no export with sha256 %s... in %s (the map it was drawn on is gone"
                          " or was never on this PC)" % (sha[:12], export_dir))
    if laz_override and seg.sha256_of(laz) != sha and not force:
        raise IngestError("--laz %s is not the map the volume was drawn on" % laz)
    log("map: %s" % laz)
    xyz, rgb = seg.load_laz(laz, with_rgb=True)
    normals = seg.load_laz_normals(laz)
    mask = seg.crop(xyz, doc["volume"])
    crop = {"xyz": xyz[mask], "rgb": None if rgb is None else rgb[mask],
            "normals": None if normals is None else normals[mask]}
    n = len(crop["xyz"])
    if n == 0:
        raise IngestError("the volume selects no points of %s" % laz)

    check = {"map_file": os.path.basename(os.path.realpath(laz)), "n_orin": n}
    sent = os.path.join(seg_dir, seg.POINTS_FILE)
    if os.path.exists(sent):
        sx = seg.load_laz(sent)
        dn = abs(len(sx) - n) / max(n, 1)
        dc = float(np.linalg.norm(sx.mean(axis=0) - crop["xyz"].mean(axis=0)))
        check.update({"n_sent": int(len(sx)), "count_rel_diff": dn, "centroid_diff_m": dc})
        log("cross-check: orin %d pts, sent %d pts (%.1f%%), centroid diff %.1f mm"
            % (n, len(sx), 100 * dn, 1000 * dc))
        if (dn > count_tol or dc > centroid_tol) and not force:
            raise IngestError("orin's crop disagrees with the sent points (tol %.0f%%, %.0f mm);"
                              " --force to override" % (100 * count_tol, 1000 * centroid_tol))
    else:
        log("WARNING: no %s in the segment, cross-check skipped" % seg.POINTS_FILE)
    return crop, check


def cap_height(xyz, floor_z, max_gap=0.05):
    zlo = float(xyz[:, 2].min())
    if floor_z is not None and zlo - max_gap <= floor_z <= zlo:
        return float(floor_z)
    return zlo


def footprint_cap(xyz, spacing, z):
    from matplotlib.path import Path
    from scipy.spatial import ConvexHull
    xy = xyz[:, :2]
    hull = xy[ConvexHull(xy).vertices]
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0] + spacing, spacing),
                         np.arange(lo[1], hi[1] + spacing, spacing))
    g = np.column_stack([gx.ravel(), gy.ravel()])
    g = g[Path(hull).contains_points(g)]
    cap = np.column_stack([g, np.full(len(g), z)])
    return cap, np.tile([0.0, 0.0, -1.0], (len(cap), 1))


def oriented_normals(xyz, normals, radius):
    import open3d as o3d
    if normals is None:
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
        pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
        normals = np.asarray(pc.normals)
    normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    out = np.einsum("ij,ij->i", normals, xyz - xyz.mean(axis=0)) < 0
    normals[out] *= -1.0
    return normals


def bottom_frame(xyz, cap_z):
    from scipy.spatial import ConvexHull
    hull = xyz[ConvexHull(xyz[:, :2]).vertices, :2]
    x, y = hull[:, 0], hull[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    a = 0.5 * cross.sum()
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6 * a)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6 * a)
    return np.array([cx, cy, cap_z])


def object_pose(args, xyz, cap_z):
    if args.object_pose:
        parts = [p for p in args.object_pose.replace(" ", "").split(";") if p]
        if len(parts) != 2:
            raise IngestError("--object-pose must be 'x,y,z;qw,qx,qy,qz'")
        t = np.array([float(v) for v in parts[0].split(",")])
        q = np.array([float(v) for v in parts[1].split(",")])
        if t.shape != (3,) or q.shape != (4,):
            raise IngestError("--object-pose must be 'x,y,z;qw,qx,qy,qz'")
        return t, q / np.linalg.norm(q), "cli"
    if args.tf:
        import rospy
        import tf2_ros
        if not rospy.core.is_initialized():
            rospy.init_node("ingest_segment", anonymous=True, disable_signals=True)
        buf = tf2_ros.Buffer()
        tf2_ros.TransformListener(buf)
        tr = buf.lookup_transform(args.world_frame, args.object_frame, rospy.Time(0),
                                  rospy.Duration(args.tf_timeout))
        tt, r = tr.transform.translation, tr.transform.rotation
        return (np.array([tt.x, tt.y, tt.z]), np.array([r.w, r.x, r.y, r.z]),
                "tf %s->%s" % (args.world_frame, args.object_frame))
    return bottom_frame(xyz, cap_z), np.array([1.0, 0, 0, 0]), "scan_bottom"


def to_object_frame(xyz, normals, t, q_wxyz):
    R = seg.quat_wxyz_to_R(q_wxyz)
    return (xyz - t) @ R, normals @ R


def build_mesh(xyz, normals, method, depth, trim_quantile):
    import open3d as o3d
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz))
    pc.normals = o3d.utility.Vector3dVector(normals)
    if method == "hull":
        mesh, _ = pc.compute_convex_hull()
    else:
        mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth)
        dens = np.asarray(dens)
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, trim_quantile))
        box = pc.get_axis_aligned_bounding_box()
        box = o3d.geometry.AxisAlignedBoundingBox(box.min_bound - 0.01, box.max_bound + 0.01)
        mesh = mesh.crop(box)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) == 0:
        raise IngestError("mesh reconstruction produced no triangles")
    mesh.orient_triangles()
    mesh.compute_vertex_normals()
    tri = np.asarray(mesh.triangles)
    v = np.asarray(mesh.vertices)
    fc = v[tri].mean(axis=1)
    mesh.compute_triangle_normals()
    if np.mean(np.einsum("ij,ij->i", np.asarray(mesh.triangle_normals), fc - v.mean(axis=0))) < 0:
        mesh.triangles = o3d.utility.Vector3iVector(tri[:, ::-1])
        mesh.compute_vertex_normals()
        mesh.compute_triangle_normals()
    return mesh


def load_profile(path):
    if not path:
        return {}
    import yaml
    with open(os.path.expanduser(path)) as f:
        doc = yaml.safe_load(f) or {}
    return doc.get("segment") or {}


def _end_level(s, r, R, band, s_end, sign, end_band=0.03, cover=0.10, cell=0.01):
    r_in = 0.75 * R
    face = (r < r_in) & (np.abs(s - s_end) <= end_band)
    min_face = max(50, int(cover * np.pi * r_in ** 2 / cell ** 2))
    if face.sum() >= min_face:
        return float(np.median(s[face])), "face"
    wall = r >= R - 3 * band
    return float(np.percentile(s[wall], 99 if sign > 0 else 1)), "wall"


def _frame_from_axis(u):
    x = np.array([1.0, 0, 0]) - u[0] * u
    if np.linalg.norm(x) < 1e-6:
        x = np.array([0, 1.0, 0]) - u[1] * u
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(u, x), u])


def close_auto(xyz, normals, rgb, t, q, src, prof, args, floor_z, bottom_gap):
    import open3d as o3d
    band = args.shell_band
    tilt_max = float(prof.get("tilt_max_deg", args.tilt_max))
    agree_deg = float(prof.get("axis_agree_deg", 5.0))
    r_exp, h_exp = prof.get("radius"), prof.get("height")
    tol = prof.get("size_tol") or {}
    rep = {"pose_source": src}

    if src == "scan_bottom":
        o0 = xyz.mean(axis=0)
        k0, i0 = ocl.shell_trim(xyz, o0, np.array([0, 0, 1.0]), band=band, radius_hint=r_exp)
        uv0, _ = ocl.to_axis_coords(xyz, np.asarray(i0["axis_origin"]), np.array([0, 0, 1.0]))
        w0 = k0 & (np.hypot(uv0[:, 0], uv0[:, 1]) > i0["radius"] - 3 * band)
        a = ocl.scan_axis(normals[w0])
        R_ext = None
        origin = o0
        rep["pose_source"] = "scan_axis"
    else:
        R_ext = seg.quat_wxyz_to_R(q)
        a = R_ext[:, 2]
        origin = np.asarray(t, dtype=np.float64)
    tilt = ocl.axis_angle_deg(a, [0, 0, 1.0])
    upright = tilt <= tilt_max
    u = ocl.up_axis(a) if upright else a / np.linalg.norm(a)

    keep, info = ocl.shell_trim(xyz, origin, u, band=band, radius_hint=r_exp)
    P, N = xyz[keep], normals[keep]
    C = None if rgb is None else rgb[keep]
    ax0 = np.asarray(info["axis_origin"])
    Rf = info["radius"]
    uv, s = ocl.to_axis_coords(P, ax0, u)
    r = np.hypot(uv[:, 0], uv[:, 1])
    s_top, top_src = _end_level(s, r, Rf, band, info["s_hi"], +1)
    s_lo, bot_src = _end_level(s, r, Rf, band, info["s_lo"], -1)
    s_bot = s_lo
    if upright and floor_z is not None:
        s_floor = (floor_z - ax0[2]) / u[2]
        if 0.0 <= s_lo - s_floor <= bottom_gap:
            s_bot, bot_src = float(s_floor), "floor"
    span = s_top - s_bot
    mid = (r > Rf - 3 * band) & (s > s_bot + 0.15 * span) & (s < s_top - 0.15 * span)
    a_scan = ocl.scan_axis(N[mid]) if mid.sum() >= 20 else u
    axis_deg = ocl.axis_angle_deg(a_scan, a)
    rep.update({"tilt_deg": tilt, "tilt_max_deg": tilt_max, "upright": bool(upright),
                "radius_fit": Rf, "height_fit": float(span),
                "ends": {"top": top_src, "bottom": bot_src},
                "axis_check": {"deg": axis_deg, "agree": bool(axis_deg <= agree_deg),
                               "max_deg": agree_deg},
                "shell": {"n_in": int(len(xyz)), "n_kept": int(keep.sum())}})
    log("closure: axis tilt %.1f deg -> %s; r %.3f m, h %.3f m (top %s, bottom %s); "
        "scan axis vs pose %.1f deg" % (tilt, "upright" if upright else "NOT upright", Rf, span,
                                        top_src, bot_src, axis_deg))
    if R_ext is not None and not rep["axis_check"]["agree"]:
        log("WARNING: the scan's cylinder axis is %.1f deg off the pose's z axis (> %.1f): "
            "check the object extrinsic" % (axis_deg, agree_deg))
    if r_exp is not None and abs(Rf - float(r_exp)) > float(tol.get("radius", 0.05)):
        raise IngestError("size check: radius %.3f m vs profile %.3f +- %.3f"
                          % (Rf, float(r_exp), float(tol.get("radius", 0.05))))
    if upright and h_exp is not None and abs(span - float(h_exp)) > float(tol.get("height", 0.08)):
        raise IngestError("size check: height %.3f m vs profile %.3f +- %.3f"
                          % (span, float(h_exp), float(tol.get("height", 0.08))))

    if R_ext is None:
        R_ext = _frame_from_axis(u)
        t = ax0 + s_bot * u
        q = seg.R_to_quat_wxyz(R_ext)
    t = np.asarray(t, dtype=np.float64)

    if upright:
        L, LN, which = ocl.lid_points(P, ax0, u, s_bot, s_top, spacing=args.cap_spacing,
                                      gap=args.lid_gap)
        rep["lids"] = {"top": int((which == 1).sum()), "bottom": int((which == -1).sum())}
        SK, SKN = ocl.skirt_points(P[r >= Rf - 3 * band], N[r >= Rf - 3 * band], ax0, u, s_bot)
        rep["skirt_points"] = int(len(SK))
        L, LN = np.vstack([L, SK]), np.vstack([LN, SKN])
    else:
        L, LN = np.zeros((0, 3)), np.zeros((0, 3))
        rep["lids"] = {"top": 0, "bottom": 0}
    rep["mode"] = "lids" if upright else "stitched"
    pts, nrm = np.vstack([P, L]), np.vstack([N, LN])
    is_added = np.r_[np.zeros(len(P), dtype=bool), np.ones(len(L), dtype=bool)]
    p_obj, n_obj = to_object_frame(pts, nrm, t, q)

    shape = args.shape
    if shape == "cylinder" and not upright:
        log("--shape cylinder needs an upright object (no lids otherwise): using general")
        rep["shape_note"] = "cylinder skipped: not upright"
        shape = "general"
    if shape == "cylinder":
        cyl = o3d.geometry.TriangleMesh.create_cylinder(radius=Rf, height=span, resolution=96,
                                                        split=max(4, int(span / 0.05)))
        e1, e2 = ocl.axis_basis(u)
        M = np.column_stack([e1, e2, u])
        c = ax0 + u * (s_bot + s_top) / 2
        Vw = np.asarray(cyl.vertices) @ M.T + c
        V, _ = to_object_frame(Vw, Vw, t, q)
        F = np.asarray(cyl.triangles, dtype=np.int64)
        rep["mesh"] = "cylinder"
    else:
        m = build_mesh(p_obj, n_obj, "poisson", args.poisson_depth, args.trim_quantile)
        comp, cnt, _ = m.cluster_connected_triangles()
        comp = np.asarray(comp)
        m.remove_triangles_by_mask(comp != int(np.argmax(np.asarray(cnt))))
        m.remove_unreferenced_vertices()
        V, F = np.asarray(m.vertices), np.asarray(m.triangles, dtype=np.int64)
        rep["mesh"] = "poisson"
    stitched = np.zeros(len(F), dtype=bool)
    n_loops = 0
    for _ in range(2):
        V, F, kept = ocl.clean_for_stitch(V, F)
        V, F, new, n = ocl.stitch_holes(V, F)
        stitched = np.r_[stitched[kept], np.zeros(len(F) - len(kept), dtype=bool)] | new
        n_loops += n
        if ocl.mesh_closed(F):
            break
    if not ocl.mesh_closed(F):
        log("WARNING: stitching did not close the mesh; falling back to the convex hull")
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p_obj))
        hull, _ = pc.compute_convex_hull()
        V, F = np.asarray(hull.vertices), np.asarray(hull.triangles, dtype=np.int64)
        stitched = np.zeros(len(F), dtype=bool)
        rep["mesh"] = "hull"
    if ocl.signed_volume(V, F) < 0:
        F = F[:, ::-1].copy()
    P_obj, _ = to_object_frame(P, N, t, q)
    added, frgb, dist = ocl.face_labels(V, F, stitched, p_obj, is_added, P_obj, C,
                                        far=args.added_far)
    area = ocl.face_areas(V, F)
    rep.update({"closed": bool(ocl.mesh_closed(F)), "boundary_loops": int(n_loops),
                "stitched_faces": int(stitched.sum()),
                "stitched_area_frac": float(area[stitched].sum() / max(area.sum(), 1e-12)),
                "added_faces": int(added.sum()),
                "added_area_frac": float(area[added].sum() / max(area.sum(), 1e-12)),
                "n_faces": int(len(F))})
    log("closure: %s mesh, %d faces, closed=%s; %d loops stitched (%.1f%% area); lids top %d "
        "bottom %d; added %.1f%% of the area" % (rep["mesh"], len(F), rep["closed"], n_loops,
                                                 100 * rep["stitched_area_frac"],
                                                 rep["lids"]["top"], rep["lids"]["bottom"],
                                                 100 * rep["added_area_frac"]))
    return (V, F, {"added": added, "rgb": frgb, "dist": dist, "shell_world": P}, rep, t,
            np.asarray(q))


def activate(model_dir, root):
    root = os.path.expanduser(root)
    os.makedirs(root, exist_ok=True)
    link = os.path.join(root, "active")
    if os.path.islink(link) and os.path.realpath(link) != os.path.realpath(model_dir):
        prev, ptmp = os.path.join(root, "active.prev"), os.path.join(root, "active.prev.part")
        if os.path.lexists(ptmp):
            os.remove(ptmp)
        os.symlink(os.readlink(link), ptmp)
        os.replace(ptmp, prev)
    tmp = link + ".part"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(model_dir, tmp)
    os.replace(tmp, link)
    return link


def run_normalize(python, script, mesh_path, npz_path, n_max, seed):
    if not os.path.exists(script):
        raise IngestError("normalize_mesh.py not found at %s (--normalize-script)" % script)
    cmd = [python, script, "--in_obj", mesh_path, "--out_npz", npz_path,
           "--method", "poisson", "--n_max", str(n_max), "--seed", str(seed)]
    log("$ " + " ".join(cmd))
    subprocess.check_call(cmd, cwd=os.path.dirname(npz_path))


def check_npz(path, n_max):
    with np.load(path) as z:
        for k, shape in NPZ_KEYS.items():
            if k not in z.files:
                raise IngestError("%s lacks key %r" % (path, k))
            want = tuple(n_max if s is None else s for s in shape)
            if z[k].shape != want:
                raise IngestError("%s[%s] shape %s != %s" % (path, k, z[k].shape, want))
        m = z["mask"]
        lens = np.linalg.norm(z["normals"][m], axis=1)
        if not np.allclose(lens, 1.0, atol=1e-3):
            raise IngestError("%s has non-unit normals" % path)
        return {"n_valid": int(m.sum()), "scale": float(z["scale"]),
                "centroid": [float(v) for v in z["centroid"]]}


def publish_ros(doc, crop_xyz, frame, model_dir=None):
    import rospy
    from geometry_msgs.msg import Point
    from sensor_msgs import point_cloud2
    from sensor_msgs.msg import PointCloud2
    from std_msgs.msg import Header
    from visualization_msgs.msg import Marker
    if not rospy.core.is_initialized():
        rospy.init_node("ingest_segment", anonymous=True)
    pub_v = rospy.Publisher("/npm/segment/volume", Marker, queue_size=1, latch=True)
    pub_p = rospy.Publisher("/npm/segment/points", PointCloud2, queue_size=1, latch=True)
    hdr = Header(stamp=rospy.Time.now(), frame_id=frame)
    m = Marker(header=hdr, ns="npm_segment", id=0, type=Marker.LINE_LIST, action=Marker.ADD)
    m.pose.orientation.w = 1.0
    m.scale.x = 0.01
    m.color.r, m.color.g, m.color.b, m.color.a = 0.1, 0.9, 0.2, 1.0
    corners = seg.volume_corners(doc["volume"])
    for a, b in seg.volume_edges(doc["volume"]):
        m.points += [Point(*corners[a]), Point(*corners[b])]
    pub_v.publish(m)
    log("latched /npm/segment/volume in %s" % frame)
    if model_dir and os.path.exists(os.path.join(model_dir, sviz.LABELS_FILE)):
        viz = sviz.ModelPublisher()
        viz.publish(model_dir)
        log("latched /npm/segment/mesh, /npm/segment/model, /npm/segment/samples, "
            "/npm/segment/points (trimmed shell)")
    else:
        pub_p.publish(point_cloud2.create_cloud_xyz32(hdr, crop_xyz.astype(np.float32).tolist()))
        log("latched /npm/segment/points (crop)")
    log("ctrl-c to exit")
    rospy.spin()


def ingest(args):
    seg_dir = os.path.abspath(os.path.expanduser(args.segment))
    doc = seg.load_segment(seg_dir)
    log("segment %s: %s, volume %s" % (os.path.basename(seg_dir), doc["name"],
                                       doc["volume"]["type"]))
    if doc["frame_id"] != args.world_frame:
        raise IngestError("segment frame %r != %r" % (doc["frame_id"], args.world_frame))
    out = os.path.join(seg_dir, "model")
    os.makedirs(out, exist_ok=True)

    crop, check = recrop(doc, seg_dir, os.path.expanduser(args.export_dir), args.laz,
                         args.count_tol, args.centroid_tol, args.force)
    xyz = crop["xyz"]
    seg.write_points_laz(os.path.join(out, "crop_world.laz"), xyz, crop["rgb"],
                         crop["normals"], doc["frame_id"])
    report = {"segment": os.path.basename(seg_dir), "name": doc["name"],
              "volume": doc["volume"], "cross_check": check,
              "schema": doc["schema"], "n_exclude": len(doc["volume"].get("exclude") or [])}

    centroid = xyz.mean(axis=0)
    bottom_gap = 0.05 + float(doc.get("floor_cut") or 0.0)
    cz = cap_height(xyz, doc.get("floor_z"), max_gap=bottom_gap)
    t, q, src = object_pose(args, xyz, cz)
    prof = load_profile(args.profile)
    ref = t
    if prof.get("height") is not None and src != "scan_bottom":
        ref = t + seg.quat_wxyz_to_R(q)[:, 2] * 0.5 * float(prof["height"])
    off = float(np.linalg.norm(ref - centroid))
    report["object_pose_world"] = {"xyz": t.tolist(), "quat_wxyz": q.tolist(), "source": src,
                                   "origin_to_crop_centroid_m": off}
    log("object pose (%s): t=%s q_wxyz=%s, %.3f m from crop centroid"
        % (src, np.round(t, 4).tolist(), np.round(q, 4).tolist(), off))
    if src != "scan_bottom" and off > args.max_origin_offset and not args.force:
        raise IngestError("object frame origin is %.2f m from the crop (> %.2f): the object "
                          "moved since mapping, or wrong rigid body" % (off, args.max_origin_offset))

    if args.no_mesh:
        log("--no-mesh: stopping after the crop")
    else:
        normals = oriented_normals(xyz, crop["normals"], args.normal_radius)
        pts, nrm = xyz, normals
        if args.closure == "auto":
            V, F, labels, report["closure"], t, q = close_auto(
                xyz, normals, crop["rgb"], t, q, src, prof, args, doc.get("floor_z"), bottom_gap)
            if report["closure"]["pose_source"] != src:
                src = report["closure"]["pose_source"]
                report["object_pose_world"].update({"xyz": t.tolist(), "quat_wxyz": q.tolist(),
                                                    "source": src})
            sviz.write_labels(os.path.join(out, sviz.LABELS_FILE), V, F, **labels)
        elif not args.no_cap:
            cap, cap_n = footprint_cap(xyz, args.cap_spacing, cz)
            report["cap_z"] = cz
            pts, nrm = np.vstack([xyz, cap]), np.vstack([normals, cap_n])
            report["cap_points"] = int(len(cap))
        import open3d as o3d
        if args.closure == "auto":
            mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V),
                                             o3d.utility.Vector3iVector(F))
            mesh.compute_vertex_normals()
            mesh.compute_triangle_normals()
        else:
            p_obj, n_obj = to_object_frame(pts, nrm, t, q)
            mesh = build_mesh(p_obj, n_obj, args.mesh, args.poisson_depth, args.trim_quantile)
        mesh_path = os.path.join(out, "object.obj")
        o3d.io.write_triangle_mesh(mesh_path, mesh, write_vertex_normals=True)
        watertight = (report["closure"]["closed"] if args.closure == "auto"
                      else bool(mesh.is_watertight()))
        log("mesh (%s): %d vertices, %d triangles, %s=%s -> %s"
            % (report.get("closure", {}).get("mesh", args.mesh), len(mesh.vertices),
               len(mesh.triangles), "closed" if args.closure == "auto" else "watertight",
               watertight, mesh_path))
        npz_path = os.path.join(out, "object.npz")
        run_normalize(args.normalize_python, args.normalize_script, mesh_path, npz_path, args.n_max, args.seed)
        report["mesh"] = {"method": report.get("closure", {}).get("mesh", args.mesh),
                          "path": "model/object.obj",
                          "watertight": watertight}
        report["npz"] = dict(check_npz(npz_path, args.n_max), path="model/object.npz",
                             frame="object (%s)" % src)
        init = {"frame_id": doc["frame_id"], "xyz": t.tolist(), "quat_wxyz": q.tolist(),
                "source": src, "segment": os.path.basename(seg_dir),
                "map_sha256": doc["map"]["sha256"], "volume": doc["volume"],
                "floor_z": doc.get("floor_z")}
        with open(os.path.join(out, "init_pose.json"), "w") as f:
            json.dump(init, f, indent=2)
            f.write("\n")
        log("init pose -> model/init_pose.json")
    with open(os.path.join(out, "ingest.json"), "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    log("report -> %s" % os.path.join(out, "ingest.json"))
    if args.activate and not args.no_mesh:
        log("activated: %s -> %s" % (activate(out, args.activate), out))
    if args.ros:
        publish_ros(doc, xyz, doc["frame_id"], out)
    return report


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("segment", help="segment dir (<stamp>__<name>)")
    p.add_argument("--export-dir", default="~/npm_map_exports")
    p.add_argument("--laz", default="", help="override the map file (must match sha256)")
    p.add_argument("--count-tol", type=float, default=0.05)
    p.add_argument("--centroid-tol", type=float, default=0.01, help="m")
    p.add_argument("--force", action="store_true", help="override the safety refusals")
    p.add_argument("--object-pose", default="", help="world->object 'x,y,z;qw,qx,qy,qz'")
    p.add_argument("--tf", action="store_true", help="look up world->object on /tf")
    p.add_argument("--world-frame", default="world")
    p.add_argument("--object-frame", default="object")
    p.add_argument("--tf-timeout", type=float, default=3.0)
    p.add_argument("--max-origin-offset", type=float, default=0.3, help="m")
    p.add_argument("--no-mesh", action="store_true", help="crop + cross-check only")
    p.add_argument("--no-cap", action="store_true", help="skip the bottom cap")
    p.add_argument("--cap-spacing", type=float, default=0.01)
    p.add_argument("--normal-radius", type=float, default=0.03)
    p.add_argument("--mesh", choices=["poisson", "hull"], default="poisson")
    p.add_argument("--poisson-depth", type=int, default=8)
    p.add_argument("--trim-quantile", type=float, default=0.02)
    p.add_argument("--normalize-script", default=DEFAULT_NORMALIZE)
    p.add_argument("--normalize-python", default=DEFAULT_NORMALIZE_PY,
                   help="python >= 3.10 with open3d for normalize_mesh.py ($NPM_NORMALIZE_PYTHON)")
    p.add_argument("--n-max", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--activate", default="", metavar="DIR",
                   help="symlink DIR/active -> this model (e.g. ~/npm_object_models)")
    p.add_argument("--ros", action="store_true", help="latch RViz topics and spin")
    g = p.add_argument_group("--closure auto (auto_segment.py, wiki/15)")
    g.add_argument("--closure", choices=["cap", "auto"], default="cap",
                   help="cap: bottom cap at the floor (manual segments); auto: shell trim, "
                        "lids only if upright, else stitch")
    g.add_argument("--profile", default="", help="object profile yaml with a `segment:` block")
    g.add_argument("--shape", choices=["general", "cylinder"], default="general",
                   help="general: Poisson of shell + lids; cylinder: fitted closed cylinder "
                        "(upright only)")
    g.add_argument("--tilt-max", type=float, default=10.0, help="deg, if the profile has none")
    g.add_argument("--shell-band", type=float, default=0.02, help="m, halo trim band")
    g.add_argument("--lid-gap", type=float, default=0.02,
                   help="m, lid points only where no scan point is this close")
    g.add_argument("--added-far", type=float, default=0.03,
                   help="m, mesh faces further than this from the scan count as added")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        ingest(args)
    except (IngestError, ValueError) as e:
        log("REFUSED: %s" % e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
