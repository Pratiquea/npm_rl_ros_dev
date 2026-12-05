#!/usr/bin/env python3
"""Map segmentation helpers: segment volumes, crops and LAZ I/O (library, no ROS).
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess

import numpy as np

SCHEMA = "npm_segment_volume/1"
SCHEMA_V2 = "npm_segment_volume/2"
SCHEMAS = (SCHEMA, SCHEMA_V2)
VOLUME_TYPES = ("prism_z", "obb", "prism")
VOLUME_FILE = "volume.json"
POINTS_FILE = "points.laz"
SUMS_FILE = "SHA256SUMS"
INCOMING = ".incoming"


def load_laz(path, with_rgb=False):
    import laspy
    las = laspy.read(path)
    xyz = np.stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)], axis=1)
    if not with_rgb:
        return xyz
    rgb = None
    names = set(las.point_format.dimension_names)
    if {"red", "green", "blue"} <= names:
        rgb = (np.stack([np.asarray(las.red), np.asarray(las.green),
                         np.asarray(las.blue)], axis=1) // 257).astype(np.uint8)
    return xyz, rgb


def load_laz_normals(path):
    import laspy
    las = laspy.read(path)
    names = set(las.point_format.extra_dimension_names)
    if {"NormalX", "NormalY", "NormalZ"} <= names:
        return np.stack([np.asarray(las.NormalX), np.asarray(las.NormalY),
                         np.asarray(las.NormalZ)], axis=1).astype(np.float64)
    return None


def write_points_laz(path, xyz, rgb=None, normals=None, frame="world"):
    from export_map_laz import write_laz
    write_laz(path, np.asarray(xyz, dtype=np.float64), rgb, normals, frame,
              with_normals=normals is not None)


def sidecar(laz_path):
    side = os.path.splitext(os.path.realpath(laz_path))[0] + ".json"
    try:
        with open(side) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def map_identity(laz_path):
    real = os.path.realpath(laz_path)
    sha = sha256_of(real)
    return {"file": os.path.basename(real), "sha256": sha}


def find_export_by_sha(export_dir, sha):
    export_dir = os.path.expanduser(export_dir)
    for name in sorted(os.listdir(export_dir)):
        if not name.endswith(".laz.sha256") or name.startswith("latest"):
            continue
        try:
            with open(os.path.join(export_dir, name)) as f:
                tok = f.read().split()
        except OSError:
            continue
        if tok and tok[0] == sha:
            path = os.path.join(export_dir, name[:-len(".sha256")])
            if os.path.exists(path):
                return path
    return None


def estimate_floor(z, slab=0.01):
    z = np.asarray(z, dtype=np.float64)
    lo, hi = np.percentile(z, 1.0), np.percentile(z, 50.0)
    if hi - lo < slab:
        return float(np.median(z))
    hist, edges = np.histogram(z[(z >= lo) & (z <= hi)],
                               bins=max(1, int(np.ceil((hi - lo) / slab))))
    i = int(np.argmax(hist))
    return float(0.5 * (edges[i] + edges[i + 1]))


def quat_wxyz_to_R(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def R_to_quat_wxyz(R):
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.asarray(q)
    return q if q[0] >= 0 else -q


def crop_prism(xyz, polygon_xy, z_min, z_max):
    from matplotlib.path import Path
    poly = np.asarray(polygon_xy, dtype=np.float64)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError("polygon_xy needs >= 3 [x, y] vertices")
    if not z_min < z_max:
        raise ValueError("z_min must be < z_max")
    xyz = np.asarray(xyz, dtype=np.float64)
    mask = (xyz[:, 2] >= z_min) & (xyz[:, 2] <= z_max)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    mask &= np.all((xyz[:, :2] >= lo) & (xyz[:, :2] <= hi), axis=1)
    idx = np.flatnonzero(mask)
    if idx.size:
        r = 1e-9 if _signed_area(poly) > 0 else -1e-9
        inside = Path(poly).contains_points(xyz[idx, :2], radius=r)
        mask[idx[~inside]] = False
    return mask


def _signed_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def crop_obb(xyz, center, quat_wxyz, extents):
    R = quat_wxyz_to_R(quat_wxyz)
    local = (np.asarray(xyz, dtype=np.float64) - np.asarray(center, dtype=np.float64)) @ R
    return np.all(np.abs(local) <= 0.5 * np.asarray(extents, dtype=np.float64) + 1e-12, axis=1)


def crop_prism_general(xyz, origin, quat_wxyz, polygon, depth):
    R = quat_wxyz_to_R(quat_wxyz)
    local = (np.asarray(xyz, dtype=np.float64) - np.asarray(origin, dtype=np.float64)) @ R
    return crop_prism(local, polygon, float(depth[0]), float(depth[1]))


def _crop_one(xyz, volume):
    t = volume.get("type")
    if t == "prism_z":
        return crop_prism(xyz, volume["polygon_xy"], volume["z_min"], volume["z_max"])
    if t == "obb":
        return crop_obb(xyz, volume["center"], volume["quat_wxyz"], volume["extents"])
    if t == "prism":
        return crop_prism_general(xyz, volume["origin"], volume["quat_wxyz"],
                                  volume["polygon"], volume["depth"])
    raise ValueError("unknown volume type %r" % t)


def crop(xyz, volume):
    mask = _crop_one(xyz, volume)
    excl = volume.get("exclude") or []
    if excl and mask.any():
        idx = np.flatnonzero(mask)
        sub = np.asarray(xyz, dtype=np.float64)[idx]
        drop = np.zeros(len(idx), dtype=bool)
        for e in excl:
            drop |= _crop_one(sub, e)
        mask[idx[drop]] = False
    return mask


def schema_for(volume):
    if volume.get("type") == "prism" or volume.get("exclude"):
        return SCHEMA_V2
    return SCHEMA


def yaw_quat_wxyz(yaw):
    return [float(np.cos(0.5 * yaw)), 0.0, 0.0, float(np.sin(0.5 * yaw))]


def yaw_of_R(R):
    R = np.asarray(R, dtype=np.float64)
    x = R[:, 0]
    if np.hypot(x[0], x[1]) > 1e-6:
        return float(np.arctan2(x[1], x[0]))
    y = R[:, 1]
    return float(np.arctan2(y[1], y[0]) - 0.5 * np.pi)


def yaw_only(quat_wxyz):
    return yaw_quat_wxyz(yaw_of_R(quat_wxyz_to_R(quat_wxyz)))


def obb_from_yaw(center, yaw, extents):
    return {"type": "obb", "center": [float(v) for v in center],
            "quat_wxyz": yaw_quat_wxyz(yaw), "extents": [float(v) for v in extents]}


def floor_band(z, floor_z, k=3.0, lo=0.01, hi=0.12):
    h = np.asarray(z, dtype=np.float64) - floor_z
    h = h[np.abs(h) < 0.15]
    if len(h) < 100:
        return lo
    med = float(np.median(h))
    sig = 1.4826 * float(np.median(np.abs(h - med)))
    return float(np.clip(med + k * sig, lo, hi))


def grow_cluster(xyz, seed_xyz, floor_z, tol=0.03, max_r=1.5, clearance=0.01, voxel=None):
    from scipy.spatial import cKDTree
    xyz = np.asarray(xyz, dtype=np.float64)
    seed = np.asarray(seed_xyz, dtype=np.float64)
    cand = np.flatnonzero((xyz[:, 2] > floor_z + clearance)
                          & (np.hypot(xyz[:, 0] - seed[0], xyz[:, 1] - seed[1]) <= max_r))
    if cand.size == 0:
        return cand
    pts = xyz[cand]
    voxel = 0.5 * tol if voxel is None else voxel
    key = np.floor(pts / voxel).astype(np.int64)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    cent = np.zeros((len(cnt), 3))
    np.add.at(cent, inv, pts)
    cent /= cnt[:, None]
    tree = cKDTree(cent)
    start = int(tree.query(seed)[1])
    seen = np.zeros(len(cent), dtype=bool)
    seen[start] = True
    frontier = np.array([start])
    while frontier.size:
        nbrs = tree.query_ball_point(cent[frontier], tol)
        nxt = np.unique(np.fromiter((j for lst in nbrs for j in lst), dtype=np.int64))
        nxt = nxt[~seen[nxt]]
        seen[nxt] = True
        frontier = nxt
    return cand[seen[inv]]


def min_area_rect(xy):
    from scipy.spatial import ConvexHull
    xy = np.asarray(xy, dtype=np.float64)
    try:
        hull = xy[ConvexHull(xy).vertices]
    except Exception:
        hull = xy
    best = None
    edges = np.roll(hull, -1, axis=0) - hull
    for ang in np.unique(np.round(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), 0.5 * np.pi), 9)):
        c, s = np.cos(ang), np.sin(ang)
        R = np.array([[c, -s], [s, c]])
        loc = hull @ R
        lo, hi = loc.min(axis=0), loc.max(axis=0)
        area = float(np.prod(hi - lo))
        if best is None or area < best[0]:
            best = (area, ang, lo, hi, R)
    _, ang, lo, hi, R = best
    center = R @ (0.5 * (lo + hi))
    ext = hi - lo
    return center, float(ang), (float(ext[0]), float(ext[1]))


def fit_yaw_box(pts, floor_z, margin=0.02, clearance=0.01, top_pct=99.9, trim=1.0):
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("need >= 3 points to fit a box")
    _, yaw, _ = min_area_rect(pts[:, :2])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    loc = pts[:, :2] @ R
    lo = np.percentile(loc, trim, axis=0) if trim > 0 else loc.min(axis=0)
    hi = np.percentile(loc, 100 - trim, axis=0) if trim > 0 else loc.max(axis=0)
    cxy = R @ (0.5 * (lo + hi))
    lx, ly = hi - lo
    z0 = float(floor_z) + clearance
    z1 = max(float(np.percentile(pts[:, 2], top_pct)) + 0.01, z0 + 0.01)
    return obb_from_yaw([cxy[0], cxy[1], 0.5 * (z0 + z1)], yaw,
                        [lx + 2 * margin, ly + 2 * margin, z1 - z0])


def volume_corners(volume):
    if volume["type"] == "prism_z":
        p = np.asarray(volume["polygon_xy"], dtype=np.float64)
        lo = np.column_stack([p, np.full(len(p), volume["z_min"])])
        hi = np.column_stack([p, np.full(len(p), volume["z_max"])])
        return np.vstack([lo, hi])
    if volume["type"] == "prism":
        p = np.asarray(volume["polygon"], dtype=np.float64)
        d0, d1 = (float(np.clip(d, -2.0, 2.0)) for d in volume["depth"])
        R = quat_wxyz_to_R(volume["quat_wxyz"])
        loc = np.vstack([np.column_stack([p, np.full(len(p), d0)]),
                         np.column_stack([p, np.full(len(p), d1)])])
        return loc @ R.T + np.asarray(volume["origin"], dtype=np.float64)
    R = quat_wxyz_to_R(volume["quat_wxyz"])
    h = 0.5 * np.asarray(volume["extents"], dtype=np.float64)
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return (signs * h) @ R.T + np.asarray(volume["center"], dtype=np.float64)


def volume_edges(volume):
    if volume["type"] in ("prism_z", "prism"):
        n = len(volume["polygon_xy" if volume["type"] == "prism_z" else "polygon"])
        e = [(i, (i + 1) % n) for i in range(n)]
        e += [(n + i, n + (i + 1) % n) for i in range(n)]
        e += [(i, n + i) for i in range(n)]
        return e
    return [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]


def point_stats(xyz):
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) == 0:
        return {"n_points": 0, "centroid": None, "aabb": None}
    return {"n_points": int(len(xyz)),
            "centroid": [float(v) for v in xyz.mean(axis=0)],
            "aabb": [[float(v) for v in xyz.min(axis=0)], [float(v) for v in xyz.max(axis=0)]]}


def make_volume_doc(name, volume, map_id, stats, frame_id="world", tool="segment_map_volume.py",
                    extra=None):
    doc = {
        "schema": schema_for(volume),
        "name": name,
        "frame_id": frame_id,
        "units": "m",
        "map": dict(map_id),
        "volume": volume,
        "stats": stats,
        "created": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool": tool,
    }
    if extra:
        doc.update(extra)
    validate_volume_doc(doc)
    return doc


def _validate_volume(v, where="volume", allow_exclude=True):
    if not isinstance(v, dict):
        raise ValueError("%s must be an object" % where)
    t = v.get("type")
    if t == "prism_z":
        poly = np.asarray(v.get("polygon_xy"), dtype=np.float64)
        if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
            raise ValueError("%s: prism_z.polygon_xy needs >= 3 [x, y] vertices" % where)
        if abs(_signed_area(poly)) < 1e-8:
            raise ValueError("%s: prism_z.polygon_xy is degenerate (zero area)" % where)
        if not float(v["z_min"]) < float(v["z_max"]):
            raise ValueError("%s: prism_z needs z_min < z_max" % where)
    elif t in ("obb", "prism"):
        q = np.asarray(v.get("quat_wxyz", []), dtype=np.float64)
        if q.shape != (4,) or abs(np.linalg.norm(q) - 1.0) > 1e-3:
            raise ValueError("%s: %s.quat_wxyz must be a unit quaternion [w, x, y, z]"
                             % (where, t))
        if t == "obb":
            if len(v.get("center", [])) != 3 or len(v.get("extents", [])) != 3:
                raise ValueError("%s: obb needs center[3] and extents[3]" % where)
            if min(v["extents"]) <= 0:
                raise ValueError("%s: obb.extents must be > 0" % where)
        else:
            if len(v.get("origin", [])) != 3:
                raise ValueError("%s: prism needs origin[3]" % where)
            poly = np.asarray(v.get("polygon"), dtype=np.float64)
            if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
                raise ValueError("%s: prism.polygon needs >= 3 [u, v] vertices" % where)
            if abs(_signed_area(poly)) < 1e-10:
                raise ValueError("%s: prism.polygon is degenerate (zero area)" % where)
            d = v.get("depth", [])
            if len(d) != 2 or not float(d[0]) < float(d[1]):
                raise ValueError("%s: prism.depth must be [dmin, dmax] with dmin < dmax" % where)
    else:
        raise ValueError("%s.type must be one of %s, got %r" % (where, VOLUME_TYPES, t))
    excl = v.get("exclude")
    if excl is not None:
        if not allow_exclude:
            raise ValueError("%s: nested exclude is not allowed" % where)
        if not isinstance(excl, list):
            raise ValueError("%s.exclude must be a list" % where)
        for i, e in enumerate(excl):
            _validate_volume(e, "%s.exclude[%d]" % (where, i), allow_exclude=False)


def validate_volume_doc(doc):
    if doc.get("schema") not in SCHEMAS:
        raise ValueError("schema %r not in %s" % (doc.get("schema"), SCHEMAS))
    if doc.get("units") != "m":
        raise ValueError("units must be 'm'")
    if not doc.get("frame_id"):
        raise ValueError("frame_id missing")
    m = doc.get("map") or {}
    if not (isinstance(m.get("sha256"), str) and len(m["sha256"]) == 64):
        raise ValueError("map.sha256 missing or malformed")
    v = doc.get("volume") or {}
    _validate_volume(v)
    if doc["schema"] == SCHEMA and schema_for(v) != SCHEMA:
        raise ValueError("schema %s cannot carry 'prism' or 'exclude' (needs %s)"
                         % (SCHEMA, SCHEMA_V2))
    return doc


def parse_polygon(text):
    pts = [[float(c) for c in p.split(",")] for p in text.replace(" ", "").split(";") if p]
    if any(len(p) != 2 for p in pts):
        raise ValueError("polygon must be 'x,y;x,y;...'")
    return pts


def segment_dirname(name, stamp=None):
    stamp = stamp or datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or "object"
    return "%s__%s" % (stamp, safe)


def write_segment(out_root, doc, xyz, rgb=None, normals=None):
    out_root = os.path.expanduser(out_root)
    os.makedirs(out_root, exist_ok=True)
    base = os.path.join(out_root, segment_dirname(doc["name"]))
    final, k = base, 1
    while os.path.exists(final):
        k += 1
        final = "%s_%d" % (base, k)
    tmp = final + ".part"
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    with open(os.path.join(tmp, VOLUME_FILE), "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    if len(xyz):
        write_points_laz(os.path.join(tmp, POINTS_FILE), xyz, rgb, normals, doc["frame_id"])
    write_sums(tmp)
    os.replace(tmp, final)
    return final


def write_sums(seg_dir):
    names = sorted(n for n in os.listdir(seg_dir) if n != SUMS_FILE)
    with open(os.path.join(seg_dir, SUMS_FILE), "w") as f:
        for n in names:
            f.write("%s  %s\n" % (sha256_of(os.path.join(seg_dir, n)), n))


def verify_sums(seg_dir):
    path = os.path.join(seg_dir, SUMS_FILE)
    if not os.path.exists(path):
        raise ValueError("%s missing" % path)
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            sha, name = line.split(None, 1)
            name = name.strip().lstrip("*")
            if os.path.basename(name) != name:
                raise ValueError("SHA256SUMS entry %r is not a plain filename" % name)
            fp = os.path.join(seg_dir, name)
            if not os.path.exists(fp) or sha256_of(fp) != sha:
                raise ValueError("checksum mismatch: %s" % name)


def load_segment(seg_dir):
    verify_sums(seg_dir)
    with open(os.path.join(seg_dir, VOLUME_FILE)) as f:
        doc = json.load(f)
    return validate_volume_doc(doc)


def is_remote_dest(dest):
    if dest.startswith(("/", "./", "../", "~")):
        return False
    head, sep, _ = dest.partition(":")
    return bool(sep) and "/" not in head and head != ""


def _remote_rel(path):
    if path in ("~", "~/"):
        return "."
    if path.startswith("~/"):
        return path[2:]
    return path


def send_segment(seg_dir, dest, ssh_opts=(), run=subprocess.check_call):
    import shlex
    seg_dir = os.path.abspath(seg_dir.rstrip("/"))
    name = os.path.basename(seg_dir)
    if not is_remote_dest(dest):
        root = os.path.abspath(os.path.expanduser(dest))
        inc = os.path.join(root, INCOMING, name)
        final = os.path.join(root, name)
        if os.path.exists(final):
            raise FileExistsError(final)
        if os.path.exists(inc):
            shutil.rmtree(inc)
        os.makedirs(os.path.dirname(inc), exist_ok=True)
        shutil.copytree(seg_dir, inc)
        os.rename(inc, final)
        return final

    host, _, rpath = dest.partition(":")
    root = _remote_rel(rpath.rstrip("/") or "~")
    cmd = ["rsync", "-a", "--partial", "--delay-updates", "--timeout=60"]
    if ssh_opts:
        cmd += ["-e", " ".join(["ssh"] + [shlex.quote(o) for o in ssh_opts])]
    run(cmd + [seg_dir, "%s:%s/" % (host, root)])
    return "%s:%s/%s" % (host, root, name)
