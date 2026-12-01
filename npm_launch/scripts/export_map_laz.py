#!/usr/bin/python3
"""
export_map_laz exports the RTAB-Map dense cloud to LAZ in the `world` frame and
publishes it into a directory that map_http_server.py serves read-only.

    rosrun npm_launch export_map_laz.py                      # one shot, newest db in ~/.ros
    rosrun npm_launch export_map_laz.py --db ~/.ros/x.db      # one shot, named db
    rosrun npm_launch export_map_laz.py --ros                 # node: ~export (std_srvs/Trigger)
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import zlib

import numpy as np

LOCAL_WKT = (
    'LOCAL_CS["npm_rl_ws world (goal at origin)",'
    'LOCAL_DATUM["npm_rl_ws mocap world",0],'
    'UNIT["metre",1.0],'
    'AXIS["X",EAST],AXIS["Y",NORTH],AXIS["Z",UP]]'
)
VLR_USER_ID = "NPM_RL_WS"
VLR_RECORD_ID = 1


def log_info(msg):
    print(msg, flush=True)


def log_warn(msg):
    print("WARN: " + msg, file=sys.stderr, flush=True)



def newest_db(db_dir):
    db_dir = os.path.expanduser(db_dir)
    cands = [os.path.join(db_dir, f) for f in os.listdir(db_dir) if f.endswith(".db")]
    if not cands:
        raise RuntimeError("no *.db found in %s" % db_dir)
    return max(cands, key=os.path.getmtime)


def snapshot_db(db, dest):
    src = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        dst = sqlite3.connect(dest)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()


def _se3(rowmajor_3x4):
    T = np.eye(4)
    T[:3, :4] = np.asarray(rowmajor_3x4, dtype=np.float64)
    return T


def world_alignment(db):
    conn = sqlite3.connect("file:%s?mode=ro" % db, uri=True)
    try:
        ids_blob, poses_blob = conn.execute(
            "select opt_ids, opt_poses from Admin").fetchone()
        nodes = dict(conn.execute("select id, pose from Node").fetchall())
    finally:
        conn.close()

    if not ids_blob or not poses_blob:
        return None, {"note": "db holds no optimised poses"}

    opt_ids = np.frombuffer(zlib.decompress(ids_blob), dtype=np.int32)
    opt_poses = np.frombuffer(
        zlib.decompress(poses_blob), dtype=np.float32).reshape(-1, 3, 4)

    corrections, residual_t, residual_r = [], [], []
    for k, node_id in enumerate(opt_ids):
        node_id = int(node_id)
        if node_id not in nodes or nodes[node_id] is None:
            continue
        odom = np.frombuffer(nodes[node_id], dtype=np.float32).reshape(3, 4)
        corr = _se3(opt_poses[k]) @ np.linalg.inv(_se3(odom))
        corrections.append((node_id, corr))
        residual_t.append(np.linalg.norm(corr[:3, 3]))
        cos = (np.trace(corr[:3, :3]) - 1.0) / 2.0
        residual_r.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    if not corrections:
        return None, {"note": "no node matched an optimised pose"}

    # rtabmap defines its published map->odom TF by the newest node; match that.
    newest_id, newest_corr = max(corrections, key=lambda kv: kv[0])
    stats = {
        "source": "db Admin.opt_poses vs Node.pose",
        "reference_node_id": newest_id,
        "nodes_compared": len(corrections),
        "max_node_residual_mm": float(np.max(residual_t) * 1e3),
        "max_node_residual_deg": float(np.max(residual_r)),
    }
    return np.linalg.inv(newest_corr), stats



def find_export_tool():
    tool = shutil.which("rtabmap-export")
    if tool:
        return tool
    guess = os.path.expanduser("~/npm_rl_ws/devel/bin/rtabmap-export")
    if os.path.exists(guess):
        return guess
    raise RuntimeError("rtabmap-export not on PATH; source the workspace's devel/setup.bash")


def export_cloud(tool, db, out_dir, args):
    stem = "export"
    cmd = [
        tool, "--cloud",
        "--output", stem,
        "--output_dir", out_dir,
        "--opt", "0" if args.optimized else "3",
        "--max_range", str(args.max_range),
        "--min_range", str(args.min_range),
        "--decimation", str(args.decimation),
        "--voxel", str(args.voxel),
        "--noise_radius", str(args.noise_radius),
        "--noise_k", str(args.noise_k),
    ]
    if args.ba:
        cmd.append("--ba")
    cmd.append(db)

    
    env = dict(os.environ)
    extra = [os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(tool))), "lib"),
             "/opt/ros/noetic/lib",
             "/opt/ros/noetic/lib/x86_64-linux-gnu"]
    env["LD_LIBRARY_PATH"] = ":".join(
        [p for p in [env.get("LD_LIBRARY_PATH", "")] + extra if p])

    log_info("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    if proc.returncode != 0:
        raise RuntimeError("rtabmap-export failed (%d):\n%s" % (proc.returncode, proc.stdout))

    ply = os.path.join(out_dir, stem + "_cloud.ply")
    if not os.path.exists(ply):
        raise RuntimeError("rtabmap-export wrote no cloud:\n%s" % proc.stdout)
    return ply, proc.stdout



_PLY_NP = {
    "float": np.float32, "float32": np.float32,
    "double": np.float64, "float64": np.float64,
    "uchar": np.uint8, "uint8": np.uint8, "char": np.int8, "int8": np.int8,
    "ushort": np.uint16, "uint16": np.uint16, "short": np.int16, "int16": np.int16,
    "uint": np.uint32, "uint32": np.uint32, "int": np.int32, "int32": np.int32,
}


def read_ply_vertices(path):
    with open(path, "rb") as fh:
        if fh.readline().strip() != b"ply":
            raise RuntimeError("%s is not a PLY file" % path)
        fmt, count, fields, in_vertex = None, None, [], False
        while True:
            line = fh.readline()
            if not line:
                raise RuntimeError("truncated PLY header in %s" % path)
            tok = line.decode("ascii", "replace").split()
            if not tok:
                continue
            if tok[0] == "format":
                fmt = tok[1]
            elif tok[0] == "element":
                in_vertex = tok[1] == "vertex"
                if in_vertex:
                    count = int(tok[2])
            elif tok[0] == "property" and in_vertex:
                if tok[1] == "list":
                    raise RuntimeError("list property in vertex element is unsupported")
                fields.append((tok[2], _PLY_NP[tok[1]]))
            elif tok[0] == "end_header":
                break
        if fmt != "binary_little_endian":
            raise RuntimeError("expected binary_little_endian PLY, got %s" % fmt)

        dtype = np.dtype([(name, np_type) for name, np_type in fields])
        data = np.frombuffer(fh.read(count * dtype.itemsize), dtype=dtype, count=count)

    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
    rgb = None
    if all(c in data.dtype.names for c in ("red", "green", "blue")):
        rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1)
    normals = None
    if all(c in data.dtype.names for c in ("nx", "ny", "nz")):
        normals = np.stack([data["nx"], data["ny"], data["nz"]], axis=1).astype(np.float32)
    return xyz, rgb, normals



def write_laz(path, xyz, rgb, normals, frame, with_normals):
    import laspy
    from laspy.vlrs.known import WktCoordinateSystemVlr

    header = laspy.LasHeader(version="1.4", point_format=7)
    header.scales = np.array([0.001, 0.001, 0.001])
    header.offsets = np.floor(xyz.min(axis=0))
    header.global_encoding.wkt = True
    header.vlrs.append(WktCoordinateSystemVlr(LOCAL_WKT))
    header.vlrs.append(laspy.VLR(
        user_id=VLR_USER_ID, record_id=VLR_RECORD_ID,
        description="npm_rl_ws frame",
        record_data=json.dumps({"frame_id": frame}).encode("utf-8")))

    if with_normals and normals is not None:
        for axis in ("NormalX", "NormalY", "NormalZ"):
            header.add_extra_dim(laspy.ExtraBytesParams(
                name=axis, type=np.float32, description="unit normal, %s frame" % frame))

    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if rgb is not None:
        las.red = rgb[:, 0].astype(np.uint16) * 257
        las.green = rgb[:, 1].astype(np.uint16) * 257
        las.blue = rgb[:, 2].astype(np.uint16) * 257
        gray = (0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2])
        las.intensity = (gray * 257.0).astype(np.uint16)
    if with_normals and normals is not None:
        las.NormalX, las.NormalY, las.NormalZ = normals[:, 0], normals[:, 1], normals[:, 2]

    las.write(path, do_compress=True, laz_backend=laspy.LazBackend.Lazrs)



def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path, data_bytes):
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(data_bytes)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def relink_atomic(link_path, target_name):
    tmp = link_path + ".part"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(target_name, tmp)
    os.replace(tmp, link_path)


def prune(export_dir, keep):
    stems = sorted({f.split(".")[0] for f in os.listdir(export_dir)
                    if f.endswith(".laz") and not f.startswith("latest")})
    for stem in stems[:max(0, len(stems) - keep)]:
        for suffix in (".laz", ".laz.sha256", ".json"):
            victim = os.path.join(export_dir, stem + suffix)
            if os.path.exists(victim):
                os.remove(victim)
        log_info("pruned %s" % stem)


def write_index(export_dir):
    entries = []
    for name in sorted(os.listdir(export_dir)):
        if not name.endswith(".json") or name.startswith("latest"):
            continue
        with open(os.path.join(export_dir, name)) as fh:
            try:
                entries.append(json.load(fh))
            except ValueError:
                continue
    write_atomic(os.path.join(export_dir, "index.json"),
                 json.dumps({"exports": entries}, indent=2).encode("utf-8"))



def run_export(args):
    export_dir = os.path.expanduser(args.export_dir)
    os.makedirs(export_dir, exist_ok=True)

    db = os.path.expanduser(args.db) if args.db else newest_db(args.db_dir)
    if not os.path.exists(db):
        raise RuntimeError("db not found: %s" % db)
    log_info("source db: %s (mtime %s)" % (
        db, datetime.datetime.fromtimestamp(os.path.getmtime(db)).isoformat(timespec="seconds")))

    started = datetime.datetime.now()
    stamp = started.strftime("%Y%m%dT%H%M%S")
    stem = "%s__%s" % (stamp, os.path.splitext(os.path.basename(db))[0])

    work = tempfile.mkdtemp(prefix="npm_map_export_")
    try:
        snap = os.path.join(work, "snapshot.db")
        snapshot_db(db, snap)

        transform, align = world_alignment(snap)
        align = dict(align or {})
        if args.optimized:
            spread_mm = align.get("max_node_residual_mm", 0.0)
            spread_deg = align.get("max_node_residual_deg", 0.0)
            if transform is None:
                raise RuntimeError("--optimized needs optimised poses: %s" % align.get("note"))
            if (spread_mm > args.max_residual_mm or spread_deg > args.max_residual_deg) \
                    and not args.force:
                raise RuntimeError(
                    "graph deviates from mocap by up to %.1f mm / %.3f deg, so no single "
                    "rigid world<-map transform is correct. Drop --optimized (exports from "
                    "odometry poses, exact in `world`), or pass --force to accept the "
                    "approximation." % (spread_mm, spread_deg))
            align["mode"] = "optimised graph, single rigid world<-map correction"
            align["applied_transform_world_from_map"] = transform.tolist()
        else:
            align["mode"] = "odometry poses (rtabmap-export --opt 3); native `world`, no transform"
            align["applied_transform_world_from_map"] = np.eye(4).tolist()

        ply, tool_log = export_cloud(find_export_tool(), snap, work, args)
        xyz, rgb, normals = read_ply_vertices(ply)
        if xyz.shape[0] == 0:
            raise RuntimeError("exported cloud is empty")

        if args.optimized:
            xyz = (transform[:3, :3] @ xyz.T).T + transform[:3, 3]
            if normals is not None:
                normals = (transform[:3, :3] @ normals.T).T.astype(np.float32)

        laz_tmp = os.path.join(work, stem + ".laz")
        write_laz(laz_tmp, xyz, rgb, normals, args.frame, args.with_normals)

        digest = sha256_of(laz_tmp)
        lo, hi = xyz.min(axis=0), xyz.max(axis=0)
        meta = {
            "stem": stem,
            "file": stem + ".laz",
            "sha256": digest,
            "frame_id": args.frame,
            "crs": "none (local engineering WKT)",
            "point_count": int(xyz.shape[0]),
            "has_rgb": rgb is not None,
            "has_normals": bool(args.with_normals and normals is not None),
            "bbox_min": [float(v) for v in lo],
            "bbox_max": [float(v) for v in hi],
            "extent": [float(v) for v in (hi - lo)],
            "voxel": args.voxel,
            "max_range": args.max_range,
            "min_range": args.min_range,
            "decimation": args.decimation,
            "bundle_adjustment": bool(args.ba),
            "source_db": db,
            "source_db_mtime": datetime.datetime.fromtimestamp(
                os.path.getmtime(db)).isoformat(timespec="seconds"),
            "rtabmap_db_version": sqlite3.connect(
                "file:%s?mode=ro" % snap, uri=True).execute(
                    "select version from Admin").fetchone()[0],
            "exported_at": started.isoformat(timespec="seconds"),
            "export_seconds": round((datetime.datetime.now() - started).total_seconds(), 2),
            "laz_bytes": os.path.getsize(laz_tmp),
            "world_alignment": align,
        }

        final_laz = os.path.join(export_dir, stem + ".laz")
        with open(laz_tmp, "rb") as fh:
            write_atomic(final_laz, fh.read())
        write_atomic(final_laz + ".sha256", ("%s  %s.laz\n" % (digest, stem)).encode())
        write_atomic(os.path.join(export_dir, stem + ".json"),
                     json.dumps(meta, indent=2).encode("utf-8"))

        relink_atomic(os.path.join(export_dir, "latest.laz"), stem + ".laz")
        relink_atomic(os.path.join(export_dir, "latest.laz.sha256"), stem + ".laz.sha256")
        relink_atomic(os.path.join(export_dir, "latest.json"), stem + ".json")

        prune(export_dir, args.retention)
        write_index(export_dir)

        log_info("wrote %s  (%d points, %.1f MB, extent %.2f x %.2f x %.2f m)" % (
            final_laz, meta["point_count"], meta["laz_bytes"] / 1e6, *meta["extent"]))
        if tool_log and args.verbose:
            log_info(tool_log)
        return final_laz, meta
    finally:
        shutil.rmtree(work, ignore_errors=True)



def run_node(args):
    import rospy
    from std_srvs.srv import Trigger, TriggerResponse
    from std_msgs.msg import String

    rospy.init_node("map_laz_export")
    for name in ("db", "db_dir", "export_dir", "frame", "voxel", "max_range",
                 "decimation", "retention"):
        if rospy.has_param("~" + name):
            setattr(args, name, rospy.get_param("~" + name))
    args.voxel = float(args.voxel)
    args.max_range = float(args.max_range)
    args.decimation = int(args.decimation)
    args.retention = int(args.retention)

    latest_pub = rospy.Publisher("~latest", String, queue_size=1, latch=True)

    def handle(_req):
        try:
            path, meta = run_export(args)
        except Exception as exc:                                  
            rospy.logerr("map export failed: %s", exc)
            return TriggerResponse(success=False, message=str(exc))
        latest_pub.publish(String(data=json.dumps(meta)))
        rospy.loginfo("map exported: %s (%d points)", path, meta["point_count"])
        return TriggerResponse(success=True, message=path)

    rospy.Service("~export", Trigger, handle)
    rospy.loginfo("map_laz_export ready: call %s", rospy.resolve_name("~export"))
    if args.export_on_start:
        handle(None)
    rospy.spin()


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", default=None, help="db to export (default: newest in --db-dir)")
    p.add_argument("--db-dir", default="~/.ros", help="where to look for the newest *.db")
    p.add_argument("--export-dir", default="~/npm_map_exports",
                   help="published directory; map_http_server.py serves exactly this")
    p.add_argument("--frame", default="world", help="frame recorded in the sidecar and VLR")
    p.add_argument("--voxel", type=float, default=0.01)
    p.add_argument("--max-range", type=float, default=0.0,
                   help="0 = unlimited. rtabmap-export's own default is 4 m")
    p.add_argument("--min-range", type=float, default=0.0)
    p.add_argument("--decimation", type=int, default=1)
    p.add_argument("--noise-radius", type=float, default=0.0,
                   help="0 = off. Non-zero currently crashes rtabmap-export (PCL assertion)")
    p.add_argument("--noise-k", type=int, default=0)
    p.add_argument("--with-normals", action="store_true",
                   help="add NormalX/Y/Z extra dims (bigger file; many readers ignore them)")
    p.add_argument("--optimized", action="store_true",
                   help="assemble the optimised graph and apply one rigid world<-map "
                        "correction (approximate; see the module docstring)")
    p.add_argument("--max-residual-mm", type=float, default=10.0)
    p.add_argument("--max-residual-deg", type=float, default=0.5)
    p.add_argument("--force", action="store_true",
                   help="accept the rigid approximation past --max-residual-*")
    p.add_argument("--ba", action="store_true", help="global bundle adjustment first (slow)")
    p.add_argument("--retention", type=int, default=10)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--ros", action="store_true",
                   help="run as a node exposing ~export (std_srvs/Trigger)")
    p.add_argument("--export-on-start", action="store_true",
                   help="with --ros, export once at startup")
    return p


def strip_ros_args(argv):
    return [a for a in argv if ":=" not in a]


def main(argv):
    args = build_parser().parse_args(strip_ros_args(argv))
    if args.ros:
        run_node(args)
        return 0
    try:
        run_export(args)
    except Exception as exc:                                      
        log_warn(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
