#!/usr/bin/env python3
"""RViz views of a closed object model: scanned vs added faces (library).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from map_segment_lib import quat_wxyz_to_R

ADDED_RGB = (0.30, 0.30, 0.30)
HEAT_ADDED_RGB = (0.15, 0.35, 1.00)
HEAT_NEAR, HEAT_FAR = 0.01, 0.04
LABELS_FILE = "mesh_labels.npz"


def wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]])


def heat_colors(dist, added):
    d = np.clip((np.asarray(dist, dtype=np.float64) - HEAT_NEAR) / (HEAT_FAR - HEAT_NEAR), 0, 1)
    rgb = np.column_stack([np.clip(2 * d, 0, 1) * 0.9 + 0.1, 0.85 * np.clip(2 - 2 * d, 0, 1),
                           np.full(len(d), 0.1)])
    near = np.asarray(dist) <= HEAT_NEAR
    rgb[near] = (0.1, 0.8, 0.2)
    rgb[np.asarray(added, dtype=bool)] = HEAT_ADDED_RGB
    return rgb


def write_labels(path, V, F, added, rgb, dist, shell_world=None):
    np.savez_compressed(path, V=np.asarray(V, dtype=np.float32), F=np.asarray(F, dtype=np.int32),
                        added=np.asarray(added, dtype=bool), rgb=np.asarray(rgb, dtype=np.uint8),
                        dist=np.asarray(dist, dtype=np.float32),
                        shell_world=np.zeros((0, 3), np.float32) if shell_world is None
                        else np.asarray(shell_world, dtype=np.float32))


def load_pose(model_dir):
    with open(os.path.join(model_dir, "init_pose.json")) as f:
        init = json.load(f)
    return (np.asarray(init["xyz"], dtype=np.float64),
            np.asarray(init["quat_wxyz"], dtype=np.float64), init.get("frame_id", "world"))


def model_faces(model_dir):
    with np.load(os.path.join(model_dir, LABELS_FILE)) as z:
        V, F = z["V"].astype(np.float64), z["F"].astype(np.int64)
        added, rgb, dist = z["added"], z["rgb"], z["dist"]
        shell = z["shell_world"].astype(np.float64) if "shell_world" in z.files else None
    t, q, frame = load_pose(model_dir)
    R = quat_wxyz_to_R(q)
    tri = V[F] @ R.T + t
    model_rgb = rgb.astype(np.float64) / 255.0
    model_rgb[added] = ADDED_RGB
    samples = None
    npz = os.path.join(model_dir, "object.npz")
    if os.path.exists(npz):
        with np.load(npz) as z:
            m = z["mask"]
            samples = (z["pts_norm"][m] * z["scale"] + z["centroid"]) @ R.T + t
    return {"tri_world": tri, "model_rgb": model_rgb, "heat_rgb": heat_colors(dist, added),
            "added": added.astype(bool), "frame": frame, "samples_world": samples,
            "shell_world": shell}


def _tri_marker(tri, rgb, frame, stamp, ns):
    from geometry_msgs.msg import Point
    from std_msgs.msg import ColorRGBA
    from visualization_msgs.msg import Marker
    m = Marker(ns=ns, id=0, type=Marker.TRIANGLE_LIST, action=Marker.ADD)
    m.header.frame_id = frame
    m.header.stamp = stamp
    m.pose.orientation.w = 1.0
    m.scale.x = m.scale.y = m.scale.z = 1.0
    m.color.a = 1.0
    m.points = [Point(*p) for p in tri.reshape(-1, 3).tolist()]
    cols = [ColorRGBA(float(c[0]), float(c[1]), float(c[2]), 1.0) for c in rgb]
    m.colors = [c for c in cols for _ in range(3)]
    return m


def _sphere_marker(pts, frame, stamp):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker
    m = Marker(ns="npm_segment_samples", id=0, type=Marker.SPHERE_LIST, action=Marker.ADD)
    m.header.frame_id = frame
    m.header.stamp = stamp
    m.pose.orientation.w = 1.0
    m.scale.x = m.scale.y = m.scale.z = 0.015
    m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.0, 1.0, 1.0
    m.points = [Point(*p) for p in np.asarray(pts).tolist()]
    return m


class ModelPublisher(object):

    def __init__(self):
        import rospy
        from visualization_msgs.msg import Marker
        self.pub_mesh = rospy.Publisher("/npm/segment/mesh", Marker, queue_size=1, latch=True)
        self.pub_model = rospy.Publisher("/npm/segment/model", Marker, queue_size=1, latch=True)
        self.pub_samples = rospy.Publisher("/npm/segment/samples", Marker, queue_size=1,
                                           latch=True)
        from sensor_msgs.msg import PointCloud2
        self.pub_points = rospy.Publisher("/npm/segment/points", PointCloud2, queue_size=1,
                                          latch=True)

    def publish(self, model_dir):
        import rospy
        v = model_faces(model_dir)
        stamp = rospy.Time.now()
        self.pub_mesh.publish(_tri_marker(v["tri_world"], v["heat_rgb"], v["frame"], stamp,
                                          "npm_segment_mesh"))
        self.pub_model.publish(_tri_marker(v["tri_world"], v["model_rgb"], v["frame"], stamp,
                                           "npm_segment_model"))
        if v["samples_world"] is not None:
            self.pub_samples.publish(_sphere_marker(v["samples_world"], v["frame"], stamp))
        if v["shell_world"] is not None and len(v["shell_world"]):
            from sensor_msgs import point_cloud2
            from std_msgs.msg import Header
            hdr = Header(stamp=stamp, frame_id=v["frame"])
            self.pub_points.publish(point_cloud2.create_cloud_xyz32(
                hdr, v["shell_world"].astype(np.float32).tolist()))
        return v
