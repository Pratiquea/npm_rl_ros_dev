from collections import defaultdict, deque

import numpy as np
import cv2

from spot_calib import calib_lib as cl


# ------------------------------------------------------------------ messages
def _quat_xyzw_msg_to_R(q):
    return cl.quat_wxyz_to_rotmat([q.w, q.x, q.y, q.z])


def pose_msg_to_se3(msg):
    if hasattr(msg, "transform"):
        t, q = msg.transform.translation, msg.transform.rotation
    elif hasattr(msg.pose, "pose"):          # nav_msgs/Odometry
        t, q = msg.pose.pose.position, msg.pose.pose.orientation
    else:                                    # geometry_msgs/PoseStamped
        t, q = msg.pose.position, msg.pose.orientation
    return cl.make_se3(_quat_xyzw_msg_to_R(q), [t.x, t.y, t.z])


def image_msg_to_gray(msg):
    if hasattr(msg, "format"):               # CompressedImage
        buf = np.frombuffer(msg.data, np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    enc = msg.encoding.lower()
    data = np.frombuffer(msg.data, np.uint8)
    if enc in ("mono8", "8uc1"):
        img = data.reshape(msg.height, msg.step)[:, :msg.width]
        return np.ascontiguousarray(img)
    if enc in ("rgb8", "bgr8", "8uc3"):
        img = data.reshape(msg.height, msg.step)[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
        code = cv2.COLOR_RGB2GRAY if enc == "rgb8" else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(img, code)
    if enc in ("rgba8", "bgra8"):
        img = data.reshape(msg.height, msg.step)[:, :msg.width * 4].reshape(msg.height, msg.width, 4)
        code = cv2.COLOR_RGBA2GRAY if enc == "rgba8" else cv2.COLOR_BGRA2GRAY
        return cv2.cvtColor(img, code)
    if enc in ("yuv422", "uyvy"):
        img = data.reshape(msg.height, msg.step)[:, :msg.width * 2].reshape(msg.height, msg.width, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2GRAY_UYVY)
    if enc in ("yuyv", "yuv422_yuy2"):
        img = data.reshape(msg.height, msg.step)[:, :msg.width * 2].reshape(msg.height, msg.width, 2)
        return cv2.cvtColor(img, cv2.COLOR_YUV2GRAY_YUY2)
    raise ValueError("unsupported image encoding %r" % msg.encoding)


def camera_model(info_msg, mode="auto", image_topic=""):
    if mode == "auto":
        mode = "rect" if "rect" in image_topic else "raw"
    if mode == "rect":
        P = np.asarray(info_msg.P, float).reshape(3, 4)
        return P[:3, :3].copy(), np.zeros(5), mode
    K = np.asarray(info_msg.K, float).reshape(3, 3)
    D = np.asarray(info_msg.D, float).reshape(-1)
    model = (info_msg.distortion_model or "plumb_bob").lower()
    if model not in ("plumb_bob", "rational_polynomial", "inverse_brown_conrady",
                     "brown_conrady", ""):
        raise ValueError("distortion model %r is not supported by cv2.projectPoints; "
                         "use the rectified image (--camera_model rect)" % model)
    if D.size == 0:
        D = np.zeros(5)
    return K, D, mode


def static_edges(bag, topics=("/tf_static",)):
    edges = {}
    for _, msg, _ in bag.read_messages(topics=list(topics)):
        for tr in msg.transforms:
            edges[(tr.header.frame_id.lstrip("/"), tr.child_frame_id.lstrip("/"))] = pose_msg_to_se3(tr)
    return edges


def chain(edges, parent, child):
    parent, child = parent.lstrip("/"), child.lstrip("/")
    if parent == child:
        return np.eye(4)
    adj = defaultdict(list)
    for (p, c), T in edges.items():
        adj[p].append((c, T))                    
        adj[c].append((p, cl.se3_inv(T)))        
    seen = {parent: np.eye(4)}
    q = deque([parent])
    while q:
        f = q.popleft()
        for nxt, T in adj[f]:
            if nxt not in seen:
                seen[nxt] = seen[f] @ T
                if nxt == child:
                    return seen[nxt]
                q.append(nxt)
    return None


def read_pose_stream(bag, topic):
    ts, Ps, frame, child = [], [], "", ""
    for _, msg, _ in bag.read_messages(topics=[topic]):
        ts.append(msg.header.stamp.to_sec())
        Ps.append(pose_msg_to_se3(msg))
        frame = msg.header.frame_id
        child = getattr(msg, "child_frame_id", child)
    if not ts:
        return np.zeros(0), np.zeros((0, 4, 4)), frame, child
    ts = np.asarray(ts)
    order = np.argsort(ts, kind="stable")
    ts, Ps = ts[order], np.asarray(Ps)[order]
    keep = np.r_[True, np.diff(ts) > 0]
    return ts[keep], Ps[keep], frame, child


class MultiBag(object):

    def __init__(self, paths):
        import rosbag
        bags = [rosbag.Bag(p, "r") for p in paths]
        order = sorted(range(len(bags)), key=lambda i: bags[i].get_start_time())
        self.paths = [list(paths)[i] for i in order]
        self.bags = [bags[i] for i in order]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        for b in self.bags:
            b.close()

    def read_messages(self, topics=None):
        for b in self.bags:
            for item in b.read_messages(topics=topics):
                yield item

    def get_start_time(self):
        return min(b.get_start_time() for b in self.bags)

    def get_end_time(self):
        return max(b.get_end_time() for b in self.bags)

    def get_type_and_topic_info(self):
        merged = {}
        first = None
        for b in self.bags:
            info = b.get_type_and_topic_info()
            first = first or info
            for t, ti in info.topics.items():
                if t in merged:
                    merged[t] = ti._replace(message_count=merged[t].message_count + ti.message_count)
                else:
                    merged[t] = ti
        return first._replace(topics=merged)
