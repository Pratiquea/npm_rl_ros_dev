#!/usr/bin/python3
import collections
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time

import rospy
import tf2_ros
from octomap_msgs.srv import GetOctomap
from rtabmap_msgs.msg import Info
from std_msgs.msg import String
from std_srvs.srv import Empty

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import export_map_laz


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def octree_node_count(data):
    count = 1 if data else 0
    for byte in data:
        for shift in (0, 2, 4, 6):
            if (byte >> shift) & 0x3:
                count += 1
    return count


def write_bt(path, octomap):
    data = bytes(bytearray((b + 256) % 256 for b in octomap.data))
    header = ("# Octomap OcTree binary file\nid OcTree\nsize %d\nres %f\ndata\n" % (
        octree_node_count(data), octomap.resolution)).encode()
    tmp = path + ".part"
    with open(tmp, "wb") as fh:
        fh.write(header)
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class MappingSession(object):
    def __init__(self):
        self.mode = rospy.get_param("~mode", "live")
        self.world = rospy.get_param("~world_frame", "world")
        self.mocap_body = rospy.get_param("~mocap_body_frame", "spot_body_mocap")
        self.arm_distance = float(rospy.get_param("~arm_distance", 0.5))
        self.still_hold = float(rospy.get_param("~still_hold", 2.0))
        self.still_v = float(rospy.get_param("~still_v", 0.02))
        self.still_w = float(rospy.get_param("~still_w", 0.02))
        self.require_path_done = bool(rospy.get_param("~require_path_done", self.mode == "live"))
        self.bag_end_requires_still = bool(rospy.get_param("~bag_end_requires_still", False))
        self.clock_stall = float(rospy.get_param("~clock_stall", 2.0))
        self.drain_timeout = float(rospy.get_param("~drain_timeout", 10.0))
        self.rtabmap_ns = rospy.get_param("~rtabmap_ns", "/rtabmap").rstrip("/")
        self.db_path = os.path.expanduser(rospy.get_param("~database_path"))
        self.session_root = os.path.expanduser(
            rospy.get_param("~session_root", "~/.ros/npm_sessions"))
        self.save_octomap = bool(rospy.get_param("~save_octomap", True))
        self.export_dir = os.path.expanduser(rospy.get_param("~export_dir", "~/npm_map_exports"))
        self.export_voxel = float(rospy.get_param("~export_voxel", 0.01))
        self.export_retention = int(rospy.get_param("~export_retention", 10))
        self.push = bool(rospy.get_param("~push", False))
        self.push_host = rospy.get_param("~push_host", "")
        self.push_user = rospy.get_param("~push_user", "")
        self.push_dir = rospy.get_param("~push_dir", ".")
        self.push_key = os.path.expanduser(rospy.get_param("~push_key", "~/.ssh/npm_map_push"))
        self.push_retries = int(rospy.get_param("~push_retries", 3))
        self.push_io_timeout = int(rospy.get_param("~push_io_timeout", 60))
        # AUTO_SEGMENT (wiki/15): segment + close + activate the orbited object, on this PC
        self.auto_segment = bool(rospy.get_param("~auto_segment", False))
        self.object_frame = rospy.get_param("~object_frame", "object_link")
        self.object_body_frame = rospy.get_param("~object_body_frame", "")
        self.object_calib = os.path.expanduser(rospy.get_param("~object_calib", ""))
        self.object_name = rospy.get_param("~object_name", "object")
        self.object_profile = os.path.expanduser(rospy.get_param("~object_profile", ""))
        self.close_shape = rospy.get_param("~close_shape", "general")
        self.segments_dir = os.path.expanduser(
            rospy.get_param("~segments_dir", os.path.join(self.export_dir, "segments")))
        self.models_dir = os.path.expanduser(rospy.get_param("~models_dir", "~/npm_object_models"))
        self.activate_model = bool(rospy.get_param("~activate_model", True))
        self.pose_period = float(rospy.get_param("~object_pose_period", 0.1))
        self.max_spread_m = float(rospy.get_param("~object_max_spread_m", 0.01))
        self.max_spread_deg = float(rospy.get_param("~object_max_spread_deg", 1.0))
        self.normalize_python = rospy.get_param("~normalize_python", "")
        self.object_samples = collections.deque(maxlen=50000)
        self.body_samples = collections.deque(maxlen=50000)
        self.viz = None
        if self.auto_segment:
            import segment_viz
            self.viz = segment_viz.ModelPublisher()

        self.session_id = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self.status = {"session_id": self.session_id, "mode": self.mode, "state": "WAIT_ARM",
                       "history": []}
        self.status_pub = rospy.Publisher("/npm/map/session_status", String, queue_size=1,
                                          latch=True)

        self.tf = tf2_ros.Buffer(rospy.Duration(30.0))
        self.listener = tf2_ros.TransformListener(self.tf)
        self.samples = collections.deque(maxlen=4000)
        self.origin = None
        self.armed = False
        self.path_state = None
        self.info_stamp = None
        self.clock_wall = (time.time(), rospy.Time.now())
        self.lock = threading.Lock()

        rospy.Subscriber("/npm/path/status", String, self._on_path_status, queue_size=1)
        rospy.Subscriber(self.rtabmap_ns + "/info", Info, self._on_info, queue_size=5)
        self._publish("WAIT_ARM", message="waiting for the robot to move %.2f m" % self.arm_distance)

    def _publish(self, state, **extra):
        self.status["state"] = state
        self.status.update(extra)
        self.status["history"].append({"state": state, "wall": time.time(),
                                       "ros": rospy.Time.now().to_sec()})
        rospy.loginfo("mapping_session: %s %s", state, extra.get("message", ""))
        self.status_pub.publish(String(data=json.dumps(self.status)))

    def _on_path_status(self, msg):
        try:
            self.path_state = json.loads(msg.data).get("state")
        except ValueError:
            self.path_state = None

    def _on_info(self, msg):
        with self.lock:
            if self.info_stamp is None or msg.header.stamp > self.info_stamp:
                self.info_stamp = msg.header.stamp

    def _sample(self):
        try:
            tfs = self.tf.lookup_transform(self.world, self.mocap_body, rospy.Time(0))
        except tf2_ros.TransformException:
            return
        stamp = tfs.header.stamp.to_sec()
        if self.samples and stamp <= self.samples[-1][0]:
            return
        t, q = tfs.transform.translation, tfs.transform.rotation
        self.samples.append((stamp, t.x, t.y, yaw_of(q)))
        if self.origin is None:
            self.origin = (t.x, t.y)
        if not self.armed and math.hypot(t.x - self.origin[0], t.y - self.origin[1]) > \
                self.arm_distance:
            self.armed = True
            self._publish("MAPPING", message="armed: robot moved %.2f m" % self.arm_distance)

    def _sample_object(self):
        """world -> object_frame while MAPPING (the object must not move during the run).
        ROS quaternions are xyzw; the samples are stored wxyz (CLAUDE.md)."""
        self._sample_frame(self.object_frame, self.object_samples)
        if self.object_body_frame:
            self._sample_frame(self.object_body_frame, self.body_samples)

    def _sample_frame(self, frame, out):
        try:
            tfs = self.tf.lookup_transform(self.world, frame, rospy.Time(0))
        except tf2_ros.TransformException:
            return
        stamp = tfs.header.stamp.to_sec()
        if out and stamp < out[-1][0] + self.pose_period:
            return
        t, q = tfs.transform.translation, tfs.transform.rotation
        out.append((stamp, [t.x, t.y, t.z, q.w, q.x, q.y, q.z]))

    def _write_samples(self, path, frame, samples):
        with open(path, "w") as fh:
            json.dump({"frame_id": self.world, "child_frame_id": frame,
                       "order": "x y z qw qx qy qz",
                       "stamps": [s[0] for s in samples],
                       "samples": [s[1] for s in samples]}, fh)
        return path

    def run_auto_segment(self, session_dir, db, laz):
        import auto_segment
        argv = ["--laz", laz, "--export-dir", self.export_dir, "--name", self.object_name,
                "--segments-dir", self.segments_dir, "--shape", self.close_shape,
                "--world-frame", self.world, "--object-frame", self.object_frame,
                "--max-spread-m", str(self.max_spread_m),
                "--max-spread-deg", str(self.max_spread_deg)]
        if self.object_profile:
            argv += ["--profile", self.object_profile]
        if self.activate_model:
            argv += ["--activate", self.models_dir]
        if self.normalize_python:
            argv += ["--normalize-python", self.normalize_python]
        if self.object_calib:
            argv += ["--calib", self.object_calib]
            if self.body_samples:
                argv += ["--body-samples", self._write_samples(
                    os.path.join(session_dir, "object_body_samples.json"),
                    self.object_body_frame, self.body_samples)]
            else:
                rospy.logwarn("mapping_session: no %s -> %s TF while mapping; the association "
                              "derives the body pose from %s and the calib", self.world,
                              self.object_body_frame or "<object_body_frame unset>",
                              self.object_frame)
        if self.object_samples:
            argv += ["--pose-samples", self._write_samples(
                os.path.join(session_dir, "object_pose_samples.json"), self.object_frame,
                self.object_samples)]
            seed = "mocap %s (%d samples)" % (self.object_frame, len(self.object_samples))
        elif self.object_calib and self.body_samples:
            seed = "mocap %s * calib (%d samples)" % (self.object_body_frame,
                                                       len(self.body_samples))
        else:
            rospy.logwarn("mapping_session: no %s -> %s TF while mapping; seeding from the "
                          "orbit centre", self.world, self.object_frame)
            argv += ["--orbit-db", db]
            seed = "orbit centre"
        self._publish("AUTO_SEGMENT", message=seed)
        report, seg_dir = auto_segment.run(auto_segment.build_parser().parse_args(argv))
        model_dir = os.path.join(seg_dir, "model")
        cl = report.get("closure", {})
        result = {"ok": True, "segment": seg_dir, "model": model_dir,
                  "activated": self.activate_model,
                  "closure": {k: cl.get(k) for k in (
                      "mode", "mesh", "upright", "tilt_deg", "radius_fit", "height_fit", "lids",
                      "closed", "stitched_area_frac", "added_area_frac", "axis_check",
                      "pose_source")}}
        if report.get("assoc"):
            a = report["assoc"]
            result["assoc"] = {k: a.get(k) for k in ("ok", "fitness", "rmse", "delta_m",
                                                     "delta_deg", "body_frame")}
        if self.viz is not None:
            self.viz.publish(model_dir)
        return result

    def _still_since(self):
        if not self.samples:
            return None
        t_last, x_last, y_last, yaw_last = self.samples[-1]
        window = [s for s in self.samples if s[0] >= t_last - self.still_hold]
        if window[0][0] > t_last - 0.9 * self.still_hold:
            return None
        for _, x, y, yaw in window:
            if math.hypot(x - x_last, y - y_last) > self.still_v * self.still_hold:
                return None
            if abs(math.atan2(math.sin(yaw - yaw_last), math.cos(yaw - yaw_last))) > \
                    self.still_w * self.still_hold:
                return None
        return window[0][0]

    def _clock_stalled(self):
        now_ros = rospy.Time.now()
        if now_ros != self.clock_wall[1]:
            self.clock_wall = (time.time(), now_ros)
            return False
        return time.time() - self.clock_wall[0] > self.clock_stall

    def wait_for_end(self):
        while not rospy.is_shutdown():
            self._sample()
            if self.armed and self.auto_segment:
                self._sample_object()
            if self.armed:
                still = self._still_since()
                if self.mode == "bag":
                    if self._clock_stalled():
                        if still is None and self.bag_end_requires_still:
                            raise RuntimeError("bag ended while the robot was moving")
                        t_stop = still if still is not None else self.samples[-1][0]
                        return t_stop, "bag ended" + ("" if still is not None else
                                                      " (robot not still)")
                else:
                    path_ok = (not self.require_path_done) or self.path_state == "DONE"
                    if self.path_state == "ABORTED":
                        raise RuntimeError("path replay aborted")
                    if path_ok and still is not None:
                        return still, "path done and robot still for %.1f s" % self.still_hold
            time.sleep(0.05)
        raise RuntimeError("shutdown before the session ended")

    def drain(self, t_stop):
        deadline = time.time() + self.drain_timeout
        while time.time() < deadline and not rospy.is_shutdown():
            with self.lock:
                stamp = self.info_stamp
            if stamp is not None and stamp.to_sec() >= t_stop:
                return False
            time.sleep(0.1)
        return True

    def call(self, name, srv_type, timeout=10.0, req=None):
        rospy.wait_for_service(name, timeout)
        proxy = rospy.ServiceProxy(name, srv_type)
        return proxy() if req is None else proxy(req)

    def archive(self, session_dir):
        self.call(self.rtabmap_ns + "/backup", Empty, timeout=10.0)
        back = self.db_path + ".back"
        if not os.path.exists(back):
            raise RuntimeError("rtabmap backup did not write %s" % back)
        stem = os.path.splitext(os.path.basename(self.db_path))[0]
        dest = os.path.join(session_dir, "%s_%s.db" % (stem, self.session_id))
        shutil.copy2(back, dest + ".part")
        os.replace(dest + ".part", dest)
        return dest

    def export(self, db):
        args = export_map_laz.build_parser().parse_args([
            "--db", db, "--export-dir", self.export_dir, "--frame", self.world,
            "--voxel", str(self.export_voxel), "--retention", str(self.export_retention)])
        return export_map_laz.run_export(args)

    def rsync_cmd(self, files, extra):
        ssh = "ssh -i %s -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=yes" % \
            self.push_key
        dest = "%s@%s:%s" % (self.push_user, self.push_host, self.push_dir) if self.push_user \
            else "%s:%s" % (self.push_host, self.push_dir)
        return ["rsync", "-a", "--timeout=%d" % self.push_io_timeout, "-e", ssh] + extra + \
            files + [dest]

    def push_files(self, files):
        err = None
        for attempt in range(1, self.push_retries + 1):
            started = time.time()
            proc = subprocess.run(self.rsync_cmd(files, ["--partial", "--delay-updates"]),
                                  cwd=self.export_dir, capture_output=True, text=True)
            if proc.returncode == 0:
                check = subprocess.run(
                    self.rsync_cmd(files, ["--dry-run", "--checksum", "--itemize-changes"]),
                    cwd=self.export_dir, capture_output=True, text=True)
                if check.returncode == 0 and not check.stdout.strip():
                    return attempt, round(time.time() - started, 3)
                err = "verify failed (rc %d): %s %s" % (check.returncode, check.stdout.strip(),
                                                       check.stderr.strip())
            else:
                err = "rsync rc %d: %s" % (proc.returncode, proc.stderr.strip())
            rospy.logwarn("mapping_session: push attempt %d/%d failed: %s", attempt,
                          self.push_retries, err)
            if attempt < self.push_retries:
                time.sleep(2.0 ** attempt)
        raise RuntimeError(err)

    def run(self):
        try:
            t_stop, why = self.wait_for_end()
            self._publish("DRAIN", message=why, t_stop=t_stop)
            timed_out = self.drain(t_stop)
            self._publish("PAUSE", drain_timeout=timed_out)
            self.call(self.rtabmap_ns + "/pause", Empty)

            session_dir = os.path.join(self.session_root, self.session_id)
            os.makedirs(session_dir, exist_ok=True)
            if self.save_octomap:
                try:
                    resp = self.call(self.rtabmap_ns + "/octomap_binary", GetOctomap, timeout=5.0)
                    bt = os.path.join(session_dir, "octomap_%s.bt" % self.session_id)
                    write_bt(bt, resp.map)
                    self.status["octomap"] = bt
                except Exception as exc:
                    rospy.logwarn("mapping_session: octomap not saved: %s", exc)
                    self.status["octomap_error"] = str(exc)

            self._publish("EXPORT", message="closing the rtabmap db")
            db = self.archive(session_dir)
            laz, meta = self.export(db)
            stem = meta["stem"]
            self.status.update(db=db, laz=laz, sha256=meta["sha256"],
                               point_count=meta["point_count"])

            if self.auto_segment:
                # A refusal does not fail the session: the map is exported and pushed as
                # usual, and the manual GUI (wiki/13) remains the fallback.
                try:
                    result = self.run_auto_segment(session_dir, db, laz)
                    self._publish("AUTO_SEGMENT_DONE", auto_segment=result,
                                  message=result["model"])
                except Exception as exc:  # noqa: BLE001 - report every refusal / crash
                    rospy.logerr("mapping_session: AUTO_SEGMENT refused: %s", exc)
                    self._publish("AUTO_SEGMENT_FAILED", auto_segment={"ok": False,
                                                                       "reason": str(exc)},
                                  message=str(exc))

            if self.push:
                self._publish("PUSH", message="%s:%s" % (self.push_host, self.push_dir))
                files = [stem + ".laz", stem + ".laz.sha256", stem + ".json", "latest.laz",
                         "latest.laz.sha256", "latest.json", "index.json"]
                attempts, seconds = self.push_files(files)
                self._publish("VERIFY", message="remote matches local", push_attempts=attempts,
                              push_seconds=seconds)
            self._publish("DONE", message=laz)
        except Exception as exc:
            rospy.logerr("mapping_session: FAILED: %s", exc)
            self._publish("FAILED", message=str(exc))


def main():
    rospy.init_node("mapping_session")
    session = MappingSession()
    threading.Thread(target=session.run, daemon=True).start()
    rospy.spin()


if __name__ == "__main__":
    main()
