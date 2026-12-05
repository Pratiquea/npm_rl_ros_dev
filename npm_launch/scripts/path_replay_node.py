#!/usr/bin/python3
"""Drive Spot along a recorded path or an orbit around the mocap object via /spot/se2_trajectory.

    roslaunch npm_launch mapping_rtabmap_l515_mocap_live.launch spot_driver:=true path_replay:=true path_mode:=orbit
    rosservice call /path_replay/goto_start
    rosservice call /path_replay/start
    rosservice call /path_replay/abort
"""
import json
import math
import os
import sys
import threading

import actionlib
import numpy as np
import rospy
import tf2_ros
import yaml
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import Pose2D
from spot_msgs.msg import EStopState, EStopStateArray, SE2TrajectoryAction, SE2TrajectoryGoal
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger, TriggerResponse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import path_follow_lib as pfl
from path_follow_lib import wrap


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


def tf_to_se3(tfs):
    r, t = tfs.transform.rotation, tfs.transform.translation
    return se3(quat_xyzw_to_rot(r.x, r.y, r.z, r.w), [t.x, t.y, t.z])


def se2_to_se3(x, y, yaw, z=0.0):
    c, s = math.cos(yaw), math.sin(yaw)
    return se3(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), [x, y, z])


def se3_to_se2(T):
    return float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0])


class PathReplay(object):
    def __init__(self):
        self.mode = rospy.get_param("~mode", "path")
        if self.mode not in ("path", "orbit"):
            raise RuntimeError("~mode must be path or orbit, not %s" % self.mode)
        self.world = rospy.get_param("~world_frame", "world")
        self.cmd_frame = rospy.get_param("~command_frame", "vision")
        self.mocap_body = rospy.get_param("~mocap_body_frame", "spot_body_mocap")
        self.calib_file = rospy.get_param("~calib_file")
        self.start_tol_xy = float(rospy.get_param("~start_tol_xy", 0.15))
        self.start_tol_yaw = math.radians(float(rospy.get_param("~start_tol_yaw_deg", 10.0)))
        self.max_track_err = float(rospy.get_param("~max_track_err", 0.30))
        self.reanchor_rate = float(rospy.get_param("~reanchor_rate", 1.0))
        self.monitor_rate = float(rospy.get_param("~monitor_rate", 20.0))
        self.lead_time = float(rospy.get_param("~lead_time", 1.0))
        self.timeout_margin = float(rospy.get_param("~timeout_margin", 10.0))
        self.time_slack = float(rospy.get_param("~time_slack", 2.0))
        self.mocap_timeout = float(rospy.get_param("~mocap_timeout", 0.25))
        self.goto_speed = float(rospy.get_param("~goto_start_speed", 0.25))
        self.autostart = bool(rospy.get_param("~autostart", False))
        self.horizon = float(rospy.get_param("~horizon", 4.0))
        self.window = float(rospy.get_param("~progress_window", 3.0))
        self.yaw_weight = float(rospy.get_param("~progress_yaw_weight", 0.3))
        self.stall_timeout = float(rospy.get_param("~stall_timeout", 3.0))
        self.skip_step = float(rospy.get_param("~skip_step", 0.5))
        self.max_skip_lag = float(rospy.get_param("~max_skip_lag", 0.5))
        self.final_tol_xy = float(rospy.get_param("~final_tol_xy", 0.15))
        self.final_tol_yaw = math.radians(float(rospy.get_param("~final_tol_yaw_deg", 15.0)))
        self.final_settle = float(rospy.get_param("~final_settle", 5.0))

        self.path_file = None
        self.orbit_info = None
        self.t = None
        if self.mode == "path":
            self.path_file = rospy.get_param("~path_file")
            with open(self.path_file) as fh:
                doc = yaml.safe_load(fh)
            if doc.get("frame_id") != self.world:
                raise RuntimeError("path frame %s != %s" % (doc.get("frame_id"), self.world))
            pts = np.asarray(doc["points"], dtype=float)
            self._set_path(pts[:, 0], pts[:, 1], pts[:, 2], np.unwrap(pts[:, 3]))
            self.body_frame = doc.get("body_frame", "body")
        else:
            self.body_frame = rospy.get_param("~body_frame", "body")
            self.object_frame = rospy.get_param("~object_frame", "object_link")
            self.object_body_frame = rospy.get_param("~object_body_frame", "")
            self.sensor_frame = rospy.get_param("~sensor_frame", "l515_color_optical_frame")
            self.standoff = float(rospy.get_param("~standoff", 0.45))
            self.sweep_deg = float(rospy.get_param("~sweep_deg", 380.0))
            self.direction = rospy.get_param("~direction", "ccw")
            self.orbit_speed = float(rospy.get_param("~orbit_speed", 0.2))
            self.ramp_time = float(rospy.get_param("~ramp_time", 2.0))
            self.step_deg = float(rospy.get_param("~waypoint_step_deg", 5.0))
            self.max_object_drift = float(rospy.get_param("~max_object_drift", 0.05))
            seg = {}
            profile = rospy.get_param("~object_profile", "")
            if profile:
                with open(profile) as fh:
                    seg = (yaml.safe_load(fh) or {}).get("segment", {}) or {}
            self.object_radius = float(rospy.get_param("~object_radius", seg.get("radius", 0.0)))
            if self.object_radius <= 0.0:
                raise RuntimeError("orbit needs ~object_radius or segment.radius in ~object_profile")
            self.tilt_max = math.radians(float(seg.get("tilt_max_deg", 10.0)))
            self.sym_axis = np.asarray(seg.get("symmetry_axis", [0.0, 0.0, 1.0]), dtype=float)
            self.sym_axis /= np.linalg.norm(self.sym_axis)

        with open(self.calib_file) as fh:
            ext = yaml.safe_load(fh)["body_extrinsic"]
        w, x, y, z = ext["rotation_wxyz"]
        self.T_sbm_calib = se3(quat_xyzw_to_rot(x, y, z, w), ext["translation"])
        self.calib_child = ext["child_frame"]
        self.T_calib_body = None

        self.tf = tf2_ros.Buffer(rospy.Duration(30.0))
        self.listener = tf2_ros.TransformListener(self.tf)

        self.lock = threading.Lock()
        self.state = "IDLE"
        self.abort_reason = None
        self.estop_ok = False
        self.motion_allowed = False
        self.status_pub = rospy.Publisher("/npm/path/status", String, queue_size=1, latch=True)
        rospy.Subscriber("/spot/status/estop", EStopStateArray, self._on_estop, queue_size=1)
        rospy.Subscriber("/spot/status/motion_allowed", Bool, self._on_motion, queue_size=1)

        self.client = actionlib.SimpleActionClient(
            rospy.get_param("~action", "/spot/se2_trajectory"), SE2TrajectoryAction)
        self.stop_srv = rospy.ServiceProxy(rospy.get_param("~stop_service", "/spot/stop"), Trigger)

        rospy.Service("~start", Trigger, self._srv_start)
        rospy.Service("~goto_start", Trigger, self._srv_goto_start)
        rospy.Service("~abort", Trigger, self._srv_abort)
        rospy.on_shutdown(self._on_shutdown)
        if self.mode == "path":
            self._publish(message="loaded %d points, %.2f s from %s" % (
                len(self.t), self.duration, self.path_file))
        else:
            self._publish(message="orbit %s: radius %.3f m, standoff %.2f m, %.0f deg %s" % (
                self.object_frame, self.object_radius, self.standoff, self.sweep_deg,
                self.direction))

    def _set_path(self, t, x, y, yaw):
        self.t, self.x, self.y, self.yaw = t, x, y, yaw
        self.duration = float(t[-1])

    def _on_estop(self, msg):
        states = [s.state for s in msg.estop_states]
        self.estop_ok = bool(states) and EStopState.STATE_ESTOPPED not in states and \
            EStopState.STATE_NOT_ESTOPPED in states

    def _on_motion(self, msg):
        self.motion_allowed = bool(msg.data)

    def _publish(self, **extra):
        doc = {"state": self.state, "mode": self.mode,
               "path": self.path_file if self.mode == "path" else "orbit:%s" % self.object_frame,
               "stamp": rospy.Time.now().to_sec()}
        if self.orbit_info:
            doc["orbit"] = self.orbit_info
        doc.update(extra)
        self.status_pub.publish(String(data=json.dumps(doc)))

    def _set_state(self, state, **extra):
        self.state = state
        rospy.loginfo("path_replay: %s %s", state, extra.get("message", ""))
        self._publish(**extra)

    def _T_mocap_body(self):
        if self.T_calib_body is None:
            if self.calib_child == self.body_frame:
                self.T_calib_body = np.eye(4)
            else:
                self.T_calib_body = tf_to_se3(self.tf.lookup_transform(
                    self.calib_child, self.body_frame, rospy.Time(0), rospy.Duration(1.0)))
        return self.T_sbm_calib @ self.T_calib_body

    def body_in_world(self):
        T_mb = self._T_mocap_body()
        tfs = self.tf.lookup_transform(self.world, self.mocap_body, rospy.Time(0),
                                       rospy.Duration(0.2))
        age = (rospy.Time.now() - tfs.header.stamp).to_sec()
        if age > self.mocap_timeout:
            raise RuntimeError("mocap pose is %.2f s old" % age)
        return se3_to_se2(tf_to_se3(tfs) @ T_mb) + (tfs.header.stamp,)

    def world_to_cmd(self):
        return tf_to_se3(self.tf.lookup_transform(self.cmd_frame, self.world, rospy.Time(0),
                                                  rospy.Duration(0.5)))

    def object_in_world(self):
        frames = [self.object_frame] + ([self.object_body_frame] if self.object_body_frame else [])
        last = None
        for f in frames:
            try:
                tfs = self.tf.lookup_transform(self.world, f, rospy.Time(0), rospy.Duration(0.2))
            except Exception as exc:
                last = exc
                continue
            age = (rospy.Time.now() - tfs.header.stamp).to_sec()
            if age > self.mocap_timeout:
                raise RuntimeError("object pose %s is %.2f s old" % (f, age))
            T = tf_to_se3(tfs)
            if f == self.object_frame:
                axis = T[:3, :3] @ self.sym_axis
                tilt = math.acos(min(1.0, abs(axis[2])))
                if tilt > self.tilt_max:
                    raise RuntimeError("object tilted %.1f deg > %.1f deg: a circle orbit "
                                       "needs it upright" % (math.degrees(tilt),
                                                             math.degrees(self.tilt_max)))
            else:
                rospy.logwarn_throttle(10.0, "path_replay: %s missing, orbiting the mocap pivot "
                                       "%s (no tilt check)", self.object_frame, f)
            return np.array([T[0, 3], T[1, 3]]), f
        raise RuntimeError("no object pose in TF (%s): %s" % (", ".join(frames), last))

    def _prepare_orbit(self, bx, by, reuse):
        c, frame = self.object_in_world()
        if reuse and self.orbit_info is not None and \
                np.hypot(*(c - np.asarray(self.orbit_info["center"]))) <= self.max_object_drift:
            return
        T_bs = np.linalg.inv(self._T_mocap_body()) @ tf_to_se3(self.tf.lookup_transform(
            self.mocap_body, self.sensor_frame, rospy.Time(0), rospy.Duration(1.0)))
        sx, sy, sh = pfl.sensor_geometry(T_bs)
        t, x, y, yaw, info = pfl.make_orbit(
            c, self.object_radius, self.standoff, (sx, sy), sh, (bx, by),
            sweep_deg=self.sweep_deg, direction=self.direction, speed=self.orbit_speed,
            ramp_time=self.ramp_time, step_deg=self.step_deg)
        info.update(center_frame=frame, radius=self.object_radius, standoff=self.standoff,
                    sensor=[round(sx, 4), round(sy, 4), round(math.degrees(sh), 2)])
        self._set_path(t, x, y, yaw)
        self.orbit_info = {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in info.items()}
        rospy.loginfo("path_replay: orbit %s", json.dumps(self.orbit_info))

    def preconditions(self):
        if not self.estop_ok:
            return "no active, released e-stop on /spot/status/estop"
        if not self.motion_allowed:
            return "/spot/status/motion_allowed is false"
        if not self.client.wait_for_server(rospy.Duration(2.0)):
            return "action server %s not available" % self.client.action_client.ns
        return None

    def goal(self, idx, k, reference_stamp, robot_world_yaw):
        T = self.world_to_cmd()
        cur = se3_to_se2(T @ se2_to_se3(0.0, 0.0, robot_world_yaw))[2]
        poses = [se3_to_se2(T @ se2_to_se3(self.x[i], self.y[i], self.yaw[i])) for i in idx]
        yaws = pfl.continuous_yaws([p[2] for p in poses], cur)
        g = SE2TrajectoryGoal()
        g.frame_id = self.cmd_frame
        g.reference_stamp = reference_stamp
        g.precise_final = idx[-1] == len(self.t) - 1
        g.timeout_margin = self.timeout_margin
        g.poses = [Pose2D(x=p[0], y=p[1], theta=float(a)) for p, a in zip(poses, yaws)]
        g.times_from_start = pfl.command_times(self.t, idx, k)
        return g

    def _start_error(self, bx, by, byaw):
        return math.hypot(bx - self.x[0], by - self.y[0]), abs(wrap(byaw - self.yaw[0]))

    def _srv_start(self, _req):
        with self.lock:
            if self.state in ("RUNNING", "GOTO_START"):
                return TriggerResponse(False, "already %s" % self.state)
            err = self.preconditions()
            if err:
                return TriggerResponse(False, err)
            try:
                bx, by, byaw, _ = self.body_in_world()
                if self.mode == "orbit":
                    self._prepare_orbit(bx, by, reuse=True)
            except Exception as exc:
                return TriggerResponse(False, "pose unavailable: %s" % exc)
            dxy, dyaw = self._start_error(bx, by, byaw)
            if dxy > self.start_tol_xy or dyaw > self.start_tol_yaw:
                return TriggerResponse(False, "robot is %.2f m / %.1f deg from the path start; "
                                       "call ~goto_start first" % (dxy, math.degrees(dyaw)))
            self.abort_reason = None
            self._set_state("RUNNING", message="start")
        threading.Thread(target=self._run, daemon=True).start()
        return TriggerResponse(True, "replay started: %.2f s nominal" % self.duration)

    def _srv_goto_start(self, _req):
        with self.lock:
            if self.state in ("RUNNING", "GOTO_START"):
                return TriggerResponse(False, "already %s" % self.state)
            err = self.preconditions()
            if err:
                return TriggerResponse(False, err)
            try:
                bx, by, byaw, _ = self.body_in_world()
                if self.mode == "orbit":
                    self._prepare_orbit(bx, by, reuse=False)
                T = self.world_to_cmd()
            except Exception as exc:
                return TriggerResponse(False, "pose unavailable: %s" % exc)
            self.abort_reason = None
            self._set_state("GOTO_START", message="moving to the path start")
        dist, turn = self._start_error(bx, by, byaw)
        duration = max(3.0, dist / self.goto_speed + turn / self.goto_speed + 2.0)
        cx, cy, cyaw = se3_to_se2(T @ se2_to_se3(self.x[0], self.y[0], self.yaw[0]))
        g = SE2TrajectoryGoal(frame_id=self.cmd_frame, reference_stamp=rospy.Time.now(),
                              poses=[Pose2D(x=cx, y=cy, theta=cyaw)],
                              times_from_start=[duration], precise_final=True,
                              timeout_margin=self.timeout_margin)
        self.client.send_goal(g)
        finished = self.client.wait_for_result(rospy.Duration(duration + self.timeout_margin))
        ok = finished and self.client.get_state() == GoalStatus.SUCCEEDED
        if not ok and not self.abort_reason:
            try:
                bx, by, byaw, _ = self.body_in_world()
                dxy, dyaw = self._start_error(bx, by, byaw)
                ok = dxy <= self.start_tol_xy and dyaw <= self.start_tol_yaw
                if ok:
                    self.client.cancel_all_goals()
                    rospy.logwarn("path_replay: goto_start not precise (%.2f m / %.1f deg), "
                                  "within start tolerance", dxy, math.degrees(dyaw))
            except Exception as exc:
                rospy.logwarn("path_replay: goto_start pose check failed: %s", exc)
        if not ok:
            self._stop(self.abort_reason or "goto_start did not reach the start")
            with self.lock:
                self._set_state("ABORTED", message=self.abort_reason or "goto_start failed")
            return TriggerResponse(False, "goto_start failed")
        with self.lock:
            self._set_state("IDLE", message="at the path start")
        return TriggerResponse(True, "at the path start")

    def _srv_abort(self, _req):
        self.abort_reason = "operator abort"
        self._stop(self.abort_reason)
        return TriggerResponse(True, "stop sent")

    def _stop(self, why):
        rospy.logwarn("path_replay: stopping robot (%s)", why)
        try:
            self.client.cancel_all_goals()
        except Exception as exc:
            rospy.logerr("path_replay: cancel failed: %s", exc)
        try:
            self.stop_srv.call()
        except Exception as exc:
            rospy.logerr("path_replay: /spot/stop failed: %s", exc)

    def _run(self):
        max_err = 0.0
        trk = pfl.ProgressTracker(self.t, self.x, self.y, self.yaw, window=self.window,
                                  yaw_weight=self.yaw_weight, stall_timeout=self.stall_timeout,
                                  skip_step=self.skip_step)
        n = len(self.t)
        fxy = fyaw = 0.0
        try:
            t_start = rospy.Time.now()
            deadline = self.duration * self.time_slack + self.timeout_margin
            bx, by, byaw, _ = self.body_in_world()
            ref = t_start + rospy.Duration(self.lead_time)
            trk.last_progress = ref.to_sec()
            idx = trk.horizon(self.horizon)
            self.client.send_goal(self.goal(idx, trk.k, ref, byaw))
            last_send, sent_last = t_start, idx[-1]
            end_since = None
            within = False
            rate = rospy.Rate(self.monitor_rate)
            while not rospy.is_shutdown():
                if self.abort_reason:
                    raise RuntimeError(self.abort_reason)
                now = rospy.Time.now()
                elapsed = (now - t_start).to_sec()
                bx, by, byaw, _ = self.body_in_world()
                if self.mode == "orbit":
                    c, _f = self.object_in_world()
                    drift = float(np.hypot(*(c - np.asarray(self.orbit_info["center"]))))
                    if drift > self.max_object_drift:
                        raise RuntimeError("object moved %.3f m > %.3f m during the orbit" % (
                            drift, self.max_object_drift))

                k_prev = trk.k
                skipped = trk.update(bx, by, byaw, now.to_sec())
                if skipped:
                    rospy.logwarn("path_replay: no progress for %.1f s at point %d/%d, "
                                  "commanding from %d (was %d)", self.stall_timeout, trk.m,
                                  n - 1, trk.k, k_prev)
                if now >= ref:
                    max_err = max(max_err, trk.cross_err)
                if trk.cross_err > self.max_track_err:
                    raise RuntimeError("cross-track error %.2f m > %.2f m at point %d/%d" % (
                        trk.cross_err, self.max_track_err, trk.m, n - 1))
                if trk.lag > self.max_skip_lag:
                    raise RuntimeError("stuck: commands skipped %.2f m > %.2f m past the robot "
                                       "at point %d/%d" % (trk.lag, self.max_skip_lag, trk.m,
                                                          n - 1))

                fxy = math.hypot(bx - self.x[-1], by - self.y[-1])
                fyaw = abs(wrap(byaw - self.yaw[-1]))
                near_end = self.t[trk.k] >= self.duration - self.window
                within = near_end and fxy <= self.final_tol_xy and fyaw <= self.final_tol_yaw

                need_send = (now - last_send).to_sec() >= 1.0 / self.reanchor_rate or skipped
                if need_send and not (trk.at_end and sent_last == n - 1):
                    idx = trk.horizon(self.horizon)
                    self.client.send_goal(self.goal(idx, trk.k, now, byaw))
                    last_send, sent_last = now, idx[-1]

                state = self.client.get_state()
                final_goal = sent_last == n - 1
                if final_goal and state == GoalStatus.SUCCEEDED:
                    break
                if state in (GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.LOST):
                    text = self.client.get_goal_status_text()
                    if final_goal and (trk.at_end or within):
                        rospy.logwarn("path_replay: final goal ended (%s) near the end; "
                                      "accepting", text)
                        break
                    raise RuntimeError("driver ended the trajectory: %s" % text)
                if trk.at_end or within:
                    end_since = end_since or now
                    if within and (now - end_since).to_sec() >= 1.0:
                        break
                    if (now - end_since).to_sec() >= self.final_settle:
                        rospy.logwarn("path_replay: end not reached within tolerance after "
                                      "%.1f s (%.2f m / %.1f deg); finishing", self.final_settle,
                                      fxy, math.degrees(fyaw))
                        break
                if elapsed > deadline:
                    raise RuntimeError("did not finish within %.1f s (nominal %.1f s)" % (
                        deadline, self.duration))
                rate.sleep()

            self.client.cancel_all_goals()
            bx, by, byaw, _ = self.body_in_world()
            fxy = math.hypot(bx - self.x[-1], by - self.y[-1])
            fyaw = abs(wrap(byaw - self.yaw[-1]))
            with self.lock:
                self._set_state(
                    "DONE", message="path complete",
                    final_err_xy=round(fxy, 4),
                    final_err_yaw_deg=round(math.degrees(fyaw), 3),
                    final_within_tol=bool(fxy <= self.final_tol_xy and fyaw <= self.final_tol_yaw),
                    max_err_xy=round(max_err, 4), skips=trk.skips,
                    t_start=t_start.to_sec(), t_end=rospy.Time.now().to_sec())
        except Exception as exc:
            self._stop(str(exc))
            with self.lock:
                self._set_state("ABORTED", message=str(exc), max_err_xy=round(max_err, 4),
                                skips=trk.skips, progress=[trk.m, n - 1])

    def _on_shutdown(self):
        if self.state in ("RUNNING", "GOTO_START"):
            self._stop("node shutdown")

    def spin(self):
        if self.autostart:
            while not rospy.is_shutdown() and self.state == "IDLE":
                resp = self._srv_start(None)
                if resp.success:
                    break
                rospy.logwarn_throttle(5.0, "path_replay: autostart waiting: %s", resp.message)
                rospy.sleep(0.5)
        rospy.spin()


def main():
    rospy.init_node("path_replay")
    PathReplay().spin()


if __name__ == "__main__":
    main()
