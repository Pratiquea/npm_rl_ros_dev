#!/usr/bin/python3
import json
import math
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


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class PathReplay(object):
    def __init__(self):
        self.path_file = rospy.get_param("~path_file")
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
        self.mocap_timeout = float(rospy.get_param("~mocap_timeout", 0.25))
        self.goto_speed = float(rospy.get_param("~goto_start_speed", 0.25))
        self.autostart = bool(rospy.get_param("~autostart", False))

        with open(self.path_file) as fh:
            doc = yaml.safe_load(fh)
        if doc.get("frame_id") != self.world:
            raise RuntimeError("path frame %s != %s" % (doc.get("frame_id"), self.world))
        pts = np.asarray(doc["points"], dtype=float)
        self.t, self.x, self.y = pts[:, 0], pts[:, 1], pts[:, 2]
        self.yaw = np.unwrap(pts[:, 3])
        self.duration = float(self.t[-1])
        self.body_frame = doc.get("body_frame", "body")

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
        self._publish(message="loaded %d points, %.2f s from %s" % (
            len(self.t), self.duration, self.path_file))

    def _on_estop(self, msg):
        states = [s.state for s in msg.estop_states]
        self.estop_ok = bool(states) and EStopState.STATE_ESTOPPED not in states and \
            EStopState.STATE_NOT_ESTOPPED in states

    def _on_motion(self, msg):
        self.motion_allowed = bool(msg.data)

    def _publish(self, **extra):
        doc = {"state": self.state, "path": self.path_file, "stamp": rospy.Time.now().to_sec()}
        doc.update(extra)
        self.status_pub.publish(String(data=json.dumps(doc)))

    def _set_state(self, state, **extra):
        self.state = state
        rospy.loginfo("path_replay: %s %s", state, extra.get("message", ""))
        self._publish(**extra)

    def body_in_world(self):
        if self.T_calib_body is None:
            if self.calib_child == self.body_frame:
                self.T_calib_body = np.eye(4)
            else:
                self.T_calib_body = tf_to_se3(self.tf.lookup_transform(
                    self.calib_child, self.body_frame, rospy.Time(0), rospy.Duration(1.0)))
        tfs = self.tf.lookup_transform(self.world, self.mocap_body, rospy.Time(0),
                                       rospy.Duration(0.2))
        age = (rospy.Time.now() - tfs.header.stamp).to_sec()
        if age > self.mocap_timeout:
            raise RuntimeError("mocap pose is %.2f s old" % age)
        return se3_to_se2(tf_to_se3(tfs) @ self.T_sbm_calib @ self.T_calib_body) + \
            (tfs.header.stamp,)

    def world_to_cmd(self):
        return tf_to_se3(self.tf.lookup_transform(self.cmd_frame, self.world, rospy.Time(0),
                                                  rospy.Duration(0.5)))

    def reference(self, elapsed):
        e = min(max(elapsed, 0.0), self.duration)
        return (float(np.interp(e, self.t, self.x)), float(np.interp(e, self.t, self.y)),
                float(np.interp(e, self.t, self.yaw)))

    def preconditions(self):
        if not self.estop_ok:
            return "no active, released e-stop on /spot/status/estop"
        if not self.motion_allowed:
            return "/spot/status/motion_allowed is false"
        if not self.client.wait_for_server(rospy.Duration(2.0)):
            return "action server %s not available" % self.client.action_client.ns
        return None

    def goal(self, idx, reference_stamp, precise):
        T = self.world_to_cmd()
        g = SE2TrajectoryGoal()
        g.frame_id = self.cmd_frame
        g.reference_stamp = reference_stamp
        g.precise_final = precise
        g.timeout_margin = self.timeout_margin
        for i in idx:
            cx, cy, cyaw = se3_to_se2(T @ se2_to_se3(self.x[i], self.y[i], self.yaw[i]))
            g.poses.append(Pose2D(x=cx, y=cy, theta=cyaw))
            g.times_from_start.append(float(self.t[i]))
        return g

    def _srv_start(self, _req):
        with self.lock:
            if self.state in ("RUNNING", "GOTO_START"):
                return TriggerResponse(False, "already %s" % self.state)
            err = self.preconditions()
            if err:
                return TriggerResponse(False, err)
            try:
                bx, by, byaw, _ = self.body_in_world()
            except Exception as exc:
                return TriggerResponse(False, "pose unavailable: %s" % exc)
            dxy = math.hypot(bx - self.x[0], by - self.y[0])
            dyaw = abs(wrap(byaw - self.yaw[0]))
            if dxy > self.start_tol_xy or dyaw > self.start_tol_yaw:
                return TriggerResponse(False, "robot is %.2f m / %.1f deg from the path start; "
                                       "call ~goto_start first" % (dxy, math.degrees(dyaw)))
            self.abort_reason = None
            self._set_state("RUNNING", message="start")
        threading.Thread(target=self._run, daemon=True).start()
        return TriggerResponse(True, "replay started: %.2f s" % self.duration)

    def _srv_goto_start(self, _req):
        with self.lock:
            if self.state in ("RUNNING", "GOTO_START"):
                return TriggerResponse(False, "already %s" % self.state)
            err = self.preconditions()
            if err:
                return TriggerResponse(False, err)
            try:
                bx, by, byaw, _ = self.body_in_world()
                T = self.world_to_cmd()
            except Exception as exc:
                return TriggerResponse(False, "pose unavailable: %s" % exc)
            self._set_state("GOTO_START", message="moving to the path start")
        dist = math.hypot(bx - self.x[0], by - self.y[0])
        turn = abs(wrap(byaw - self.yaw[0]))
        duration = max(3.0, dist / self.goto_speed + turn / self.goto_speed + 2.0)
        cx, cy, cyaw = se3_to_se2(T @ se2_to_se3(self.x[0], self.y[0], self.yaw[0]))
        g = SE2TrajectoryGoal(frame_id=self.cmd_frame, reference_stamp=rospy.Time.now(),
                              poses=[Pose2D(x=cx, y=cy, theta=cyaw)],
                              times_from_start=[duration], precise_final=True,
                              timeout_margin=self.timeout_margin)
        self.client.send_goal(g)
        finished = self.client.wait_for_result(rospy.Duration(duration + self.timeout_margin))
        ok = finished and self.client.get_state() == GoalStatus.SUCCEEDED
        if not ok:
            self._stop("goto_start did not reach the start")
            with self.lock:
                self._set_state("ABORTED", message="goto_start failed")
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
        try:
            t0 = rospy.Time.now() + rospy.Duration(self.lead_time)
            self.client.send_goal(self.goal(range(len(self.t)), t0, True))
            last_anchor = rospy.Time.now()
            anchoring = True
            rate = rospy.Rate(self.monitor_rate)
            while not rospy.is_shutdown():
                if self.abort_reason:
                    raise RuntimeError(self.abort_reason)
                now = rospy.Time.now()
                elapsed = (now - t0).to_sec()
                bx, by, byaw, stamp = self.body_in_world()
                rx, ry, ryaw = self.reference((stamp - t0).to_sec())
                err = math.hypot(bx - rx, by - ry)
                if elapsed > 0.0:
                    max_err = max(max_err, err)
                    if err > self.max_track_err:
                        raise RuntimeError("tracking error %.2f m > %.2f m at t=%.2f s" % (
                            err, self.max_track_err, elapsed))

                if anchoring and (now - last_anchor).to_sec() >= 1.0 / self.reanchor_rate:
                    first = int(np.searchsorted(self.t, elapsed, side="right"))
                    if first >= len(self.t):
                        anchoring = False
                    else:
                        idx = range(max(0, first - 1), len(self.t))
                        self.client.send_goal(self.goal(idx, t0, True))
                        last_anchor = now

                state = self.client.get_state()
                if state == GoalStatus.SUCCEEDED and elapsed >= self.duration:
                    break
                if state in (GoalStatus.ABORTED, GoalStatus.REJECTED, GoalStatus.LOST):
                    raise RuntimeError("driver ended the trajectory: %s" %
                                       self.client.get_goal_status_text())
                if elapsed > self.duration + self.timeout_margin:
                    raise RuntimeError("did not finish within %.1f s of the path end" %
                                       self.timeout_margin)
                rate.sleep()

            bx, by, byaw, _ = self.body_in_world()
            fx, fy, fyaw = self.reference(self.duration)
            with self.lock:
                self._set_state(
                    "DONE", message="path complete",
                    final_err_xy=round(math.hypot(bx - fx, by - fy), 4),
                    final_err_yaw_deg=round(math.degrees(abs(wrap(byaw - fyaw))), 3),
                    max_err_xy=round(max_err, 4),
                    t_start=t0.to_sec(), t_end=rospy.Time.now().to_sec())
        except Exception as exc:
            self._stop(str(exc))
            with self.lock:
                self._set_state("ABORTED", message=str(exc), max_err_xy=round(max_err, 4))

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
