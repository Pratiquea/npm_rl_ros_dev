#!/usr/bin/env python3
import rospy
from std_msgs.msg import String

from npm_policy import obs_lib as ol


def describe(npz_path):
    return "%s (sha1 %s)" % (npz_path, ol.model_sha1(npz_path)[:8])


class ModelInfoWatch(object):
    """Check the latched /npm/model_info once against this node's .npz."""

    def __init__(self, who, npz_path, shrink=1.0, timeout=5.0):
        self.who = who
        self.npz_path = npz_path
        self.shrink = float(shrink)
        self.timeout = float(timeout)
        self.checked = False
        rospy.Subscriber("/npm/model_info", String, self._cb, queue_size=1)
        rospy.Timer(rospy.Duration(self.timeout), self._on_timeout, oneshot=True)

    def _cb(self, msg):
        if self.checked:
            return
        self.checked = True
        ok, text = ol.check_model_info(msg.data, self.npz_path, self.shrink)
        (rospy.loginfo if ok else rospy.logerr)("%s: %s", self.who, text)

    def _on_timeout(self, _event):
        if self.checked:
            return
        rospy.logwarn("%s: no /npm/model_info after %.1f s: object model %s is "
                      "UNVERIFIED against the observation publisher.",
                      self.who, self.timeout, self.npz_path)
