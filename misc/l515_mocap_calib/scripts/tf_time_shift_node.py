#!/usr/bin/env python3
"""
Relay a TF stream while shifting the mocap edges by the calibrated camera/mocap offset.
(td = t_cam - t_mocap)

    rosrun l515_mocap_calib tf_time_shift_node.py _in_topic:=/tf_bag_unused \
        _calib_file:=$(rospack find l515_mocap_calib)/config/l515_mocap_calib.yaml

"""
import rospy
from tf2_msgs.msg import TFMessage

from l515_mocap_calib import calib_io
from l515_mocap_calib.tf_shift import shift_tf_message


def main():
    rospy.init_node("tf_time_shift")
    in_topic = rospy.get_param("~in_topic", "/tf_bag_unused")
    out_topic = rospy.get_param("~out_topic", "/tf")
    frames = set(rospy.get_param("~child_frames", ["spot_body_mocap"]))
    if rospy.has_param("~td_s"):
        td = float(rospy.get_param("~td_s"))
    else:
        td = calib_io.load_time_offset(rospy.get_param("~calib_file"))

    pub = rospy.Publisher(out_topic, TFMessage, queue_size=100)
    rospy.Subscriber(in_topic, TFMessage,
                     lambda m: pub.publish(shift_tf_message(m, frames, td)),
                     queue_size=100)
    rospy.loginfo("tf_time_shift: %s -> %s, %s shifted by %+.2f ms",
                  in_topic, out_topic, sorted(frames), td * 1e3)
    rospy.spin()


if __name__ == "__main__":
    main()
