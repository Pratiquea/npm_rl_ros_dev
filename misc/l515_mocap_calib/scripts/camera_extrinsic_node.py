#!/usr/bin/env python3
"""Publish the calibrated spot_body_mocap -> L515 extrinsic on /tf_static.

    rosrun l515_mocap_calib camera_extrinsic_node.py \
        _calib_file:=$(rospack find l515_mocap_calib)/config/l515_mocap_calib.yaml
"""
import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped

from l515_mocap_calib import calib_io
from spot_calib import calib_lib as cl


def main():
    rospy.init_node("l515_camera_extrinsic")
    path = rospy.get_param("~calib_file")
    key = rospy.get_param("~key", "") or None
    T, parent, child = calib_io.load_extrinsic(path, key)
    reparent_file = rospy.get_param("~reparent_calib_file", "")
    if reparent_file:
        T, parent = calib_io.reparent(T, parent, reparent_file)
    parent = rospy.get_param("~parent_frame", parent)
    child = rospy.get_param("~child_frame", child)

    q = calib_io.to_ros_xyzw(cl.rotmat_to_quat_wxyz(T[:3, :3]))   # wxyz -> xyzw 
    tf = TransformStamped()
    tf.header.stamp = rospy.Time.now()
    tf.header.frame_id = parent
    tf.child_frame_id = child
    tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = \
        (float(v) for v in T[:3, 3])
    tf.transform.rotation.x, tf.transform.rotation.y, tf.transform.rotation.z, \
        tf.transform.rotation.w = (float(v) for v in q)

    tf2_ros.StaticTransformBroadcaster().sendTransform(tf)
    rospy.loginfo("l515_camera_extrinsic: %s -> %s  t=[%.4f %.4f %.4f]  q_xyzw=[%.5f %.5f %.5f %.5f]",
                  parent, child, *(list(T[:3, 3]) + list(q)))
    rospy.spin()


if __name__ == "__main__":
    main()
