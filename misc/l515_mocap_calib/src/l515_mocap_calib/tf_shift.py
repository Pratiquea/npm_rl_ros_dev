import copy

import rospy


def shift_tf_message(msg, child_frames, dt):
    if not dt:
        return msg
    out = copy.deepcopy(msg)
    d = rospy.Duration.from_sec(dt)
    for tf in out.transforms:
        if tf.child_frame_id in child_frames:
            tf.header.stamp = tf.header.stamp + d
    return out
