cmake_minimum_required(VERSION 3.16)
project(l515_mocap_calib)

find_package(catkin REQUIRED COMPONENTS
  rospy
  geometry_msgs
  tf2_ros
  tf2_msgs
  spot_calib
)

catkin_python_setup()

catkin_package(
  CATKIN_DEPENDS rospy geometry_msgs tf2_ros tf2_msgs spot_calib
)

catkin_install_python(PROGRAMS
  scripts/extract_pairs.py
  scripts/calibrate.py
  scripts/camera_extrinsic_node.py
  scripts/tf_time_shift_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
