# Nonprehensile Manipulation ROS wrapper

## Setup and Building the Project
### Deps

```bash
sudo apt install \
libserial-dev \
setserial \
cpufrequtils \
chrony \
ethtool \
ptpd \
linuxptp \
liblapack-dev \
liblapacke-dev \
libopenblas-dev \
libspdlog-dev \
libgtkmm-3.0-dev \
libgtkglextmm-x11-1.2-dev \
libglade2-dev \
libglademm-2.4-1v5 \
libglademm-2.4-dev \
build-essential \
libssl-dev \
libusb-1.0-0-dev \
libudev-dev \
pkg-config \
libglfw3-dev \
libgl1-mesa-dev \
libglu1-mesa-dev \
at

# Sophus (FAST_LIVO2 dependency, needs cmake 3)
#---------------------------------------------------------------------
cd ~/Downloads/
git clone https://github.com/strasdat/Sophus.git
cd Sophus
git checkout a621ff

# gcc>=5: Eigen complex real()/imag() are no longer lvalues
sed -i 's/unit_complex_\.real() = 1\.;/unit_complex_.real(1.);/; s/unit_complex_\.imag() = 0\.;/unit_complex_.imag(0.);/' sophus/so2.cpp

# cmake 4: global LINK_LIBRARIES makes target link to itself
sed -i 's|^LINK_LIBRARIES (${PROJECT_NAME} ${LIBS})|#&|' CMakeLists.txt
sed -i '/ADD_EXECUTABLE(test_/d; /^ADD_TEST(test_/d' CMakeLists.txt

# cmake 4: location property no longer readable
sed -i 's|GET_TARGET_PROPERTY( FULL_LIBRARY_NAME ${PROJECT_NAME} LOCATION )|set( FULL_LIBRARY_NAME ${PROJECT_BINARY_DIR}/lib${PROJECT_NAME}.so )|' CMakeLists.txt

mkdir -p build && cd build
cmake .. -DCMAKE_POLICY_VERSION_MINIMUM=3.5
make -j$(nproc)
sudo make install && sudo ldconfig
```


### Build Catkin packages

```bash
# Generate a catkin workspace
#---------------------------------------------------------------------
mkdir -p $HOME/npm_rl_ws/src
cd $HOME/npm_rl_ws
catkin init
catkin config --cmake-args -DCMAKE_BUILD_TYPE=Release -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cd src

# Clone packages
#---------------------------------------------------------------------
git clone --recursive git@github.com:robowork/npm_rl_ros.git  
  
# Ignore building librealsense as catkin package
#---------------------------------------------------------------------
touch $HOME/npm_rl_ws/src/npm_rl_ros/sensors/librealsense/CATKIN_IGNORE

# Build librealsene and configuration
#---------------------------------------------------------------------
# add udev rules
sudo cp npm_rl_ros/sensors/librealsense/config/99-realsense-libusb.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger

cd $HOME/npm_rl_ws/src/npm_rl_ros/sensors/librealsense/
mkdir build && cd build
cmake .. -DFORCE_RSUSB_BACKEND=ON \
         -DBUILD_EXAMPLES=ON \
         -DBUILD_GRAPHICAL_EXAMPLES=ON \
         -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_POLICY_VERSION_MINIMUM=3.5
make -j$(nproc)
sudo make install

# Verify
rs-enumerate-devices 
realsense-viewer

# Build catkin packages
#---------------------------------------------------------------------
cd $HOME/npm_rl_ws/
catkin build
```

### RGB-D mapping: RTAB-Map + ORB-SLAM3

Submodules under `npm_perception/`: `rtabmap` + `rtabmap_ros` (pinned to `0.21.13-noetic`),
`orb_slam3_ros` (thien94 catkin wrapper) and `Pangolin` (`v0.8`, ORB-SLAM3 viewer).

```bash
#---------------------------------------------------------------------
sudo apt install ros-noetic-move-base-msgs ros-noetic-libg2o ros-noetic-gtsam \
                 ros-noetic-costmap-2d ros-noetic-grid-map-ros ros-noetic-imu-filter-madgwick \
                 ros-noetic-hector-trajectory-server

touch $HOME/npm_rl_ws/src/npm_rl_ros/npm_perception/rtabmap_ros/rtabmap_demos/CATKIN_IGNORE
touch $HOME/npm_rl_ws/src/npm_rl_ros/npm_perception/rtabmap_ros/rtabmap_examples/CATKIN_IGNORE

# unquoted empty CMAKE_CXX_STANDARD breaks an IF() in rtabmap
sed -i 's|IF((NOT (${CMAKE_CXX_STANDARD} STREQUAL "17"))|IF((NOT ("${CMAKE_CXX_STANDARD}" STREQUAL "17"))|' \
    $HOME/npm_rl_ws/src/npm_rl_ros/npm_perception/rtabmap/CMakeLists.txt

cd $HOME/npm_rl_ws/
catkin build pangolin
catkin build orb_slam3_ros rtabmap_launch
```

### Fix for realsense-ros filling up disc (uvcdynctrl udev hook creating huge log files)
```bash
sudo ln -s /dev/null /etc/udev/rules.d/80-uvcdynctrl.rules
sudo udevadm control --reload-rules

# Limit log file to 150 MB approx incase the above rule is undone or not applied
sudo tee /etc/logrotate.d/uvcdynctrl >/dev/null <<'EOF'
/var/log/uvcdynctrl-udev.log {
    size 50M
    rotate 2
    compress
    missingok
    notifempty
    copytruncate
}
EOF
```

This happens because uvcdynctrl installs a udev hook. Librealsense uses RSUSB instead of uvcvideo driver to communicate with l515 camera, and every time roslaunch starts, it detaches the kernel driver and on close re-attaches it, which creates /dev/video* nodes with each node being one udev event. This causes the disc to fill up fast