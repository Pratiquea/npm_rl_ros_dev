# l515_mocap_calib

Robot-world hand-eye calibration of the L515 color camera against the
mocap-tracked Spot body, using a static Kalibr AprilGrid.

```
X = T_{spot_body_mocap <- l515_color_optical_frame}   (solved)
Y = T_{mocap_world     <- aprilgrid}                  (solved, nuisance)
A_i = Y . B_i . inv(X)     A = mocap body pose, B = T_{grid<-cam} from PnP
```

The solver is `spot_calib.calib_lib.solve_robot_world`, followed by a refinement of
corner reprojection error. The result is published as
`spot_body_mocap -> l515_link`, so realsense's own `l515_link -> optical` chain
stays intact.

## Target

`config/aprilgrid_6x6_97mm.yaml` is a verbatim copy of
`/media/ssd/rosbags/Camera_imu_calib/apriltag.yaml` (the physical board):
6x6, tagSize 0.097 m, tagSpacing 0.309. If you reprint the board, measure one tag's
outer black edge again and update `tagSize`.

Kalibr tags have a 2-bit black border, so OpenCV needs `markerBorderBits=2`.
Corners are refined with our own `cornerSubPix` instead of aruco's built-in
refinement, which is about 4x more accurate on these tags.

## Record (single bag on the Jetson)

- PC: `roslaunch npm_launch optitrack_bringup.launch spot_bridge:=false`
- Record these topics: `/l515/color/image_rect_color`, `/l515/color/camera_info`,
  `/mocap_node/spot_body/pose`, `/tf`, `/tf_static`.
- Keep the board fixed. Move Spot by hand, mixing yaw, roll, pitch and height.
  Pause about 1 s, holding still, at 15 or more distinct poses at 0.8-2 m. Add some
  brisk rotations for the time offset.
- Check `chronyc tracking` (Jetson synced to the PC) before recording.

## Solve

```bash
rosrun l515_mocap_calib extract_pairs.py --bag calib.bag --out /tmp/l515_pairs.npz --debug_dir /tmp/l515_dbg
# split recordings: pass every part, they are read in time order as one bag
rosrun l515_mocap_calib extract_pairs.py --bag /path/to/npm_*.bag --out /tmp/l515_pairs.npz
rosrun l515_mocap_calib calibrate.py --pairs /tmp/l515_pairs.npz \
    --out $(rospack find l515_mocap_calib)/config/l515_mocap_calib.yaml
roslaunch l515_mocap_calib camera_extrinsic.launch
```

`calibrate.py` exits with code 3 and writes `calibrated: false` if a quality gate
fails. The gates are: reprojection rms 0.5 px, pose residual or k-fold spread
0.3 deg / 5 mm, and excitation. The static-TF node refuses an uncalibrated yaml.
`--accept` overrides this after you have inspected the result.

Time offset convention: `td = t_cam - t_mocap`. The image stamped `t` pairs with
`mocap(t - td)`.

## Test

```bash
python3 test/test_l515_mocap_calib.py
```

The tests cover:
- rendered grid -> detector + PnP
- layout vs the real Kalibr pdf
- quaternion boundary, TF chain, interpolation gaps
- time-offset recovery
- a full synthetic `calibrate.py` run
