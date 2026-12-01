#!/usr/bin/env python3
"""
detect the AprilGrid in every image of a bag and save relevant data for calibration. 

    rosrun l515_mocap_calib extract_pairs.py --bag /media/ssd/rosbags/npm/l515_calib.bag \
        --out /tmp/l515_pairs.npz --debug_dir /tmp/l515_dbg

"""
import argparse
import json
import os
import sys
import time

import numpy as np
import cv2
import rosbag
import rospkg

from l515_mocap_calib import aprilgrid as ag
from l515_mocap_calib import bag_io


def default_target():
    try:
        return os.path.join(rospkg.RosPack().get_path("l515_mocap_calib"),
                            "config", "aprilgrid_6x6_97mm.yaml")
    except rospkg.ResourceNotFound:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config",
                            "aprilgrid_6x6_97mm.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True, nargs="+",
                    help="bag file(s); split parts are read in time order as one bag")
    ap.add_argument("--out", required=True, help="output .npz")
    ap.add_argument("--target", default=default_target(), help="Kalibr aprilgrid yaml")
    ap.add_argument("--image_topic", default="/l515/color/image_rect_color")
    ap.add_argument("--info_topic", default="/l515/color/camera_info")
    ap.add_argument("--camera_model", choices=["auto", "rect", "raw"], default="auto",
                    help="rect: K=P[:3,:3], D=0; raw: K, D from camera_info; "
                         "auto: rect iff 'rect' in the image topic")
    ap.add_argument("--mocap_topic", default="/mocap_node/spot_body/pose",
                    help="PoseStamped / Odometry / TransformStamped of the body")
    ap.add_argument("--mocap_child_frame", default="spot_body_mocap",
                    help="child frame of the mocap pose (PoseStamped carries none)")
    ap.add_argument("--link_frame", default="l515_link",
                    help="camera body frame RTAB-Map attaches to; its static chain to "
                         "the optical frame is read from /tf_static")
    ap.add_argument("--min_tags", type=int, default=4)
    ap.add_argument("--max_rms_px", type=float, default=1.0,
                    help="drop frames whose own PnP fit is worse than this")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th image")
    ap.add_argument("--start", type=float, default=0.0, help="skip the first s seconds")
    ap.add_argument("--duration", type=float, default=0.0, help="0 = to the end")
    ap.add_argument("--debug_dir", default="", help="write annotated frames here")
    ap.add_argument("--debug_every", type=int, default=30)
    args = ap.parse_args()

    grid = ag.load_target(args.target)
    det = ag.Detector(grid)
    print("target  %s  (%s)" % (grid, args.target))
    if args.debug_dir:
        os.makedirs(args.debug_dir, exist_ok=True)

    with bag_io.MultiBag(args.bag) as bag:
        paths = bag.paths
        if len(paths) > 1:
            print("bags    %d parts: %s ... %s" % (len(paths), os.path.basename(paths[0]),
                                                    os.path.basename(paths[-1])))
        topics = bag.get_type_and_topic_info().topics
        for t in (args.image_topic, args.info_topic, args.mocap_topic):
            if t not in topics:
                sys.exit("ERROR: topic %s not in bag. Topics: %s" % (t, ", ".join(sorted(topics))))

        info = next(m for _, m, _ in bag.read_messages(topics=[args.info_topic]))
        K, D, mode = bag_io.camera_model(info, args.camera_model, args.image_topic)
        optical = info.header.frame_id.lstrip("/")
        print("camera  %s  %dx%d  mode=%s  fx=%.1f fy=%.1f cx=%.1f cy=%.1f  D=%s" % (
            optical, info.width, info.height, mode, K[0, 0], K[1, 1], K[0, 2], K[1, 2],
            np.round(D, 4).tolist()))

        edges = bag_io.static_edges(bag)
        T_link_opt = bag_io.chain(edges, args.link_frame, optical)
        if T_link_opt is None:
            print("WARN: no /tf_static chain %s -> %s; only the optical-frame extrinsic "
                  "will be written" % (args.link_frame, optical))
            T_link_opt = np.full((4, 4), np.nan)

        t_m, P_m, m_frame, m_child = bag_io.read_pose_stream(bag, args.mocap_topic)
        m_child = m_child or args.mocap_child_frame
        if len(t_m) < 10:
            sys.exit("ERROR: only %d mocap samples on %s" % (len(t_m), args.mocap_topic))
        dts = np.diff(t_m)
        print("mocap   %s  %d samples  %.1f Hz  %s<-%s  gaps>50ms: %d (max %.3f s)" % (
            args.mocap_topic, len(t_m), 1.0 / np.median(dts), m_frame, m_child,
            int((dts > 0.05).sum()), dts.max()))

        t_begin = bag.get_start_time() + args.start
        t_end = t_begin + args.duration if args.duration > 0 else None
        n_total = topics[args.image_topic].message_count

        rec = dict(t=[], T=[], rms=[], max_px=[], ntag=[])
        fidx, objs, imgs = [], [], []
        n_seen = n_det = n_fewtags = n_badfit = 0
        tic = time.time()
        for k, (_, msg, tb) in enumerate(bag.read_messages(topics=[args.image_topic])):
            if tb.to_sec() < t_begin or (t_end is not None and tb.to_sec() > t_end):
                continue
            if k % args.stride:
                continue
            n_seen += 1
            gray = bag_io.image_msg_to_gray(msg)
            ids, corners = det.detect(gray)
            pose = ag.estimate_pose(grid, ids, corners, K, D, args.min_tags) if len(ids) else None
            if len(ids):
                n_det += 1
            if len(ids) and len(ids) < args.min_tags:
                n_fewtags += 1
            if pose is not None and pose["rms_px"] > args.max_rms_px:
                n_badfit += 1
                pose = None
            if args.debug_dir and n_seen % args.debug_every == 0:
                vis = ag.draw_detections(gray, ids, corners, pose, K, D, grid)
                cv2.imwrite(os.path.join(args.debug_dir, "%06d.jpg" % k), vis)
            if pose is None:
                continue
            f = len(rec["t"])
            rec["t"].append(msg.header.stamp.to_sec())
            rec["T"].append(pose["T_cam_grid"])
            rec["rms"].append(pose["rms_px"])
            rec["max_px"].append(pose["max_px"])
            rec["ntag"].append(pose["n_tags"])
            fidx.append(np.full(len(pose["obj"]), f))
            objs.append(pose["obj"])
            imgs.append(pose["img"])
            if n_seen % 300 == 0:
                print("  %d/%d images, %d poses, %.1f img/s" % (
                    n_seen, n_total // args.stride, f + 1, n_seen / (time.time() - tic)))

    n = len(rec["t"])
    print("images  %d used, %d with tags, %d < min_tags, %d rejected fit (> %.2f px), %d poses" % (
        n_seen, n_det, n_fewtags, n_badfit, args.max_rms_px, n))
    if n < 10:
        sys.exit("ERROR: only %d usable grid poses; check target yaml / topic / --debug_dir" % n)
    order = np.argsort(rec["t"], kind="stable")
    remap = np.empty(n, int)
    remap[order] = np.arange(n)
    rms = np.asarray(rec["rms"])
    print("PnP rms px: median %.3f  p95 %.3f   tags/frame median %d" % (
        np.median(rms), np.percentile(rms, 95), int(np.median(rec["ntag"]))))

    np.savez_compressed(
        args.out,
        t_img=np.asarray(rec["t"])[order], T_cam_grid=np.asarray(rec["T"])[order],
        pnp_rms_px=rms[order], pnp_max_px=np.asarray(rec["max_px"])[order],
        n_tags=np.asarray(rec["ntag"])[order],
        fidx=remap[np.concatenate(fidx)], obj=np.concatenate(objs), img=np.concatenate(imgs),
        t_mocap=t_m, P_mocap=P_m, K=K, D=D,
        T_link_optical=T_link_opt,
        meta=json.dumps(dict(
            bag=[os.path.abspath(p) for p in paths], image_topic=args.image_topic,
            info_topic=args.info_topic, camera_mode=mode, width=info.width,
            height=info.height, optical_frame=optical, link_frame=args.link_frame,
            mocap_topic=args.mocap_topic, mocap_frame=m_frame, mocap_child_frame=m_child,
            target=grid.as_dict(), target_file=os.path.abspath(args.target),
            images_used=n_seen, images_with_tags=n_det)))
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
