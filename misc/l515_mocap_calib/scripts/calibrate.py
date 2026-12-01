#!/usr/bin/env python3
"""calibration script: solve T_{spot_body_mocap <- L515 optical} from extract_pairs output.

    rosrun l515_mocap_calib calibrate.py --pairs /tmp/l515_pairs.npz \
        --out $(rospack find l515_mocap_calib)/config/l515_mocap_calib.yaml
"""
import argparse
import json
import sys

import numpy as np

from spot_calib import calib_lib as cl
from l515_mocap_calib import calib_io, select_samples as sel, solve, time_offset, traj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True, help=".npz from extract_pairs.py")
    ap.add_argument("--out", required=True, help="output calibration yaml")
    ap.add_argument("--td_ms", type=float, default=None,
                    help="fix td (ms) instead of estimating it")
    ap.add_argument("--max_td", type=float, default=0.15, help="xcorr search range (s)")
    ap.add_argument("--no_refine_td", action="store_true")
    ap.add_argument("--mocap_max_gap", type=float, default=0.05,
                    help="max mocap sample spacing to interpolate across (s)")
    ap.add_argument("--still_deg_s", type=float, default=3.0, help="stillness: body ang speed")
    ap.add_argument("--still_m_s", type=float, default=0.01, help="stillness: body lin speed")
    ap.add_argument("--min_station_frames", type=int, default=5)
    ap.add_argument("--per_station", type=int, default=5, help="frames per station in refinement")
    ap.add_argument("--min_stations", type=int, default=10)
    ap.add_argument("--max_pnp_rms", type=float, default=0.8)
    ap.add_argument("--force", action="store_true", help="solve even if excitation is poor")
    ap.add_argument("--accept", action="store_true",
                    help="mark calibrated: true even if a quality gate failed")
    # quality gates
    ap.add_argument("--gate_rms_px", type=float, default=0.5)
    ap.add_argument("--gate_rot_deg", type=float, default=0.3)
    ap.add_argument("--gate_trans_m", type=float, default=0.005)
    args = ap.parse_args()

    z = np.load(args.pairs, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    t_img, T_cg = z["t_img"], z["T_cam_grid"]
    fidx, obj, img = z["fidx"], z["obj"], z["img"]
    t_m, P_m, K, D = z["t_mocap"], z["P_mocap"], z["K"], z["D"]
    B_all = np.linalg.inv(T_cg)                      # grid <- cam
    print("loaded %d grid poses, %d corners, %d mocap samples (%s)" % (
        len(t_img), len(obj), len(t_m), args.pairs))

    # td est
    td_info = dict(source="fixed")
    if args.td_ms is not None:
        td = args.td_ms * 1e-3
    else:
        r = time_offset.estimate_td_xcorr(t_m, P_m, t_img, B_all, max_td=args.max_td,
                                          max_gap_mocap=args.mocap_max_gap)
        if r["td"] is None:
            print("WARN: td not observable (%s); using 0. Record some brisk rotations." % r["reason"])
            td, td_info = 0.0, dict(source="none", reason=r["reason"])
        else:
            td = r["td"]
            td_info = dict(source="xcorr", xcorr_ms=round(td * 1e3, 2), ncc=round(r["ncc"], 3))
            print("td xcorr: %+.2f ms (ncc %.3f)%s" % (td * 1e3, r["ncc"],
                  "  WARN: at search edge, raise --max_td" if r["at_edge"] else ""))
            if r["ncc"] < 0.7:
                print("WARN: weak correlation (%.2f); td may be unreliable" % r["ncc"])

    def build(td):
        validA, A = traj.interp(t_m, P_m, t_img - td, args.mocap_max_gap)
        vs, ang, lin = sel.stillness(t_m, P_m, t_img - td, max_gap=args.mocap_max_gap)
        still = validA & vs & (ang < args.still_deg_s) & (lin < args.still_m_s) \
            & (z["pnp_rms_px"] < args.max_pnp_rms)
        st = sel.find_stations(t_img, A, B_all, still, min_frames=args.min_station_frames)
        st = sel.drop_duplicate_stations(st, A)
        return validA, A, still, st

    def fit(A, stations):
        Am, Bm = sel.station_means(stations, A, B_all)
        X0, Y0 = solve.solve_linear(Am, Bm)
        frames = np.concatenate([sel.thin(s, args.per_station) for s in stations])
        X, Y, res = solve.refine(X0, Y0, *solve.gather(frames, A, fidx, obj, img), K, D)
        return X0, Y0, X, Y, frames, Am, Bm

    validA, A, still, stations = build(td)
    print("frames: %d with mocap, %d still -> %d stations" % (validA.sum(), still.sum(), len(stations)))
    if len(stations) < args.min_stations:
        sys.exit("ERROR: %d stations < %d. Pause (~1 s, body still) at more distinct poses, "
                 "or relax --still_deg_s/--still_m_s." % (len(stations), args.min_stations))
    Am, _ = sel.station_means(stations, A, B_all)
    exc = cl.excitation(Am)
    print("excitation:", exc)
    if not exc["ready"] and not args.force:
        sys.exit("ERROR: motion is (near-)degenerate. Re-record with body roll/pitch as well "
                 "as yaw, or pass --force.")

    # linear solve + refine
    X0, Y0, X, Y, frames, Am, Bm = fit(A, stations)
    print("linear  -> refined change: %.3f deg, %.4f m" % solve.pose_disagreement(X0, X))

    # td refine
    if args.td_ms is None and not args.no_refine_td and td_info["source"] == "xcorr":
        r = solve.refine_td(X, Y, t_img, t_m, P_m, fidx, obj, img, K, D, td,
                            max_gap=args.mocap_max_gap)
        if r is not None:
            print("td reproj: %+.2f ms (median %.3f px, was %.3f px at xcorr td, %d frames)" % (
                r["td"] * 1e3, r["median_px"], r["median_px_at_td0"], r["n_frames"]))
            td_info.update(reproj_ms=round(r["td"] * 1e3, 2), source="xcorr+reproj")
            td = r["td"]
            validA, A, still, stations = build(td)
            X0, Y0, X, Y, frames, Am, Bm = fit(A, stations)


    e = solve.reproj_errors(X, Y, *solve.gather(frames, A, fidx, obj, img), K, D)
    reproj = solve.error_stats(e)
    rot_e, trans_e = cl.residuals(Am, Bm, X, Y)
    X_axxb = cl.solve_axxb_manual(Am, Bm)
    ax_deg, ax_m = solve.pose_disagreement(X, X_axxb)
    kf = solve.kfold(stations, A, B_all, fidx, obj, img, K, D, X, per_station=args.per_station)
    print("reprojection (still frames): %s" % reproj)
    print("pose residual (station means): %.4f deg, %.4f m" % (rot_e, trans_e))
    print("AX=XB cross-check disagreement: %.3f deg, %.4f m" % (ax_deg, ax_m))
    print("k-fold: %s" % kf)

    fails = []
    if reproj["rms_px"] > args.gate_rms_px:
        fails.append("reprojection rms %.3f > %.3f px" % (reproj["rms_px"], args.gate_rms_px))
    if rot_e > args.gate_rot_deg or trans_e > args.gate_trans_m:
        fails.append("pose residual %.3f deg / %.4f m > %.3f / %.4f" % (
            rot_e, trans_e, args.gate_rot_deg, args.gate_trans_m))
    if kf is not None and (kf["X_spread_deg_max"] > args.gate_rot_deg
                           or kf["X_spread_m_max"] > args.gate_trans_m):
        fails.append("k-fold spread %.3f deg / %.4f m" % (kf["X_spread_deg_max"], kf["X_spread_m_max"]))
    if not exc["ready"]:
        fails.append("excitation not ready")
    for f in fails:
        print("GATE FAIL: " + f)

    body, opt, link = meta["mocap_child_frame"], meta["optical_frame"], meta["link_frame"]
    T_lo = z["T_link_optical"]
    out = dict(
        calibrated=bool(not fails or args.accept),
        gate_failures=fails,
        camera_extrinsic=calib_io.block(X, body, opt),
        camera_link_extrinsic=(calib_io.block(X @ cl.se3_inv(T_lo), body, link)
                               if np.isfinite(T_lo).all() else None),
        grid_pose=calib_io.block(Y, meta["mocap_frame"], "aprilgrid"),
        time_offset=dict(td_ms=round(td * 1e3, 2),
                         convention="td = t_cam - t_mocap; mocap(t_img - td) pairs with image t_img",
                         **td_info),
        residual=dict(reprojection=reproj, rot_deg=round(rot_e, 4), trans_m=round(trans_e, 5),
                      axxb_disagreement_deg=round(ax_deg, 4), axxb_disagreement_m=round(ax_m, 5),
                      linear_vs_refined_deg=round(solve.pose_disagreement(X0, X)[0], 4)),
        validation=kf,
        excitation=exc,
        num_stations=len(stations), num_frames=int(len(frames)),
        camera=dict(K=np.asarray(K).round(4).tolist(), D=np.asarray(D).round(6).tolist(),
                    mode=meta["camera_mode"], width=meta["width"], height=meta["height"]),
        target=meta["target"], target_file=meta["target_file"],
        source=dict(bag=meta["bag"], image_topic=meta["image_topic"], mocap_topic=meta["mocap_topic"]),
    )
    calib_io.write(args.out, out)
    print("wrote %s  (calibrated: %s)" % (args.out, out["calibrated"]))
    print("%s -> %s : t=%s  q_wxyz=%s" % (body, opt, np.round(X[:3, 3], 4).tolist(),
                                         np.round(out["camera_extrinsic"]["rotation_wxyz"], 5).tolist()))
    return 0 if out["calibrated"] else 3


if __name__ == "__main__":
    sys.exit(main())
