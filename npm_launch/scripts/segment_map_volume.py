#!/usr/bin/env python3
"""Mark one object's volume in a map export and send it to the mapping PC.

    segment_map_volume.py --laz ~/npm_map_exports/latest.laz --name box_a
    segment_map_volume.py --name box_a --send user@orin:~/npm_map_exports/segments
    segment_map_volume.py --name box_a --polygon "0.2,0.1;0.6,0.1;0.6,0.5;0.2,0.5" --z-min 0.01 --z-max 0.45 --preview
    segment_map_volume.py --name box_a --obb "0.4,0.3,0.2;1,0,0,0;0.4,0.4,0.4"
    segment_map_volume.py --name drum --volume-json old_segment/volume.json --send DEST
    ~/venvs/npm_seg3d/bin/python segment_map_volume.py --name drum --send DEST
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import map_segment_lib as seg

DEFAULT_LAZ = "~/npm_map_exports/latest.laz"
DEFAULT_OUT = "~/npm_map_segments"
FLOOR_CLEARANCE = 0.01


def log(msg):
    print(msg, flush=True)


class MapData:
    def __init__(self, laz, roi=None):
        self.path = os.path.realpath(os.path.expanduser(laz))
        log("loading %s" % self.path)
        self.xyz, self.rgb = seg.load_laz(self.path, with_rgb=True)
        self.normals = seg.load_laz_normals(self.path)
        if roi is not None:
            x0, x1, y0, y1 = roi
            keep = ((self.xyz[:, 0] >= x0) & (self.xyz[:, 0] <= x1)
                    & (self.xyz[:, 1] >= y0) & (self.xyz[:, 1] <= y1))
            self.xyz = self.xyz[keep]
            self.rgb = None if self.rgb is None else self.rgb[keep]
            self.normals = None if self.normals is None else self.normals[keep]
        if len(self.xyz) == 0:
            raise SystemExit("map is empty (after --roi)")
        side = seg.sidecar(self.path)
        self.frame = side.get("frame_id", "world")
        self.map_id = seg.map_identity(self.path)
        if side.get("sha256") and side["sha256"] != self.map_id["sha256"]:
            log("WARNING: sidecar sha256 does not match the file; using the file's hash")
        self.floor = seg.estimate_floor(self.xyz[:, 2])
        log("%d points, frame=%s, floor z=%.3f, sha256=%s..."
            % (len(self.xyz), self.frame, self.floor, self.map_id["sha256"][:12]))

    def select(self, volume):
        return seg.crop(self.xyz, volume)

    def save(self, name, volume, out_root, tool="segment_map_volume.py", extra=None):
        mask = self.select(volume)
        if not mask.any():
            raise ValueError("the volume selects no points")
        sel = self.xyz[mask]
        doc = seg.make_volume_doc(
            name, volume, self.map_id, seg.point_stats(sel), frame_id=self.frame, tool=tool,
            extra=dict({"floor_z": self.floor}, **(extra or {})))
        out = seg.write_segment(
            out_root, doc, sel,
            None if self.rgb is None else self.rgb[mask],
            None if self.normals is None else self.normals[mask])
        log("wrote %s (%d points)" % (out, len(sel)))
        return out


def preview_3d(md, volume, context=1.0, max_context=400000):
    import open3d as o3d
    corners = seg.volume_corners(volume)
    lo, hi = corners.min(axis=0) - context, corners.max(axis=0) + context
    near = np.all((md.xyz >= lo) & (md.xyz <= hi), axis=1)
    mask = md.select(volume)
    ctx_idx = np.flatnonzero(near & ~mask)
    if len(ctx_idx) > max_context:
        ctx_idx = np.random.default_rng(0).choice(ctx_idx, max_context, replace=False)
    geoms = []
    for idx, color in ((ctx_idx, (0.6, 0.6, 0.6)), (np.flatnonzero(mask), (0.9, 0.1, 0.1))):
        if len(idx):
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(md.xyz[idx]))
            pc.paint_uniform_color(color)
            geoms.append(pc)
    for vol, color in [(volume, (0.1, 0.8, 0.2))] + [(e, (0.9, 0.6, 0.1))
                                                     for e in volume.get("exclude") or []]:
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(seg.volume_corners(vol)),
                                  o3d.utility.Vector2iVector(seg.volume_edges(vol)))
        ls.paint_uniform_color(color)
        geoms.append(ls)
    geoms.append(o3d.geometry.TriangleMesh.create_coordinate_frame(
        size=0.2, origin=corners.mean(axis=0)))
    o3d.visualization.draw_geometries(
        geoms, window_name="segment preview: red=selected (%d pts), green=volume" % mask.sum())


class SegmentGui:
    def __init__(self, md, args):
        import matplotlib
        if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
            raise SystemExit("no display: use --polygon/--obb for headless segmentation")
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, PolygonSelector, RangeSlider, TextBox
        self.plt = plt
        self.md, self.args = md, args
        self.poly = None
        self.last_out = None

        self.fig = plt.figure(figsize=(15, 8))
        self.fig.canvas.manager.set_window_title("segment_map_volume - %s" % os.path.basename(md.path))
        gs = self.fig.add_gridspec(1, 3, width_ratios=[3, 2, 0.15], left=0.05, right=0.97,
                                   bottom=0.16, top=0.92, wspace=0.4)
        self.ax_top = self.fig.add_subplot(gs[0])
        self.ax_side = self.fig.add_subplot(gs[1])
        ax_sl = self.fig.add_subplot(gs[2])

        self._draw_top()
        z = md.xyz[:, 2]
        zlo = max(float(np.percentile(z, 0.5)), md.floor - 0.5)
        zhi = min(float(np.percentile(z, 99.5)), md.floor + 3.0)
        z0 = md.floor + FLOOR_CLEARANCE
        self.slider = RangeSlider(ax_sl, "z [m]", zlo, zhi, valinit=(z0, min(z0 + 0.5, zhi)),
                                  orientation="vertical", valfmt="%.3f")
        self.slider.on_changed(lambda _v: self._refresh())

        self.selector = PolygonSelector(self.ax_top, self._on_poly,
                                        props=dict(color="lime", linewidth=1.5),
                                        handle_props=dict(markersize=5))
        bx = 0.05
        self._buttons = []
        for label, cb in (("3D preview", self._on_preview), ("Save", self._on_save),
                          ("Save+Send", self._on_send), ("Clear", self._on_clear)):
            b = Button(self.fig.add_axes([bx, 0.04, 0.09, 0.05]), label)
            b.on_clicked(cb)
            self._buttons.append(b)
            bx += 0.1
        self.name_box = TextBox(self.fig.add_axes([bx + 0.05, 0.04, 0.15, 0.05]), "name ",
                                initial=args.name)
        self.status = self.fig.text(0.62, 0.055, "", fontsize=10)
        self._set_status("draw the object's footprint in the top view")
        self._refresh()

    def _draw_top(self):
        md, res = self.md, self.args.res
        xy = md.xyz[:, :2]
        x0, y0 = xy.min(axis=0)
        W = int(np.ceil((xy[:, 0].max() - x0) / res)) + 1
        H = int(np.ceil((xy[:, 1].max() - y0) / res)) + 1
        col = ((xy[:, 0] - x0) / res).astype(np.int64)
        row = ((xy[:, 1] - y0) / res).astype(np.int64)
        h = np.clip(md.xyz[:, 2] - md.floor, -0.2, 2.0)
        img = np.full(H * W, -np.inf)
        np.maximum.at(img, row * W + col, h)
        img = img.reshape(H, W)
        img[~np.isfinite(img)] = np.nan
        im = self.ax_top.imshow(img, origin="lower", cmap="viridis", interpolation="nearest",
                                extent=(x0, x0 + W * res, y0, y0 + H * res))
        self.fig.colorbar(im, ax=self.ax_top, fraction=0.04, pad=0.01,
                          label="max height above floor [m]")
        self.ax_top.set_aspect("equal")
        self.ax_top.set_xlabel("x [m] (%s)" % md.frame)
        self.ax_top.set_ylabel("y [m]")
        self.ax_top.set_title("top view: click the footprint polygon")
        self.ax_top.plot([0], [0], "r+", markersize=12)

    def volume(self):
        if self.poly is None:
            return None
        zmin, zmax = self.slider.val
        return {"type": "prism_z", "polygon_xy": [[float(x), float(y)] for x, y in self.poly],
                "z_min": float(zmin), "z_max": float(zmax)}

    def _on_poly(self, verts):
        if len(verts) < 3:
            return
        first = self.poly is None
        self.poly = np.asarray(verts, dtype=np.float64)
        if first:
            inside = seg.crop_prism(self.md.xyz, self.poly, -np.inf, np.inf)
            if inside.any():
                top = float(np.percentile(self.md.xyz[inside, 2], 99.9)) + 0.01
                zmin = self.slider.val[0]
                self.slider.set_val((zmin, min(max(top, zmin + 0.01), self.slider.valmax)))
        self._refresh()

    def _refresh(self):
        ax = self.ax_side
        ax.clear()
        zmin, zmax = self.slider.val
        ax.axhline(zmin, color="r", ls="--", lw=1)
        ax.axhline(zmax, color="r", ls="--", lw=1)
        ax.axhline(self.md.floor, color="k", ls=":", lw=1)
        ax.set_ylabel("z [m]")
        ax.set_ylim(self.slider.valmin - 0.05, self.slider.valmax + 0.05)
        if self.poly is None:
            ax.set_title("side view (draw a polygon first)")
            self.fig.canvas.draw_idle()
            return
        inside = seg.crop_prism(self.md.xyz, self.poly, -np.inf, np.inf)
        pts = self.md.xyz[inside]
        n_sel = int(np.count_nonzero((pts[:, 2] >= zmin) & (pts[:, 2] <= zmax)))
        if len(pts):
            c = self.poly.mean(axis=0)
            u, s, vt = np.linalg.svd(self.poly - c)
            axis = vt[0]
            s_coord = (pts[:, :2] - c) @ axis
            if len(pts) > 40000:
                k = np.random.default_rng(0).choice(len(pts), 40000, replace=False)
                s_coord, pz = s_coord[k], pts[k, 2]
            else:
                pz = pts[:, 2]
            keep = (pz >= zmin) & (pz <= zmax)
            ax.scatter(s_coord[~keep], pz[~keep], s=1, c="0.6")
            ax.scatter(s_coord[keep], pz[keep], s=1, c="tab:red")
            ax.set_xlabel("along footprint long axis [m]")
        ax.set_title("side view: %d of %d footprint points selected" % (n_sel, len(pts)))
        self.fig.canvas.draw_idle()

    def _set_status(self, msg):
        self.status.set_text(msg)
        log(msg)
        self.fig.canvas.draw_idle()

    def _need_volume(self):
        v = self.volume()
        if v is None:
            self._set_status("no polygon yet")
        return v

    def _on_preview(self, _evt):
        v = self._need_volume()
        if v:
            preview_3d(self.md, v)

    def _save(self):
        v = self._need_volume()
        if not v:
            return None
        name = self.name_box.text.strip() or "object"
        try:
            self.last_out = self.md.save(name, v, self.args.out)
        except ValueError as e:
            self._set_status("not saved: %s" % e)
            return None
        self._set_status("saved %s" % os.path.basename(self.last_out))
        return self.last_out

    def _on_save(self, _evt):
        self._save()

    def _on_send(self, _evt):
        if not self.args.send:
            self._set_status("start with --send DEST to enable sending")
            return
        out = self._save()
        if out:
            try:
                dst = seg.send_segment(out, self.args.send, self.args.ssh_opt)
                self._set_status("sent -> %s" % dst)
                self.status.set_text("sent %s" % os.path.basename(dst))
            except Exception as e:
                self._set_status("send FAILED (kept locally): %s" % e)

    def _on_clear(self, _evt):
        self.selector.clear()
        self.poly = None
        self._refresh()
        self._set_status("cleared")

    def run(self):
        self.plt.show()


def parse_obb(text):
    parts = [p for p in text.replace(" ", "").split(";") if p]
    if len(parts) != 3:
        raise ValueError("--obb must be 'cx,cy,cz;qw,qx,qy,qz;ex,ey,ez'")
    c, q, e = ([float(v) for v in p.split(",")] for p in parts)
    q = list(np.asarray(q) / np.linalg.norm(q))
    return {"type": "obb", "center": c, "quat_wxyz": q, "extents": e}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--laz", default=DEFAULT_LAZ)
    p.add_argument("--name", default="object", help="object name (used in the dir name)")
    p.add_argument("--out", default=DEFAULT_OUT, help="local root for segment dirs")
    p.add_argument("--send", default="", help="user@host:path (rsync/ssh) or a local path")
    p.add_argument("--ssh-opt", action="append", default=[],
                   help="extra ssh option, repeatable, e.g. --ssh-opt=-p2222")
    p.add_argument("--roi", default="", help="xmin,xmax,ymin,ymax pre-crop of the map (use --roi=-3,3,-3,3 for negatives)")
    p.add_argument("--gui", choices=("3d", "2d"), default="3d",
                   help="3d: PyVista/Qt box + carve (default); 2d: matplotlib top/side views")
    p.add_argument("--res", type=float, default=0.02, help="2d: top-view cell size (m)")
    p.add_argument("--max-display", type=int, default=2000000,
                   help="3d: decimate the rendered map above this many points "
                        "(selection always uses every point)")
    g = p.add_argument_group("headless")
    g.add_argument("--polygon", default="", help="'x,y;x,y;x,y...' footprint (prism_z)")
    g.add_argument("--z-min", type=float, default=None,
                   help="default: floor + %.2f m" % FLOOR_CLEARANCE)
    g.add_argument("--z-max", type=float, default=None)
    g.add_argument("--obb", default="", help="'cx,cy,cz;qw,qx,qy,qz;ex,ey,ez' (wxyz)")
    g.add_argument("--volume-json", default="",
                   help="replay the volume of a saved volume.json (incl. exclude/carves)")
    g.add_argument("--preview", action="store_true", help="Open3D preview before saving")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    roi = None
    if args.roi:
        roi = [float(v) for v in args.roi.split(",")]
        if len(roi) != 4:
            raise SystemExit("--roi needs xmin,xmax,ymin,ymax")
    md = MapData(args.laz, roi)

    given = [a for a in (args.polygon, args.obb, args.volume_json) if a]
    if not given:
        if args.gui == "2d":
            SegmentGui(md, args).run()
            return 0
        try:
            import pyvista
            import pyvistaqt
            import segment_gui3d
        except ImportError as e:
            raise SystemExit(
                "3D GUI unavailable (%s). It needs VTK >= 9 + pyvista + pyvistaqt:\n"
                "  python3 -m venv --without-pip --system-site-packages ~/venvs/npm_seg3d\n"
                "  ~/venvs/npm_seg3d/bin/python -m pip install vtk==9.3.1 pyvista==0.44.2 "
                "pyvistaqt==0.11.1\n"
                "  ~/venvs/npm_seg3d/bin/python %s ...\n"
                "or use --gui 2d" % (e, os.path.abspath(__file__)))
        return segment_gui3d.run(md, args)

    if len(given) > 1:
        raise SystemExit("give one of --polygon, --obb, --volume-json")
    if args.volume_json:
        with open(os.path.expanduser(args.volume_json)) as f:
            doc = __import__("json").load(f)
        volume = doc["volume"] if "volume" in doc else doc
        seg._validate_volume(volume)
    elif args.obb:
        volume = parse_obb(args.obb)
    else:
        if args.z_max is None:
            raise SystemExit("--polygon needs --z-max")
        z_min = md.floor + FLOOR_CLEARANCE if args.z_min is None else args.z_min
        volume = {"type": "prism_z", "polygon_xy": seg.parse_polygon(args.polygon),
                  "z_min": float(z_min), "z_max": float(args.z_max)}
    if args.preview:
        preview_3d(md, volume)
    out = md.save(args.name, volume, args.out)
    if args.send:
        log("sent -> %s" % seg.send_segment(out, args.send, args.ssh_opt))
    return 0


if __name__ == "__main__":
    sys.exit(main())
