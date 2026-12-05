#!/usr/bin/env python3
"""Object closure helpers for auto-segmentation: axis tilt, circle fit, shell trim, lids, stitching (library).
"""
import math

import numpy as np


def axis_angle_deg(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(3)
    b = np.asarray(b, dtype=np.float64).reshape(3)
    c = abs(float(a @ b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
    return math.degrees(math.acos(min(1.0, c)))


def axis_tilt_deg(R):
    return axis_angle_deg(np.asarray(R, dtype=np.float64)[:, 2], [0.0, 0.0, 1.0])


def is_upright(R, tilt_max_deg=10.0):
    return axis_tilt_deg(R) <= tilt_max_deg


def up_axis(a):
    a = np.asarray(a, dtype=np.float64).reshape(3)
    a = a / np.linalg.norm(a)
    return a if a[2] >= 0 else -a


def rot_angle_deg(Ra, Rb):
    c = (np.trace(np.asarray(Ra) @ np.asarray(Rb).T) - 1.0) / 2.0
    return math.degrees(math.acos(float(np.clip(c, -1.0, 1.0))))


def project_so3(M):
    U, _, Vt = np.linalg.svd(np.asarray(M, dtype=np.float64))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def mean_pose(ts, Rs):

    ts = np.asarray(ts, dtype=np.float64).reshape(-1, 3)
    Rs = [np.asarray(R, dtype=np.float64) for R in Rs]
    if len(ts) == 0 or len(ts) != len(Rs):
        raise ValueError("need matching, non-empty translation and rotation samples")
    t = np.median(ts, axis=0)
    R = project_so3(np.sum(Rs, axis=0))
    dm = float(np.linalg.norm(ts - t, axis=1).max())
    dd = max(rot_angle_deg(Ri, R) for Ri in Rs)
    return t, R, dm, dd


def orbit_center(xy, heading, min_arc_deg=180.0, max_resid=0.5):

    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    heading = np.asarray(heading, dtype=np.float64).ravel()
    if len(xy) < 10:
        raise ValueError("orbit: too few poses (%d)" % len(xy))
    d = np.column_stack([np.cos(heading), np.sin(heading)])
    A = np.zeros((2, 2))
    b = np.zeros(2)
    for q, di in zip(xy, d):
        P = np.eye(2) - np.outer(di, di)
        A += P
        b += P @ q
    if np.linalg.cond(A) > 1e3:
        raise ValueError("orbit: viewing rays are (nearly) parallel")
    c = np.linalg.solve(A, b)
    rel = xy - c
    resid = np.abs(rel[:, 0] * d[:, 1] - rel[:, 1] * d[:, 0])
    ang = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    arc = math.degrees(float(ang.max() - ang.min()))
    info = {"arc_deg": arc, "resid_median_m": float(np.median(resid)),
            "radius_min_m": float(np.linalg.norm(rel, axis=1).min()),
            "radius_max_m": float(np.linalg.norm(rel, axis=1).max()), "n": int(len(xy))}
    if arc < min_arc_deg:
        raise ValueError("orbit: the path covers %.0f deg around the centre (< %.0f)"
                         % (arc, min_arc_deg))
    if info["resid_median_m"] > max_resid:
        raise ValueError("orbit: rays miss the centre by %.2f m (median)" % info["resid_median_m"])
    return c, info


def read_db_poses(db_path):

    import sqlite3
    con = sqlite3.connect("file:%s?mode=ro" % db_path, uri=True)
    try:
        rows = con.execute("SELECT pose FROM Node ORDER BY id").fetchall()
    finally:
        con.close()
    P = [np.frombuffer(r[0], dtype=np.float32).reshape(3, 4) for r in rows
         if r[0] is not None and len(r[0]) == 48]
    P = [p for p in P if np.all(np.isfinite(p)) and abs(np.linalg.det(p[:, :3]) - 1) < 1e-2]
    if not P:
        raise ValueError("no valid Node poses in %s" % db_path)
    return np.asarray(P, dtype=np.float64)


def axis_basis(u):

    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    h = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(u, h)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(u, e1)


def to_axis_coords(p, origin, u):
    e1, e2 = axis_basis(u)
    d = np.asarray(p, dtype=np.float64) - origin
    return np.column_stack([d @ e1, d @ e2]), d @ np.asarray(u, dtype=np.float64)


def from_axis_coords(uv, s, origin, u):
    e1, e2 = axis_basis(u)
    return (origin + np.outer(uv[:, 0], e1) + np.outer(uv[:, 1], e2)
            + np.outer(s, np.asarray(u, dtype=np.float64)))


def fit_circle(uv, iters=5, k=2.5):
    uv = np.asarray(uv, dtype=np.float64)
    m = np.ones(len(uv), dtype=bool)
    cx = cy = r = 0.0
    for _ in range(iters):
        if m.sum() < 3:
            break
        x, y = uv[m, 0], uv[m, 1]
        A = np.column_stack([x, y, np.ones_like(x)])
        sol = np.linalg.lstsq(A, x * x + y * y, rcond=None)[0]
        cx, cy = 0.5 * sol[0], 0.5 * sol[1]
        r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 0.0))
        res = np.abs(np.hypot(uv[:, 0] - cx, uv[:, 1] - cy) - r)
        sig = 1.4826 * float(np.median(res[m])) + 1e-4
        m = res < k * sig
    return float(cx), float(cy), float(r)


def scan_axis(normals):
    n = np.asarray(normals, dtype=np.float64)
    w, V = np.linalg.eigh(n.T @ n)
    return up_axis(V[:, 0])


def shell_trim(p, origin, u, band=0.02, slab=0.05, sectors=36, end_band=0.03,
               radius_hint=None):
    p = np.asarray(p, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    uv, s = to_axis_coords(p, origin, u)
    s_lo, s_hi = np.percentile(s, [0.5, 99.5])
    mid = (s > s_lo + 0.15 * (s_hi - s_lo)) & (s < s_hi - 0.15 * (s_hi - s_lo))
    r0 = np.hypot(uv[:, 0], uv[:, 1])
    pre = mid & (r0 > 0.5 * (radius_hint or np.percentile(r0[mid], 75)))
    cx, cy, R = fit_circle(uv[pre] if pre.sum() >= 10 else uv[mid])
    uv = uv - [cx, cy]
    r = np.hypot(uv[:, 0], uv[:, 1])
    th = np.arctan2(uv[:, 1], uv[:, 0])
    keep = np.zeros(len(p), dtype=bool)
    near_end = (np.abs(s - s_lo) <= end_band) | (np.abs(s - s_hi) <= end_band)
    keep |= near_end & (r <= R - band)
    cand = (r > R - 3 * band) & (r < R + 0.15)
    ks = np.floor((s - s_lo) / slab).astype(np.int64)
    kt = np.floor((th + np.pi) / (2 * np.pi) * sectors).astype(np.int64) % sectors
    cell = ks * sectors + kt
    order = np.argsort(cell[cand], kind="stable")
    idx = np.flatnonzero(cand)[order]
    cells, starts = np.unique(cell[idx], return_index=True)
    bounds = list(starts[1:]) + [len(idx)]
    for a, b in zip(starts, bounds):
        sel = idx[a:b]
        rc = float(np.median(r[sel])) if len(sel) >= 5 else R
        keep[sel] |= np.abs(r[sel] - rc) <= band
    keep &= (s >= s_lo - end_band) & (s <= s_hi + end_band)
    centre = origin + axis_basis(u)[0] * cx + axis_basis(u)[1] * cy
    return keep, {"radius": float(R), "center_uv": [cx, cy], "s_lo": float(s_lo),
                  "s_hi": float(s_hi), "axis_origin": centre.tolist()}


def lid_points(p, origin, u, s_bot, s_top, spacing=0.01, gap=0.02):

    from matplotlib.path import Path
    from scipy.spatial import ConvexHull, cKDTree
    p = np.asarray(p, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    uv, _ = to_axis_coords(p, origin, u)
    hull = uv[ConvexHull(uv).vertices]
    lo, hi = hull.min(axis=0), hull.max(axis=0)
    g1, g2 = np.meshgrid(np.arange(lo[0], hi[0] + spacing, spacing),
                         np.arange(lo[1], hi[1] + spacing, spacing))
    g = np.column_stack([g1.ravel(), g2.ravel()])
    g = g[Path(hull).contains_points(g)]
    tree = cKDTree(p)
    pts, nrm, which = [], [], []
    for s, sign in ((s_bot, -1), (s_top, 1)):
        q = from_axis_coords(g, np.full(len(g), s), origin, u)
        d, _ = tree.query(q)
        q = q[d > gap]
        pts.append(q)
        nrm.append(np.tile(sign * u, (len(q), 1)))
        which.append(np.full(len(q), sign, dtype=np.int8))
    return np.vstack(pts), np.vstack(nrm), np.concatenate(which)


def skirt_points(p, normals, origin, u, s_bot, band=0.03, step=0.01, gap=0.02):

    p = np.asarray(p, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    uv, s = to_axis_coords(p, origin, u)
    s_low = float(np.percentile(s, 1))
    if s_low - s_bot < gap:
        return np.zeros((0, 3)), np.zeros((0, 3))
    ring = s <= s_low + band
    levels = np.arange(s_bot, s_low, step)
    pts = [from_axis_coords(uv[ring], np.full(ring.sum(), lv), origin, u) for lv in levels]
    nrm = [normals[ring]] * len(levels)
    return np.vstack(pts), np.vstack(nrm)


def _edge_counts(F):
    F = np.asarray(F, dtype=np.int64)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, cu = np.unique(und, axis=0, return_counts=True)
    _, cd = np.unique(e, axis=0, return_counts=True)
    return cu, cd


def mesh_closed(F):

    if len(F) == 0:
        return False
    cu, cd = _edge_counts(F)
    return bool(np.all(cu == 2) and np.all(cd == 1))


def signed_volume(V, F):
    V = np.asarray(V, dtype=np.float64)
    a, b, c = (V[np.asarray(F)[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def boundary_loops(F):
    F = np.asarray(F, dtype=np.int64)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    und = np.sort(e, axis=1)
    _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
    bd = e[cnt[inv.ravel()] == 1]
    nxt = {}
    for a, b in bd:
        nxt.setdefault(int(a), []).append(int(b))
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop = [start]
        cur = start
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            b = outs.pop()
            if not outs:
                del nxt[cur]
            if b == start:
                break
            loop.append(b)
            cur = b
            if len(loop) > len(bd) + 1:
                break
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def _ear_clip(P2, forbid=None):

    n = len(P2)
    area = 0.5 * float(np.sum(P2[:, 0] * np.roll(P2[:, 1], -1) - np.roll(P2[:, 0], -1) * P2[:, 1]))
    if abs(area) < 1e-12:
        return None
    sgn = 1.0 if area > 0 else -1.0
    idx = list(range(n))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        clipped = False
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P2[i0], P2[i1], P2[i2]
            if sgn * cross(a, b, c) <= 1e-14:
                continue
            if forbid is not None and m > 3 and forbid(i0, i2):
                continue
            inside = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                q = P2[j]
                if (sgn * cross(a, b, q) >= 0 and sgn * cross(b, c, q) >= 0
                        and sgn * cross(c, a, q) >= 0):
                    inside = True
                    break
            if inside:
                continue
            tris.append((i0, i1, i2))
            del idx[k]
            clipped = True
            break
        if not clipped:
            return None
    if len(idx) == 3:
        tris.append(tuple(idx))
    return tris


def stitch_holes(V, F, max_ear=2000):

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    loops = boundary_loops(F)
    newV = [V]
    newF = []
    nv = len(V)
    edges = set()
    for a, b in np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]).tolist():
        edges.add((a, b) if a < b else (b, a))
    for loop in loops:
        L = np.asarray(loop)
        P = V[L]
        c = P.mean(axis=0)
        _, _, Vt = np.linalg.svd(P - c)
        P2 = (P - c) @ Vt[:2].T

        def forbid(i, j, L=L):
            a, b = int(L[i]), int(L[j])
            return ((a, b) if a < b else (b, a)) in edges

        tris = _ear_clip(P2, forbid) if len(L) <= max_ear else None
        if tris is not None:
            for i0, i1, i2 in tris:
                newF.append([L[i2], L[i1], L[i0]])
                for x, y in ((i0, i1), (i1, i2), (i2, i0)):
                    a, b = int(L[x]), int(L[y])
                    edges.add((a, b) if a < b else (b, a))
        else:
            newV.append(c[None])
            ci = nv
            nv += 1
            for k in range(len(L)):
                a, b = L[k], L[(k + 1) % len(L)]
                newF.append([b, a, ci])
    V2 = np.vstack(newV)
    F2 = np.vstack([F] + ([np.asarray(newF, dtype=np.int64)] if newF else []))
    added = np.zeros(len(F2), dtype=bool)
    added[len(F):] = True
    return V2, F2, added, len(loops)


def face_areas(V, F):
    V = np.asarray(V)
    F = np.asarray(F)
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def clean_for_stitch(V, F):

    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    kept = np.arange(len(F))
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F, kept = F[ok], kept[ok]
    ok = face_areas(V, F) > 1e-12
    F, kept = F[ok], kept[ok]
    _, first = np.unique(np.sort(F, axis=1), axis=0, return_index=True)
    first = np.sort(first)
    F, kept = F[first], kept[first]
    for _ in range(5):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        und = np.sort(e, axis=1)
        _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
        _, dinv, dcnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        bad_e = (cnt[inv.ravel()] > 2) | (dcnt[dinv.ravel()] > 1)
        bad_f = bad_e.reshape(3, -1).any(axis=0)
        if not bad_f.any():
            break
        F, kept = F[~bad_f], kept[~bad_f]
    for _ in range(5):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        und = np.sort(e, axis=1)
        _, inv, cnt = np.unique(und, axis=0, return_inverse=True, return_counts=True)
        bd = e[cnt[inv.ravel()] == 1]
        if len(bd) == 0:
            break
        out = np.bincount(bd[:, 0], minlength=len(V))
        bad_v = np.flatnonzero(out > 1)
        if len(bad_v) == 0:
            break
        ok = ~np.isin(F, bad_v).any(axis=1)
        F, kept = F[ok], kept[ok]
    used = np.unique(F)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F], kept


def face_labels(V, F, stitched, samples, sample_is_added, scan_pts, scan_rgb=None,
                far=0.03, k_rgb=4):

    from scipy.spatial import cKDTree
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    cen = V[F].mean(axis=1)
    added = np.asarray(stitched, dtype=bool).copy()
    if samples is not None and len(samples):
        _, j = cKDTree(samples).query(cen)
        added |= np.asarray(sample_is_added, dtype=bool)[j]
    tree = cKDTree(scan_pts)
    d, j = tree.query(cen, k=k_rgb)
    added |= d[:, 0] > far
    if scan_rgb is not None:
        rgb = np.asarray(scan_rgb, dtype=np.float64)[j].mean(axis=1).astype(np.uint8)
    else:
        rgb = np.full((len(F), 3), 180, dtype=np.uint8)
    return added, rgb, d[:, 0]
