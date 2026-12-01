
import numpy as np
import cv2
import yaml

# corner k of a tag = (x0, y0) + s * TAG_CORNER_OFFSETS[k]
TAG_CORNER_OFFSETS = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]])


class AprilGrid(object):
    def __init__(self, rows, cols, tag_size, tag_spacing):
        self.rows = int(rows)
        self.cols = int(cols)
        self.tag_size = float(tag_size)
        self.tag_spacing = float(tag_spacing)
        if self.rows < 1 or self.cols < 1 or self.tag_size <= 0 or self.tag_spacing <= 0:
            raise ValueError("bad aprilgrid %r" % self.as_dict())

    @property
    def n_tags(self):
        return self.rows * self.cols

    @property
    def pitch(self):
        return self.tag_size * (1.0 + self.tag_spacing)

    @property
    def gap(self):
        return self.tag_size * self.tag_spacing

    def tag_origin(self, tag_id):
        row, col = divmod(int(tag_id), self.cols)
        return np.array([col * self.pitch, row * self.pitch])

    def object_points(self, tag_id):
        # (4, 3) grid-frame corners of tag_id, in OpenCV detection order.
        xy = self.tag_origin(tag_id) + self.tag_size * TAG_CORNER_OFFSETS
        return np.hstack([xy, np.zeros((4, 1))])

    def object_points_for(self, ids):
        return np.vstack([self.object_points(i) for i in ids]) if len(ids) else np.zeros((0, 3))

    def as_dict(self):
        return dict(target_type="aprilgrid", tagRows=self.rows, tagCols=self.cols,
                    tagSize=self.tag_size, tagSpacing=self.tag_spacing)

    def __repr__(self):
        return "AprilGrid(%dx%d, tagSize=%.4f m, tagSpacing=%.3f)" % (
            self.rows, self.cols, self.tag_size, self.tag_spacing)


def load_target(path):
    with open(path) as f:
        d = yaml.safe_load(f)
    if d.get("target_type", "aprilgrid") != "aprilgrid":
        raise ValueError("%s: target_type %r is not 'aprilgrid'" % (path, d.get("target_type")))
    return AprilGrid(d["tagRows"], d["tagCols"], d["tagSize"], d["tagSpacing"])


def _dictionary():
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)


def _params():
    if hasattr(cv2.aruco, "DetectorParameters_create"):      
        p = cv2.aruco.DetectorParameters_create()
    else:
        p = cv2.aruco.DetectorParameters()
    p.markerBorderBits = 2                      # Kalibr tags: 2-bit black border
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    return p


SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 100, 1e-3)


class Detector(object):

    def __init__(self, grid):
        self.grid = grid
        self.dictionary = _dictionary()
        self.params = _params()
        self._det = cv2.aruco.ArucoDetector(self.dictionary, self.params) \
            if hasattr(cv2.aruco, "ArucoDetector") else None

    def detect(self, image):
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self._det is not None:
            corners, ids, _ = self._det.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        if ids is None or len(ids) == 0:
            return np.zeros((0,), int), np.zeros((0, 4, 2))
        ids = ids.reshape(-1).astype(int)
        corners = np.array([c.reshape(4, 2) for c in corners], dtype=np.float64)
        keep = ids < self.grid.n_tags
        ids, corners = ids[keep], corners[keep]
        # a duplicated id is a false detection somewhere; drop every copy of it
        u, cnt = np.unique(ids, return_counts=True)
        ok = np.isin(ids, u[cnt == 1])
        order = np.argsort(ids[ok])
        ids, corners = ids[ok][order], corners[ok][order]
        return ids, self._refine(gray, corners)

    def _refine(self, gray, corners):
        if len(corners) == 0:
            return corners
        out = corners.copy()
        side = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).min(axis=1)
        # the aruco contour corners start ~2 px off, so the window must be >= 3 px;
        # it must also stay < one gap so it never sees the neighbouring junction
        win = np.clip(np.round(0.5 * side * self.grid.tag_spacing), 3, 8).astype(int)
        for w in np.unique(win):
            sel = win == w
            pts = corners[sel].reshape(-1, 1, 2).astype(np.float32)
            cv2.cornerSubPix(gray, pts, (int(w), int(w)), (-1, -1), SUBPIX_CRITERIA)
            out[sel] = pts.reshape(-1, 4, 2)
        jump = np.linalg.norm(out - corners, axis=2) > 1.5 * win[:, None]
        out[jump] = corners[jump]
        return out


def estimate_pose(grid, ids, corners, K, D, min_tags=4):

    if len(ids) < min_tags:
        return None
    obj = grid.object_points_for(ids)
    img = corners.reshape(-1, 2)
    D = np.zeros(5) if D is None else np.asarray(D, float).reshape(-1)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, D, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.reshape(3)
    if T[2, 3] <= 0:                           
        return None
    return dict(T_cam_grid=T, rms_px=float(np.sqrt(np.mean(err ** 2))),
                max_px=float(err.max()), n_tags=int(len(ids)), obj=obj, img=img)


def _marker_image(dictionary, tag_id, side_px):
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, int(tag_id), int(side_px), borderBits=2)
    return cv2.aruco.drawMarker(dictionary, int(tag_id), int(side_px), borderBits=2)


def render(grid, px_per_m, margin_m=0.02):
    g, s, p = grid.gap, grid.tag_size, grid.pitch
    width = grid.cols * p + g + 2 * margin_m          # x in [-g, cols*p]!!!
    height = grid.rows * p + g + 2 * margin_m
    W, H = int(round(width * px_per_m)), int(round(height * px_per_m))
    img = np.full((H, W), 255, np.uint8)
    x_off, y_top = g + margin_m, grid.rows * p + margin_m

    def to_px(x, y):
        return (x + x_off) * px_per_m, (y_top - y) * px_per_m

    d = _dictionary()
    side = int(round(s * px_per_m))
    for tid in range(grid.n_tags):
        x0, y0 = grid.tag_origin(tid)
        u0, v1 = to_px(x0, y0)                         
        u0, v0 = int(round(u0)), int(round(v1 - s * px_per_m))
        m = np.rot90(_marker_image(d, tid, side), 2)  
        img[v0:v0 + side, u0:u0 + side] = m
    gs = g * px_per_m
    for r in range(grid.rows + 1):
        for c in range(grid.cols + 1):
            uc, vc = to_px(c * p - g / 2, r * p - g / 2)
            img[int(round(vc - gs / 2)):int(round(vc + gs / 2)),
                int(round(uc - gs / 2)):int(round(uc + gs / 2))] = 0
    M = np.array([[1.0 / px_per_m, 0, -x_off],
                  [0, -1.0 / px_per_m, y_top],
                  [0, 0, 1.0]])
    return img, M


def draw_detections(image, ids, corners, pose=None, K=None, D=None, grid=None):
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    for i, c in zip(ids, corners):
        cv2.polylines(out, [c.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1)
        cv2.putText(out, str(i), tuple(c.mean(0).astype(int)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (0, 0, 255), 1)
    if pose is not None and K is not None:
        T = pose["T_cam_grid"]
        rvec, _ = cv2.Rodrigues(T[:3, :3])
        L = grid.pitch if grid is not None else 0.1
        Dz = np.zeros(5) if D is None else np.asarray(D, float)
        cv2.drawFrameAxes(out, K, Dz, rvec, T[:3, 3], L)
        cv2.putText(out, "rms %.2f px, %d tags" % (pose["rms_px"], pose["n_tags"]), (10, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out
