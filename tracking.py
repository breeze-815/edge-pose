"""Temporal front end for EdgePose: tracking, camera-motion compensation, detector-miss rescue, smoothing.

numpy + opencv only.  All timing is in seconds from frame timestamps (never a fixed fps).

    import edgepose as ep, tracking
    pipe = tracking.TrackingPipeline(ep.EdgePose("models", pose="s"), target="lock")
    for t, frame in stream:                       # t in seconds
        for st in pipe(frame, t):                 # list[TrackState]
            ...                                   # st.id, st.kpts, st.scores, st.kpts_f, st.src, ...
    series = tracking.series_from_video("clip.mp4", tracking.TrackingPipeline(ep.EdgePose()))   # {id: TrackSeries}

Per frame (TrackingPipeline.__call__):
 1. detector boxes >= low (0.1), at most 20;
 2. camera ego-motion (sparse LK + similarity, person boxes masked) warps the Kalman predictions, the stored skeletons
    and the filter states into the current frame;
 3. association on buffered IoU (C-BIoU, Yang et al. WACV 2023): high boxes vs tracks (>= match1), then low boxes vs the
    remaining confirmed tracks (>= match2);
 4. pose on matched and new-candidate boxes: rotated crop when the track's previous body angle |a| >= 20 deg
    (unless the track's last comparison preferred the axis-aligned crop), else axis-aligned; a second pass with the
    other crop (rotated by the new skeleton's angle when it is tilted >= 20 deg) runs for new boxes and when a
    comparison is due (0.5 s since the last one, body angle moved >= 15 deg, or first-pass mean body-joint score
    < 0.5); a wide box whose axis-aligned skeleton fails (no torso) is also tried at +90 and -90 deg (lying person);
    the best pass by mean body-joint score is kept; a track keeps its last body angle for 1 s while the torso is
    unseen.  (A high camera makes upright people look tilted by 15-25 deg; comparing every frame cost 0.85 extra pose
    crops per frame on the CAUCAFall dev clips.)
 5. keypoint gate: low-box matches need mean body-joint score >= 0.3 and OKS(new, predicted skeleton) >= 0.5; high-box
    matches only a loose OKS >= 0.1 (IoU >= 0.3 with the prediction or a plausible skeleton when OKS cannot be
    computed); rejected matches leave the track unmatched;
 6. rescue of confirmed unmatched tracks: box from the predicted skeleton (score >= 0.3, >= 4 points, x1.25), pose only,
    accepted if mean body-joint score >= 0.3, for at most 0.5 s after the last detector match; then coasting until
    max_age_s after the last observation, then deletion;
 7. new tentative tracks from unmatched boxes >= new (0.35), confirmed after min_hits observations.
 Before 6 and 7 commit, OKS-NMS drops duplicate observations of one person (two overlapping detector boxes on the same
 body give nearly the same skeleton, OKS >= 0.5): the oldest track keeps it; a new or tentative track's box nested in
 a confirmed track's box (intersection >= 70% of the smaller) is dropped unless it carries its own distinct skeleton
 (blurred frames give several nested boxes per body).  Rescues duplicating an observed skeleton are rejected.
Evidence (survey eng): E5-E8 full frame rate, BIoU +2.9 recall points, tracker < 0.5 ms; E7 rescue +2.0 and ungated low
boxes harmful; E14 ego-motion; E15 rotated crops.  Never filter boxes by aspect ratio (a lying person is wide).
"""
from __future__ import annotations

import dataclasses
import time

import cv2
import numpy as np

import edgepose as ep
import rotpose

BODY = rotpose.BODY
KPT_THR = rotpose.KPT_THR
COCO_SIGMAS = np.array([.26, .25, .25, .35, .35, .79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89]) / 10.0

# ----------------------------------------------------------------------------- TrackSeries
SERIES_SPEC = {      # key: (dtype, shape with None = number of frames T)
    "t": (np.float64, (None,)), "kpts": (np.float32, (None, 17, 2)), "scores": (np.float32, (None, 17)),
    "box": (np.float32, (None, 4)), "box_score": (np.float32, (None,)), "src": (np.int8, (None,)),
    "angle": (np.float32, (None,)), "ego": (np.float32, (None, 2, 3)), "img_hw": (np.int32, (2,)),
    "fps": (np.float64, ()), "track_id": (np.int64, ()), "source": (np.str_, ()),
}
SERIES_OPTIONAL = {"roll_pitch": (np.float32, (None, 2)),       # camera roll, pitch (deg) from a robot IMU
                   "frame": (np.int64, (None,))}                 # source frame index of each row (added by this module)
SRC_DET, SRC_RESCUED, SRC_LOW, SRC_NONE = 0, 1, 2, -1


class TrackSeries(dict):
    """One person track of one video: a dict of numpy arrays (keys of SERIES_SPEC) that also
    allows attribute access (s.kpts is s["kpts"]).  t: seconds; kpts NaN and scores 0 where not observed; src codes
    0 detector >= high, 2 low box accepted by the keypoint gate, 1 rescued, -1 coasting; ego maps row i-1 -> row i."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k) from None

    def __setattr__(self, k, v):
        self[k] = v

    @property
    def n_frames(self) -> int:
        return len(self["t"])


def new_series(n: int, img_hw=(0, 0), fps: float = float("nan"), track_id: int = -1, source: str = "") -> TrackSeries:
    """Empty TrackSeries of n rows: nothing observed (kpts/box NaN, scores 0, src -1), ego identity in row 0, then
    NaN."""
    ego = np.full((n, 2, 3), np.nan, np.float32)
    if n:
        ego[0] = np.eye(2, 3)
    return TrackSeries(t=np.zeros(n), kpts=np.full((n, 17, 2), np.nan, np.float32),
                       scores=np.zeros((n, 17), np.float32), box=np.full((n, 4), np.nan, np.float32),
                       box_score=np.full(n, np.nan, np.float32),
                       src=np.full(n, -1, np.int8), angle=np.zeros(n, np.float32), ego=ego,
                       img_hw=np.asarray(img_hw, np.int32), fps=np.float64(fps), track_id=np.int64(track_id),
                       source=str(source))


def check_series(s) -> None:
    """Raise ValueError if `s` does not follow SERIES_SPEC (required keys, dtypes, shapes, monotonic t)."""
    n = len(np.asarray(s["t"]))
    for k, (dt, shape) in {**SERIES_SPEC, **{k: v for k, v in SERIES_OPTIONAL.items() if k in s}}.items():
        if k not in s:
            raise ValueError(f"TrackSeries: missing key {k!r}")
        a = np.asarray(s[k])
        want = tuple(n if d is None else d for d in shape)
        if a.shape != want or (dt is not np.str_ and a.dtype != dt) or (dt is np.str_ and a.dtype.kind != "U"):
            raise ValueError(f"TrackSeries[{k!r}]: got {a.dtype} {a.shape}, want {np.dtype(dt)} {want}")
    if n > 1 and not np.all(np.diff(s["t"]) > 0):
        raise ValueError("TrackSeries: t must be strictly increasing")


def save_series(path: str, series) -> None:
    """Write a TrackSeries to `path` (.npz, exactly this file name, no pickle)."""
    check_series(series)
    with open(path, "wb") as f:
        np.savez(f, **{k: np.asarray(v) for k, v in series.items()})


def load_series(path: str) -> TrackSeries:
    """Read a TrackSeries written by save_series (scalars come back as np.float64 / np.int64 / str)."""
    out = TrackSeries()
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            a = z[k]
            if k == "source":
                a = str(a[()])
            elif a.ndim == 0:
                a = a[()]                                  # np.float64 / np.int64 scalar
            out[k] = a
    return out


# ----------------------------------------------------------------------------- One-Euro filter
class OneEuro:
    """Causal One-Euro filter (Casiez et al. CHI 2012) on arrays of any shape, element-wise, with timestamp-based dt.

    __call__(t, x, scale=1.0): `scale` sets the speed unit (pass torso length or box height in pixels, so beta is in
    body units per second).  NaN entries leave that element's state untouched and come back NaN; an element unobserved
    for more than reset_gap_s (0.3 s) restarts from its next value.  Defaults (min_cutoff 1 Hz, beta 7 per unit/s,
    d_cutoff 1 Hz) follow eng E10/E11: ~20-30 ms lag, jitter about halved at 20-30 fps."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 7.0, d_cutoff: float = 1.0, reset_gap_s: float = 0.3):
        self.min_cutoff, self.beta, self.d_cutoff, self.reset_gap_s = min_cutoff, beta, d_cutoff, reset_gap_s
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(dt, fc):
        return 1.0 / (1.0 + 1.0 / (2.0 * np.pi * fc * dt))

    def reset(self) -> None:
        self.x = self.dx = self.t = None

    def warp(self, A) -> None:
        """Move a (..., 2) point state by a 2x3 transform (camera ego-motion), so filtered points follow the image."""
        if self.x is not None and A is not None and self.x.shape[-1:] == (2,):
            self.x = self.x @ np.asarray(A)[:, :2].T + np.asarray(A)[:, 2]

    def __call__(self, t: float, x, scale=1.0) -> np.ndarray:
        x = np.asarray(x, np.float64)
        if self.x is None or self.x.shape != x.shape:
            self.x, self.dx, self.t = np.full(x.shape, np.nan), np.zeros(x.shape), np.full(x.shape, -np.inf)
        ok = np.isfinite(x)
        dt = t - self.t
        fresh = ok & ((dt > self.reset_gap_s) | ~np.isfinite(self.x))
        upd = ok & ~fresh & (dt > 0)
        if fresh.any():
            self.x[fresh], self.dx[fresh], self.t[fresh] = x[fresh], 0.0, t
        if upd.any():
            sc = np.broadcast_to(np.asarray(scale, np.float64), x.shape)[upd]
            sc = np.where(np.isfinite(sc) & (sc > 0), sc, 1.0)
            d, xp, dxp = dt[upd], self.x[upd], self.dx[upd]
            dx = dxp + self._alpha(d, self.d_cutoff) * ((x[upd] - xp) / d / sc - dxp)
            a = self._alpha(d, self.min_cutoff + self.beta * np.abs(dx))
            self.x[upd], self.dx[upd], self.t[upd] = xp + a * (x[upd] - xp), dx, t
        return np.where(ok, self.x, np.nan)


# ----------------------------------------------------------------------------- camera ego-motion
class EgoMotion:
    """Frame-to-frame camera motion as a similarity transform (eng E14: ~2 ms, robust to real blur; never homography
    or ECC, their tails are bad).  goodFeaturesToTrack on the `width`-wide grey frame with person boxes (dilated 10%)
    masked, pyramidal LK, cv2.estimateAffinePartial2D (RANSAC).

    __call__(frame_bgr, person_boxes) -> (A (2, 3) mapping previous-frame pixels to current-frame pixels at full
    resolution, inlier ratio) or (None, 0.0) on the first frame / failure.  person_boxes are this frame's boxes; they
    mask the feature search when this frame becomes the previous one."""

    def __init__(self, width: int = 320, max_corners: int = 200, box_dilate: float = 0.1, min_points: int = 8,
                 ransac_px: float = 3.0):
        self.width, self.max_corners, self.box_dilate = width, max_corners, box_dilate
        self.min_points, self.ransac_px = min_points, ransac_px
        self.prev = self.prev_mask = None

    def reset(self) -> None:
        self.prev = self.prev_mask = None

    def __call__(self, frame_bgr: np.ndarray, person_boxes=None):
        H, W = frame_bgr.shape[:2]
        w = min(self.width, W)
        h = max(1, int(round(H * w / W)))
        grey = frame_bgr if frame_bgr.ndim == 2 else cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(grey, (w, h), interpolation=cv2.INTER_AREA)
        f = np.array([W / w, H / h])
        mask = np.full((h, w), 255, np.uint8)
        for b in np.asarray(person_boxes if person_boxes is not None else [], np.float64).reshape(-1, 4):
            dx, dy = self.box_dilate * (b[2] - b[0]), self.box_dilate * (b[3] - b[1])
            x1, y1 = int(max(0, np.floor((b[0] - dx) / f[0]))), int(max(0, np.floor((b[1] - dy) / f[1])))
            x2, y2 = int(np.ceil((b[2] + dx) / f[0])) + 1, int(np.ceil((b[3] + dy) / f[1])) + 1
            mask[y1:y2, x1:x2] = 0
        A, inl = None, 0.0
        if self.prev is not None and self.prev.shape == g.shape:
            pts = cv2.goodFeaturesToTrack(self.prev, maxCorners=self.max_corners, qualityLevel=0.01, minDistance=8,
                                          blockSize=3, mask=self.prev_mask)
            if pts is not None and len(pts) >= self.min_points:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, pts, None, winSize=(21, 21), maxLevel=3)
                ok = st.ravel() == 1
                if ok.sum() >= self.min_points:
                    p0, p1 = pts[ok].reshape(-1, 2) * f, nxt[ok].reshape(-1, 2) * f
                    M, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                                             ransacReprojThreshold=self.ransac_px * f[0])
                    if M is not None:
                        A, inl = M.astype(np.float64), float(inliers.mean())
        self.prev, self.prev_mask = g, mask
        return A, inl


def apply_affine(A, pts) -> np.ndarray:
    """2x3 transform applied to points (..., 2)."""
    A = np.asarray(A, np.float64)
    return np.asarray(pts, np.float64) @ A[:, :2].T + A[:, 2]


# ----------------------------------------------------------------------------- boxes, matching, OKS
def iou_matrix(a, b) -> np.ndarray:
    """IoU between xyxy boxes a (N, 4) and b (M, 4) -> (N, M)."""
    a, b = np.asarray(a, np.float64).reshape(-1, 4), np.asarray(b, np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), -1)
    area = lambda x: np.prod(np.clip(x[:, 2:] - x[:, :2], 0, None), -1)    # noqa: E731
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def buffered(boxes, k: float) -> np.ndarray:
    """Boxes grown by k x width on the left and on the right and k x height on top and bottom (C-BIoU buffer)."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    return b + np.stack([-w, -h, w, h], 1) * k


def biou_matrix(a, b, k: float) -> np.ndarray:
    """Buffered IoU: IoU of both box sets grown by `k` (k = 0 is plain IoU)."""
    return iou_matrix(buffered(a, k), buffered(b, k))


def greedy_match(sim, thr: float) -> list:
    """One-to-one matching on a similarity matrix, best pair first, pairs with sim >= thr; [(row, col), ...]."""
    sim = np.asarray(sim, np.float64)
    if sim.size == 0:
        return []
    ii, jj = np.nonzero(sim >= thr)
    order = np.argsort(-sim[ii, jj], kind="stable")
    rows, cols, pairs = set(), set(), []
    for o in order:
        i, j = int(ii[o]), int(jj[o])
        if i not in rows and j not in cols:
            pairs.append((i, j))
            rows.add(i)
            cols.add(j)
    return pairs


def oks(k_new, s_new, k_ref, s_ref, area: float, thr: float = KPT_THR, min_pts: int = 4) -> float:
    """COCO object keypoint similarity between two skeletons over joints valid (score >= thr, finite) in both;
    `area` = s^2 (box area of the reference).  NaN when fewer than min_pts joints are shared."""
    k_new, k_ref = np.asarray(k_new, np.float64), np.asarray(k_ref, np.float64)
    ok = (np.asarray(s_new) >= thr) & (np.asarray(s_ref) >= thr) & np.isfinite(k_new).all(1) & np.isfinite(k_ref).all(1)
    if ok.sum() < min_pts or not area > 0:
        return float("nan")
    d2 = np.sum((k_new[ok] - k_ref[ok]) ** 2, 1)
    return float(np.mean(np.exp(-d2 / (2.0 * area * (2.0 * COCO_SIGMAS[ok]) ** 2))))


def kpt_box(kpts, scores, pad: float = 1.25, thr: float = KPT_THR, min_pts: int = 4, min_half: float = 8.0):
    """xyxy box around the keypoints with score >= thr (at least min_pts), half-size x pad; None if too few points."""
    k = np.asarray(kpts, np.float64)
    ok = (np.asarray(scores) >= thr) & np.isfinite(k).all(1)
    if ok.sum() < min_pts:
        return None
    lo, hi = k[ok].min(0), k[ok].max(0)
    c, half = (lo + hi) / 2, np.maximum((hi - lo) / 2 * pad, min_half)
    return np.r_[c - half, c + half]


def box_area(b) -> float:
    return float(max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0))


# ----------------------------------------------------------------------------- Kalman filter + tracker
class KalmanBox:
    """Kalman filter on (cx, cy, a = w/h, h) with velocities per second (ByteTrack's state layout).  The centre moves
    with constant velocity; the size (a, h) is a random walk: it is NOT extrapolated.  ByteTrack extrapolates a and h
    too, which collapses the predicted box at the impact of a fall (h falling and a rising fast: w = a x h dropped by
    ~64% in one frame), so a continuously detected fall lost its match and got a new id one frame after impact.  The
    size velocities x[6:8] therefore stay 0.  ByteTrack's per-frame noise (pos 1/20, vel 1/160 of h) is made
    time-based: variances scale with dt * FPS_REF.  Aspect noise is relative to a (ByteTrack: absolute 0.01 / 0.1), so
    a person lying down (a 0.4 -> 2.5) is followed.
    """
    W_POS, W_VEL, FPS_REF = 1.0 / 20, 1.0 / 160, 30.0

    def __init__(self, box, t: float):
        z = self.xyah(box)
        self.x, self.t = np.r_[z, np.zeros(4)], float(t)
        f, (a, h) = self.FPS_REF, z[2:]
        std = [2 * self.W_POS * h, 2 * self.W_POS * h, 2 * self.W_POS * a, 2 * self.W_POS * h,
               10 * self.W_VEL * h * f, 10 * self.W_VEL * h * f, 10 * self.W_VEL * a * f, 10 * self.W_VEL * h * f]
        self.P = np.diag(np.square(std))

    @staticmethod
    def xyah(b) -> np.ndarray:
        w, h = max(b[2] - b[0], 1e-3), max(b[3] - b[1], 1e-3)
        return np.array([b[0] + w / 2, b[1] + h / 2, w / h, h], np.float64)

    def box(self) -> np.ndarray:
        cx, cy, a, h = self.x[:4]
        h, a = max(h, 1.0), max(a, 1e-2)
        return np.array([cx - a * h / 2, cy - h / 2, cx + a * h / 2, cy + h / 2])

    def center(self) -> np.ndarray:
        return self.x[:2].copy()

    def predict(self, t: float) -> None:
        dt = float(t) - self.t
        if dt <= 0:
            return
        F = np.eye(8)
        F[:2, 4:6] = dt * np.eye(2)                    # centre only: the size is not extrapolated (see class doc)
        f, a, h = self.FPS_REF, abs(self.x[2]), abs(self.x[3])
        q = np.square([self.W_POS * h, self.W_POS * h, self.W_POS * a, self.W_POS * h,
                       self.W_VEL * h * f, self.W_VEL * h * f, self.W_VEL * a * f, self.W_VEL * h * f]) * (dt * f)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + np.diag(q)
        self.t = float(t)

    def update(self, box) -> None:
        z = self.xyah(box)
        a, h = abs(self.x[2]), abs(self.x[3])
        R = np.diag(np.square([self.W_POS * h, self.W_POS * h, self.W_POS * a, self.W_POS * h]))
        S = self.P[:4, :4] + R
        K = np.linalg.solve(S, self.P[:4, :]).T                     # P H^T S^-1 (S symmetric)
        self.x = self.x + K @ (z - self.x[:4])
        self.P = self.P - K @ self.P[:4, :]

    def warp(self, A) -> None:
        """Apply a 2x3 similarity (camera motion, previous -> current frame) to the state and covariance."""
        A = np.asarray(A, np.float64)
        L = A[:, :2]
        s = float(np.sqrt(abs(np.linalg.det(L))))
        T = np.zeros((8, 8))
        T[0:2, 0:2] = T[4:6, 4:6] = L
        T[2, 2] = T[6, 6] = 1.0
        T[3, 3] = T[7, 7] = s
        self.x = T @ self.x
        self.x[:2] += A[:, 2]
        self.P = T @ self.P @ T.T

    def stop_size_velocity(self) -> None:
        """Zero the aspect and height velocities (done while coasting, as ByteTrack does for h)."""
        self.x[6:8] = 0.0


class Track:
    """One tracked person: Kalman state, bookkeeping times (s) and the pipeline's skeleton / filter state."""

    def __init__(self, tid: int, box, score: float, t: float, confirmed: bool):
        self.id, self.kf, self.confirmed = tid, KalmanBox(box, t), confirmed
        self.t_first = self.t_obs = self.t_det = float(t)     # birth, last observation (det/rescue), last det match
        self.hits, self.score, self.box = 1, float(score), np.asarray(box, np.float64)
        self.kpts = self.kscores = self.c_obs = None          # last skeleton (current-frame coords) and KF centre then
        self.body_angle, self.body_angle_t = float("nan"), float(t)
        # last rotated-vs-axis-aligned comparison: time, body angle then, winner; last failed +-90 (lying) trial
        self.test_t, self.test_angle, self.prefer_rot, self.lying_t = -np.inf, float("nan"), True, -np.inf
        self.evid, self.evid_max, self.t_evid = 0.0, 0.0, None   # person evidence: EMA of box score x body score
        self.filter, self.kpts_f = None, np.full((17, 2), np.nan, np.float32)
        self.now = None                                       # this frame's observation dict (or None = coasting)

    def predicted_skeleton(self):
        """Last skeleton moved by the Kalman centre displacement since it was observed (ego already applied)."""
        if self.kpts is None:
            return None
        return self.kpts + (self.kf.center() - self.c_obs)


class ByteTrackLite:
    """ByteTrack-style two-stage tracker in numpy (greedy matching on buffered IoU, no scipy / lap), time based.

    update(boxes, scores, t, ego=None) -> confirmed tracks observed at t (box-only use).  TrackingPipeline drives the
    steps itself: predict -> associate -> observe / spawn -> prune.  Tracks spawned on the first update are confirmed
    at once (as ByteTrack); later ones after min_hits observations.  Tentative tracks die when missed once, confirmed
    ones max_age_s after their last observation.  Boxes are never filtered by aspect ratio."""

    def __init__(self, high: float = 0.3, low: float = 0.1, new: float = 0.35, biou: float = 0.5, match1: float = 0.2,
                 match2: float = 0.5, max_age_s: float = 1.0, min_hits: int = 2):
        self.high, self.low, self.new, self.biou = high, low, new, biou
        self.match1, self.match2, self.max_age_s, self.min_hits = match1, match2, max_age_s, min_hits
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self.next_id, self.t, self.n_updates = 1, None, 0

    def predict(self, t: float, ego=None) -> None:
        for tr in self.tracks:
            if tr.t_obs < tr.kf.t:                           # missed at the previous step -> coasting
                tr.kf.stop_size_velocity()
            tr.kf.predict(t)
            if ego is not None:
                tr.kf.warp(ego)
        self.t = float(t)

    def associate(self, boxes, scores):
        """Stage 1: high boxes vs confirmed tracks, then vs tentative tracks (BIoU >= match1); stage 2: low boxes vs
        the remaining confirmed tracks (BIoU >= match2).  Returns (stage1 [(track, det)], stage2, free high det idx)."""
        boxes, scores = np.asarray(boxes, np.float64).reshape(-1, 4), np.asarray(scores, np.float64).reshape(-1)
        hi = np.flatnonzero(scores >= self.high)
        lo = np.flatnonzero((scores >= self.low) & (scores < self.high))

        def match(trs, dets, thr):
            if not trs or len(dets) == 0:
                return []
            sim = biou_matrix(np.array([tr.kf.box() for tr in trs]), boxes[dets], self.biou)
            return [(trs[i], int(dets[j])) for i, j in greedy_match(sim, thr)]

        conf = [tr for tr in self.tracks if tr.confirmed]
        m1 = match(conf, hi, self.match1)
        free = np.array([d for d in hi if d not in {j for _, j in m1}], int)
        m1 += match([tr for tr in self.tracks if not tr.confirmed], free, self.match1)
        free = [int(d) for d in hi if d not in {j for _, j in m1}]
        taken = {id(tr) for tr, _ in m1}
        m2 = match([tr for tr in conf if id(tr) not in taken], lo, self.match2)
        return m1, m2, free

    def observe(self, tr: Track, box, score: float, t: float, detector: bool = True) -> None:
        tr.kf.update(box)
        tr.t_obs, tr.hits, tr.box = float(t), tr.hits + 1, np.asarray(box, np.float64)
        if detector:
            tr.t_det, tr.score = float(t), float(score)
        if tr.hits >= self.min_hits:
            tr.confirmed = True

    def spawn(self, box, score: float, t: float) -> Track:
        tr = Track(self.next_id, box, score, t, confirmed=self.n_updates == 0 or self.min_hits <= 1)
        self.next_id += 1
        self.tracks.append(tr)
        return tr

    def prune(self, t: float) -> None:
        self.tracks = [tr for tr in self.tracks if (tr.confirmed and t - tr.t_obs <= self.max_age_s) or tr.t_obs == t]
        self.n_updates += 1

    def update(self, boxes, scores, t: float, ego=None) -> list:
        """Box-only tracking step; returns the confirmed tracks observed at t."""
        boxes, scores = np.asarray(boxes, np.float64).reshape(-1, 4), np.asarray(scores, np.float64).reshape(-1)
        self.predict(t, ego)
        m1, m2, free = self.associate(boxes, scores)
        for tr, d in m1 + m2:
            self.observe(tr, boxes[d], scores[d], t)
        for d in free:
            if scores[d] >= self.new:
                self.spawn(boxes[d], scores[d], t)
        self.prune(t)
        return [tr for tr in self.tracks if tr.confirmed and tr.t_obs == t]


# ----------------------------------------------------------------------------- full pipeline
@dataclasses.dataclass
class TrackState:
    """One person in one frame.  box = box the pose ran on (NaN when coasting); box_score NaN unless src is 0 or 2;
    kpts NaN / scores 0 when coasting; kpts_f = One-Euro filtered keypoints (NaN where score < 0.3; for display and
    rules, not for the latency-critical warning path); angle = crop rotation used (deg); age_s = seconds since the last
    observation (0 when observed); reacquired = lock target switched to a new internal track on this frame;
    box_pred = Kalman box in this frame; internal_id = the tracker's own id (differs from id after a lock
    re-acquisition)."""
    id: int
    t: float
    box: np.ndarray
    box_score: float
    kpts: np.ndarray
    scores: np.ndarray
    kpts_f: np.ndarray
    src: int
    angle: float
    hits: int
    age_s: float
    confirmed: bool
    reacquired: bool = False
    box_pred: np.ndarray | None = None
    internal_id: int = -1


class TrackingPipeline:
    """EdgePose + tracker + ego-motion + rotation-aware pose + rescue + smoothing; see the module docstring.

    target: "all" (every live track, tentative ones with confirmed=False), "largest" (the confirmed track with the
    largest key = Kalman box area x person evidence, where person evidence = best EMA (evid_tau_s) of detector score
    x mean body-joint score; halved while coasting; the current main track gets x main_stick; while `hold_main` is
    True - set by a caller, e.g. monitor.py while the watched person is down - the current main track is kept as
    long as it exists), "lock" (one target: the largest confirmed track at start; see _reacquire for how it is
    found again after a loss; after reacquire_s without it a new target is locked under a new id).
    ego: True (EgoMotion()), False, or any callable(frame, boxes) -> (A or None, inlier ratio).
    pose_fn(img, boxes, angles, kpts_prev) -> (kpts, scores) replaces rotpose.pose_rotated(edgepose.pose, ...) (tests).
    Rotation: min_angle (20 deg) to use a rotated crop; the rotated / axis-aligned comparison of a track is repeated
    only when due (retest_s 0.5 s, body angle moved retest_deg 15 deg, or first-pass body score < retest_score 0.5),
    see _pose.  nest_frac (0.7): nested-box duplicate rule, see _duplicate.
    Other keyword arguments go to ByteTrackLite.  After each call: last_ego (2x3 or None), last_dets (boxes, scores),
    last_timing (seconds: total, det, ego, pose = first pose pass, pose2 = rotation/fallback second passes, rescue =
    rescue pose runs; n_pose, n_pose2, n_rescue crops)."""

    def __init__(self, edgepose: ep.EdgePose, target: str = "all", rotate: bool = True, ego=True, rescue: bool = True,
                 smooth: bool = True, *, gate_score: float = 0.3, gate_oks: float = 0.5, gate_oks_high: float = 0.1,
                 dup_oks: float = 0.5, skel_max_age_s: float = 0.3, rescue_max_s: float = 0.5, min_angle: float = 20.0,
                 angle_keep_s: float = 1.0, retest_s: float = 0.5, retest_deg: float = 15.0, retest_score: float = 0.5,
                 nest_frac: float = 0.7,
                 evid_tau_s: float = 0.5, main_stick: float = 1.25, reacquire_s: float = 3.0, max_boxes: int = 20,
                 min_inlier_ratio: float = 0.25, one_euro=(1.0, 7.0, 1.0), pose_fn=None, **tracker_kw):
        if target not in ("all", "largest", "lock"):
            raise ValueError("target must be 'all', 'largest' or 'lock'")
        self.ep, self.target, self.rotate, self.rescue, self.smooth = edgepose, target, rotate, rescue, smooth
        self.ego = EgoMotion() if ego is True else (ego or None)
        self.pose_fn = pose_fn or (lambda img, b, a, k: rotpose.pose_rotated(edgepose.pose, img, b, a, k))
        self.gate_score, self.gate_oks, self.gate_oks_high, self.dup_oks = gate_score, gate_oks, gate_oks_high, dup_oks
        self.retest_s, self.retest_deg, self.retest_score = retest_s, retest_deg, retest_score
        self.nest_frac = nest_frac
        self.skel_max_age_s, self.rescue_max_s, self.min_angle = skel_max_age_s, rescue_max_s, min_angle
        self.reacquire_s, self.max_boxes, self.min_inlier_ratio = reacquire_s, max_boxes, min_inlier_ratio
        self.angle_keep_s, self.evid_tau_s, self.main_stick = angle_keep_s, evid_tau_s, main_stick
        self.one_euro = one_euro
        self.tracker = ByteTrackLite(**tracker_kw)
        self.reset()

    def reset(self) -> None:
        self.tracker.reset()
        if self.ego is not None and hasattr(self.ego, "reset"):
            self.ego.reset()
        self.lock_track, self.lock_id, self.lock_ref, self.main_track = None, None, None, None
        self.lock_kpts = None              # last observed skeleton of the lock target ((17, 2), scores), ego-warped
        self.lock_sep: set = set()         # internal ids seen in the same frame as the lock target, elsewhere
        self.hold_main = False
        self.last_ego, self.last_dets, self.last_timing = None, None, {}

    # -- pose with rotation logic --------------------------------------------------------------------------------
    def _pose(self, img, boxes, tracks, prev_kpts, t, tm, key):
        """Pose for boxes; tracks[i] = the track the box belongs to (None = new candidate), prev_kpts[i] its predicted
        skeleton (NaN where invalid) or None.  First pass: rotated by the track's body angle when |angle| >=
        min_angle and the track's last comparison did not prefer the axis-aligned crop, else axis-aligned.  Second
        pass (kept if its mean body-joint score is higher): the other crop (axis-aligned, or rotated by the new
        skeleton's angle when it is tilted >= min_angle, else by the track's previous angle when that is), or +-90 deg
        for a wide box whose skeleton has no torso and no angle is known.  The second pass runs for new boxes
        and whenever a comparison is due for the track: first-pass mean body-joint score < retest_score (0.5; clear
        upright skeletons score ~0.7), body angle moved >= retest_deg since the last comparison, or retest_s elapsed
        (a failed +-90 trial waits retest_s).
        Returns kpts, scores, angle used and per box the comparison record for _observe (None = no comparison)."""
        n = len(boxes)
        if n == 0:
            return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32), np.zeros(0, np.float32), []
        prev = np.array([tr.body_angle if tr else np.nan for tr in tracks], np.float64)
        prefer = np.array([tr.prefer_rot if tr else True for tr in tracks])
        a1 = np.where(self.rotate & prefer & (np.abs(np.nan_to_num(prev)) >= self.min_angle), prev, 0.0)
        kp1 = np.stack([np.full((17, 2), np.nan) if k is None else k for k in prev_kpts])
        t0 = time.perf_counter()
        k, s = self.pose_fn(img, boxes, a1, kp1)
        k, s = np.array(k, np.float32), np.array(s, np.float32)
        tm[key] += time.perf_counter() - t0
        tm["n_" + key] += n
        used, tests = a1.astype(np.float32), [None] * n
        if not self.rotate:
            return k, s, used, tests
        body = s[:, BODY].mean(1)
        ang = np.array([rotpose.body_axis_angle(k[i], s[i]) for i in range(n)])
        now = np.where(np.isfinite(ang), ang, prev)
        due = np.array([tr is None or body[i] < self.retest_score or t - tr.test_t >= self.retest_s
                        or abs((now[i] - tr.test_angle + 180.0) % 360.0 - 180.0) >= self.retest_deg
                        for i, tr in enumerate(tracks)])
        big = lambda a: np.abs(np.nan_to_num(a)) >= self.min_angle                             # noqa: E731
        alt = np.where(big(ang), ang, prev)        # rotation to try: the new skeleton's tilt, else the track's angle
        tilt = due & (a1 == 0) & big(alt)
        back = due & (a1 != 0)                                                  # rotated first: try axis-aligned
        wide = (boxes[:, 2] - boxes[:, 0]) >= (boxes[:, 3] - boxes[:, 1])
        lying = (a1 == 0) & ~tilt & (body < self.gate_score) & wide & \
            np.array([tr is None or t - tr.lying_t >= self.retest_s for tr in tracks])   # torso missing, wide box
        one, nl = np.flatnonzero(tilt | back), int(lying.sum())
        idx = np.r_[one, np.flatnonzero(lying), np.flatnonzero(lying)].astype(int)
        if len(idx):
            a2 = np.r_[np.where(tilt[one], alt[one], 0.0), np.full(nl, 90.0), np.full(nl, -90.0)]
            kp2 = rotpose.mask_kpts(k[idx], s[idx])
            kp2[len(one):] = np.nan                                             # +-90: crop size from the box
            t0 = time.perf_counter()
            k2, s2 = self.pose_fn(img, boxes[idx], a2, kp2)
            k2, s2 = np.asarray(k2, np.float32), np.asarray(s2, np.float32)
            tm["pose2"] += time.perf_counter() - t0
            tm["n_pose2"] += len(idx)
            won = np.zeros(n, bool)
            for j, i in enumerate(idx):                                         # keep the best pass per box
                if s2[j, BODY].mean() > s[i, BODY].mean():
                    k[i], s[i], used[i], won[i] = k2[j], s2[j], a2[j], True
            for i in set(idx.tolist()):
                tests[i] = dict(prefer_rot=bool(used[i] != 0), lying_failed=bool(lying[i] and not won[i]),
                                angle=float(now[i]))
        return k, s, used, tests

    # -- one frame -------------------------------------------------------------------------------------------------
    def __call__(self, frame_bgr: np.ndarray, t: float) -> list:
        t, T0 = float(t), time.perf_counter()
        tm = dict(det=0.0, ego=0.0, pose=0.0, pose2=0.0, rescue=0.0, n_pose=0, n_pose2=0, n_rescue=0)
        trk = self.tracker
        boxes, scores = self.ep.detector(frame_bgr, score_thr=trk.low)
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)[: self.max_boxes]
        scores = np.asarray(scores, np.float64).reshape(-1)[: self.max_boxes]
        tm["det"] = time.perf_counter() - T0
        self.last_dets = (boxes, scores)

        A = None
        if self.ego is not None:
            t0 = time.perf_counter()
            A, inl = self.ego(frame_bgr, boxes)
            if A is not None and inl < self.min_inlier_ratio:
                A = None
            tm["ego"] = time.perf_counter() - t0
        self.last_ego = A
        trk.predict(t, A)
        for tr in trk.tracks:
            tr.now = None
            if A is not None:
                if tr.kpts is not None:
                    tr.kpts, tr.c_obs = apply_affine(A, tr.kpts), apply_affine(A, tr.c_obs)
                if tr.filter is not None:
                    tr.filter.warp(A)
        if A is not None and self.lock_ref is not None:
            self.lock_ref = np.r_[apply_affine(A, self.lock_ref[:2]), apply_affine(A, self.lock_ref[2:])]
            if self.lock_kpts is not None:
                self.lock_kpts = (apply_affine(A, self.lock_kpts[0]), self.lock_kpts[1])

        # association + pose on matched and new-candidate boxes
        m1, m2, free = trk.associate(boxes, scores)
        reqs = [(tr, d, 1) for tr, d in m1] + [(tr, d, 2) for tr, d in m2] + \
               [(None, d, 0) for d in free if scores[d] >= trk.new]
        prev_k = [rotpose.mask_kpts(tr.predicted_skeleton(), tr.kscores) if tr and tr.kpts is not None else None
                  for tr, _, _ in reqs]
        K, S, ANG, TST = self._pose(frame_bgr, boxes[[d for _, d, _ in reqs]].reshape(-1, 4), [tr for tr, _, _ in reqs],
                                    prev_k, t, tm, "pose")
        tests = {d: x for (_, d, _), x in zip(reqs, TST)}       # rotation comparison record per detection
        cands, released = [], []                                # cands: (track or None, det, k, s, angle, src)
        for (tr, d, stage), k, s, a in zip(reqs, K, S, ANG):
            if tr is None:
                cands.append((None, d, k, s, a, SRC_DET))
            elif self._gate(tr, k, s, t, stage, boxes[d]):
                cands.append((tr, d, k, s, a, SRC_DET if stage == 1 else SRC_LOW))
            elif stage == 1:
                released.append((d, k, s, a, tr))
        # a high box rejected by one track gets a second chance with the other unmatched tracks (e.g. the new track of
        # the person it belongs to); boxes nobody takes become new-track candidates
        if released:
            claimed = {id(c[0]) for c in cands if c[0] is not None}
            free_tr = [tr for tr in trk.tracks if id(tr) not in claimed]
            taken = set()
            if free_tr:
                sim = biou_matrix(np.array([tr.kf.box() for tr in free_tr]), boxes[[r[0] for r in released]], trk.biou)
                for j, r in enumerate(released):
                    sim[[i for i, tr in enumerate(free_tr) if tr is r[4]], j] = -1.0
                for i, j in greedy_match(sim, trk.match1):
                    d, k, s, a, _ = released[j]
                    if self._gate(free_tr[i], k, s, t, 1, boxes[d]):
                        cands.append((free_tr[i], d, k, s, a, SRC_DET))
                        taken.add(j)
            cands += [(None, *r[:4], SRC_DET) for j, r in enumerate(released)
                      if j not in taken and scores[r[0]] >= trk.new]
        # OKS-NMS: two boxes on one person give the same skeleton; keep the oldest track's observation.  A new or
        # tentative track's box nested in a confirmed track's box needs its own distinct skeleton (duplicate boxes)
        rank = lambda c: (2 if c[0] is None else (0 if c[0].confirmed else 1),               # noqa: E731
                          np.inf if c[0] is None else c[0].t_first, c[5] == SRC_LOW, -scores[c[1]])
        kept = []
        for c in sorted(cands, key=rank):
            if not any(self._duplicate(c, q, boxes) for q in kept):
                kept.append(c)
        for tr, d, k, s, a, src in kept:
            if tr is None:
                tr = trk.spawn(boxes[d], scores[d], t)
                self._observe(tr, boxes[d], scores[d], k, s, a, t, src, new=True, test=tests[d])
            else:
                self._observe(tr, boxes[d], scores[d], k, s, a, t, src, test=tests[d])
        accepted = [(boxes[d], k, s) for _, d, k, s, _, _ in kept]

        # rescue of confirmed unmatched tracks
        if self.rescue:
            res = []
            for tr in trk.tracks:
                if tr.now is None and tr.confirmed and tr.kpts is not None and t - tr.t_det <= self.rescue_max_s:
                    pred = tr.predicted_skeleton()
                    b = kpt_box(pred, tr.kscores, pad=1.25)
                    if b is not None and not (accepted and
                                              iou_matrix(b[None], np.array([x[0] for x in accepted])).max() >= 0.5):
                        res.append((tr, b, rotpose.mask_kpts(pred, tr.kscores)))
            if res:
                rb = np.array([b for _, b, _ in res])
                K, S, ANG, TST = self._pose(frame_bgr, rb, [tr for tr, _, _ in res], [kp for *_, kp in res], t, tm,
                                            "rescue")
                for (tr, b, _), k, s, a, x in zip(res, K, S, ANG, TST):
                    if s[BODY].mean() >= self.gate_score and \
                            not any(self._same_person(k, s, b, ka, sa, ba) for ba, ka, sa in accepted):
                        kb = kpt_box(k, s, pad=1.25)
                        self._observe(tr, b, np.nan, k, s, a, t, SRC_RESCUED, kf_box=b if kb is None else kb, test=x)
                        accepted.append((b, k, s))

        trk.prune(t)
        self._smooth_all(t)
        out = self._select(t)
        tm["total"] = time.perf_counter() - T0
        self.last_timing = tm
        return out

    def _same_person(self, k1, s1, b1, k2, s2, b2) -> bool:
        """Duplicate test for two observations of one frame: the boxes overlap (intersection >= half the smaller box)
        and the skeletons agree (OKS >= dup_oks, scale = the larger box)."""
        b1, b2 = np.asarray(b1, np.float64), np.asarray(b2, np.float64)
        inter = box_area(np.r_[np.maximum(b1[:2], b2[:2]), np.minimum(b1[2:], b2[2:])])
        if inter < 0.5 * min(box_area(b1), box_area(b2)):
            return False
        return bool(oks(k1, s1, k2, s2, max(box_area(b1), box_area(b2))) >= self.dup_oks)

    def _duplicate(self, c, q, boxes) -> bool:
        """Candidate c duplicates the kept candidate q: same person (_same_person), or c belongs to no / a tentative
        track, q to a confirmed one, one box is nested in the other (intersection >= nest_frac x the smaller box) and
        c has no skeleton of its own (mean body-joint score < gate_score, or OKS with q's skeleton >= dup_oks or not
        computable).  Under blur the detector fires several nested boxes on one body whose skeletons differ too much
        for OKS-NMS; without this rule each one becomes a track and the main person flips between them."""
        (b1, k1, s1), (b2, k2, s2) = (boxes[c[1]], c[2], c[3]), (boxes[q[1]], q[2], q[3])
        if self._same_person(k1, s1, b1, k2, s2, b2):
            return True
        if (c[0] is not None and c[0].confirmed) or q[0] is None or not q[0].confirmed:
            return False
        b1, b2 = np.asarray(b1, np.float64), np.asarray(b2, np.float64)
        inter = box_area(np.r_[np.maximum(b1[:2], b2[:2]), np.minimum(b1[2:], b2[2:])])
        if inter < self.nest_frac * min(box_area(b1), box_area(b2)):
            return False
        o = oks(k1, s1, k2, s2, max(box_area(b1), box_area(b2)))
        return not (s1[BODY].mean() >= self.gate_score and o < self.dup_oks)

    def _gate(self, tr, k, s, t, stage, box) -> bool:
        """Keypoint gate.  Stage 2 (low box): mean body-joint score >= gate_score and OKS with the predicted skeleton
        >= gate_oks (skeleton at most skel_max_age_s old).  Stage 1 (high box): OKS >= gate_oks_high; when OKS cannot
        be computed (stale skeleton or < 4 shared joints) the box must overlap the prediction (IoU >= 0.3) or carry a
        plausible skeleton (mean body-joint score >= gate_score): a coasting track cannot jump to a distant object."""
        pred, recent = tr.predicted_skeleton(), t - tr.t_obs <= self.skel_max_age_s
        o = oks(k, s, pred, tr.kscores, box_area(tr.kf.box())) if pred is not None else float("nan")
        if stage == 2:
            return bool(s[BODY].mean() >= self.gate_score and recent and o >= self.gate_oks)
        if recent and np.isfinite(o):
            return bool(o >= self.gate_oks_high)
        near = iou_matrix(tr.kf.box()[None], np.asarray(box)[None])[0, 0] >= 0.3
        return bool(s[BODY].mean() >= self.gate_score or near)

    def _observe(self, tr, box, score, k, s, angle, t, src, kf_box=None, new=False, test=None):
        if not new:
            self.tracker.observe(tr, box if kf_box is None else kf_box, score, t, detector=src in (SRC_DET, SRC_LOW))
        if test is not None:                                                   # rotation comparison made this frame
            tr.test_t, tr.test_angle, tr.prefer_rot = t, test["angle"], test["prefer_rot"]
            if test["lying_failed"]:
                tr.lying_t = t
        tr.kpts, tr.kscores, tr.c_obs = np.asarray(k, np.float64), np.asarray(s, np.float32), tr.kf.center()
        if src in (SRC_DET, SRC_LOW):                                          # person evidence from detector frames
            w = 1.0 - np.exp(-(t - tr.t_evid) / self.evid_tau_s) if tr.t_evid is not None else 1.0 - np.exp(-1.0)
            tr.evid += w * (float(score) * float(np.mean(s[BODY])) - tr.evid)
            tr.evid_max, tr.t_evid = max(tr.evid_max, tr.evid), t
        a = rotpose.body_axis_angle(k, s)
        if np.isfinite(a) or t - tr.body_angle_t > self.angle_keep_s:          # torso not seen: keep the last angle
            tr.body_angle, tr.body_angle_t = a, t
        tr.now = dict(box=np.asarray(box, np.float32), score=float(score) if src in (SRC_DET, SRC_LOW) else np.nan,
                      kpts=np.asarray(k, np.float32), scores=np.asarray(s, np.float32), src=src, angle=float(angle))

    def _smooth_all(self, t) -> None:
        """Feed every track's One-Euro filter with this frame's keypoints (NaN when coasting or score < 0.3)."""
        for tr in self.tracker.tracks:
            x = rotpose.mask_kpts(tr.now["kpts"], tr.now["scores"]) if tr.now is not None else np.full((17, 2), np.nan)
            if self.smooth:
                if tr.filter is None:
                    tr.filter = OneEuro(*self.one_euro)
                bp = tr.kf.box()
                x = tr.filter(t, x, scale=max(bp[2] - bp[0], bp[3] - bp[1]))      # speed in body lengths / s
            tr.kpts_f = np.asarray(x, np.float32)

    def _state(self, tr, t, public_id=None, reacquired=False) -> TrackState:
        now = tr.now or dict(box=np.full(4, np.nan, np.float32), score=np.nan, scores=np.zeros(17, np.float32),
                             kpts=np.full((17, 2), np.nan, np.float32), src=SRC_NONE, angle=0.0)
        return TrackState(id=tr.id if public_id is None else public_id, t=t, box=now["box"], box_score=now["score"],
                          kpts=now["kpts"], scores=now["scores"], kpts_f=tr.kpts_f, src=now["src"], angle=now["angle"],
                          hits=tr.hits, age_s=t - tr.t_obs, confirmed=tr.confirmed, reacquired=reacquired,
                          box_pred=tr.kf.box().astype(np.float32), internal_id=tr.id)

    def _main_key(self, tr, current: bool) -> float:
        """Main-person key for "largest" and the initial "lock": box area x best person evidence (so a big box the
        detector keeps firing on with a poor skeleton - a door, a coat - loses to the person), halved while coasting,
        x main_stick for the current main track (hysteresis against flips between two similar tracks)."""
        return (box_area(tr.kf.box()) * max(tr.evid_max, 1e-3) * (1.0 if tr.now is not None else 0.5)
                * (self.main_stick if current else 1.0))

    @staticmethod
    def _cur_box(tr):
        return tr.now["box"].astype(np.float64) if tr.now is not None else tr.kf.box()

    def _select(self, t) -> list:
        tracks = self.tracker.tracks
        if self.target == "all":
            return [self._state(tr, t) for tr in sorted(tracks, key=lambda x: x.id)]
        conf = [tr for tr in tracks if tr.confirmed]
        main = self.main_track if self.main_track in conf else None
        if self.hold_main and main is not None:
            largest = main
        else:
            largest = max(conf, key=lambda tr: self._main_key(tr, tr is main), default=None)
        self.main_track = largest
        if self.target == "largest":
            return [] if largest is None else [self._state(largest, t)]
        # lock
        reacq = False
        lt = self.lock_track
        if lt is not None:
            alive = lt in tracks
            if alive and lt.now is not None:                   # reference = last OBSERVED box, never the prediction
                self._lock_observed(lt, tracks)
            if not alive or lt.now is None:
                best = self._reacquire(lt, conf, t)
                if best is not None:
                    self.lock_track, reacq = best, True
                    self._lock_observed(best, tracks)
                elif not alive and t - lt.t_obs > self.reacquire_s:
                    self.lock_track = None
            if self.lock_track is not None and self.lock_track not in tracks:
                return []
        if self.lock_track is None:
            if largest is None:
                return []
            self.lock_track, self.lock_id, self.lock_ref, self.lock_kpts = largest, largest.id, None, None
            self.lock_sep = set()
            if largest.now is not None:
                self._lock_observed(largest, tracks)
            else:
                self.lock_ref = largest.kf.box()
        return [self._state(self.lock_track, t, public_id=self.lock_id, reacquired=reacq)]

    def _lock_observed(self, lt, tracks) -> None:
        """The lock target is observed this frame: store its box and skeleton as the re-acquisition reference, and
        remember every other observed track whose box is clearly elsewhere (IoU < 0.3 and not nested) as another
        person.  A track co-observed in the same place (a duplicate box on the same body, frequent during a fall)
        stays eligible for re-acquisition."""
        self.lock_ref = lt.now["box"].astype(np.float64)
        self.lock_kpts = (lt.now["kpts"].astype(np.float64), lt.now["scores"].astype(np.float64))
        live = {tr.id for tr in tracks}
        self.lock_sep &= live
        b1 = self.lock_ref
        for tr in tracks:
            if tr is lt or tr.now is None:
                continue
            b2 = tr.now["box"].astype(np.float64)
            inter = box_area(np.r_[np.maximum(b1[:2], b2[:2]), np.minimum(b1[2:], b2[2:])])
            if iou_matrix(b1[None], b2[None])[0, 0] < 0.3 and inter < self.nest_frac * min(box_area(b1), box_area(b2)):
                self.lock_sep.add(tr.id)

    def _reacquire(self, lost, conf, t):
        """Track that continues the lock target, searched as soon as the target is not observed (it may be coasting)
        and for at most reacquire_s after its last observation: a confirmed track observed now, never seen in the same
        frame as the target at a clearly different place (lock_sep; a duplicate track born on the same body during a
        fall stays eligible), whose box centre is within (1.5 + 1/s x time lost) x the size of the target's last
        OBSERVED box, and whose size is plausible: sqrt area ratio 0.4..2.5 to that box, or a skeleton matching the
        target's last skeleton (OKS >= gate_oks; a tall-to-wide flip keeps the area but not always the ratio).
        The best by centre distance + |log area ratio| wins."""
        dt = t - lost.t_obs
        if dt > self.reacquire_s or self.lock_ref is None:
            return None
        ref = self.lock_ref
        rc, rs = (ref[:2] + ref[2:]) / 2, max(ref[2] - ref[0], ref[3] - ref[1], 1.0)
        best, cost = None, np.inf
        for tr in conf:
            if tr is lost or tr.now is None or tr.id in self.lock_sep:
                continue
            b = self._cur_box(tr)
            d = np.linalg.norm((b[:2] + b[2:]) / 2 - rc) / rs
            r = np.sqrt(max(box_area(b), 1.0) / max(box_area(ref), 1.0))
            size_ok = 0.4 <= r <= 2.5
            if not size_ok and self.lock_kpts is not None:
                o = oks(tr.now["kpts"], tr.now["scores"], *self.lock_kpts, max(box_area(ref), box_area(b)))
                size_ok = bool(o >= self.gate_oks)
            if d <= 1.5 + dt and size_ok and d + abs(np.log(r)) < cost:
                best, cost = tr, d + abs(np.log(r))
        return best


# ----------------------------------------------------------------------------- video -> series
def series_from_video(path, pipe: TrackingPipeline, every: int = 1, max_frames: int | None = None,
                      shake=None) -> dict:
    """Run `pipe` (reset first) over a video file and collect one TrackSeries per public track id.  Rows cover every
    processed frame from the track's first to its last state (missing frames: src -1).  Timestamps: CAP_PROP_POS_MSEC
    when it increases monotonically, else frame_index / fps.  shake: optional callable frame -> frame applied before
    the pipeline (degradation experiments).  Ids that never reach confirmed=True are dropped.  Adds key 'frame'."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    pipe.reset()
    rows, times, frames, egos, hw = {}, [], [], [], (0, 0)
    i, t_prev = -1, -np.inf
    try:
        while max_frames is None or len(times) < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            i += 1
            if i % every:
                continue
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000.0 if np.isfinite(ms) and ms / 1000.0 > t_prev else (i / fps if fps > 0 else t_prev + 1e-3)
            t = max(t, t_prev + 1e-6)
            if shake is not None:
                img = shake(img)
            hw = img.shape[:2]
            for st in pipe(img, t):
                rows.setdefault(st.id, []).append((len(times), st))
            times.append(t)
            frames.append(i)
            egos.append(np.full((2, 3), np.nan) if pipe.last_ego is None else pipe.last_ego)
            t_prev = t
    finally:
        cap.release()
    out = {}
    for tid, lst in rows.items():
        if not any(st.confirmed for _, st in lst):
            continue
        r0, r1 = lst[0][0], lst[-1][0]
        s = new_series(r1 - r0 + 1, hw, fps, tid, str(path))
        s["t"] = np.array(times[r0:r1 + 1], np.float64)
        s["frame"] = np.array(frames[r0:r1 + 1], np.int64)
        s["ego"][1:] = np.array(egos[r0 + 1:r1 + 1], np.float32).reshape(-1, 2, 3)
        for r, st in lst:
            j = r - r0
            s["kpts"][j], s["scores"][j], s["box"][j] = st.kpts, st.scores, st.box
            s["box_score"][j], s["src"][j], s["angle"][j] = st.box_score, st.src, st.angle
        out[tid] = s
    return out
