"""fallwatch.py: fall screening on EdgePose person tracks for video monitoring.

A screening aid, not a medical device.  The primary output is the post-fall state: "down" (on the ground after a
descent) and "fallen" (down for confirm_s without getting up).  The pre-impact "falling" alert is experimental: the
rule version is the literature baseline B0 (descent + trunk inclination, after Wu 2000 / Chen 2020), which on staged
CAUCAFall clips also fires on many sit-downs; a learned model has to beat it on held-out subjects before it is trusted.

    from fallwatch import FallWatch
    fw = FallWatch(fps_hint=25)                                  # bundled GRU + rules; model=None for rules only
    out = fw.update(track_id, t, kpts, scores, src, ego=A, roll_pitch=None)
    out["state"], out["events"]                                  # also p_falling, p_down, feats, quality
    fw.tick(t, seen_ids)                                         # every frame: advances tracks the tracker dropped
    fw.decide(track_id, t, feat, quality, probs)                 # harnesses: update() on precomputed features

Per-frame inputs follow the TrackSeries layout: t in seconds (any frame rate, may vary),
kpts (17, 2) image pixels in COCO-17 order (NaN = not observed), scores (17,) SimCC max-logits, src (0 detector,
2 low-score detector box, 1 rescued, -1 not observed), ego (2, 3) similarity mapping frame t-1 pixels -> frame t
(None = static camera, NaN = estimation failed), roll_pitch (2,) camera roll / pitch in degrees (None = image vertical).

Gravity frame.  roll is the angle by which the image is rotated relative to gravity, in image coordinates (x right,
y down) with the rotation matrix [[cos, -sin], [sin, cos]]: a positive roll turns the image of a plumb line clockwise
on screen.  Keypoints are rotated by -roll.  Every feature is a difference of points expressed in the same (current)
frame, so the centre of that rotation (the image centre) cancels and is not needed here.  pitch is not used.

Length unit L = running upright torso length (shoulder-mid to hip-mid): median over the last 2 s of upright frames
(trunk < 30 deg, both shoulders and hips valid, not descending); frozen otherwise.  Before the first upright frames:
fallback = longer side of the keypoint extent / 3 (quality["L_src"] == "fallback").

Drop references.  hip_drop / head_drop are measured against the median hip-mid / head point of the last 1 s (at least
3 samples) of "reference" frames: upright, not descending, and within 0.3 L of the current reference (so a sit-down or
a fall freezes the reference; a seated start initialises it at seat height).  The reference re-anchors only after 1.5 s of
upright frames with a standing-height keypoint extent (>= 2.6 L).  Reference points are stored in pixels and carried
through every ego transform, so camera motion does not look like body motion (a NaN ego = failed estimate is treated
as no camera motion for that frame; quality["ego"] == "failed").

Velocities are causal least-squares fits over the last 0.15 s of ego-compensated, gravity-frame positions (exact for
linear motion, lag about half the window, no centred filters); hip acceleration is a quadratic fit over 0.3 s.  The
windows are time-adaptive: when the previous update (for the acceleration: the update before it) is older than the
window, the window is stretched to include it, up to VEL_MAX_GAP_S (0.35 s) per frame interval.  So the velocities
exist at any rate >= ~3 fps and across dropped frames; at frame intervals <= 0.15 s (>= 6.7 fps without drops, e.g.
the 20-30 fps training data) the features are bit-identical to the fixed windows.  quality["vel_win_s"] is the
velocity window used (NaN when the previous update is more than VEL_MAX_GAP_S old: velocities NaN).

The feature constants below are part of the feature definition: a model trained on these features must be retrained
if they change (FEATURE_VERSION).  RuleConfig holds the decision thresholds, which may be fitted on training folds.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import math
import numbers
import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np

import edgepose as ep

FEATURE_VERSION = 1
FEATURE_NAMES = (
    "trunk_deg",        # trunk (hip-mid -> shoulder-mid) angle to gravity vertical, 0 upright .. 90 horizontal .. 180
    "trunk_rate",       # d trunk_deg / dt, deg/s
    "aspect",           # keypoint-extent width / height in the gravity frame
    "vext_L",           # keypoint-extent height / L
    "hip_drop",         # hip-mid below its upright reference, L (positive = lower)
    "head_drop",        # head (mean of valid face points) below its upright reference, L
    "hip_vy",           # hip-mid vertical velocity, L/s (positive = downward)
    "head_vy",          # head vertical velocity, L/s (positive = downward)
    "hip_ay",           # hip-mid vertical acceleration, L/s^2 (positive = downward)
    "knee_l", "knee_r",     # knee angle hip-knee-ankle, deg (180 = straight); needs the ankle
    "hipang_l", "hipang_r", # hip angle shoulder-hip-knee, deg (180 = straight)
    "scale_ratio",      # current torso length / L
    "hip_above_ankle",  # hip-mid above ankle-mid, L (optional; NaN without ankles)
    "q_valid_1s",       # fraction of updates in the last 1 s with a valid skeleton (>= 1 shoulder and >= 1 hip)
    "q_score",          # mean score of the 12 body joints (0 when not observed)
    "src_det", "src_low", "src_rescued", "src_missing",  # src one-hot (0, 2, 1, -1)
    "dt",               # seconds since the previous update (1 / fps_hint on the first)
)
NF = len(FEATURE_NAMES)
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
STATES = ("unknown", "ok", "unstable", "falling", "down", "fallen", "recovered")
EVENT_TYPES = ("falling", "down", "fallen", "recovered", "lost_while_down")

# feature definition constants (changing them changes the features -> retrain any model)
KPT_THR = 0.3           # keypoint valid if score >= KPT_THR
UPRIGHT_DEG = 30.0      # upright = trunk angle below this
FREEZE_V = 0.5          # descending (L and reference frozen) if hip_vy > FREEZE_V L/s
L_WIN_S = 2.0           # torso-length median window (s of upright frames)
REF_WIN_S = 1.0         # reference median window (s of reference frames)
REF_TOL = 0.3           # reference frames must be within REF_TOL L of the current reference
REF_MIN_N = 3           # samples needed before L / references are used
REANCHOR_S = 1.5        # upright + standing-height extent for this long -> re-anchor the reference
TALL_VEXT = 2.6         # standing-height keypoint extent, L (standing about 3, chair 2.3, kneeling 2.1)
VEL_WIN_S = 0.15        # velocity fit window ...
ACC_WIN_S = 0.30        # acceleration fit window ...
VEL_MAX_GAP_S = 0.35    # ... stretched to the previous update(s) when they are older, up to this per frame interval
HIST_S = 2 * VEL_MAX_GAP_S + 0.05   # history kept for the fits (s)
Q_WIN_S = 1.0           # quality window

_FACE = [0, 1, 2, 3, 4]
_SH, _HIP, _ANK = [5, 6], [11, 12], [15, 16]
_EPS = 1e-9


def _rot(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _mid(P: np.ndarray, ok: np.ndarray, idx) -> np.ndarray | None:
    m = ok[idx]
    return P[idx][m].mean(0) if m.any() else None


def _angle(a, b, c) -> float:
    """Angle at b (deg) between b->a and b->c; NaN if a point is missing."""
    if a is None or b is None or c is None:
        return math.nan
    u, v = a - b, c - b
    return math.degrees(math.atan2(abs(u[0] * v[1] - u[1] * v[0]), u[0] * v[0] + u[1] * v[1]))


def _slope(ts: np.ndarray, ys: np.ndarray) -> float:
    tm = ts - ts.mean()
    d = float((tm * tm).sum())
    return float((tm * (ys - ys.mean())).sum() / d) if d > _EPS else math.nan


def _accel(ts: np.ndarray, ys: np.ndarray) -> float:
    if len(ts) < 3 or np.ptp(ts) <= _EPS:
        return math.nan
    X = np.stack([np.ones_like(ts), ts, ts * ts], 1)
    return float(2.0 * np.linalg.lstsq(X, ys, rcond=None)[0][2])


def _warp(B: np.ndarray, A: np.ndarray, cols) -> None:
    """Apply the 2x3 affine A in place to the point columns (ix, iy) of buffer B."""
    for ix, iy in cols:
        x, y = B[:, ix].copy(), B[:, iy].copy()
        B[:, ix] = A[0, 0] * x + A[0, 1] * y + A[0, 2]
        B[:, iy] = A[1, 0] * x + A[1, 1] * y + A[1, 2]


def _recent(B: np.ndarray, t: float, win: float) -> np.ndarray:
    """Rows of buffer B (column 0 = time) within win s of t, always keeping the REF_MIN_N most recent rows."""
    keep = B[:, 0] >= t - win - _EPS
    keep[-REF_MIN_N:] = True
    return B[keep]


def _is_real(v) -> bool:
    """A real number (int / float / numpy scalar), not a bool and not a string."""
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


_WARNED_ONCE: set = set()   # keys of once-per-process warnings already issued (FallWatch._check_veto, FallModel)


def _warn_once(key, msg: str, stacklevel: int = 2) -> None:
    """warnings.warn(msg, UserWarning) the first time `key` (hashable; a tuple that starts with the warning kind and
    holds everything the warning is about, e.g. (kind, value, flag, source, sidecar path)) comes up in this process,
    then never again for that key (replays build one FallWatch per stream: one line per configuration and process
    instead of one per instance; a different configuration warns again)."""
    if key in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(key)
    warnings.warn(msg, UserWarning, stacklevel=stacklevel + 1)


def _reset_warn_once() -> None:
    """Forget the once-per-process warnings (tests)."""
    _WARNED_ONCE.clear()


def _get(series, key):
    try:
        return series[key]
    except (KeyError, IndexError):
        return None


class FeatureExtractor:
    """Streaming per-frame features of one person track (FEATURE_NAMES order).

    update() is causal: the features of frame t depend only on frames <= t.  features_series() replays a whole
    TrackSeries through a fresh extractor and is therefore identical to calling update() frame by frame.
    """

    def __init__(self, fps_hint: float = 25.0):
        self.fps_hint = float(fps_hint)
        self.reset()

    def reset(self):
        self._t_prev = None
        self._t0 = None
        self._Lbuf = np.zeros((0, 2))           # t, torso length (px)
        self._ref = np.zeros((0, 5))            # t, hip x, y, head x, y (pixels of the current frame)
        self._anchor = np.zeros((0, 5))         # candidate re-anchor samples
        self._t_anchor = None
        self._hist = np.zeros((0, 6))           # t, hip x, y, head x, y, trunk_deg
        self._q = np.zeros((0, 2))              # t, valid

    # ------------------------------------------------------------------ helpers
    def _carry(self, A: np.ndarray):
        for B in (self._ref, self._anchor, self._hist):
            if len(B):
                _warp(B, A, ((1, 2), (3, 4)))

    def _L(self):
        return float(np.median(self._Lbuf[:, 1])) if len(self._Lbuf) >= REF_MIN_N else None

    def _ref_y(self, R: np.ndarray, col: int):
        """Median gravity-frame y of the reference points in columns (col, col + 1); None if too few."""
        pts = self._ref[:, col:col + 2]
        pts = pts[np.isfinite(pts).all(1)]
        return float(np.median(pts @ R[1])) if len(pts) >= REF_MIN_N else None

    def _win(self, t, win, acc=False) -> float:
        """Fit window: `win`, stretched to the previous update (acc: the one before it) when that is older, by at most
        VEL_MAX_GAP_S per frame interval (depends only on update times, not on keypoint validity); NaN if too old."""
        k = 3 if acc else 2
        if len(self._hist) < k:
            return win
        gap = t - self._hist[-k, 0]
        return win if gap <= win else (gap if gap <= (k - 1) * VEL_MAX_GAP_S + _EPS else math.nan)

    def _fit(self, t, R, L, col, win, acc=False):
        """Causal fit of the gravity-frame y of history column pair col (or the trunk angle if col == 5)."""
        w = self._win(t, win, acc)
        if not math.isfinite(w):
            return math.nan
        H = self._hist[self._hist[:, 0] >= t - w - _EPS]
        y = H[:, 5] if col == 5 else (H[:, col:col + 2] @ R[1]) / L
        m = np.isfinite(y)
        if not m[-1] or m.sum() < 2:
            return math.nan
        ts, ys = H[m, 0] - t, y[m]
        return _accel(ts, ys) if acc else _slope(ts, ys)

    # ------------------------------------------------------------------ main
    def update(self, t, kpts, scores, src, ego=None, roll_pitch=None):
        """One frame -> (feat (NF,) float32 with NaN where unavailable, quality dict)."""
        t = float(t)
        if self._t_prev is not None and t <= self._t_prev:
            raise ValueError(f"timestamps must increase ({t} after {self._t_prev})")
        dt = 1.0 / self.fps_hint if self._t_prev is None else t - self._t_prev
        if self._t0 is None:
            self._t0 = t
        P = np.asarray(kpts, np.float64).reshape(17, 2)
        S = np.nan_to_num(np.asarray(scores, np.float64).reshape(17))
        src = int(src)

        ego_state = "none"
        if ego is not None:
            A = np.asarray(ego, np.float64).reshape(2, 3)
            ego_state = "given" if np.isfinite(A).all() else "failed"
            if ego_state == "given" and self._t_prev is not None:
                self._carry(A)
        roll = math.nan if roll_pitch is None else float(np.asarray(roll_pitch, np.float64).reshape(-1)[0])
        R = _rot(-roll) if math.isfinite(roll) else np.eye(2)

        ok = (S >= KPT_THR) & np.isfinite(P).all(1) & (src >= 0)
        G = P @ R.T
        sh, hp = _mid(G, ok, _SH), _mid(G, ok, _HIP)
        valid = sh is not None and hp is not None
        head, an = _mid(G, ok, _FACE), _mid(G, ok, _ANK)

        # length unit
        L, L_src = self._L(), "upright"
        if L is None:
            pts = G[ok]
            L = float(max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 3.0) if len(pts) >= 3 else None
            L, L_src = (L, "fallback") if L and L > _EPS else (None, "none")
        nan = math.nan
        f = np.full(NF, nan)

        L_inst, trunk = nan, nan
        if valid:
            v = sh - hp
            L_inst = float(math.hypot(v[0], v[1]))
            trunk = math.degrees(math.atan2(abs(v[0]), -v[1]))
        f[FI["trunk_deg"]] = trunk

        # history (pixels of the current frame; rotated at fit time)
        Rinv = R.T
        hip_px = Rinv @ hp if hp is not None else np.full(2, nan)
        head_px = Rinv @ head if head is not None else np.full(2, nan)
        keep = self._hist[:, 0] >= t - HIST_S
        keep[-2:] = True                                    # the last two updates are always kept (low frame rates)
        self._hist = np.vstack([self._hist[keep], [[t, *hip_px, *head_px, trunk]]])

        ry_hip, ry_head = self._ref_y(R, 1), self._ref_y(R, 3)
        if L is not None:
            if hp is not None and ry_hip is not None:
                f[FI["hip_drop"]] = (hp[1] - ry_hip) / L
            if head is not None and ry_head is not None:
                f[FI["head_drop"]] = (head[1] - ry_head) / L
            f[FI["hip_vy"]] = self._fit(t, R, L, 1, VEL_WIN_S)
            f[FI["head_vy"]] = self._fit(t, R, L, 3, VEL_WIN_S)
            f[FI["hip_ay"]] = self._fit(t, R, L, 1, ACC_WIN_S, acc=True)
            if valid:
                f[FI["scale_ratio"]] = L_inst / L
            if hp is not None and an is not None:
                f[FI["hip_above_ankle"]] = (an[1] - hp[1]) / L
        f[FI["trunk_rate"]] = self._fit(t, R, 1.0, 5, VEL_WIN_S)

        pts = G[ok]
        if len(pts) >= 4:
            w, h = np.ptp(pts[:, 0]), np.ptp(pts[:, 1])
            f[FI["aspect"]] = w / h if h > _EPS else nan
            if L is not None:
                f[FI["vext_L"]] = h / L
        Gk = [G[i] if ok[i] else None for i in range(17)]
        f[FI["knee_l"]], f[FI["knee_r"]] = _angle(Gk[11], Gk[13], Gk[15]), _angle(Gk[12], Gk[14], Gk[16])
        f[FI["hipang_l"]], f[FI["hipang_r"]] = _angle(Gk[5], Gk[11], Gk[13]), _angle(Gk[6], Gk[12], Gk[14])

        # quality
        self._q = np.vstack([self._q[self._q[:, 0] > t - Q_WIN_S + _EPS], [[t, float(valid)]]])
        f[FI["q_valid_1s"]] = self._q[:, 1].mean()
        f[FI["q_score"]] = S[5:17].mean() if src >= 0 else 0.0
        f[FI["src_det"]], f[FI["src_low"]] = float(src == 0), float(src == 2)
        f[FI["src_rescued"]], f[FI["src_missing"]] = float(src == 1), float(src < 0)
        f[FI["dt"]] = dt

        # update the running length and the references with this frame (used from the next frame on)
        hip_vy, hip_drop = f[FI["hip_vy"]], f[FI["hip_drop"]]
        upright = valid and trunk < UPRIGHT_DEG
        descending = hip_vy > FREEZE_V
        if upright and not descending:
            if ok[_SH].all() and ok[_HIP].all():
                self._Lbuf = _recent(np.vstack([self._Lbuf, [[t, L_inst]]]), t, L_WIN_S)
            row = np.array([[t, *hip_px, *head_px]])
            if len(self._ref) < REF_MIN_N or abs(hip_drop) <= REF_TOL:
                self._ref = _recent(np.vstack([self._ref, row]), t, REF_WIN_S)
                self._anchor, self._t_anchor = np.zeros((0, 5)), None
            elif f[FI["vext_L"]] >= TALL_VEXT:
                self._t_anchor = t if self._t_anchor is None else self._t_anchor
                self._anchor = _recent(np.vstack([self._anchor, row]), t, REF_WIN_S)
                if t - self._t_anchor >= REANCHOR_S - _EPS:
                    self._ref, self._anchor, self._t_anchor = self._anchor, np.zeros((0, 5)), None
            else:
                self._anchor, self._t_anchor = np.zeros((0, 5)), None
        elif valid:
            self._anchor, self._t_anchor = np.zeros((0, 5)), None
        self._t_prev = t

        quality = {"valid": bool(valid), "valid_frac_1s": float(f[FI["q_valid_1s"]]),
                   "mean_score": float(f[FI["q_score"]]), "src": src, "dt": float(dt),
                   "L_px": None if L is None else float(L), "L_src": L_src,
                   "ref_ok": ry_hip is not None,
                   "ref_age_s": float(t - self._ref[-1, 0]) if len(self._ref) else None,
                   "upright": bool(upright), "descending": bool(descending),
                   "vel_win_s": float(self._win(t, VEL_WIN_S)),
                   "gravity": "roll" if math.isfinite(roll) else "image", "ego": ego_state,
                   "age_s": float(t - self._t0)}
        return f.astype(np.float32), quality

    def features_series(self, series) -> np.ndarray:
        """(T, NF) float32 features of a whole TrackSeries (dict or npz with t, kpts, scores, src and optional ego,
        roll_pitch), computed by a fresh extractor with this fps_hint: identical to streaming update()."""
        fx = FeatureExtractor(self.fps_hint)
        t, kp, sc, src = series["t"], series["kpts"], series["scores"], series["src"]
        ego, rp = _get(series, "ego"), _get(series, "roll_pitch")
        out = np.empty((len(t), NF), np.float32)
        for i in range(len(t)):
            out[i] = fx.update(t[i], kp[i], sc[i], src[i], None if ego is None else ego[i],
                               None if rp is None else rp[i])[0]
        return out


def features_series(series, fps_hint: float | None = None) -> np.ndarray:
    """Module-level shortcut: FeatureExtractor(fps_hint or series["fps"]).features_series(series)."""
    fps = fps_hint if fps_hint is not None else float(_get(series, "fps") or 25.0)
    return FeatureExtractor(fps).features_series(series)


# ============================================================================ decisions
@dataclass
class RuleConfig:
    """Decision thresholds of FallWatch (rule baseline B0 + state machine).  Units: lengths in L (running upright
    torso length, about 0.3 of standing height), speeds in L/s, angles in deg, times in s.  The defaults come from body
    proportions and the literature, NOT from fitting: fit them later on training folds only.

    "down" candidates.  The rule posture is low = valid and ((hip_drop >= down_hip_drop and horizontal) or
    (very_low and (horizontal or vext_L <= down_compact_vext))), with horizontal = down_trunk_deg <= trunk <=
    down_trunk_max_deg or aspect >= down_aspect, and very_low = hip_drop >= down_floor_hip_drop (without hips: head_drop
    >= down_head_drop_nohip).  With a model, a frame is a candidate when this posture holds or p_down >= the model's
    down threshold; posture_down_min_p (below) can veto posture-only frames.
    Descent timing.  The descent clock of a frame is t - t_high (time since the last valid frame with hip_drop <
    high_hip_drop).  Candidate frames accumulate leaky evidence (a run starts when the evidence was 0 and ends when it
    falls back to 0); a run may fire "down" only once it is "fast": a model-down frame makes it fast, a posture frame
    makes it fast when its descent clock is <= down_descent_max_s, or <= down_compact_descent_max_s when the frame is
    low ONLY through very_low + compact (not horizontal).  Fast is sticky for the rest of the run, and the evidence of
    all candidate frames of the run counts.  Because t_high is frozen while the hips stay low, the clock only grows
    within a run, so in practice a compact-only run must start within down_compact_descent_max_s of the last high
    frame, while a run that later turns horizontal becomes fast at that frame if its clock is still within
    down_descent_max_s.  Values of down_compact_descent_max_s above down_descent_max_s relax the compact route.
    The new options of 2026-12-16 (down_trunk_max_deg, down_compact_descent_max_s, posture_down_min_p) are off by
    default and then reproduce the earlier behaviour exactly (posture_veto_respects_falling only matters while the
    veto is on; ignore_sidecar_veto only matters with a model sidecar that has veto keys).

    WARNING down_trunk_max_deg: keep it at 180 (off).  A person lying head toward or away from an elevated camera
    shows a trunk angle of about 150-180 deg in the image (CAUCAFall forward falls fire their first posture "down" at
    151-179 deg with aspect < 1), and picking something up spans 101-167 deg, so there is no usable limit: in a
    rules-only replay of CAUCAFall every tried value <= 176 deg lost real falls (120 deg: clean down recall 72% ->
    50%).  It is not searched by the harness fit any more, and FallWatch warns (UserWarning) when it is < 180.
    NOTE down_compact_descent_max_s: off by default.  On staged young-adult CAUCAFall falls 0.8-1.6 s removed some
    kneel false downs without losing a fall, but slow slumps to the floor (e.g. an older adult sliding down) are not
    represented in any data used here and would be cut by it."""
    # quality gate: "unknown" instead of "ok" when the track cannot vouch for "no fall"
    gate_valid_frac: float = 0.6        # valid skeleton in >= 60% of the updates of the last 1 s
    gate_min_history_s: float = 0.5     # and the track is at least this old and has a hip reference
    # "falling" (experimental pre-impact alert, B0 after Wu 2000 / Chen 2020; P25 of the survey)
    fall_hip_drop: float = 0.3          # hip already below its upright reference (about 0.1 standing height)
    fall_speed: float = 0.8             # hip or head moving down >= 0.8 L/s (about 2-3x normal vertical speeds)
    fall_trunk_deg: float = 45.0        # trunk inclined >= 45 deg ...
    fall_trunk_rate: float = 100.0      # ... or rotating >= 100 deg/s
    fall_window_s: float = 1.5          # ... within 1.5 s of the last "high" frame (descent about 0.6 s and
                                        #     imbalance-to-impact 1.27 s on average in real falls, Choi 2015)
    fall_persist_s: float = 0.05        # condition held this long and on >= 2 consecutive updates
    falling_hold_s: float = 1.5         # "falling" display/episode kept this long after the condition ends
    # "down" (on the ground after a descent, sustained)
    down_hip_drop: float = 0.6          # low: chair sitting is about 0.8, floor about 1.5 in a side view ...
    down_trunk_deg: float = 60.0        # ... AND horizontal: trunk >= 60 deg
    down_trunk_max_deg: float = 180.0   #     and <= this (180 = off; keep it off: real falls toward / away from an
                                        #     elevated camera show 150-180 deg, see the WARNING in the docstring)
    down_aspect: float = 1.0            #     or keypoint extent wider than tall (this route has no trunk limit)
    down_floor_hip_drop: float = 1.2    # very low hips (floor level) ...
    down_head_drop_nohip: float = 2.0   # (or, without hips, a very low head) ...
    down_compact_vext: float = 2.0      # ... AND horizontal or compact (extent <= 2 L: sitting/lying on the floor)
    high_hip_drop: float = 0.3          # "high" = hip within 0.3 L of its upright reference
    down_descent_max_s: float = 2.5     # the low posture must start <= 2.5 s after the last high frame
    down_compact_descent_max_s: float | None = None  # the same limit for frames that are low only via very_low +
                                        # compact (not horizontal); None = down_descent_max_s (off); see the docstring
                                        # (slow slumps are not represented in the data it was tried on)
    down_sustain_s: float = 0.5         # leaky evidence: +dt per low frame, -dt per other valid frame
    lost_after_falling_s: float = 1.0   # "falling" then no valid skeleton for 1 s -> "down" (0 disables), only when
                                        # the last valid view was low (hip_drop >= down_hip_drop) or tilted
                                        # (trunk >= down_trunk_deg): the person vanished on the way down.
                                        # Also (2026-12-16, safety fix): "falling" held open only by down evidence (a
                                        # fast run of rule-posture or model p_down frames) with no valid skeleton for
                                        # falling_hold_s + lost_after_falling_s (counted from the later of the last
                                        # valid frame and the alert) -> "down", reason lost_after_falling, whatever the
                                        # last view was (before, a track the tracker deleted could stay "falling"
                                        # forever); with 0 that evidence stops holding the alert open then (it expires)
    # recovery
    recover_trunk_deg: float = 30.0     # upright trunk ...
    recover_hip_drop: float = 0.5       # ... with the hip back near its pre-fall reference
    recover_s: float = 1.0              # for >= 1 s (invalid frames pause, other valid frames reset)
    recover_seated_hip_drop: float = 1.1  # or upright trunk with the hip at chair height (chair about 0.8-1.0 L,
    recover_seated_s: float = 3.0       # floor sitting about 1.5 L) for >= 3 s: a sit-down mistaken for "down"
                                        # must not end in "fallen" (kneeling upright for 3 s also passes)
    recovered_hold_s: float = 2.0       # "recovered" shown this long, then normal states
    # safety and bookkeeping
    lost_s: float = 3.0                 # "lost_while_down" after this long without a valid skeleton while down
    max_evidence_dt: float = 0.2        # one update adds at most this much evidence time (frame drops)
    stale_s: float = 30.0               # tick() forgets tracks without an open episode after this long
    # "unstable" (informative only, no event)
    unstable_trunk_deg: float = 30.0
    unstable_trunk_rate: float = 90.0
    unstable_speed: float = 0.8
    rule_falling_with_model: bool = False  # with a model, "falling" comes from the model only unless True
    posture_down_min_p: float = 0.0     # EXPERIMENTAL.  With a model: a frame that is a "down" candidate only through
                                        # the rule posture (p_down below the model's down threshold) counts as down
                                        # evidence only when p_down >= this (0 = off; no effect without a model).  A
                                        # model sidecar with thresholds.posture_down_min_p overrides this value unless
                                        # ignore_sidecar_veto (FallWatch.posture_min_p).  FallWatch warns when the veto
                                        # in effect is > 0, from the sidecar or from here (once per process for each
                                        # value / safety flag / source / sidecar; with the safety flag off
                                        # warnings.warn is called for every instance, and since Python's default
                                        # filter shows an identical message from one call site only once, the
                                        # warning is also printed to stderr for every instance), and when a sidecar
                                        # value (also 0) overrides a non-default value here.
                                        # The veto never touches recovery, "falling" hold / lost_after_falling, or a
                                        # person who is already down.  Must be a real number in [0, 1] (bools and
                                        # strings are refused); a value >= the model's down threshold switches the
                                        # rule posture route off (FallWatch warns).
    posture_veto_respects_falling: bool = True  # SAFETY with the veto on: no veto while a "falling" alert of the
                                        # track is open (including the update where it fires) or closed less than
                                        # falling_hold_s ago, so a fall that the system itself flagged and that ends in
                                        # a low posture the model does not call "down" (e.g. sitting on the floor)
                                        # still reaches "down".  At every update of that window the no-veto evidence
                                        # run is carried over when it is ahead (FallWatch docstring; whatever p_down is
                                        # there, NaN included): such a down comes at its no-veto time, or at the alert
                                        # when that time has already passed.  No
                                        # effect while the veto is off (posture_min_p 0).  A model sidecar with
                                        # thresholds.posture_veto_respects_falling overrides this value.
    ignore_sidecar_veto: bool = False   # True: ignore the model sidecar's EXPERIMENTAL veto keys
                                        # (thresholds.posture_down_min_p, thresholds.posture_veto_respects_falling);
                                        # the two RuleConfig values above decide (default 0 = veto off).  Settable from
                                        # monitor.py --rule-json ({"ignore_sidecar_veto": true}).
    model_down_visibility_gate: str = "off"  # Causal visibility gate on model-only down evidence (opt-in, default
                                        # 'off'): 'seen' requires a valid pose on the current frame; 'recent' requires
                                        # a reliable pose (valid, age >= gate_min_history_s, valid_frac_1s >=
                                        # gate_valid_frac) within lost_after_falling_s; 'hybrid' allows 'seen' or
                                        # 'recent'.  Rule posture and lost_after_falling safety channels are untouched.


VISIBILITY_GATES = ("off", "seen", "recent", "hybrid")


class FallModel:
    """Optional learned detector: ONNX streaming GRU plus a sidecar JSON next to it (same stem, .json).

    ONNX inputs  x (1, 1, F) float32, h (L, 1, H) float32; outputs logits (1, 1, 3) [ok, falling, down], h_out.
    Sidecar: {"feature_names": FEATURE_NAMES or an ordered subset of it (F names), "mean": [F], "std": [F],
              "thresholds": {"falling": p, "down": p}, "persist_frames": n, "classes": ["ok", "falling", "down"],
              "fps": training frame rate, optional "feature_version": FEATURE_VERSION}.
    step() takes the full FEATURE_NAMES vector and feeds the model only the named columns (self.cols; None = all).
    Frame-rate-robust sidecars drop the
    time-step input 'dt' from feature_names and add
      "train_fps_range": [lo, hi]  the frame rates the model was trained for (every training sequence resampled to a
                                   random rate in this range each epoch; self.train_fps_range),
      "input_clip_z": c            standardised inputs are clipped to |z| <= c, as in training (self.input_clip_z),
      "std_floor": s               the training std floor (the stored std is already >= s; applied again at load).
    Sidecars without these keys (every model before 2026-12-16, e.g. gru_cauca_hn) load and run exactly as before:
    all FEATURE_NAMES, no clip, no floor.
    Optional EXPERIMENTAL thresholds keys:
    "posture_down_min_p" (a number in 0..1): the model veto of rule-posture-only "down" frames chosen on training folds
    (RuleConfig.posture_down_min_p), and "posture_veto_respects_falling" (bool): the safety-rule setting it was chosen
    with.  When present they take precedence over the RuleConfig values (unless RuleConfig.ignore_sidecar_veto), so an
    exported model behaves as it was evaluated; FallWatch warns when the veto is on and when a sidecar value overrides
    a non-default RuleConfig value.  Absent ->
    self.posture_down_min_p / self.posture_veto_respects_falling = None (RuleConfig decides).
    Inputs are standardised with mean/std and NaN -> 0 (the mean), then clipped to |z| <= input_clip_z when the
    sidecar has it.  The model is refused (ValueError) when its feature_names are neither FEATURE_NAMES nor an ordered
    subset of it (unknown, repeated or reordered names).  persist_frames is converted to time at the sidecar fps.

    FRAME RATE GUARD (warnings only; the outputs are unchanged).  A model works only at the frame rate it was trained at
    unless its sidecar says it was trained for a range of frame rates: train_fps_range (frame-rate augmentation; these
    models have no 'dt' input), or a training std of the time-step input 'dt' of at least DEGENERATE_STD.  The
    CAUCAFall GRUs gru_cauca, gru_cauca_hn and gru_cauca_gate* were trained with 'dt' at 20 fps only (dt std about
    2.4e-5 s): at 25 or 30 fps their standardised 'dt' input is hundreds of SDs out of range and their 'falling'
    output switches off.  The frame-rate-robust gru_cauca_fps (2026-12-16) has no 'dt' input and train_fps_range
    12-30 fps.
    - At load: a training std < DEGENERATE_STD of a time-step input (TIME_STEP_FEATURES) warns (UserWarning), naming
      the implied training frame rate (1 / mean dt) and the sidecar fps; once per process for that sidecar (replays
      build one model per stream).  self.single_rate_fps = that frame rate (None when the std is not degenerate).
    - At run time (step()), each at most once per model instance:
      (a) any model: a standardised input stays beyond |z| > Z_WARN for Z_WARN_STEPS consecutive step() calls; the
          warning names the feature(s) (for 'dt' also the frame rate of the incoming frames).  In the 300-stream
          CAUCAFall replay at the series' own 20 fps with gru_cauca_hn/final it fired in 2 streams (head_vy in
          FallForwardS10 none, hip_ay in HopS8 indep3; never 'dt'), so it names an input far outside the training
          data, not necessarily an error.
      (b) single-rate models (self.single_rate_fps set): the standardised 'dt' is beyond |z| > Z_WARN in at least
          DT_SHARE_WARN of the last DT_SHARE_STEPS step() calls (round 6, 2026-12-16).  (a) misses inputs that are out
          of range only part of the time: 20 fps video decimated to 15 fps alternates frame intervals of 0.05 / 0.10 s,
          and gru_cauca_hn lost most of its 'falling' output there without any runtime warning.
      (c) models with train_fps_range (round 6; mean instead of median since round 7, 2026-12-16): the mean incoming
          frame interval (window time / steps) over the last >= FPS_WINDOW_S s of step() calls (at least FPS_MIN_STEPS
          of them) lies outside 1 / hi .. 1 / lo, with a relative tolerance of FPS_RANGE_TOL at both ends (timestamp
          rounding: a 30 fps camera with millisecond timestamps gives 33 ms, 30.3 fps).  The mean is how
          train_fps_range is defined (nominal rate = 1 / mean interval; decimating 20
          fps video to 13.3 fps alternates 0.05 / 0.10 s, mean 75 ms, inside 12-30 fps; the median warned there).  An
          interval longer than FPS_GAP_S is a pause of the track, not a frame interval: it empties the window (a 3 s
          gap at 30 fps does not warn); FPS_MIN_STEPS such intervals in a row are a frame rate below 1 / FPS_GAP_S and
          warn.  The first step of a sequence (hidden state = the initial zeros, e.g. a new FallWatch track) is
          skipped: its 'dt' is FeatureExtractor's 1 / fps_hint, not a measured interval.  The interval is the 'dt'
          column of the full feature vector, which FeatureExtractor computes whether or not the model uses it.
      (b) and (c) are the frame-rate warning, at most one per instance (also not after (a) has named 'dt'; (a) then
      no longer names 'dt' either).  The counts and the window run over consecutive step() calls of the instance,
      whatever track they belong to: with several tracks the window fills faster, and the mean is still a frame
      interval of the tracks.  Models with neither a degenerate 'dt' std nor train_fps_range get (a) only.
    """
    CLASSES = ("ok", "falling", "down")
    TIME_STEP_FEATURES = ("dt",)    # inputs that encode the frame interval
    DEGENERATE_STD = 1e-3           # s; a smaller training std of a time-step input = trained at one frame rate
    Z_WARN, Z_WARN_STEPS = 6.0, 5   # runtime guard (a): |z| > 6 on 5 consecutive step() calls
    DT_SHARE_STEPS, DT_SHARE_WARN = 20, 0.3      # (b) single-rate models: |z_dt| > Z_WARN in >= 30% of the last 20
    FPS_WINDOW_S, FPS_MIN_STEPS = 2.0, 5         # (c) train_fps_range models: mean frame interval over >= 2 s
    FPS_RANGE_TOL = 0.02                         # (c) relative tolerance at both ends of train_fps_range
    FPS_GAP_S = 1.0                              # (c) a longer interval is a pause of the track: window restarts

    def __init__(self, path: str, device: str = "cpu", threads: int | None = 1, sidecar: str | None = None):
        if sidecar is None:
            cands = [os.path.splitext(path)[0] + ".json", path + ".json"]
            sidecar = next((c for c in cands if os.path.exists(c)), cands[0])
        with open(sidecar) as fh:
            meta = json.load(fh)
        need = ("feature_names", "mean", "std", "thresholds", "persist_frames", "classes", "fps")
        if [k for k in need if k not in meta]:
            raise ValueError(f"{sidecar}: missing keys {[k for k in need if k not in meta]}")
        names = [str(n) for n in meta["feature_names"]]
        self.cols = None                                    # None = all FEATURE_NAMES (the format before 2026-12-16)
        if names != list(FEATURE_NAMES):
            pos = [FI.get(n) for n in names]
            if not names or None in pos or len(set(pos)) != len(pos) or pos != sorted(pos):
                diff = [(i, a, b) for i, (a, b) in enumerate(zip(names, FEATURE_NAMES)) if a != b][:4]
                raise ValueError(f"{sidecar}: feature_names differ from fallwatch.FEATURE_NAMES and are not an ordered "
                                 f"subset of it ({len(names)} vs {NF} names, first differences {diff}, unknown "
                                 f"{[n for n in names if n not in FI][:4]}); refusing the model")
            self.cols = np.asarray(pos, np.int64)
        self.feature_names, self.nf = tuple(names), len(names)
        if meta.get("feature_version", FEATURE_VERSION) != FEATURE_VERSION:
            raise ValueError(f"{sidecar}: feature_version {meta['feature_version']} != {FEATURE_VERSION}")
        self.mean, self.std = np.asarray(meta["mean"], np.float64), np.asarray(meta["std"], np.float64)
        if self.mean.shape != (self.nf,) or self.std.shape != (self.nf,) or not np.isfinite(self.mean).all() \
                or not np.isfinite(self.std).all() or (self.std <= 0).any():
            raise ValueError(f"{sidecar}: mean/std must be {self.nf} finite values, one per feature_names entry "
                             f"(std > 0)")
        pos_num = lambda v: _is_real(v) and math.isfinite(float(v)) and float(v) > 0.0
        cz, fl, fr = meta.get("input_clip_z"), meta.get("std_floor"), meta.get("train_fps_range")
        if cz is not None and not pos_num(cz):
            raise ValueError(f"{sidecar}: input_clip_z must be a positive number, got {cz!r}")
        if fl is not None and not pos_num(fl):
            raise ValueError(f"{sidecar}: std_floor must be a positive number, got {fl!r}")
        if fr is not None and not (isinstance(fr, (list, tuple)) and len(fr) == 2 and all(pos_num(v) for v in fr)
                                   and float(fr[0]) <= float(fr[1])):
            raise ValueError(f"{sidecar}: train_fps_range must be [lo, hi] with 0 < lo <= hi, got {fr!r}")
        self.input_clip_z = None if cz is None else float(cz)
        self.std_floor = None if fl is None else float(fl)
        self.train_fps_range = None if fr is None else (float(fr[0]), float(fr[1]))
        if self.std_floor is not None:
            self.std = np.maximum(self.std, self.std_floor)
        if [str(c) for c in meta["classes"]] != list(self.CLASSES):
            raise ValueError(f"{sidecar}: classes must be {list(self.CLASSES)}")
        self.thr_falling = float(meta["thresholds"]["falling"])
        self.thr_down = float(meta["thresholds"]["down"])
        pm = meta["thresholds"].get("posture_down_min_p")
        if pm is not None and not (_is_real(pm) and 0.0 <= float(pm) <= 1.0):
            raise ValueError(f"{sidecar}: thresholds.posture_down_min_p must be a number in [0, 1], got {pm!r}")
        self.posture_down_min_p = None if pm is None else float(pm)
        pf = meta["thresholds"].get("posture_veto_respects_falling")
        if pf is not None and not isinstance(pf, bool):
            raise ValueError(f"{sidecar}: thresholds.posture_veto_respects_falling must be true or false, got {pf!r}")
        self.posture_veto_respects_falling = pf
        vg = meta["thresholds"].get("model_down_visibility_gate")
        if vg is not None and vg not in VISIBILITY_GATES:
            raise ValueError(f"{sidecar}: thresholds.model_down_visibility_gate must be one of {VISIBILITY_GATES}, "
                             f"got {vg!r}")
        self.model_down_visibility_gate = vg
        self.persist_frames, self.fps = int(meta["persist_frames"]), float(meta["fps"])
        if self.persist_frames < 1 or self.fps <= 0:
            raise ValueError(f"{sidecar}: persist_frames >= 1 and fps > 0 required")
        self.persist_s = (self.persist_frames - 1) / self.fps
        self.sess = ep.make_session(path, device, threads)
        ins = {i.name: i.shape for i in self.sess.get_inputs()}
        outs = {o.name for o in self.sess.get_outputs()}
        if set(ins) != {"x", "h"} or not {"logits", "h_out"} <= outs:
            raise ValueError(f"{path}: expected inputs x, h and outputs logits, h_out; "
                             f"got {sorted(ins)}, {sorted(outs)}")
        xs, hs = ins["x"], ins["h"]
        if len(xs) != 3 or (isinstance(xs[2], int) and xs[2] != self.nf):
            raise ValueError(f"{path}: input x has shape {xs}, expected (1, 1, {self.nf})")
        if len(hs) != 3 or not (isinstance(hs[0], int) and isinstance(hs[2], int)):
            raise ValueError(f"{path}: input h needs a static shape (L, 1, H), got {hs}")
        self.h_shape = (hs[0], 1, hs[2])
        self.path, self.sidecar = path, sidecar
        self._z_run, self._z_warned = np.zeros(self.nf, np.int64), False
        self._rate_warned = False                           # frame-rate warning (b) / (c) issued by this instance
        self._dt_j = self.feature_names.index("dt") if "dt" in self.feature_names else None
        self._dt_out = collections.deque(maxlen=self.DT_SHARE_STEPS)     # (b): |z_dt| > Z_WARN of the last steps
        self._dt_seen = collections.deque(maxlen=self.DT_SHARE_STEPS)    # (b): their frame intervals (message only)
        self._dt_win, self._dt_sum = collections.deque(), 0.0            # (c): recent frame intervals, their sum
        self._gap_n, self._gap_sum = 0, 0.0                              # (c): intervals > FPS_GAP_S in a row, sum
        self.single_rate_fps = None
        self._check_time_step_std()

    def _check_time_step_std(self):
        """Load-time FRAME RATE GUARD (class docstring): warn when a time-step input has a degenerate training std."""
        for n in self.TIME_STEP_FEATURES:
            if n not in self.feature_names:                 # e.g. the frame-rate-robust models: no 'dt' input
                continue
            j = self.feature_names.index(n)
            sd, mu = float(self.std[j]), float(self.mean[j])
            if sd >= self.DEGENERATE_STD:
                continue
            fps_tr = 1.0 / mu if mu > 0 else math.nan
            if n == "dt":
                self.single_rate_fps = fps_tr
            _warn_once(("degenerate_time_step_std", n, os.path.abspath(str(self.sidecar)), sd, mu),
                       f"{self.sidecar}: the training std of the time-step input '{n}' is {sd:.3g} s (< "
                       f"{self.DEGENERATE_STD:g}): this model was trained at a single frame rate, about {fps_tr:.2f} fps "
                       f"(1 / mean '{n}' {mu:.5g} s; sidecar fps {self.fps:g}).  Each 1 ms of difference in the frame "
                       f"interval moves its standardised '{n}' input by {1e-3 / sd:.0f} SD, so at any other frame rate "
                       f"the outputs are not valid (the 'falling' output can switch off).  Use it only at about "
                       f"{fps_tr:.0f} fps, or retrain it for a range of frame rates; the rules (no model) work at any "
                       f"frame rate.  (Shown once per process for this sidecar.)", stacklevel=3)

    def _watch_z(self, z: np.ndarray, feat, first: bool = False) -> None:
        """Runtime FRAME RATE GUARD (class docstring): (a) |z| > Z_WARN persists, (b) / (c) the frame rate.
        first: the first step of a sequence (its 'dt' is FeatureExtractor's 1 / fps_hint, not a measured interval;
        (c) skips it).  Warnings only; z (unclipped) and feat are not changed."""
        if not self._z_warned:
            self._z_run = np.where(np.abs(z) > self.Z_WARN, self._z_run + 1, 0)
            hit = np.flatnonzero(self._z_run >= self.Z_WARN_STEPS)
            if self._rate_warned and self._dt_j is not None:
                hit = hit[hit != self._dt_j]                # the frame rate was already reported by this instance
            if hit.size:
                self._warn_z(hit, feat)
        if self._rate_warned:
            return
        if self.single_rate_fps is not None and self._dt_j is not None:
            self._watch_dt_share(z, feat)
        if self.train_fps_range is not None and not self._rate_warned and not first:
            self._watch_interval(feat)

    def _watch_dt_share(self, z: np.ndarray, feat) -> None:
        """(b) single-rate models: |z_dt| > Z_WARN in >= DT_SHARE_WARN of the last DT_SHARE_STEPS steps."""
        self._dt_out.append(bool(abs(float(z[self._dt_j])) > self.Z_WARN))
        self._dt_seen.append(float(np.asarray(feat, np.float64)[FI["dt"]]))
        k = sum(self._dt_out)
        if k < self.DT_SHARE_WARN * self.DT_SHARE_STEPS - 1e-9:
            return
        self._rate_warned = True
        dts = np.asarray([d for d in self._dt_seen if math.isfinite(d)], np.float64)
        seen = (f"frame intervals of these steps: median {1e3 * float(np.median(dts)):.1f} ms, range "
                f"{1e3 * float(dts.min()):.1f}-{1e3 * float(dts.max()):.1f} ms") if dts.size else "no finite intervals"
        warnings.warn(f"{self.sidecar}: the time-step input 'dt' (the frame interval) was beyond |z| > {self.Z_WARN:g} "
                      f"in {k} of the last {len(self._dt_out)} steps ({seen}).  This model was trained at a single "
                      f"frame rate, about {self.single_rate_fps:.0f} fps, with regular frames: at a different or "
                      f"irregular frame rate (e.g. decimated video or dropped frames) p_falling / p_down are not valid "
                      f"(the 'falling' output can switch off).  Use it only at about {self.single_rate_fps:.0f} fps, or "
                      f"a model trained for a range of frame rates; the rules (no model) work at any frame rate.  "
                      f"(Shown once per model instance; the outputs are unchanged.)", UserWarning, stacklevel=5)

    def _watch_interval(self, feat) -> None:
        """(c) train_fps_range models: mean incoming frame interval (window time / steps) over >= FPS_WINDOW_S s
        outside the range; an interval > FPS_GAP_S empties the window, FPS_MIN_STEPS of them in a row warn."""
        dt = float(np.asarray(feat, np.float64)[FI["dt"]])
        if not (math.isfinite(dt) and dt > 0.0):
            return
        if dt > self.FPS_GAP_S:
            self._dt_win.clear()
            self._dt_sum = 0.0
            self._gap_n += 1
            self._gap_sum += dt
            if self._gap_n < self.FPS_MIN_STEPS:
                return
            n, win = self._gap_n, self._gap_sum
        else:
            self._gap_n, self._gap_sum = 0, 0.0
            self._dt_win.append(dt)
            self._dt_sum += dt
            while len(self._dt_win) > self.FPS_MIN_STEPS and self._dt_sum - self._dt_win[0] >= self.FPS_WINDOW_S:
                self._dt_sum -= self._dt_win.popleft()
            if self._dt_sum < self.FPS_WINDOW_S or len(self._dt_win) < self.FPS_MIN_STEPS:
                return
            n, win = len(self._dt_win), math.fsum(self._dt_win)
        mean = win / n
        lo, hi = self.train_fps_range
        if lo / (1.0 + self.FPS_RANGE_TOL) <= 1.0 / mean <= hi * (1.0 + self.FPS_RANGE_TOL):
            return
        self._rate_warned = True
        warnings.warn(f"{self.sidecar}: the mean frame interval of the last {n} steps "
                      f"({win:.1f} s of frames) is {1e3 * mean:.1f} ms, about {1.0 / mean:.1f} fps, outside the "
                      f"frame rates this model was trained for (train_fps_range {lo:g}-{hi:g} fps, frame interval "
                      f"{1e3 / hi:.1f}-{1e3 / lo:.1f} ms): p_falling / p_down may not be valid.  The rules (no model) "
                      f"work at any frame rate.  (Shown once per model instance; the outputs are unchanged.)",
                      UserWarning, stacklevel=5)

    def _warn_z(self, hit: np.ndarray, feat) -> None:
        """(a): the warning for the inputs `hit` that stayed beyond |z| > Z_WARN for Z_WARN_STEPS steps."""
        self._z_warned = True
        names = [self.feature_names[j] for j in hit]
        if "dt" in names:
            self._rate_warned = True                        # one frame-rate warning per instance
        stats = "; ".join(f"'{self.feature_names[j]}' mean {self.mean[j]:.4g}, std {self.std[j]:.3g}" for j in hit)
        msg = (f"{self.sidecar}: standardised model input(s) {names} stayed beyond |z| > {self.Z_WARN:g} for "
               f"{self.Z_WARN_STEPS} consecutive steps: far outside the model's training data, so p_falling / p_down "
               f"may not be valid (training {stats}).")
        if "dt" in names:
            dt_now = float(np.asarray(feat, np.float64)[FI["dt"]])
            fps_now = f"about {1.0 / dt_now:.0f} fps" if dt_now > 0 else f"dt {dt_now:g} s"
            fps_tr = self.single_rate_fps if self.single_rate_fps is not None else self.fps
            msg += (f"  'dt' is the frame interval: the frames come at {fps_now}, the model was trained at about "
                    f"{fps_tr:.0f} fps.  A model works only at the frame rate it was trained at unless its sidecar "
                    f"says it was trained for a range (a 'dt' std >= {self.DEGENERATE_STD:g} s).")
        warnings.warn(msg + "  (Shown once per model instance.)", UserWarning, stacklevel=5)

    def init_state(self) -> np.ndarray:
        return np.zeros(self.h_shape, np.float32)

    def step(self, feat: np.ndarray, h: np.ndarray):
        """One frame (the full FEATURE_NAMES vector) -> (probabilities (3,) [ok, falling, down], new hidden state).
        The model's columns (self.cols) are standardised, NaN -> 0, and clipped to |z| <= input_clip_z when the
        sidecar has it (the runtime guard sees the unclipped values)."""
        f = np.asarray(feat, np.float64)
        if self.cols is not None:
            f = f[self.cols]
        x = (f - self.mean) / self.std
        x = np.where(np.isfinite(x), x, 0.0)
        self._watch_z(x, feat, first=not np.any(h))        # warnings only; x is unchanged; h = 0: a new sequence
        if self.input_clip_z is not None:
            x = np.clip(x, -self.input_clip_z, self.input_clip_z)
        x = x.astype(np.float32).reshape(1, 1, self.nf)
        logits, h_out = self.sess.run(["logits", "h_out"], {"x": x, "h": h})
        z = np.asarray(logits, np.float64).reshape(-1)[:3]
        z = np.exp(z - z.max())
        return z / z.sum(), np.asarray(h_out, np.float32).reshape(self.h_shape)


class _Track:
    """Per-track state of FallWatch."""

    def __init__(self, tid, fps_hint, model):
        self.id, self.fx = tid, FeatureExtractor(fps_hint)
        self.h = model.init_state() if model is not None else None
        self.state = "unknown"
        self.t_step = self.t_seen = self.t_high = None
        self.t_reliable = -math.inf
        self.fall_t0, self.fall_n, self.t_fall_true = None, 0, -math.inf
        self.down_ev, self.run_t0, self.run_fast, self.run_descent = 0.0, None, False, None
        self.raw_ev, self.raw_fast = 0.0, False     # the down evidence without the model veto (== down_ev when off)
        self.raw_t0 = self.raw_descent = None   # start time / descent clock of that no-veto run (for the carry-over)
        self.run_spared = False                 # a posture frame of the current run escaped the veto (falling alert)
        self.run_carried = False                # the current run was taken over from the no-veto run (carry-over)
        self.n_carry = 0                        # carry-overs of this track (diagnostics only)
        self.t_alert_end = -math.inf            # when the last "falling" alert closed without "down"
        self.t_falling = -math.inf              # when the last "falling" alert opened (state -> "falling")
        self.up_ev = self.seat_ev = 0.0
        self.last_low = False                   # last valid view low or tilted (for lost_after_falling)
        self.t_down = self.t_recovered = None
        self.down_reason = None
        self.episode = None                     # set of event types emitted in the open episode


def _r(x):
    x = float(x)
    return None if not math.isfinite(x) else round(x, 3)


BUNDLED_GRU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "fallwatch_gru.onnx")


class FallWatch:
    """Per-track fall state machine on EdgePose tracks.

    States: "unknown" (quality gate fails while nothing is happening: too few valid skeletons in the last 1 s, track
    younger than 0.5 s or no upright reference yet), "ok", "unstable" (informative: tilted, fast descent or a low
    posture reached slowly), "falling" (experimental pre-impact alert), "down" (low / horizontal posture reached by a
    descent, sustained 0.5 s; or a "falling" alert followed by lost_after_falling_s without a valid skeleton after a
    low or tilted last view; or a "falling" alert held open by down evidence followed by falling_hold_s +
    lost_after_falling_s without a valid skeleton), "fallen" (down for confirm_s without getting up: the primary alarm), "recovered"
    (after down: upright trunk with the hip back near its reference for recover_s, or upright trunk with the hip at
    chair height for recover_seated_s; evidence "how" = standing / seated).
    Events {"type", "t", "track", "evidence"} with type falling / down / fallen / recovered / lost_while_down, each at
    most once per episode (an episode opens with falling or down and closes at recovery or when a falling alert
    expires without down).
    SAFETY: once down, losing the person never resets the state.  It stays down until positive evidence of recovery,
    escalates to fallen after confirm_s, and emits lost_while_down after rule.lost_s without a valid skeleton.  A
    track that the tracker deletes is advanced by tick(t, seen_ids), which must be called every frame.  A "falling"
    alert is held open while down evidence (a fast run of rule-posture or model p_down frames) exists; that evidence
    can only decay on valid frames (it can still grow from model p_down on invalid frames), so without valid frames it
    never runs out, and the hold is bounded by time instead (2026-12-16; before, a deleted track whose
    last view was not low could stay "falling" forever): after falling_hold_s + lost_after_falling_s without a valid
    skeleton (from the later of the last valid frame and the alert) the track goes "down" (reason lost_after_falling,
    evidence lost_with_down_evidence), then lost_while_down / fallen as usual; an alert without down evidence expires
    falling_hold_s after its last "falling" update, as before.
    The bundled GRU runs by default (12-30 fps). Pass model=None for rules only.
    With a model, "falling" comes from the model (p_falling >= threshold for persist_frames) and "down" from rules OR
    model; p_falling / p_down are then model probabilities, otherwise rule indicators (p_down = evidence fraction).
    Model veto (posture_min_p > 0, model only): a frame that is a down candidate only through the rule posture adds
    down evidence only when p_down >= posture_min_p (a NaN p_down never vetoes); otherwise it counts like any other
    valid frame.  The veto only affects entering "down": recovery evidence is still blocked by any rule posture, and
    while a "falling" alert is open the un-vetoed posture evidence keeps it open (so lost_after_falling still turns a
    person who vanishes after a low view into "down"); once down, nothing changes.  With
    rule.posture_veto_respects_falling (default) there is no veto at all while a "falling" alert of the track is open
    or closed less than falling_hold_s ago (the safety window; the down evidence then says posture_veto_spared).  This
    safety rule works from the alert on; CARRY-OVER restores the evidence the veto removed before it: at EVERY update
    inside the safety window (not only at frames the veto would remove, so also when p_down is >= the veto or NaN
    there), when the shadow no-veto run (raw_ev, kept alongside) is ahead of the vetoed run (more evidence, or fast
    while the vetoed run is not), the vetoed run takes over its evidence, fast flag, start time and descent clock (the
    down evidence then also says posture_veto_carried_over and posture_veto_spared).  The vetoed run's frames are a
    subset of the no-veto run's, so the takeover never gives a "down" earlier than, or in addition to, the no-veto one.
    So a flagged fall gets its no-veto "down" time when that time lies after the alert opened, and its "down" at the
    alert when the no-veto time has already passed (a late alert while the person already lies in a vetoed posture;
    round-3 review fix 2026-12-16: before, this needed a below-veto posture frame inside the window and could otherwise
    stay "falling" without down / fallen).  Both only act while the veto is on, so the defaults are unchanged.
    The veto is EXPERIMENTAL (development results on staged young-adult CAUCAFall falls only).  Its value and the
    safety-rule setting come from the model sidecar when it has them (posture_min_p, veto_respects_falling), unless
    rule.ignore_sidecar_veto.  The constructor raises ValueError for invalid values and warns (UserWarning): when the
    veto in effect is > 0 (sidecar or RuleConfig; EXPERIMENTAL) once per process for each (value, safety-rule flag,
    source, sidecar path), and when that veto runs with veto_respects_falling False (UNSAFE) warnings.warn is called
    for every instance (Python's default warning filter shows an identical message from one call site only once, so
    this one is also printed to stderr for every instance); and
    per instance when the veto is >= the model's down threshold, when rule.down_trunk_max_deg < 180 (unsafe), and when
    a sidecar value overrides a non-default RuleConfig value (posture_down_min_p, sidecar 0 included, or
    posture_veto_respects_falling).  A model (FallModel) also warns about its frame rate (FallModel docstring).
    """

    def __init__(self, fps_hint: float = 25.0, model=BUNDLED_GRU, rule: RuleConfig | None = None, confirm_s: float = 10.0,
                 device: str = "cpu", threads: int | None = 1):
        self.fps_hint, self.confirm_s = float(fps_hint), float(confirm_s)
        self.rule = rule if rule is not None else RuleConfig()
        self.model = FallModel(model, device, threads) if isinstance(model, (str, os.PathLike)) else model
        self.tracks: dict = {}
        self._check_veto()

    def _check_veto(self):
        """Validate the veto settings (ValueError) and warn (UserWarning) about experimental or unsafe ones.
        posture_down_min_p (RuleConfig and the model's sidecar value) must be real numbers in [0, 1] (no bools, no
        strings); posture_veto_respects_falling / ignore_sidecar_veto (and the sidecar flag) must be bools.  Warnings:
        the effective veto is > 0 with a model, from the sidecar or from RuleConfig (EXPERIMENTAL; once per process for
        each (value, safety-rule flag, source, sidecar path), so replays that build one FallWatch per stream log it
        once per configuration, and a different configuration in the same process warns again; with the safety rule
        posture_veto_respects_falling off, UNSAFE, warnings.warn is called for every instance and, because Python's
        default filter shows an identical message from one call site only once, the warning is also printed to stderr
        for every instance); it is >= the model's down threshold (the rule
        posture route is off); down_trunk_max_deg < 180 (unsafe: real falls toward / away from the camera reach
        150-180 deg); the sidecar's posture_down_min_p (0 included) or posture_veto_respects_falling overrides a
        RuleConfig value that was set explicitly (detectable only when it differs from the RuleConfig default)."""
        r, m = self.rule, self.model
        for name in ("posture_veto_respects_falling", "ignore_sidecar_veto"):
            if not isinstance(getattr(r, name), (bool, np.bool_)):
                raise ValueError(f"RuleConfig.{name} must be a bool, got {getattr(r, name)!r}")
        if r.model_down_visibility_gate not in VISIBILITY_GATES:
            raise ValueError(f"RuleConfig.model_down_visibility_gate must be one of {VISIBILITY_GATES}, "
                             f"got {r.model_down_visibility_gate!r}")
        mvg = getattr(m, "model_down_visibility_gate", None) if m is not None else None
        if mvg is not None and mvg not in VISIBILITY_GATES:
            raise ValueError(f"model_down_visibility_gate of the model must be one of {VISIBILITY_GATES}, got {mvg!r}")
        checks = [("RuleConfig.posture_down_min_p", r.posture_down_min_p)]
        mv = getattr(m, "posture_down_min_p", None) if m is not None else None
        if mv is not None:
            checks.append(("posture_down_min_p of the model (sidecar; the effective value unless "
                           "RuleConfig.ignore_sidecar_veto)", mv))
        for what, v in checks:
            if not (_is_real(v) and 0.0 <= float(v) <= 1.0):            # NaN fails the range test
                raise ValueError(f"{what} must be a real number in [0, 1], got {v!r}")
        mf = getattr(m, "posture_veto_respects_falling", None) if m is not None else None
        if mf is not None and not isinstance(mf, (bool, np.bool_)):
            raise ValueError(f"posture_veto_respects_falling of the model (sidecar) must be a bool, got {mf!r}")
        v, src = self.posture_min_p, self.veto_source
        thr_d = getattr(m, "thr_down", None) if m is not None else None
        if v > 0.0 and m is not None:                       # without a model the veto has no effect
            flag, side = self.veto_respects_falling, getattr(m, "sidecar", None)
            if src == "sidecar":
                origin = f"the model sidecar ({side if side is not None else type(m).__name__})"
                off = ("set RuleConfig.ignore_sidecar_veto = True (monitor.py --rule-json "
                       "{\"ignore_sidecar_veto\": true})")
            else:
                origin = "RuleConfig.posture_down_min_p (e.g. monitor.py / evaluate.py --rule-json)"
                off = "leave RuleConfig.posture_down_min_p at 0 (the default)"
            msg = (f"posture_down_min_p {v} from {origin}: the posture veto is EXPERIMENTAL (development results on "
                   f"staged CAUCAFall falls only; it can delay or remove the 'down' of a real fall that has no "
                   f"'falling' alert); safety rule posture_veto_respects_falling = {flag}.  To switch it off: {off}.")
            if not flag:                                    # the combination that must stay off: warn every instance
                unsafe = msg + ("  The safety rule is OFF, so even a fall the system flagged as 'falling' can lose its "
                                "'down' (UNSAFE).")
                warnings.warn(unsafe + "  (warnings.warn is called for every FallWatch; Python's default filter shows "
                                       "an identical message once per call site, so it is also printed to stderr for "
                                       "every FallWatch.)", UserWarning, stacklevel=3)
                print(f"fallwatch WARNING (every FallWatch): {unsafe}", file=sys.stderr, flush=True)
            else:
                _warn_once(("experimental_veto", float(v), bool(flag), src,
                            None if side is None else os.path.abspath(str(side))),
                           msg + "  (Shown once per process for this value, safety-rule setting, source and "
                                 "sidecar.)", stacklevel=3)
        default_p = next(f.default for f in dataclasses.fields(RuleConfig) if f.name == "posture_down_min_p")
        if mv is not None and not r.ignore_sidecar_veto and float(r.posture_down_min_p) != float(default_p) \
                and float(mv) != float(r.posture_down_min_p):
            warnings.warn(f"RuleConfig.posture_down_min_p = {r.posture_down_min_p} is overridden by the model sidecar "
                          f"({getattr(m, 'sidecar', type(m).__name__)}: {float(mv)}"
                          f"{', i.e. the veto is OFF' if float(mv) == 0.0 else ''}); set RuleConfig.ignore_sidecar_veto "
                          f"= True to use the RuleConfig value", UserWarning, stacklevel=3)
        if v > 0.0 and thr_d is not None and v >= float(thr_d):
            warnings.warn(f"posture_down_min_p {v} >= the model's down threshold {float(thr_d)}: every frame that is a "
                          f"'down' candidate only through the rule posture is vetoed (the rule posture route is off)",
                          UserWarning, stacklevel=3)
        if r.down_trunk_max_deg < 180.0:
            warnings.warn(f"down_trunk_max_deg {r.down_trunk_max_deg} < 180 is UNSAFE: real falls toward / away from an "
                          f"elevated camera show a trunk angle of 150-180 deg in the image and lose their 'down'; keep "
                          f"180 (off)", UserWarning, stacklevel=3)
        default_flag = next(f.default for f in dataclasses.fields(RuleConfig) if f.name == "posture_veto_respects_falling")
        if mf is not None and not r.ignore_sidecar_veto and bool(r.posture_veto_respects_falling) != default_flag \
                and bool(mf) != bool(r.posture_veto_respects_falling):
            warnings.warn(f"RuleConfig.posture_veto_respects_falling = {r.posture_veto_respects_falling} is overridden "
                          f"by the model sidecar ({bool(mf)}, the setting its veto was chosen with); set "
                          f"RuleConfig.ignore_sidecar_veto = True to use the RuleConfig values", UserWarning, stacklevel=3)

    def reset(self, track_id=None):
        if track_id is None:
            self.tracks.clear()
        else:
            self.tracks.pop(track_id, None)

    def states(self) -> dict:
        return {k: tr.state for k, tr in self.tracks.items()}

    def _sidecar(self, key):
        """The model's (sidecar) value of key; None when there is no model, it has no value, or
        rule.ignore_sidecar_veto."""
        if self.model is None or self.rule.ignore_sidecar_veto:
            return None
        return getattr(self.model, key, None)

    @property
    def veto_source(self) -> str:
        """Where posture_min_p comes from: "sidecar" (the model's value) or "rule" (RuleConfig)."""
        return "rule" if self._sidecar("posture_down_min_p") is None else "sidecar"

    @property
    def posture_min_p(self) -> float:
        """EXPERIMENTAL model veto threshold of rule-posture-only down frames (0 = off): the model's own value (sidecar
        thresholds.posture_down_min_p) when it has one and rule.ignore_sidecar_veto is False, else
        rule.posture_down_min_p.  Used only with a model."""
        v = self._sidecar("posture_down_min_p")
        return float(self.rule.posture_down_min_p if v is None else v)

    @property
    def veto_respects_falling(self) -> bool:
        """The safety rule of the veto in effect: the sidecar's thresholds.posture_veto_respects_falling when it has
        one and rule.ignore_sidecar_veto is False, else rule.posture_veto_respects_falling."""
        v = self._sidecar("posture_veto_respects_falling")
        return bool(self.rule.posture_veto_respects_falling if v is None else v)

    @property
    def visibility_gate(self) -> str:
        """Causal visibility gate on model-only down evidence ('off', 'seen', 'recent', 'hybrid')."""
        v = self._sidecar("model_down_visibility_gate")
        return str(self.rule.model_down_visibility_gate if v is None else v)

    def _track(self, track_id) -> _Track:
        tr = self.tracks.get(track_id)
        if tr is None:
            tr = self.tracks[track_id] = _Track(track_id, self.fps_hint, self.model)
        return tr

    def update(self, track_id, t, kpts, scores, src, ego=None, roll_pitch=None) -> dict:
        """One observation of one track -> dict(state, p_falling, p_down, events, feats, quality)."""
        tr = self._track(track_id)
        feat, q = tr.fx.update(t, kpts, scores, src, ego, roll_pitch)
        probs = None
        if self.model is not None:
            probs, tr.h = self.model.step(feat, tr.h)
        return self._step(tr, float(t), feat, q, probs)

    def decide(self, track_id, t, feat, quality, probs=None) -> dict:
        """The decision half of update() on features computed elsewhere: feat, quality = FeatureExtractor.update(...)
        of this track's frame (an extractor with this fps_hint, fed frame by frame) and, with a model, probs = the
        model's [ok, falling, down] probabilities for that frame (the model then only supplies thresholds:
        thr_falling, thr_down, persist_frames, persist_s, optional posture_down_min_p).  update() is exactly
        FeatureExtractor.update + model.step + decide.  For harnesses that extract features once and replay the state
        machine under several settings; do not mix update() and decide() on one track (the track's own extractor and
        hidden state are not advanced here)."""
        if probs is not None and self.model is None:
            raise ValueError("decide(probs=...) needs a model (it supplies the thresholds)")
        return self._step(self._track(track_id), float(t), feat, quality, probs)

    def tick(self, t: float, seen=()) -> list:
        """Advance every track that got no update at time t (call once per frame with the ids updated).  Keeps the
        SAFETY timers running for people who are down and no longer tracked; forgets idle tracks after stale_s."""
        events, seen = [], set(seen)
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tid in seen or tr.t_step is None or t <= tr.t_step:
                continue
            if tr.state in ("falling", "down", "fallen"):
                events += self._step(tr, float(t), None, None, None)["events"]
            elif t - tr.t_step > self.rule.stale_s:
                del self.tracks[tid]
        return events

    # ------------------------------------------------------------------ state machine
    def _emit(self, tr, typ, t, evidence):
        if tr.episode is None:
            tr.episode = set()
        if typ in tr.episode:
            return []
        tr.episode.add(typ)
        return [{"type": typ, "t": t, "track": tr.id, "evidence": evidence}]

    def _step(self, tr: _Track, t: float, feat, q, probs) -> dict:
        r, m = self.rule, self.model
        dte = min(t - tr.t_step, r.max_evidence_dt) if tr.t_step is not None else min(1.0 / self.fps_hint,
                                                                                         r.max_evidence_dt)
        tr.t_step = t
        valid = bool(q is not None and q["valid"])
        g = (lambda n: float(feat[FI[n]])) if feat is not None else (lambda n: math.nan)
        hip_drop, head_drop, trunk, trate = g("hip_drop"), g("head_drop"), g("trunk_deg"), g("trunk_rate")
        hip_vy, head_vy, aspect, vext = g("hip_vy"), g("head_vy"), g("aspect"), g("vext_L")
        if valid:
            tr.t_seen = t
            if hip_drop < r.high_hip_drop:
                tr.t_high = t
            tr.last_low = bool(hip_drop >= r.down_hip_drop or trunk >= r.down_trunk_deg)
            if q["age_s"] >= r.gate_min_history_s and q["valid_frac_1s"] >= r.gate_valid_frac:
                tr.t_reliable = t

        vg = self.visibility_gate
        if probs is not None and vg != "off":
            recent = (t - tr.t_reliable) <= r.lost_after_falling_s
            allow = valid if vg == "seen" else (recent if vg == "recent" else (valid or recent))
            if not allow:
                probs = (probs[0], probs[1], 0.0)

        # rule flags (NaN compares False); the trunk route to "horizontal" stops at down_trunk_max_deg (180 = off)
        tilted = trunk >= r.down_trunk_deg and (r.down_trunk_max_deg >= 180.0 or trunk <= r.down_trunk_max_deg)
        horizontal = tilted or aspect >= r.down_aspect
        very_low = hip_drop >= r.down_floor_hip_drop or (math.isnan(hip_drop) and head_drop >= r.down_head_drop_nohip)
        posture = valid and ((hip_drop >= r.down_hip_drop and horizontal) or
                             (very_low and (horizontal or vext <= r.down_compact_vext)))
        rule_fall = valid and hip_drop >= r.fall_hip_drop and (hip_vy >= r.fall_speed or head_vy >= r.fall_speed) \
            and (trunk >= r.fall_trunk_deg or trate >= r.fall_trunk_rate) \
            and tr.t_high is not None and t - tr.t_high <= r.fall_window_s + _EPS
        m_fall = m_down = False
        if probs is not None:
            m_fall, m_down = probs[1] >= m.thr_falling, probs[2] >= m.thr_down
        if m is not None:
            fall_now = m_fall or (r.rule_falling_with_model and rule_fall)
            persist_s, min_n = m.persist_s, (1 if m.persist_frames == 1 else 2)
        else:
            fall_now, persist_s, min_n = rule_fall, r.fall_persist_s, 2

        # falling persistence (consecutive updates)
        if fall_now:
            if tr.fall_t0 is None:
                tr.fall_t0, tr.fall_n = t, 0
            tr.fall_n += 1
            tr.t_fall_true = t
        elif feat is not None:
            tr.fall_t0, tr.fall_n = None, 0
        fall_fire = fall_now and tr.fall_n >= min_n and t - tr.fall_t0 >= persist_s - _EPS

        # model veto of posture-only candidates (off when posture_min_p is 0 or without model probabilities; a NaN
        # p_down does not veto).  SAFETY (veto_respects_falling): no veto inside the safety window = while a "falling"
        # alert of this track is open (state "falling", or it fires in this update) or closed less than falling_hold_s ago
        gate_p = self.posture_min_p if probs is not None else 0.0
        safety_window = bool(gate_p > 0.0 and self.veto_respects_falling
                             and (tr.state == "falling" or fall_fire or t - tr.t_alert_end < r.falling_hold_s))
        vetoed = bool(posture and not m_down and gate_p > 0.0 and probs[2] < gate_p)
        spared = vetoed and safety_window
        vetoed = vetoed and not spared
        # CARRY-OVER (only inside the safety window, so only while the veto and the safety rule are on): at EVERY update
        # of the window (whatever p_down is there, NaN included; not only at frames the veto would remove), when the
        # no-veto run is ahead of the vetoed run, the vetoed run takes it over (evidence, fast flag, start, descent
        # clock), so the flagged fall gets the no-veto timing.  down_ev <= raw_ev always holds (the vetoed run's frames
        # are a subset of the raw run's), so the takeover never gives a down earlier than the no-veto one.
        if safety_window and tr.raw_ev > 0.0 and (tr.raw_ev > tr.down_ev or (tr.raw_fast and not tr.run_fast)):
            tr.down_ev, tr.run_fast, tr.run_t0, tr.run_descent = tr.raw_ev, tr.raw_fast, tr.raw_t0, tr.raw_descent
            tr.run_spared = tr.run_carried = True
            tr.n_carry += 1

        # down evidence (leaky, time-based); the run must start soon after the last high frame (descent clock limit:
        # down_compact_descent_max_s for frames low only via very_low + compact, else down_descent_max_s; see RuleConfig)
        cand = (posture and not vetoed) or m_down
        lim = r.down_descent_max_s if (r.down_compact_descent_max_s is None or horizontal) \
            else r.down_compact_descent_max_s
        fast_now = m_down or (tr.t_high is not None and t - tr.t_high <= lim)
        if cand:
            if tr.down_ev <= 0.0:
                tr.run_t0, tr.run_fast, tr.run_spared, tr.run_carried = t, False, False, False
                tr.run_descent = None if tr.t_high is None else t - tr.t_high
            tr.run_fast = tr.run_fast or fast_now
            tr.run_spared = tr.run_spared or spared
            tr.down_ev = min(tr.down_ev + dte, r.down_sustain_s)
        elif valid:
            tr.down_ev = max(tr.down_ev - dte, 0.0)
        down_fire = tr.run_fast and tr.down_ev >= r.down_sustain_s - _EPS
        # the same evidence without the veto (identical to down_ev when the veto is off): it keeps an open "falling"
        # alert open while the rule posture says low, so lost_after_falling is not weakened by the veto
        if cand or vetoed:
            if tr.raw_ev <= 0.0:
                tr.raw_fast = False
                tr.raw_t0, tr.raw_descent = t, (None if tr.t_high is None else t - tr.t_high)
            tr.raw_fast = tr.raw_fast or fast_now
            tr.raw_ev = min(tr.raw_ev + dte, r.down_sustain_s)
        elif valid:
            tr.raw_ev = max(tr.raw_ev - dte, 0.0)

        # recovery evidence (invalid frames pause it; any down evidence resets it): standing, or seated upright.
        # SAFETY: the veto does not apply here, any rule posture (vetoed or not) still blocks recovery.
        upright = valid and not (posture or m_down) and trunk < r.recover_trunk_deg
        if upright and hip_drop < r.recover_hip_drop:
            tr.up_ev += dte
        elif valid:
            tr.up_ev = 0.0
        if upright and hip_drop < r.recover_seated_hip_drop:
            tr.seat_ev += dte
        elif valid:
            tr.seat_ev = 0.0

        def evidence(**extra):
            e = {k: _r(g(k)) for k in ("hip_drop", "head_drop", "trunk_deg", "trunk_rate", "aspect", "vext_L",
                                       "hip_vy", "head_vy")}
            e["valid_frac_1s"] = None if q is None else _r(q["valid_frac_1s"])
            if probs is not None:
                e["p_falling"], e["p_down"] = _r(probs[1]), _r(probs[2])
            e.update(extra)
            return e

        events, S = [], tr.state
        if S in ("down", "fallen"):
            stood, sat = tr.up_ev >= r.recover_s - _EPS, tr.seat_ev >= r.recover_seated_s - _EPS
            if stood or sat:
                events += self._emit(tr, "recovered", t, evidence(t_down=tr.t_down, down_s=_r(t - tr.t_down),
                                                                  how="standing" if stood else "seated"))
                tr.state, tr.t_recovered, tr.episode = "recovered", t, None
                tr.down_ev, tr.run_fast = 0.0, False
                tr.raw_ev, tr.raw_fast = 0.0, False
            else:
                if S == "down" and t - tr.t_down >= self.confirm_s - _EPS:
                    events += self._emit(tr, "fallen", t, evidence(t_down=tr.t_down, down_s=_r(t - tr.t_down),
                                                                   reason=tr.down_reason))
                    tr.state = "fallen"
                if not valid and tr.t_seen is not None and t - tr.t_seen > r.lost_s:
                    events += self._emit(tr, "lost_while_down", t, evidence(t_last_seen=tr.t_seen, t_down=tr.t_down))
        else:
            lost_fall = (S == "falling" and r.lost_after_falling_s > 0 and not valid and tr.t_seen is not None
                         and tr.last_low and t - tr.t_seen >= r.lost_after_falling_s - _EPS)
            # down evidence that holds an open alert (with or without the veto); the evidence can only decay on valid
            # frames (it can still grow from model p_down on invalid frames), so without valid frames it never runs out;
            # it holds for at most falling_hold_s + lost_after_falling_s without a valid frame (from the later of the
            # last valid frame and the alert), then -> "down" (SAFETY fix 2026-12-16: a deleted track stayed "falling")
            ev_hold = (tr.down_ev > 0.0 and tr.run_fast) or (tr.raw_ev > 0.0 and tr.raw_fast)
            unseen = (S == "falling" and not valid and t - max(tr.t_falling, -math.inf if tr.t_seen is None
                                                                else tr.t_seen)
                      >= r.falling_hold_s + r.lost_after_falling_s - _EPS)
            lost_ev = unseen and ev_hold and r.lost_after_falling_s > 0
            if down_fire or lost_fall or lost_ev:
                reason = "lost_after_falling" if ((lost_fall or lost_ev) and not down_fire) else \
                    ("model" if m_down and not posture else "posture")
                extra = {"posture_min_p": _r(gate_p)} if gate_p > 0.0 else {}
                if down_fire and tr.run_spared:
                    extra["posture_veto_spared"] = True     # the run used posture frames the veto let through
                if down_fire and tr.run_carried:
                    extra["posture_veto_carried_over"] = True   # ... and took over the no-veto run (carry-over)
                if lost_ev and not (down_fire or lost_fall):
                    extra["lost_with_down_evidence"] = True     # the bounded evidence hold, not a low last view
                events += self._emit(tr, "down", t, evidence(reason=reason, t_run_start=tr.run_t0,
                                                             descent_s=_r(tr.run_descent) if tr.run_descent is not None
                                                             else None, t_last_seen=tr.t_seen, **extra))
                tr.state, tr.t_down, tr.down_reason, tr.up_ev, tr.seat_ev = "down", t, reason, 0.0, 0.0
            elif fall_fire and (tr.episode is None or "falling" not in tr.episode):
                events += self._emit(tr, "falling", t, evidence(source="model" if m_fall else "rule"))
                tr.state, tr.t_falling = "falling", t
            elif S == "falling" and (t - tr.t_fall_true < r.falling_hold_s or (ev_hold and not unseen)):
                pass
            else:
                if S == "falling":
                    tr.episode, tr.t_alert_end = None, t
                if not (S == "recovered" and t - tr.t_recovered < r.recovered_hold_s):
                    gate = (q is not None and q["age_s"] >= r.gate_min_history_s - _EPS
                            and q["valid_frac_1s"] >= r.gate_valid_frac and q["ref_ok"])
                    unstable = valid and gate and (trunk >= r.unstable_trunk_deg or abs(trate) >= r.unstable_trunk_rate
                                                   or hip_vy >= r.unstable_speed or (posture and not tr.run_fast))
                    tr.state = "unstable" if unstable else ("ok" if gate else "unknown")

        if probs is not None:
            p_fall, p_down = float(probs[1]), float(probs[2])
        else:
            p_fall = float(rule_fall)
            p_down = 1.0 if tr.state in ("down", "fallen") else \
                (tr.down_ev / r.down_sustain_s if tr.run_fast else 0.0)
        return {"state": tr.state, "p_falling": p_fall, "p_down": p_down, "events": events,
                "feats": feat if feat is not None else np.full(NF, np.nan, np.float32), "quality": q}
