"""Rotation-aware top-down pose for EdgePose (tilted and lying bodies).  No change to edgepose.py.

The shipped crops are axis-aligned 3:4 portraits (edgepose.crop_affine), so a person lying on the floor fills a thin
strip of the crop.  On rotated COCO people the person score drops from 83.6 (upright) to 48.3 at 90 deg; an upright
crop recovers 67.4 (survey eng E15).  This module cuts crops rotated so that the body axis points up, runs the
unchanged pose model and maps the keypoints back with the inverse affine.

Angle convention (image pixels, y down): body_axis_angle() is the direction of the vector hip-mid -> shoulder-mid
measured from image-up (-y), positive clockwise on screen:
    0 = shoulders straight above the hips, +90 = head to the right, -90 = head to the left, +-180 = upside down.
A crop cut with angle a rotates the image by -a about the crop centre, so a body at angle a appears upright.

    import edgepose as ep, rotpose
    pose = ep.PoseEstimator("models/rtmpose_s_blur.onnx")
    kpts, scores, angles = rotpose.pose_two_pass(pose, frame, boxes)        # detector boxes, (N, 4)
"""
from __future__ import annotations

import cv2
import numpy as np

import edgepose as ep

BODY = slice(5, 17)          # the 12 body joints (shoulders .. ankles)
KPT_THR = 0.3                # the package's keypoint visibility threshold (max SimCC logit, not a probability)
_ASPECT = ep.POSE_INPUT_WH[0] / ep.POSE_INPUT_WH[1]


def body_axis_angle(kpts, scores, thr: float = KPT_THR) -> float:
    """Signed angle (deg) of hip-mid -> shoulder-mid relative to image-up; see the module docstring for the sign.
    A pair with one valid side uses that side alone; NaN if both shoulders or both hips are below `thr`."""
    k = np.asarray(kpts, np.float64).reshape(17, 2)
    ok = (np.asarray(scores).reshape(17) >= thr) & np.isfinite(k).all(1)

    def mid(i, j):
        sel = [x for x in (i, j) if ok[x]]
        return k[sel].mean(0) if sel else None

    sh, hp = mid(5, 6), mid(11, 12)
    if sh is None or hp is None or not np.any(sh != hp):
        return float("nan")
    v = sh - hp
    return float(np.degrees(np.arctan2(v[0], -v[1])))


def rotated_crop_affine(center, scale_wh, angle_deg: float, out_wh=ep.POSE_INPUT_WH) -> np.ndarray:
    """Forward 2x3 affine image -> crop: rotate by -angle about `center` (so a body at `angle_deg` is upright in the
    crop), then scale like ep.crop_affine (center -> crop centre, scale_wh image pixels -> out_wh).
    angle 0 returns exactly ep.crop_affine(center, scale_wh, out_wh)."""
    if angle_deg == 0:
        return ep.crop_affine(center, scale_wh, out_wh)
    W, H = out_wh
    sx, sy = W / scale_wh[0], H / scale_wh[1]
    r = np.radians(angle_deg)
    c, s = np.cos(r), np.sin(r)
    L = np.array([[sx * c, sx * s], [-sy * s, sy * c]])          # diag(sx, sy) @ R(-angle), image y down
    return np.hstack([L, (np.array([W / 2.0, H / 2.0]) - L @ np.asarray(center, np.float64))[:, None]])


def _fix_aspect(w: float, h: float, padding: float = ep.BOX_PADDING) -> np.ndarray:
    """Grow (w, h) to the pose input aspect 3:4 and pad, as ep.box_to_center_scale does."""
    if w > _ASPECT * h:
        h = w / _ASPECT
    elif w < _ASPECT * h:
        w = h * _ASPECT
    return np.array([w, h], np.float64) * padding


def rotated_center_scale(box, angle_deg: float, kpts_prev=None, thr: float = KPT_THR):
    """Crop centre (box centre) and size for a rotated crop.  Size = extent of the valid previous keypoints in the
    body-aligned frame (>= 4 points), measured symmetrically about the box centre (twice the largest distance of a
    keypoint from it along each body axis: the plain extent when the box is centred on the skeleton, larger when the
    box is off-centre, e.g. it also covers a chair or a blur halo on one side, so no keypoint falls outside the
    crop), padded 1.25 at aspect 3:4; fallback = square of max(box w, h), same rule.
    kpts_prev: (17, 2) with NaN for invalid points, or (17, 3) with a score column (score < thr = invalid)."""
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    if kpts_prev is not None:
        k = np.asarray(kpts_prev, np.float64)
        ok = np.isfinite(k[:, :2]).all(1) & ((k[:, 2] >= thr) if k.shape[1] > 2 else True)
        if ok.sum() >= 4:
            r = np.radians(angle_deg)
            c, s = np.cos(r), np.sin(r)
            q = (k[ok, :2] - center) @ np.array([[c, s], [-s, c]]).T      # body-aligned (upright) frame
            w, h = 2.0 * np.abs(q[:, 0]).max(), 2.0 * np.abs(q[:, 1]).max()
            if max(np.ptp(q[:, 0]), np.ptp(q[:, 1])) >= 4.0:
                return center, _fix_aspect(w, h)
    side = max(x2 - x1, y2 - y1, 1.0)
    return center, _fix_aspect(side, side)


def pose_rotated(pose, img_bgr: np.ndarray, boxes, angles, kpts_prev=None):
    """Top-down pose on rotated crops.  boxes (N, 4) xyxy, angles (N,) deg (0 or NaN = the package's axis-aligned
    crop), kpts_prev None or (N, 17, 2|3) used for the rotated crop size.  Returns kpts (N, 17, 2) float32 in image
    pixels and scores (N, 17).  Entries with angle 0 reproduce ep.PoseEstimator.__call__ exactly (same crops, same
    batch, same back-mapping); rotated crops map back with cv2.invertAffineTransform.  `pose` needs only .run(x)."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    n = len(boxes)
    if n == 0:
        return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
    angles = np.broadcast_to(np.nan_to_num(np.asarray(angles, np.float64), nan=0.0), (n,))
    W, H = ep.POSE_INPUT_WH
    x = np.empty((n, 3, H, W), np.float32)
    mats = np.empty((n, 2, 3), np.float64)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    for i, b in enumerate(boxes):
        if angles[i] == 0:
            mats[i] = ep.crop_affine(*ep.box_to_center_scale(b))
        else:
            kp = None if kpts_prev is None else kpts_prev[i]
            mats[i] = rotated_crop_affine(*rotated_center_scale(b, angles[i], kp), angles[i])
        x[i] = cv2.warpAffine(rgb, mats[i], (W, H), flags=cv2.INTER_LINEAR).transpose(2, 0, 1)
    xy, scores = ep.decode_simcc(*pose.run(x))
    out = np.empty((n, 17, 2), np.float32)
    for i in range(n):
        if angles[i] == 0:
            out[i] = ep.crop_to_image(xy[i:i + 1], mats[i:i + 1])[0]
        else:
            inv = cv2.invertAffineTransform(mats[i])
            out[i] = xy[i].astype(np.float64) @ inv[:, :2].T + inv[:, 2]
    return out, scores


def mask_kpts(kpts, scores, thr: float = KPT_THR) -> np.ndarray:
    """Keypoints with NaN where score < thr (the kpts_prev format of pose_rotated)."""
    return np.where(np.asarray(scores)[..., None] >= thr, kpts, np.nan)


def pose_two_pass(pose, img_bgr: np.ndarray, boxes, min_angle: float = 20.0):
    """Axis-aligned pass; where |body_axis_angle| >= min_angle re-run with a rotated crop (size from the first-pass
    keypoints) and keep the pass with the higher mean score of the 12 body joints.
    Returns kpts (N, 17, 2), scores (N, 17), angles_used (N,) (0 = axis-aligned kept)."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
    k, s = pose_rotated(pose, img_bgr, boxes, np.zeros(len(boxes)))
    used = np.zeros(len(boxes), np.float32)
    ang = np.array([body_axis_angle(k[i], s[i]) for i in range(len(boxes))], np.float64).reshape(-1)
    redo = np.flatnonzero(np.isfinite(ang) & (np.abs(np.nan_to_num(ang)) >= min_angle))
    if len(redo):
        k2, s2 = pose_rotated(pose, img_bgr, boxes[redo], ang[redo], mask_kpts(k[redo], s[redo]))
        better = s2[:, BODY].mean(1) > s[redo][:, BODY].mean(1)
        idx = redo[better]
        k[idx], s[idx], used[idx] = k2[better], s2[better], ang[idx]
    return k, s, used
