"""EdgePose: a lightweight, blur-robust 2D human pose pipeline for edge devices.

    frame (BGR) -> RTMDet-nano person boxes -> 192x256 crop per person -> RTMPose (SimCC) -> 17 COCO keypoints

Only numpy, opencv-python and onnxruntime are needed.  The pose models are RTMPose-t / RTMPose-s
fine-tuned on synthetic camera shake (see README.md for how they were trained and measured).

    from edgepose import EdgePose, draw_poses
    pipe = EdgePose("models", pose="s")             # or pose="t" for the smallest model
    result = pipe(frame_bgr)                         # dict of numpy arrays, see EdgePose.__call__
    vis = draw_poses(frame_bgr, result)

Model interfaces (also needed when running the ONNX files with TensorRT or another runtime):
    pose  input  "input"   float32 (N, 3, 256, 192), RGB, values 0..255 (normalisation is inside the model)
          output "simcc_x" float32 (N, 17, 384), "simcc_y" float32 (N, 17, 512)
          keypoint = (argmax simcc_x / 2, argmax simcc_y / 2) in crop pixels,
          score    = min(max simcc_x, max simcc_y)
    det   input  "input"   float32 (1, 3, 320, 320), BGR, letterboxed (pad 114), normalised with
                           mean (103.53, 116.28, 123.675) and std (57.375, 57.12, 58.395)
          output "dets"    float32 (1, M, 5) = x1, y1, x2, y2, score in input pixels (NMS is inside)
                 "labels"  int64 (1, M), always 0 (person)
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import onnxruntime as ort

KEYPOINT_NAMES = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
                  "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
                  "left_knee", "right_knee", "left_ankle", "right_ankle"]
SKELETON = [(15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6), (5, 7), (6, 8),
            (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)]
FLIP_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
POSE_INPUT_WH = (192, 256)
SIMCC_SPLIT = 2.0
BOX_PADDING = 1.25
DET_INPUT = 320
DET_MEAN = np.array([103.53, 116.28, 123.675], np.float32)
DET_STD = np.array([57.375, 57.12, 58.395], np.float32)
MODEL_FILES = {"det": "rtmdet_nano_person.onnx", "s": "rtmpose_s_blur.onnx", "t": "rtmpose_t_blur.onnx"}


def make_session(path: str, device: str = "cpu", threads: int | None = None, cache_dir: str | None = None):
    """ONNX Runtime session.  device: "cpu", "cuda" or "tensorrt" (FP16 engine, cached next to the model)."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = int(threads)
    available = ort.get_available_providers()
    providers: list = []
    if device == "tensorrt" and "TensorrtExecutionProvider" in available:
        cache = cache_dir or os.path.join(os.path.dirname(os.path.abspath(path)), "trt_cache")
        os.makedirs(cache, exist_ok=True)
        providers.append(("TensorrtExecutionProvider", {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                                                        "trt_engine_cache_path": cache}))
    if device in ("cuda", "tensorrt") and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return ort.InferenceSession(path, sess_options=opts, providers=providers)


# ----------------------------------------------------------------------------- person detector
class PersonDetector:
    """RTMDet-nano trained on COCO + Objects365 persons (MMPose model zoo, Apache-2.0)."""

    def __init__(self, path: str, device: str = "cpu", threads: int | None = None, score_thr: float = 0.3):
        self.sess = make_session(path, device, threads)
        self.input_name = self.sess.get_inputs()[0].name
        self.score_thr = score_thr

    @staticmethod
    def preprocess(img_bgr: np.ndarray):
        h, w = img_bgr.shape[:2]
        ratio = min(DET_INPUT / h, DET_INPUT / w)
        nw, nh = int(w * ratio), int(h * ratio)
        canvas = np.full((DET_INPUT, DET_INPUT, 3), 114, np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = (canvas.astype(np.float32) - DET_MEAN) / DET_STD
        return x.transpose(2, 0, 1)[None].copy(), ratio

    def __call__(self, img_bgr: np.ndarray, score_thr: float | None = None):
        """Returns boxes (N, 4) x1, y1, x2, y2 in image pixels and scores (N,), highest score first."""
        thr = self.score_thr if score_thr is None else score_thr
        x, ratio = self.preprocess(img_bgr)
        dets = self.sess.run(None, {self.input_name: x})[0][0]
        dets = dets[dets[:, 4] >= thr]
        boxes = dets[:, :4] / ratio
        h, w = img_bgr.shape[:2]
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h - 1)
        order = np.argsort(-dets[:, 4], kind="stable")
        return boxes[order].astype(np.float32), dets[order, 4].astype(np.float32)


# ----------------------------------------------------------------------------- pose model
def box_to_center_scale(box_xyxy, padding: float = BOX_PADDING, aspect: float = POSE_INPUT_WH[0] / POSE_INPUT_WH[1]):
    """Person box -> crop center (2,) and size (2,) in image pixels (aspect ratio fixed to 3:4, padded)."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    w, h = x2 - x1, y2 - y1
    center = np.array([x1 + 0.5 * w, y1 + 0.5 * h], np.float64)
    if w > aspect * h:
        h = w / aspect
    elif w < aspect * h:
        w = h * aspect
    return center, np.array([w, h], np.float64) * padding


def crop_affine(center, scale, out_wh=POSE_INPUT_WH) -> np.ndarray:
    """2x3 affine image -> crop (RTMPose's convention: center -> (W/2, H/2), scale W / box width)."""
    W, H = out_wh
    sx, sy = W / scale[0], H / scale[1]
    return np.array([[sx, 0.0, W / 2.0 - center[0] * sx], [0.0, sy, H / 2.0 - center[1] * sy]], np.float64)


def decode_simcc(simcc_x: np.ndarray, simcc_y: np.ndarray, split: float = SIMCC_SPLIT):
    """SimCC logits -> keypoints in crop pixels (N, K, 2) and scores (N, K)."""
    xy = np.stack([simcc_x.argmax(-1), simcc_y.argmax(-1)], axis=-1).astype(np.float32) / split
    return xy, np.minimum(simcc_x.max(-1), simcc_y.max(-1)).astype(np.float32)


def make_crops(img_bgr: np.ndarray, boxes_xyxy: np.ndarray):
    """RGB crops (N, 3, 256, 192) float32 0..255 and the 2x3 affines (N, 2, 3) that cut them."""
    W, H = POSE_INPUT_WH
    out = np.empty((len(boxes_xyxy), 3, H, W), np.float32)
    mats = np.empty((len(boxes_xyxy), 2, 3), np.float64)
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    for i, b in enumerate(boxes_xyxy):
        mats[i] = crop_affine(*box_to_center_scale(b))
        out[i] = cv2.warpAffine(rgb, mats[i], (W, H), flags=cv2.INTER_LINEAR).transpose(2, 0, 1)
    return out, mats


def run_simcc(sess, x: np.ndarray, max_batch: int = 32):
    """Raw SimCC logits of a crop batch, run in chunks of max_batch."""
    name = sess.get_inputs()[0].name
    outs = [sess.run(None, {name: x[i:i + max_batch]}) for i in range(0, len(x), max_batch)]
    return np.concatenate([o[0] for o in outs]), np.concatenate([o[1] for o in outs])


def crop_to_image(xy: np.ndarray, mats: np.ndarray) -> np.ndarray:
    """Crop pixels (N, K, 2) -> image pixels, inverting the affines of make_crops (no rotation)."""
    return ((xy - mats[:, None, :, 2]) / np.stack([mats[:, 0, 0], mats[:, 1, 1]], -1)[:, None, :]).astype(np.float32)


class PoseEstimator:
    """RTMPose-t / RTMPose-s (top-down, 256x192 input) fine-tuned on camera shake."""

    def __init__(self, path: str, device: str = "cpu", threads: int | None = None, max_batch: int = 32):
        self.sess = make_session(path, device, threads)
        self.input_name = self.sess.get_inputs()[0].name
        self.max_batch = max_batch

    def crops(self, img_bgr: np.ndarray, boxes_xyxy: np.ndarray):
        return make_crops(img_bgr, boxes_xyxy)

    def run(self, x: np.ndarray):
        return run_simcc(self.sess, x, self.max_batch)

    def __call__(self, img_bgr: np.ndarray, boxes_xyxy: np.ndarray, flip: bool = False):
        """Keypoints (N, 17, 2) in image pixels and scores (N, 17).  flip=True averages with the mirrored
        crop (about 2x the time, slightly more accurate)."""
        boxes_xyxy = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
        if len(boxes_xyxy) == 0:
            return np.zeros((0, 17, 2), np.float32), np.zeros((0, 17), np.float32)
        x, mats = self.crops(img_bgr, boxes_xyxy)
        sx, sy = self.run(x)
        if flip:
            fx, fy = self.run(np.ascontiguousarray(x[..., ::-1]))
            sx = 0.5 * (sx + fx[:, FLIP_PERM, ::-1])
            sy = 0.5 * (sy + fy[:, FLIP_PERM])
        xy, scores = decode_simcc(sx, sy)
        return crop_to_image(xy, mats), scores


# ----------------------------------------------------------------------------- full pipeline
class EdgePose:
    def __init__(self, model_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
                 pose: str = "s", device: str = "cpu", threads: int | None = None, det_thr: float = 0.3,
                 max_people: int = 20):
        if pose not in ("s", "t"):
            raise ValueError("pose must be 's' or 't'")
        self.detector = PersonDetector(os.path.join(model_dir, MODEL_FILES["det"]), device, threads, det_thr)
        self.pose = PoseEstimator(os.path.join(model_dir, MODEL_FILES[pose]), device, threads)
        self.max_people = max_people

    def __call__(self, img_bgr: np.ndarray, boxes_xyxy: np.ndarray | None = None, flip: bool = False) -> dict:
        """One frame -> {"boxes": (N, 4) x1 y1 x2 y2, "box_scores": (N,), "keypoints": (N, 17, 2),
        "keypoint_scores": (N, 17)}.  Pass boxes_xyxy to skip the detector (e.g. boxes from a tracker)."""
        if boxes_xyxy is None:
            boxes, box_scores = self.detector(img_bgr)
            boxes, box_scores = boxes[: self.max_people], box_scores[: self.max_people]
        else:
            boxes = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
            box_scores = np.ones(len(boxes), np.float32)
        kpts, kpt_scores = self.pose(img_bgr, boxes, flip=flip)
        return {"boxes": boxes, "box_scores": box_scores, "keypoints": kpts, "keypoint_scores": kpt_scores}


def to_json(result: dict, kpt_thr: float = 0.3) -> list[dict]:
    """Result of EdgePose -> list of people with named keypoints (JSON-serialisable)."""
    people = []
    for b, bs, k, ks in zip(result["boxes"], result["box_scores"], result["keypoints"], result["keypoint_scores"]):
        people.append({"box": [round(float(v), 1) for v in b], "box_score": round(float(bs), 3),
                       "keypoints": {n: [round(float(p[0]), 1), round(float(p[1]), 1), round(float(s), 3)]
                                     for n, p, s in zip(KEYPOINT_NAMES, k, ks)},
                       "visible": [n for n, s in zip(KEYPOINT_NAMES, ks) if s >= kpt_thr]})
    return people


_LEFT, _RIGHT, _MID = (0, 200, 255), (255, 128, 0), (60, 220, 60)        # BGR


def _side(i: int):
    return _MID if i == 0 else (_LEFT if i % 2 == 1 else _RIGHT)


def draw_poses(img_bgr: np.ndarray, result: dict, kpt_thr: float = 0.3, draw_boxes: bool = True) -> np.ndarray:
    """Skeletons on a copy of the frame (left side orange, right side blue)."""
    out = img_bgr.copy()
    t = max(1, int(round(max(out.shape[:2]) / 400)))
    for b, k, s in zip(result["boxes"], result["keypoints"], result["keypoint_scores"]):
        if draw_boxes:
            cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (200, 200, 200), t)
        for i, j in SKELETON:
            if s[i] >= kpt_thr and s[j] >= kpt_thr:
                c = _LEFT if (i % 2 == 1 and j % 2 == 1) else _RIGHT if (i % 2 == 0 and j % 2 == 0 and i and j) else _MID
                cv2.line(out, tuple(int(v) for v in k[i]), tuple(int(v) for v in k[j]), c, t + 1, cv2.LINE_AA)
        for i, (p, sc) in enumerate(zip(k, s)):
            if sc >= kpt_thr:
                cv2.circle(out, (int(p[0]), int(p[1])), t + 2, _side(i), -1, cv2.LINE_AA)
    return out
