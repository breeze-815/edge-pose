"""Latency of the edge package on this device (median over --runs after warm-up).

    python bench.py                          # CPU, ONNX Runtime default threads
    python bench.py --threads 4 --out bench_cpu4.json
    python bench.py --device tensorrt        # Jetson: TensorRT FP16 through ONNX Runtime

Measured parts:
    det      RTMDet-nano: letterbox + normalise + network (320x320, NMS inside)
    pose@N   RTMPose network on a batch of N person crops (crop cutting and decoding listed separately)
    crop     cutting one 256x192 crop with cv2.warpAffine
    frame@N  whole EdgePose call on a 640x480 frame with N people (boxes given, so the people count is fixed)
             + det = what one video frame costs
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgepose as ep                                                   # noqa: E402


def timeit(fn, runs, warmup):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        ts.append(1000 * (time.perf_counter() - t0))
    ts = np.array(ts)
    return {"median_ms": round(float(np.median(ts)), 3), "p90_ms": round(float(np.percentile(ts, 90)), 3)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    boxes = np.array([[100, 60, 260, 440], [300, 80, 430, 420], [450, 100, 600, 460], [20, 200, 120, 470]], np.float32)
    res = {"device": args.device, "threads": args.threads, "machine": platform.machine(), "processor": platform.processor(),
           "cpu_count": os.cpu_count(), "onnxruntime": ep.ort.__version__, "time": time.strftime("%Y-%m-%d %H:%M:%S")}

    det = ep.PersonDetector(os.path.join(args.models, ep.MODEL_FILES["det"]), args.device, args.threads)
    res["providers_det"] = det.sess.get_providers()
    res["det"] = timeit(lambda: det(frame), args.runs, args.warmup)
    res["crop"] = timeit(lambda: ep.make_crops(frame, boxes[:1]), args.runs, args.warmup)
    for size in ("t", "s"):
        pose = ep.PoseEstimator(os.path.join(args.models, ep.MODEL_FILES[size]), args.device, args.threads)
        res[f"providers_pose_{size}"] = pose.sess.get_providers()
        for n in (1, 4):
            x, _ = ep.make_crops(frame, boxes[:n])
            res[f"pose_{size}@{n}"] = timeit(lambda: pose.run(x), args.runs, args.warmup)
            res[f"frame_{size}@{n}"] = timeit(lambda: pose(frame, boxes[:n]), args.runs, args.warmup)
            res[f"total_{size}@{n}_ms"] = round(res["det"]["median_ms"] + res[f"frame_{size}@{n}"]["median_ms"], 3)
    print(json.dumps(res, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
