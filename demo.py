"""Draw human poses on images, videos or a camera stream.

    python demo.py --input photo.jpg --output photo_pose.jpg
    python demo.py --input clip.mp4 --output clip_pose.mp4 --json clip_pose.jsonl
    python demo.py --input photos/ --output photos_pose/
    python demo.py --input 0 --show                       # camera 0 (needs a display)
    python demo.py --input clip.mp4 --pose t --device tensorrt   # smallest model, TensorRT FP16 (Jetson)

--json writes one line per frame: {"frame": i, "people": [{"box", "box_score", "keypoints": {name: [x, y, score]}, "visible"}]}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from edgepose import EdgePose, draw_poses, to_json                     # noqa: E402

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def frames_of(src: str):
    """(name, frame) pairs from an image, a folder of images, a video file or a camera index."""
    is_images = os.path.isdir(src) or (os.path.isfile(src) and src.lower().endswith(IMAGE_EXT))
    if not is_images:                                             # video file, stream URL or camera index
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            raise SystemExit(f"cannot open {src}")
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield i, frame, cap.get(cv2.CAP_PROP_FPS) or 25.0
            i += 1
        cap.release()
        return
    paths = [src] if os.path.isfile(src) else sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(IMAGE_EXT))
    for p in paths:
        yield os.path.basename(p), cv2.imread(p), None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="image, folder, video file or camera index")
    ap.add_argument("--output", help="output image / folder / video (.mp4)")
    ap.add_argument("--json", help="write keypoints as JSON lines")
    ap.add_argument("--pose", default="s", choices=["s", "t"], help="s = more accurate (default), t = smallest")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for ONNX Runtime")
    ap.add_argument("--det-thr", type=float, default=0.3, help="person box score threshold")
    ap.add_argument("--kpt-thr", type=float, default=0.3, help="keypoints below this score are not drawn")
    ap.add_argument("--flip", action="store_true", help="flip test: about +1.5 AP, twice the pose time")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    args = ap.parse_args()

    pipe = EdgePose(args.models, pose=args.pose, device=args.device, threads=args.threads, det_thr=args.det_thr)
    jf = open(args.json, "w") if args.json else None
    writer, n, t_total = None, 0, 0.0
    is_dir_out = args.output and (os.path.isdir(args.input) or args.output.endswith(os.sep))
    if is_dir_out:
        os.makedirs(args.output, exist_ok=True)
    for name, frame, fps in frames_of(args.input):
        if frame is None:
            print(f"skip {name}: unreadable")
            continue
        t0 = time.perf_counter()
        res = pipe(frame, flip=args.flip)
        t_total += time.perf_counter() - t0
        n += 1
        vis = draw_poses(frame, res, kpt_thr=args.kpt_thr)
        if jf:
            jf.write(json.dumps({"frame": name, "people": to_json(res, args.kpt_thr)}, ensure_ascii=False) + "\n")
        if args.output:
            if fps is not None:                                   # video
                if writer is None:
                    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
                writer.write(vis)
            else:
                cv2.imwrite(os.path.join(args.output, name) if is_dir_out else args.output, vis)
        if args.show:
            cv2.imshow("edgepose", vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
        if fps is None:
            print(f"{name}: {len(res['boxes'])} people, {1000 * (time.perf_counter() - t0):.1f} ms")
    if writer:
        writer.release()
    if jf:
        jf.close()
    if n:
        print(f"{n} frames, {1000 * t_total / n:.1f} ms per frame on average (detector + pose, without drawing / decoding)")


if __name__ == "__main__":
    main()
