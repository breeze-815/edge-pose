"""Fall monitor: video file / image folder / camera -> EdgePose tracking -> FallWatch per person -> overlay + events.

A screening aid, not a medical device.  The primary alarm is the post-fall state
("down" = on the ground after a descent, "fallen" = down for --confirm-s without getting up); the pre-impact
"falling" alert is experimental.  The reported checks use staged falls by adults. They do not validate clinical use or
performance on robot cameras.

    python monitor.py --input clip.mp4 --output clip_monitor.mp4          # GRU + rules, plus clip_monitor.events.jsonl
    python monitor.py --input clip.mp4 --model rules --output rules.mp4   # rules only
    python monitor.py --input videos/ --output out/ --save-series series/  # every video of a folder
    python monitor.py --input frames/ --fps 25 --output seq.mp4           # image sequence (timestamps i / fps)
    python monitor.py --input clip.mp4 --fps 30 --output o.mp4            # video with broken timing: t = i / 30
    python monitor.py --input 0 --show --events live.jsonl                # camera 0, wall-clock timestamps

Who is watched (--target):
  lock     (default) one person: the largest confirmed track at start (tracking.TrackingPipeline 'lock').  When its
           track is not observed, the pipeline re-acquires the track that continues it (also a duplicate track born
           on the same body during a fall) within reacquire_s (3 s) under the same public id.  A different public id
           locked later inherits the FallWatch state only under Monitor's hand-over rules (position, size and, for a
           person who is down, a lying / low or continuing skeleton); otherwise it starts fresh while the old state
           keeps its SAFETY timers (FallWatch.tick).
  largest  one person stream ("main"): the largest confirmed track in each frame, with an unobserved row when
           nobody is tracked.  While "main" is falling / down / fallen the pipeline keeps its main track, and an
           observation from a different track is used only if its posture is compatible (Monitor source check).
           Offline checks use a stitched main track without the live hold and source checks.
  all      every confirmed track, FallWatch state per person (hand-over of new tracker ids: Monitor docstring).
Events JSONL: one line per event {"type", "t" (s), "track", "frame", "source", "tracker_id", "evidence"}.
Timestamps: video CAP_PROP_POS_MSEC when it increases, else frame / fps (with --fps: frame / --fps); camera: wall
clock; images: i / --fps.  FallWatch velocities need frames at most fallwatch.VEL_MAX_GAP_S (0.35 s) apart: run()
warns when the processing rate falls below that (e.g. a slow device on a live camera).  The rules work at any frame
rate; a --model works only at the frame rate it was trained at (gru_cauca_hn and the older CAUCAFall GRUs: 20 fps)
unless its sidecar says it was trained for a range (train_fps_range, e.g. gru_cauca_fps: 12-30 fps).
fallwatch.FallModel warns (warnings only; the outputs are unchanged): at load when the model was trained at a single
frame rate ('dt' input with a training std < 1e-3 s); at run time for such a model when its standardised 'dt' is
beyond 6 SD on 5 consecutive steps or on >= 30% of the last 20 steps; for a train_fps_range model when the mean
frame interval over the last ~2 s lies outside that range (2% tolerance; pauses > 1 s restart the window); and for
any model when any standardised input stays beyond 6 SD for 5 consecutive steps.  Each runtime warning at most
once per model instance (one per run of this CLI, which builds one FallWatch).
Camera motion: the per-frame ego transform of the tracker (None with --no-ego = static camera) is composed over the
frames a FallWatch track was not updated, so its references stay in the current frame.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edgepose as ep                                                     # noqa: E402
import fallwatch as fw                                                    # noqa: E402
import rotpose                                                            # noqa: E402
import tracking as tk                                                     # noqa: E402

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".webm")
MAIN = "main"                                    # FallWatch key of the single person stream (--target largest)
STATE_BGR = {"unknown": (150, 150, 150), "ok": (60, 200, 60), "unstable": (0, 220, 255), "falling": (0, 140, 255),
             "down": (0, 0, 255), "fallen": (180, 0, 200), "recovered": (230, 200, 0)}
ALERT = ("falling", "down", "fallen")
_I23 = np.eye(2, 3)


def compose(A, B) -> np.ndarray:
    """2x3 affine A o B (apply B, then A); NaN propagates."""
    A, B = np.asarray(A, np.float64), np.asarray(B, np.float64)
    return np.hstack([A[:, :2] @ B[:, :2], A[:, :2] @ B[:, 2:] + A[:, 2:]])


class SeriesRecorder:
    """Collects TrackStates into one TrackSeries per public id, like tracking.series_from_video (rows from a track's
    first to last state, missing frames src -1, ego = the frame's transform, NaN if not estimated; ids that never
    reach confirmed are dropped; key 'frame' = source frame index)."""

    def __init__(self, source: str = "", fps: float = float("nan")):
        self.source, self.fps = str(source), float(fps)
        self.rows, self.times, self.frames, self.egos, self.hw = {}, [], [], [], (0, 0)

    def add(self, frame_idx: int, t: float, states, ego, hw) -> None:
        r = len(self.times)
        for st in states:
            self.rows.setdefault(int(st.id), []).append((r, st))
        self.times.append(float(t))
        self.frames.append(int(frame_idx))
        self.egos.append(np.full((2, 3), np.nan) if ego is None else np.asarray(ego, np.float64))
        self.hw = tuple(hw)

    def series(self) -> dict:
        out = {}
        for tid, lst in self.rows.items():
            if not any(st.confirmed for _, st in lst):
                continue
            r0, r1 = lst[0][0], lst[-1][0]
            s = tk.new_series(r1 - r0 + 1, self.hw, self.fps, tid, self.source)
            s["t"] = np.array(self.times[r0:r1 + 1], np.float64)
            s["frame"] = np.array(self.frames[r0:r1 + 1], np.int64)
            s["ego"][1:] = np.array(self.egos[r0 + 1:r1 + 1], np.float32).reshape(-1, 2, 3)
            for r, st in lst:
                j = r - r0
                s["kpts"][j], s["scores"][j], s["box"][j] = st.kpts, st.scores, st.box
                s["box_score"][j], s["src"][j], s["angle"][j] = st.box_score, st.src, st.angle
            out[tid] = s
        return out


class Monitor:
    """TrackingPipeline + FallWatch, one frame at a time (see the module docstring for the --target semantics).

    __call__(frame_bgr, t, roll_pitch=None) -> dict(t, states (list[TrackState]), watch {key: FallWatch.update
    output}, events (list), ego (2x3, NaN = failed, None = no ego), keys {track id: watch key}).

    Watch keys.  'largest': one key "main".  'all': one key per person, bound to tracker ids; 'lock': one key per
    public id.  A fall often breaks a track (the box turns wide, the detector loses the lying body, a duplicate box on
    the same body starts a second track), so the person reappears under a new id.  A NEW id that is observed:
      1. inherits the key of a person whose id is not observed in this frame and was last observed at most
         `window` s ago (handover_s for 'all'; the pipeline's reacquire_s + handover_s for 'lock'), when its box
         centre is within (1.5 + 1/s x time since then) x the size of that person's last observed box, the box areas
         are within 0.4-2.5 x, and its posture is compatible with that person's state (_compatible: for falling /
         down / fallen the new skeleton must be lying or low, or continue the last skeleton, OKS >= 0.3).  Competing
         ids: the best match (centre distance + |log area ratio|) wins, each key goes to one id;
      2. otherwise, while its box overlaps (IoU >= 0.3 or nested) the box of a person observed in the same frame, it
         is a duplicate of that person: it is not fed and is re-examined every frame (so it can take over the key
         when the old id stops being observed);
      3. otherwise it starts its own key (= its id).
    The id that gave a key away is unbound, not retired: if it is observed again it goes through 1-3.
    Source check (all targets): when the internal tracker id feeding a key changes (a 'largest' switch, a lock
    re-acquisition, a hand-over) while the key is falling / down / fallen, the new observation is used only if
    _compatible; otherwise the key gets an unobserved row (SAFETY: a bystander or helper standing next to a person
    who is down must not produce "recovered").  With 'largest', the pipeline also keeps its main track while the
    "main" key is in an alert state (TrackingPipeline.hold_main)."""

    def __init__(self, pipe: tk.TrackingPipeline, watch: fw.FallWatch, handover_s: float = 1.5):
        self.pipe, self.watch, self.handover_s = pipe, watch, handover_s
        self.reset()

    def reset(self) -> None:
        self.pipe.reset()
        self.watch.reset()
        self._acc: dict = {}                    # watch key -> ego accumulated since its last update
        self._key = None                        # current single-target key (largest / lock)
        self._bind: dict = {}                   # track id -> watch key ('all', 'lock')
        self._last: dict = {}                   # watch key -> (t, box, kpts, scores) of its last observation
        self._srcid: dict = {}                  # watch key -> internal tracker id feeding it
        self.max_dt, self._t_prev = 0.0, None   # largest gap between frames (s): FallWatch velocities need <= VEL_MAX_GAP_S

    def _frame_ego(self):
        if self.pipe.ego is None:
            return None
        return np.full((2, 3), np.nan) if self.pipe.last_ego is None else np.asarray(self.pipe.last_ego, np.float64)

    def _alert(self, key) -> bool:
        tr = self.watch.tracks.get(key)
        return tr is not None and tr.state in ALERT

    def _compatible(self, key, st) -> bool:
        """May observation `st` continue the person of `key`?  Always, unless the key is falling / down / fallen:
        then the skeleton must be lying or low (body axis >= 45 deg from vertical, or the keypoint extent at least
        as wide as tall) or continue the key's last observed skeleton (OKS >= 0.3)."""
        if not self._alert(key):
            return True
        k, s = np.asarray(st.kpts, np.float64), np.asarray(st.scores, np.float64)
        ok = (s >= tk.KPT_THR) & np.isfinite(k).all(1)
        if ok.sum() < 4:
            return False
        a = rotpose.body_axis_angle(k, s)
        w, h = np.ptp(k[ok], 0)
        if (np.isfinite(a) and abs(a) >= 45.0) or w >= h:
            return True
        last = self._last.get(key)
        if last is None:
            return False
        o = tk.oks(k, s, last[2], last[3], max(tk.box_area(last[1]), tk.box_area(np.asarray(st.box, np.float64))))
        return bool(o >= 0.3)

    def _handover_cost(self, key, st, t, window):
        t_obs, rb = self._last[key][:2]
        dt = t - t_obs
        b = np.asarray(st.box, np.float64)
        if not 0 < dt <= window or not np.isfinite(b).all():
            return None
        rs = max(rb[2] - rb[0], rb[3] - rb[1], 1.0)
        d = np.linalg.norm((b[:2] + b[2:]) / 2 - (rb[:2] + rb[2:]) / 2) / rs
        r = np.sqrt(max(tk.box_area(b), 1.0) / max(tk.box_area(rb), 1.0))
        if d > 1.5 + dt or not 0.4 <= r <= 2.5 or not self._compatible(key, st):
            return None
        return d + abs(np.log(r))

    @staticmethod
    def _overlap(b1, b2, nest: float = 0.7) -> bool:
        b1, b2 = np.asarray(b1, np.float64), np.asarray(b2, np.float64)
        inter = tk.box_area(np.r_[np.maximum(b1[:2], b2[:2]), np.minimum(b1[2:], b2[2:])])
        return bool(tk.iou_matrix(b1[None], b2[None])[0, 0] >= 0.3 or inter >= nest * min(tk.box_area(b1),
                                                                                          tk.box_area(b2)))

    def _keys(self, states, t, window) -> list:
        """(watch key, state) for targets 'all' and 'lock': binding of new ids (see the class docstring)."""
        obs = [st for st in states if st.src >= 0]
        live = {self._bind[int(st.id)]: st for st in obs if int(st.id) in self._bind}
        new = [st for st in obs if int(st.id) not in self._bind]
        cands = []
        for st in new:
            for key in self._last:
                if key not in live:
                    c = self._handover_cost(key, st, t, window)
                    if c is not None:
                        cands.append((c, int(st.id), key, st))
        done = set()
        for c, tid, key, st in sorted(cands, key=lambda x: x[:3]):
            if tid in done or key in live:
                continue
            for k in [k for k, v in self._bind.items() if v == key]:
                del self._bind[k]                       # unbound, not retired: re-examined if observed again
            self._bind[tid], self._srcid[key], live[key] = key, st.internal_id, st
            done.add(tid)
        used = set(self._last) | set(self.watch.tracks) | set(self._bind.values())
        for st in new:
            tid = int(st.id)
            if tid in done or any(self._overlap(st.box, o.box) for o in live.values()):
                continue                                # handed over, or a duplicate of a watched person (pending)
            key = tid
            while key in used:
                key += 100000
            self._bind[tid], self._srcid[key], live[key] = key, st.internal_id, st
            used.add(key)
        return [(self._bind[int(st.id)], st) for st in states if int(st.id) in self._bind]

    def __call__(self, frame_bgr: np.ndarray, t: float, roll_pitch=None) -> dict:
        t = float(t)
        if self._t_prev is not None:
            self.max_dt = max(self.max_dt, t - self._t_prev)
        self._t_prev = t
        target = self.pipe.target
        if target == "largest":
            self.pipe.hold_main = self._alert(MAIN)
        states = self.pipe(frame_bgr, t)
        A = self._frame_ego()
        if A is not None:
            self._acc = {k: compose(A, v) for k, v in self._acc.items()}
        conf = [st for st in states if st.confirmed]
        if target == "largest":
            obs = [(MAIN, st) for st in conf]
        else:
            win = self.handover_s + (self.pipe.reacquire_s if target == "lock" else 0.0)
            obs = self._keys(conf, t, win)
        if target != "all":
            if obs:
                self._key = obs[0][0]
            elif self._key is not None and (target == "largest" or self._key in self.watch.tracks):
                obs = [(self._key, None)]                      # unobserved row: the watched person is not tracked
        checked = []
        for key, st in obs:                                     # source check (class docstring)
            if st is not None and st.src >= 0:
                sid = int(st.internal_id)
                if self._srcid.get(key, sid) != sid and not self._compatible(key, st):
                    st = None
                else:
                    self._srcid[key] = sid
                    self._last[key] = (t, np.asarray(st.box, np.float64), np.asarray(st.kpts, np.float64),
                                       np.asarray(st.scores, np.float64))
            checked.append((key, st))
        res, events = {}, []
        for key, st in checked:
            if st is None:
                kp, sc, src = np.full((17, 2), np.nan, np.float32), np.zeros(17, np.float32), tk.SRC_NONE
            else:
                kp, sc, src = st.kpts, st.scores, st.src
            ego = None if A is None else self._acc.get(key, A)
            res[key] = out = self.watch.update(key, t, kp, sc, src, ego, roll_pitch)
            if A is not None:
                self._acc[key] = _I23.copy()
            events += out["events"]
        events += self.watch.tick(t, list(res))
        self._acc = {k: v for k, v in self._acc.items() if k in self.watch.tracks}
        if target != "largest":                                # ids never come back once deleted
            ids = {int(st.id) for st in states}
            self._bind = {k: v for k, v in self._bind.items() if k in ids or target == "lock"}
            self._last = {k: v for k, v in self._last.items() if k in self.watch.tracks}
            self._srcid = {k: v for k, v in self._srcid.items() if k in self.watch.tracks or k in self._bind.values()}
        return {"t": t, "states": states, "watch": res, "events": events, "ego": A,
                "keys": {int(st.id): k for k, st in checked if st is not None}}


# ----------------------------------------------------------------------------- drawing
def draw(frame_bgr: np.ndarray, out: dict, watch: fw.FallWatch, info: str = "", kpt_thr: float = 0.3) -> np.ndarray:
    """Skeletons (raw keypoints), boxes coloured by FallWatch state, '#id state' labels, a banner for people in an
    alert state (also those the tracker no longer sees) and an info line."""
    states = [st for st in out["states"] if st.confirmed]
    obs = [st for st in states if st.src >= 0]
    res = {"boxes": np.array([st.box for st in obs], np.float32).reshape(-1, 4),
           "keypoints": np.array([st.kpts for st in obs], np.float32).reshape(-1, 17, 2),
           "keypoint_scores": np.array([st.scores for st in obs], np.float32).reshape(-1, 17)}
    img = ep.draw_poses(frame_bgr, res, kpt_thr=kpt_thr, draw_boxes=False)
    th = max(1, int(round(max(img.shape[:2]) / 400)))
    fs = 0.45 * th
    wstates = watch.states()
    for st in states:
        key = out["keys"].get(int(st.id))
        state = wstates.get(key, "unknown")
        b = st.box if st.src >= 0 else st.box_pred
        if b is None or not np.isfinite(b).all():
            continue
        c = STATE_BGR.get(state, (255, 255, 255))
        p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(img, p1, p2, c, th + (1 if state in ALERT else 0) if st.src >= 0 else 1)
        lab = f"#{st.id} {state}" + ("" if st.src >= 0 else " (lost)")
        cv2.putText(img, lab, (p1[0], max(p1[1] - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, fs, c, th, cv2.LINE_AA)
    alerts = [(k, s) for k, s in wstates.items() if s in ALERT]
    if alerts:
        worst = max(alerts, key=lambda x: ALERT.index(x[1]))[1]
        txt = "  ".join(f"{k}: {s.upper()}" for k, s in alerts)
        cv2.rectangle(img, (0, 0), (img.shape[1], int(26 * th)), STATE_BGR[worst], -1)
        cv2.putText(img, txt, (6, int(19 * th)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * th, (255, 255, 255), th + 1,
                    cv2.LINE_AA)
    if info:                                                    # bottom-left, dark text on a light outline
        y = img.shape[0] - int(8 * th)
        cv2.putText(img, info, (6, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 2, cv2.LINE_AA)
        cv2.putText(img, info, (6, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- inputs
def frames_of(src: str, fps_arg: float | None = None, max_frames: int | None = None):
    """(frame index, t seconds, frame_bgr, nominal fps) from a video file / URL, a camera index or an image folder.
    fps_arg: image folder rate (default 25); for a video file it replaces the container timing (t = i / fps_arg);
    a camera always uses the wall clock."""
    if os.path.isdir(src):
        paths = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(IMAGE_EXT))
        fps = fps_arg or 25.0
        for i, p in enumerate(paths[:max_frames]):
            img = cv2.imread(p)
            if img is not None:
                yield i, i / fps, img, fps
        return
    cam = src.isdigit()
    cap = cv2.VideoCapture(int(src) if cam else src)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    fps = fps_arg or float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    t_prev, i, t0 = -math.inf, -1, time.monotonic()
    try:
        while max_frames is None or i + 1 < max_frames:
            ok, img = cap.read()
            if not ok:
                break
            i += 1
            if cam:
                t = time.monotonic() - t0
            elif fps_arg:                                   # --fps given: the container's timing is not used
                t = i / fps
            else:                                           # same rule as tracking.series_from_video
                ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                t = ms / 1000.0 if np.isfinite(ms) and ms / 1000.0 > t_prev else i / fps
            t = max(t, t_prev + 1e-6)
            t_prev = t
            yield i, t, img, fps
    finally:
        cap.release()


def inputs_of(src: str) -> list:
    """A folder holding videos -> its videos (processed one by one); anything else -> [src]."""
    if os.path.isdir(src):
        vids = sorted(os.path.join(src, f) for f in os.listdir(src) if f.lower().endswith(VIDEO_EXT))
        if vids:
            return vids
    return [src]


def load_rule(path: str | None) -> fw.RuleConfig:
    """RuleConfig from a JSON file of fields (optionally nested under 'rule')."""
    if not path:
        return fw.RuleConfig()
    with open(path) as f:
        d = json.load(f)
    return fw.RuleConfig(**d.get("rule", d))


# ----------------------------------------------------------------------------- one input
def run(src: str, monitor: Monitor, output: str | None = None, events_path: str | None = None, show: bool = False,
        save_series: str | None = None, fps_arg: float | None = None, max_frames: int | None = None,
        quiet: bool = False) -> dict:
    """Monitor one input; returns a summary dict (frames, timing, events, final states)."""
    monitor.reset()
    writer, jf, rec, ev_all = None, None, None, []
    if events_path:
        os.makedirs(os.path.dirname(os.path.abspath(events_path)), exist_ok=True)
        jf = open(events_path, "w")
    stem = os.path.splitext(os.path.basename(src.rstrip("/")))[0] or "camera"
    n, t_proc, t_last, fps, warned = 0, 0.0, None, None, False
    try:
        for i, t, img, fps in frames_of(src, fps_arg, max_frames):
            if rec is None:
                monitor.watch.fps_hint = float(fps)
                rec = SeriesRecorder(src, fps) if save_series else None
            t0 = time.perf_counter()
            out = monitor(img, t)
            t_proc += time.perf_counter() - t0
            n, t_last = n + 1, t
            if not warned and monitor.max_dt > fw.VEL_MAX_GAP_S:
                warned = True
                print(f"[{stem}] WARNING: {monitor.max_dt:.2f} s between frames (> {fw.VEL_MAX_GAP_S} s): FallWatch "
                      "velocities are unavailable across such gaps, so the 'falling' rule cannot fire there; "
                      "process more frames per second", file=sys.stderr)
            if rec is not None:
                rec.add(i, t, out["states"], None if monitor.pipe.ego is None else monitor.pipe.last_ego,
                        img.shape[:2])
            inv = {v: k for k, v in out["keys"].items()}
            for e in out["events"]:
                row = {"type": e["type"], "t": round(float(e["t"]), 4), "track": e["track"], "frame": i,
                       "source": src, "tracker_id": inv.get(e["track"]), "evidence": e.get("evidence", {})}
                ev_all.append(row)
                if jf:
                    jf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    jf.flush()
                if not quiet:
                    print(f"[{stem}] t={t:7.2f}s frame {i}: {e['type']} (track {e['track']})")
            if output or show:
                ms = 1000 * t_proc / n
                vis = draw(img, out, monitor.watch, f"t {t:.2f}s  frame {i}  {ms:.0f} ms/frame")
                if output:
                    if writer is None:
                        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), float(fps),
                                                 (vis.shape[1], vis.shape[0]))
                    writer.write(vis)
                if show:
                    cv2.imshow("edgepose monitor", vis)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
    finally:
        if writer is not None:
            writer.release()
        if jf:
            jf.close()
    if rec is not None:
        os.makedirs(save_series, exist_ok=True)
        for tid, s in rec.series().items():
            tk.save_series(os.path.join(save_series, f"{stem}.track{tid}.npz"), s)
    return {"source": src, "frames": n, "duration_s": t_last, "ms_per_frame": 1000 * t_proc / max(n, 1),
            "max_frame_gap_s": monitor.max_dt,
            "events": ev_all, "final_states": {str(k): v for k, v in monitor.watch.states().items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="video file / URL, folder of videos or images, or camera index")
    ap.add_argument("--output", help="annotated video (.mp4); a folder when --input is a folder of videos")
    ap.add_argument("--events", help="events JSONL (default: next to --output as <name>.events.jsonl)")
    ap.add_argument("--save-series", metavar="DIR", help="write one TrackSeries .npz per track (tracking.save_series)")
    ap.add_argument("--target", default="lock", choices=["lock", "largest", "all"])
    ap.add_argument("--pose", default="s", choices=["s", "t"])
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "tensorrt"])
    ap.add_argument("--threads", type=int, default=None, help="ONNX Runtime CPU threads")
    ap.add_argument("--no-rotate", action="store_true", help="no rotated crops for tilted / lying people")
    ap.add_argument("--no-ego", action="store_true", help="static camera: no ego-motion estimate")
    ap.add_argument("--no-rescue", action="store_true", help="no pose-only rescue of detector misses")
    ap.add_argument("--model", default="gru", metavar="gru|rules|PATH",
                    help="Default: 'gru' (rules + <models>/fallwatch_gru.onnx, 12-30 fps, non-commercial "
                         "academic research only). Use 'rules' for rules only or supply an ONNX path with "
                         "a matching JSON sidecar. A model works only at the frame "
                         "rate it was trained at (older single-rate GRUs: 20 fps) unless its sidecar says it "
                         "was trained for a range (train_fps_range, e.g. fallwatch_gru.onnx: 12-30 fps).  "
                         "fallwatch.FallModel warns, without changing the outputs: at load for a single-rate "
                         "model ('dt' training std < 1e-3 s); at run time when such a model's standardised "
                         "'dt' is beyond 6 SD on 5 consecutive steps or on >= 30%% of the last 20, when the "
                         "mean frame interval over ~2 s leaves a train_fps_range (2%% tolerance; pauses > 1 s "
                         "restart the window), and when any input stays beyond 6 SD for 5 steps")
    ap.add_argument("--rule-json", help="RuleConfig fields as JSON (e.g. fit_rules final_rule.json); "
                                        "{\"ignore_sidecar_veto\": true} switches off an experimental posture veto "
                                        "that a --model sidecar sets")
    ap.add_argument("--confirm-s", type=float, default=10.0, help="'down' this long without getting up -> 'fallen'")
    ap.add_argument("--fps", type=float, help="frame rate of an image folder (default 25); for a video file, "
                    "timestamps become frame index / FPS instead of the container's (fixes broken timing) and the "
                    "annotated output uses FPS; ignored for a camera (wall clock)")
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--models", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
    a = ap.parse_args(argv)

    edge = ep.EdgePose(a.models, pose=a.pose, device=a.device, threads=a.threads)
    pipe = tk.TrackingPipeline(edge, target=a.target, rotate=not a.no_rotate, ego=not a.no_ego,
                               rescue=not a.no_rescue)
    model_arg = {"gru": os.path.join(a.models, "fallwatch_gru.onnx"), "rules": None}.get(a.model, a.model)
    watch = fw.FallWatch(model=model_arg, rule=load_rule(a.rule_json), confirm_s=a.confirm_s, device=a.device)
    mon = Monitor(pipe, watch)
    srcs = inputs_of(a.input)
    many = len(srcs) > 1 or (os.path.isdir(a.input) and srcs[0] != a.input)
    if many and a.output:
        os.makedirs(a.output, exist_ok=True)
    summaries = []
    for src in srcs:
        stem = os.path.splitext(os.path.basename(src.rstrip("/")))[0] or "camera"
        out = os.path.join(a.output, stem + "_monitor.mp4") if many and a.output else a.output
        evp = (os.path.join(a.output, stem + ".events.jsonl") if many and a.output else
               a.events or (os.path.splitext(a.output)[0] + ".events.jsonl" if a.output else None))
        if many and a.events:
            evp = os.path.join(a.events, stem + ".events.jsonl")
        s = run(src, mon, out, evp, a.show, a.save_series, a.fps, a.max_frames)
        summaries.append(s)
        kinds = {}
        for e in s["events"]:
            kinds[e["type"]] = kinds.get(e["type"], 0) + 1
        print(f"{src}: {s['frames']} frames, {s['ms_per_frame']:.1f} ms/frame (tracking + pose + FallWatch), "
              f"events {kinds or 'none'}, final states {s['final_states']}" + (f" -> {out}" if out else "")
              + (f", {evp}" if evp else ""))
    return summaries


if __name__ == "__main__":
    main()
