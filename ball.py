"""Ball flight per shot: track the ball from release, fit its arc, measure it against the rim.

usage: python ball.py            # shots/*_make.mp4, *_miss.mp4 -> out/ball.csv
Needs out/features.csv (release time). Detections are cached in out/ball/<clip>.npz.
Side view only sees short/long; left/right needs a front camera.
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from features import pose
from shotform import JOINTS

BALL_M, RIM_R_M, G = 0.239, 0.2286, 9.81  # ball diameter, rim radius (m), gravity (m/s^2)
EARLY_S = 0.3  # flight seen before "predicting" where it lands


def find_rim(bg):
    """Rim mounting bracket = biggest solid red blob in the top half of the background frame."""
    hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] < 8) | (hsv[..., 0] > 172)) & (hsv[..., 1] > 120) & (hsv[..., 2] > 70)).astype(np.uint8)
    red[bg.shape[0] // 2:] = 0
    _, _, st, _ = cv2.connectedComponentsWithStats(red)
    return st[1 + np.argmax(st[1:, 4]), :4]  # x, y, w, h


def detect(mp4, start_s):
    """-> fps, rim bracket (x, y, w, h), detections [(frame, x, y, w, conf)] from start_s on. Cached."""
    cache = Path("out/ball") / (Path(mp4).stem + ".npz")
    if not cache.exists():
        from ultralytics import YOLO  # slow import, keep out of tests

        model = YOLO("yolo11x.pt")
        cap = cv2.VideoCapture(str(mp4))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        # median over the clip erases the moving ball and player, leaving the rim
        bg = np.median(np.stack(frames[::max(1, len(frames) // 25)]), axis=0).astype(np.uint8)
        dets = []
        for i in range(max(0, int((start_s - 0.1) * fps)), len(frames)):
            r = model.predict(frames[i], classes=[32], imgsz=1280, conf=0.1, verbose=False)[0]  # 32 = sports ball
            for (x, y, w, _), c in zip(r.boxes.xywh.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                dets.append((i, x, y, w, c))
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, fps=fps, rim=find_rim(bg), dets=np.array(dets).reshape(-1, 5))
    d = np.load(cache)
    return float(d["fps"]), d["rim"], d["dets"]


def track(dets, start, x0, fps, ball_px):
    """Follow one ball from (start frame, x0 position): nearest detection to where the arc says it should be.
    -> array [(frame, x, y, w)]"""
    pts, by_frame = [], {}
    for f, x, y, w, c in dets:
        by_frame.setdefault(int(f), []).append((x, y, w))
    last, miss = None, 0
    for f in range(start, int(dets[:, 0].max()) + 1 if len(dets) else start):
        if len(pts) >= 5:  # predict from the arc so far (gravity-free fit is fine over a few frames)
            t = np.array([p[0] for p in pts]) / fps
            px = np.polyval(np.polyfit(t, [p[1] for p in pts], 1), f / fps)
            py = np.polyval(np.polyfit(t, [p[2] for p in pts], 2), f / fps)
            guess, gate = (px, py), ball_px * (2 + miss * 0.3)
        else:
            guess, gate = (last if last is not None else x0), ball_px * 3
        cands = by_frame.get(f, [])
        best = min(cands, key=lambda c: np.hypot(c[0] - guess[0], c[1] - guess[1]), default=None)
        if best is not None and np.hypot(best[0] - guess[0], best[1] - guess[1]) <= gate:
            pts.append((f, best[0], best[1], best[2]))
            last, miss = best[:2], 0
        elif pts:
            miss += 1
            if miss > fps * 0.5:  # lost for half a second: done
                break
    return np.array(pts).reshape(-1, 4)


def arc(t, x, y, ppm):
    """Gravity-constrained fit: x = x0 + vx t, y = y0 + vy t + g/2 t^2 (image y points down)."""
    vx, x0 = np.polyfit(t, x, 1)
    vy, y0 = np.polyfit(t, y - 0.5 * G * ppm * t ** 2, 1)
    return x0, vx, y0, vy


def cross(fit, rim_y, ppm):
    """Time the arc comes down through rim height (later root), or None if it never gets that high."""
    x0, vx, y0, vy = fit
    a, b, c = 0.5 * G * ppm, vy, y0 - rim_y
    disc = b * b - 4 * a * c
    return None if disc < 0 else (-b + np.sqrt(disc)) / (2 * a)


def rim_xy(rim, side, ppm):
    """Ring centre: its back edge sits at the bracket's front, toward the shooter."""
    bx, by, bw, bh = rim
    # ponytail: ring plane eyeballed off the bracket; set per camera if makes' offsets come out biased.
    return bx + bw / 2 + side * (bw / 2 + RIM_R_M * ppm), by + 0.25 * bh


def free_part(pts, fps, rim, t_rel, ppm):
    """Seconds since release, x, y, and mask of points before the ball can touch rim/backboard."""
    t, x, y = pts[:, 0] / fps - t_rel, pts[:, 1], pts[:, 2]
    side = 1 if x[0] > rim[0] else -1  # shooter right of the hoop -> ball travels left
    rim_x, rim_y = rim_xy(rim, side, ppm)
    # ballistic part only: out of the hand, not yet near rim/backboard
    free = (t >= 0.02) & (side * (x - rim_x) > 1.5 * RIM_R_M * ppm)
    return t, x, y, free, side, rim_x, rim_y


def scale(pts, fps, rim, t_rel):
    """Pixels per meter from gravity: the free arc's curvature is g/2 in m/s^2. None if the arc is too short."""
    ppm0 = float(np.median(pts[:, 3])) / BALL_M  # rough, from ball size (motion blur makes it big)
    t, _, y, free, *_ = free_part(pts, fps, rim, t_rel, ppm0)
    return 2 * np.polyfit(t[free], y[free], 2)[0] / G if free.sum() >= 30 else None


def flight(pts, fps, rim, t_rel, ppm):
    """Ball-flight features from tracked points [(frame, x, y, w)], rim bracket box, session scale."""
    t, x, y, free, side, rim_x, rim_y = free_part(pts, fps, rim, t_rel, ppm)
    t_full, t_early = t[free], t[free & (t <= EARLY_S)]
    if len(t_full) < 8 or len(t_early) < 5:
        return None
    # ponytail: one px/m scale, but the hoop is farther from the camera than the shooter, so offsets carry a
    # constant per-camera bias (makes read ~0.2-0.4 m long). Fine for the model and vs-your-makes; not absolute.
    out = {}
    for name, sel in (("", free), ("early_", free & (t <= EARLY_S))):  # early_ = known 0.3 s after release
        x0, vx, y0, vy = f = arc(t[sel], x[sel], y[sel], ppm)
        tc = cross(f, rim_y, ppm)
        out[name + "rim_offset_m"] = np.nan if tc is None else -side * (x0 + vx * tc - rim_x) / ppm  # + = long
        out[name + "launch_angle"] = np.degrees(np.arctan2(-vy, -side * vx))
        out[name + "launch_speed"] = np.hypot(vx, vy) / ppm
    x0, vx, y0, vy = arc(t_full, x[free], y[free], ppm)
    out["apex_above_rim_m"] = (rim_y - (y0 - vy ** 2 / (2 * G * ppm))) / ppm
    tc = cross((x0, vx, y0, vy), rim_y, ppm)
    out["entry_angle"] = np.nan if tc is None else np.degrees(np.arctan2(vy + G * ppm * tc, -side * vx))
    out["g_check"] = 2 * np.polyfit(t_full, y[free], 2)[0] / ppm  # this shot vs session scale; ~9.8 = consistent
    out["n_points"] = len(pts)
    return {k: round(float(v), 3) for k, v in out.items()}


def shot_track(mp4, t_rel, hand="R"):
    """-> fps, rim, tracked points (None if no ball near the hand at release)."""
    fps, rim, dets = detect(mp4, t_rel)
    frames, xy, _ = pose(mp4)
    wrist = xy[int(np.argmin(np.abs(frames / fps - t_rel))), JOINTS[hand][2]]
    near = dets[np.abs(dets[:, 0] / fps - t_rel) < 0.1] if len(dets) else dets
    if not len(near):
        return fps, rim, None
    start = near[np.argmin(np.hypot(near[:, 1] - wrist[0], near[:, 2] - wrist[1]))]  # the ball in your hand
    pts = track(dets, int(start[0]), start[1:3], fps, float(start[3]))
    return fps, rim, pts if len(pts) >= 8 else None


def main():
    rows = list(csv.DictReader(open("out/features.csv")))
    tracks = {}
    for n, r in enumerate(rows, 1):
        print(f"[{n}/{len(rows)}] {r['file']}", flush=True)
        tracks[r["file"]] = shot_track(Path("shots") / r["file"], float(r["release_t"]))
    # one scale per session (tripod doesn't move much), so a shot's "prediction" never sees its own full flight
    per = {}
    for r in rows:
        fps, rim, pts = tracks[r["file"]]
        ppm = scale(pts, fps, rim, float(r["release_t"])) if pts is not None else None
        if ppm:
            per.setdefault(r["file"].split("_s")[0], []).append(ppm)
    ppm_of = {k: float(np.median(v)) for k, v in per.items()}
    print("pixels per meter by session:", {k: round(v) for k, v in ppm_of.items()})
    out = []
    for r in rows:
        fps, rim, pts = tracks[r["file"]]
        ppm = ppm_of.get(r["file"].split("_s")[0])
        f = flight(pts, fps, rim, float(r["release_t"]), ppm) if pts is not None and ppm else None
        if f is None:
            print(f"  {r['file']}: lost the ball, skipped")
            continue
        out.append({"file": r["file"], "label": r["label"], **f})
    dst = Path("out/ball.csv")
    with dst.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)}/{len(rows)} shots tracked -> {dst}")


if __name__ == "__main__":
    main()
