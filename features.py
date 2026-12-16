"""Per-shot form features from labeled clips: shots/*_make.mp4, *_miss.mp4 -> out/features.csv

usage: python features.py [--hand L]
Pose keypoints are cached in out/pose/<clip>.npz, so re-running only recomputes the features.
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from shotform import JOINTS, analyze, frame_row
from split import PRE

ANGLES = ("elbow", "shoulder", "knee", "hip")


def pose(mp4):
    """-> frame numbers, keypoints (n,17,2) with missing joints interpolated, fps."""
    cache = Path("out/pose") / (Path(mp4).stem + ".npz")
    if not cache.exists():
        kpts, _ = analyze(str(mp4))
        cache.parent.mkdir(parents=True, exist_ok=True)
        fps = cv2.VideoCapture(str(mp4)).get(cv2.CAP_PROP_FPS)
        np.savez(cache, frames=list(kpts), xy=np.stack(list(kpts.values())), fps=fps)
    d = np.load(cache)
    frames, xy = d["frames"], d["xy"].astype(float)
    xy[(xy == 0).all(-1)] = np.nan  # YOLO puts undetected joints at (0, 0)
    for j in range(17):
        for c in (0, 1):
            v, ok = xy[:, j, c], ~np.isnan(xy[:, j, c])
            if ok.any():
                xy[:, j, c] = np.interp(frames, frames[ok], v[ok])
    return frames, xy, float(d["fps"])


def smooth(a, k=5):
    """Running median, kills single-frame pose glitches."""
    return np.median(sliding_window_view(np.pad(a, k // 2, mode="edge"), k), axis=1)


def features(t, ang, height):
    """t: seconds per frame; ang: {angle: array}; height: wrist height in body lengths (bigger = higher)."""
    # highest wrist (near where split.py put the shot, PRE s in) = arm straight up, ball still in hand;
    # release = most extended elbow in the 0.2 s after, same rule as shotform.release.
    win = np.abs(t - PRE) <= 0.5
    top = int(np.flatnonzero(win)[np.argmax(height[win])])
    after = np.flatnonzero((t >= t[top]) & (t <= t[top] + 0.2))
    r = int(after[np.argmax(ang["elbow"][after])])
    # dip = bottom of the knee bend nearest the release: walk back while the knee keeps bending.
    # (deepest bend in the window would grab the catch crouch on catch-and-shoot reps.)
    # ponytail: stops once the knee is 5 deg straighter than the lowest point so far; rides out pose jitter,
    # a noisier camera may need more.
    d = lo = top
    k = ang["knee"]
    while d > 0 and t[d - 1] >= t[top] - 1.0 and k[d - 1] <= k[lo] + 5:
        d -= 1
        lo = d if k[d] < k[lo] else lo
    d = lo
    s = d + int(np.argmin(ang["elbow"][d:top + 1]))  # elbow set point: most bent between dip and wrist peak
    f = {f"release_{a}": ang[a][r] for a in ANGLES}
    f["release_height"] = height[r]
    f["dip_t"], f["release_t"] = t[d], t[r]  # seconds into the clip, for clip.py's shot meter
    f["dip_knee"] = ang["knee"][d]
    f["dip_hip"] = ang["hip"][d]
    f["set_elbow"] = ang["elbow"][s]
    f["dip_to_release_s"] = t[r] - t[d]
    f["set_to_release_s"] = t[r] - t[s]
    f["knee_ext_speed"] = (ang["knee"][r] - ang["knee"][d]) / max(t[r] - t[d], 1e-3)  # deg/s
    f["elbow_ext_speed"] = (ang["elbow"][r] - ang["elbow"][s]) / max(t[r] - t[s], 1e-3)
    return {k: round(float(v), 3) for k, v in f.items()}


def shot(mp4, hand):
    frames, xy, fps = pose(mp4)
    rows = [frame_row(i, k, hand) for i, k in zip(frames, xy)]
    ang = {a: smooth(np.array([r[a] for r in rows])) for a in ANGLES}
    sh, _, wr, _, _, an = JOINTS[hand]
    body = np.nanmedian(xy[:, an, 1] - xy[:, sh, 1])  # shoulder-to-ankle px; fixed per clip, the dip shrinks it per frame
    height = smooth((xy[:, an, 1] - xy[:, wr, 1]) / body)
    return features(frames / fps, ang, height)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hand", default="R", choices=["R", "L"])
    a = p.parse_args()
    clips = sorted(Path("shots").glob("*_make.mp4")) + sorted(Path("shots").glob("*_miss.mp4"))
    out = []
    for n, mp4 in enumerate(clips, 1):
        print(f"[{n}/{len(clips)}] {mp4.name}", flush=True)
        out.append({"file": mp4.name, "label": mp4.stem.rsplit("_", 1)[1], **shot(mp4, a.hand)})
    dst = Path("out/features.csv")
    with dst.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=out[0].keys())
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} shots -> {dst}")


if __name__ == "__main__":
    main()
