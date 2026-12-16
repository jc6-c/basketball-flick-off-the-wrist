"""Shot form v0: shot video -> per-frame joint angles (CSV) + release-frame guess.

usage: python shotform.py clip.mp4 [--hand L] [--save]
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

# COCO-17 keypoints: shoulder, elbow, wrist, hip, knee, ankle
JOINTS = {"R": (6, 8, 10, 12, 14, 16), "L": (5, 7, 9, 11, 13, 15)}


def angle(a, b, c):
    """Angle at b (degrees) formed by points a-b-c."""
    ba, bc = np.asarray(a) - b, np.asarray(c) - b
    cos = ba @ bc / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def frame_row(i, xy, hand):
    sh, el, wr, hip, kn, an = (xy[j] for j in JOINTS[hand])
    return {
        "frame": i,
        "elbow": round(angle(sh, el, wr), 1),
        "shoulder": round(angle(hip, sh, el), 1),  # arm raise vs torso
        "knee": round(angle(hip, kn, an), 1),
        "hip": round(angle(sh, hip, kn), 1),
        "wrist_y": round(float(wr[1]), 1),  # pixels, smaller = higher
    }


def release(rows, fps=120):
    """Highest wrist is the set point (arm straight up, ball still in hand); the ball leaves as the arm
    snaps forward, so release = most extended elbow in the 0.2 s after it."""
    # ponytail: elbow-extension proxy for ball release; real fix is detecting the ball leaving the hand.
    i = min(range(len(rows)), key=lambda k: rows[k]["wrist_y"])
    return max(rows[i:i + max(1, int(0.2 * fps))], key=lambda r: r["elbow"])


def analyze(video, hand="R", save=False):
    """Returns ({frame: keypoints xy (17,2)}, rows of angles)."""
    from ultralytics import YOLO  # slow import, keep out of tests

    model = YOLO("yolo11x-pose.pt")
    kpts, rows, last = {}, [], None
    for i, r in enumerate(model(video, stream=True, verbose=False, save=save)):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        centers = r.boxes.xywh[:, :2].cpu().numpy()
        # shooter: most confident person in the first frame, then whoever is nearest to the shooter's last spot
        # (posters/wall art/crowd get detected as people too, so "biggest" or "most confident each frame" both flicker).
        # ponytail: breaks if someone walks right through the shooter; switch to model.track() IDs if that happens.
        j = int(r.boxes.conf.argmax()) if last is None else int(np.linalg.norm(centers - last, axis=1).argmin())
        last = centers[j]
        kpts[i] = r.keypoints.xy[j].cpu().numpy()
        rows.append(frame_row(i, kpts[i], hand))
    if not rows:
        raise SystemExit("no person detected")
    return kpts, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--hand", default="R", choices=["R", "L"])
    p.add_argument("--save", action="store_true", help="also write annotated video to runs/")
    args = p.parse_args()

    _, rows = analyze(args.video, args.hand, args.save)
    fps = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FPS) or 120

    out = Path("out") / (Path(args.video).stem + ".csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    rel = release(rows, fps)
    print(f"{len(rows)} frames -> {out}")
    print(f"release ~frame {rel['frame']}: elbow {rel['elbow']}°, shoulder {rel['shoulder']}°, knee {rel['knee']}°")


if __name__ == "__main__":
    main()
