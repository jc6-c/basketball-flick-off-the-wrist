"""Social clip: vertical video with skeleton, wrist trail, release freeze, make %, form-break callout.

usage:
  python clip.py data/shot01_make.mp4 [--hand L] [--prob 0.73] [--ref ref.json]
  python clip.py --build-ref out/      # baseline from release angles in out/*make*.csv
"""
import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from shotform import JOINTS, analyze, release

ANGLES = ("elbow", "shoulder", "knee", "hip")
VERTEX = {"elbow": 1, "shoulder": 0, "knee": 4, "hip": 3}  # index into JOINTS[hand]
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
WHITE, ACCENT, RED, GREEN = (255, 255, 255), (0, 140, 255), (60, 60, 255), (90, 220, 90)  # BGR


def build_ref(csv_dir):
    rels = []
    for f in Path(csv_dir).glob("*make*.csv"):
        with f.open() as fh:
            rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
        rels.append(release(rows))
    if len(rels) < 3:
        raise SystemExit(f"need 3+ make clips in {csv_dir}, found {len(rels)}")
    return {a: {"mean": float(np.mean([r[a] for r in rels])), "std": float(np.std([r[a] for r in rels]) + 1.0)}
            for a in ANGLES}  # +1° std floor so tiny samples don't flag noise


def breakdown(rel, ref, z_min=1.5):
    """Worst angle vs your makes at release: (angle, degrees off) or None if all within z_min."""
    z = {a: (rel[a] - ref[a]["mean"]) / ref[a]["std"] for a in ANGLES}
    worst = max(z, key=lambda a: abs(z[a]))
    return (worst, rel[worst] - ref[worst]["mean"]) if abs(z[worst]) >= z_min else None


def describe(angle, diff):
    word = ("higher" if diff > 0 else "lower") if angle == "shoulder" else ("straighter" if diff > 0 else "more bent")
    return f"{angle} {abs(diff):.0f} deg {word} than your makes"


def banner(img, text, y, color, s):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.1 * s, max(1, int(2 * s)))
    fit = (img.shape[1] * 0.9) / tw
    if fit < 1:  # shrink to fit narrow 9:16 frames
        s *= fit
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 1.1 * s, max(1, int(2 * s)))
    x = (img.shape[1] - tw) // 2
    pad = int(14 * s)
    roi = img[max(0, y - th - pad):y + pad, max(0, x - pad):x + tw + pad]
    roi[:] = (roi * 0.35).astype(np.uint8)  # dark backing so text reads on any court
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 1.1 * s, color, max(1, int(2 * s)), cv2.LINE_AA)


def draw_pose(img, xy, hand, bad, s):
    ok = lambda p: p[0] > 0 and p[1] > 0
    arm = set(JOINTS[hand][:3])
    for a, b in BONES:
        if ok(xy[a]) and ok(xy[b]):
            c = ACCENT if a in arm and b in arm else WHITE
            cv2.line(img, tuple(map(int, xy[a])), tuple(map(int, xy[b])), c, max(2, int(4 * s)), cv2.LINE_AA)
    for j in range(5, 17):
        if ok(xy[j]):
            c = RED if j == bad else ACCENT if j in arm else WHITE
            cv2.circle(img, tuple(map(int, xy[j])), int((12 if j == bad else 6) * s), c, -1, cv2.LINE_AA)


def render(video, hand, prob, ref, out):
    kpts, rows = analyze(video, hand)
    rel = release(rows)
    rel_i = rel["frame"]
    brk = breakdown(rel, ref) if ref else None
    bad = JOINTS[hand][VERTEX[brk[0]]] if brk else None

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, cw = 0, w
    if w > h:  # landscape -> 9:16 crop centered on the shooter's hips
        cw = int(h * 9 / 16) // 2 * 2
        hip_x = np.median([k[JOINTS[hand][3]][0] for k in kpts.values()])
        x0 = int(np.clip(hip_x - cw / 2, 0, w - cw))
    s = h / 1080

    tmp = Path(tempfile.mkdtemp()) / "raw.mp4"
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (cw, h))
    trail, i = [], 0
    while True:
        okf, frame = cap.read()
        if not okf:
            break
        img = np.ascontiguousarray(frame[:, x0:x0 + cw])
        xy = kpts[i] - [x0, 0] if i in kpts else None
        after = i >= rel_i
        if xy is not None:
            trail = (trail + [tuple(map(int, xy[JOINTS[hand][2]]))])[-int(fps * 0.4):]
            if len(trail) > 1:
                cv2.polylines(img, [np.array(trail)], False, ACCENT, max(2, int(3 * s)), cv2.LINE_AA)
            draw_pose(img, xy, hand, bad if after else None, s)
        if after:
            if brk:
                banner(img, "FORM BREAK", int(90 * s), RED, s)
                banner(img, describe(*brk), int(150 * s), WHITE, s * 0.7)
            elif ref:
                banner(img, "FORM: matches your makes", int(90 * s), GREEN, s * 0.8)
            if prob is not None and i > rel_i:
                t = min(1.0, (i - rel_i) / (fps * 0.5))  # bar fills over 0.5 s
                banner(img, f"MAKE PROBABILITY {prob * t:.0%}", h - int(80 * s), WHITE, s)
                bw = int((cw - 80 * s) * prob * t)
                cv2.rectangle(img, (int(40 * s), h - int(40 * s)), (int(40 * s) + bw, h - int(28 * s)), GREEN, -1)
        wr.write(img)
        if i == rel_i:  # freeze on release
            frz = img.copy()
            if xy is not None:
                cv2.circle(frz, trail[-1], int(40 * s), ACCENT, max(2, int(4 * s)), cv2.LINE_AA)
            banner(frz, "RELEASE", int(h * 0.2), ACCENT, s * 1.4)
            banner(frz, f"elbow {rel['elbow']:.0f}  knee {rel['knee']:.0f}  shoulder {rel['shoulder']:.0f}",
                   int(h * 0.2 + 70 * s), WHITE, s * 0.7)
            for _ in range(int(fps * 0.8)):
                wr.write(frz)
        i += 1
    cap.release()
    wr.release()
    # H.264 + yuv420p: what Instagram/TikTok accept without complaint
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(out)], check=True)
    print(f"release frame {rel_i}" + (f", {describe(*brk)}" if brk else "") + f" -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--hand", default="R", choices=["R", "L"])
    p.add_argument("--prob", type=float, help="make probability 0-1 (from the model, once trained)")
    p.add_argument("--ref", help="ref.json from --build-ref; enables the form-break callout")
    p.add_argument("--build-ref", metavar="CSV_DIR")
    a = p.parse_args()
    if a.build_ref:
        Path("ref.json").write_text(json.dumps(build_ref(a.build_ref), indent=2))
        return print("wrote ref.json")
    if not a.video:
        p.error("video required")
    ref = json.loads(Path(a.ref).read_text()) if a.ref else None
    out = Path("out") / (Path(a.video).stem + "_social.mp4")
    out.parent.mkdir(exist_ok=True)
    render(a.video, a.hand, a.prob, ref, out)


if __name__ == "__main__":
    main()
