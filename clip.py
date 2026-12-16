"""Social clip: vertical video with mocap-style skeleton, shot meter, release freeze, make %, form-break callout.

usage:
  python clip.py shots/IMG_6277_s48_make.mp4 [--hand L] [--prob 0.73] [--ref ref.json]
  python clip.py --build-ref out/features.csv   # baseline (angles + dip-to-release timing) from your makes
"""
import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from features import ANGLES, pose, shot
from shotform import JOINTS

TIMING = "dip_to_release_s"
VERTEX = {"elbow": 1, "shoulder": 0, "knee": 4, "hip": 3}  # index into JOINTS[hand]
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
WHITE, ACCENT, RED, GREEN = (255, 255, 255), (0, 140, 255), (60, 60, 255), (90, 220, 90)  # BGR
EARLY, LATE, DARK = (255, 190, 60), (60, 60, 255), (25, 25, 25)
VERDICT = {"PERFECT": GREEN, "EARLY": EARLY, "LATE": LATE}


def build_ref(features_csv):
    with open(features_csv) as fh:
        makes = [r for r in csv.DictReader(fh) if r["label"] == "make"]
    if len(makes) < 3:
        raise SystemExit(f"need 3+ makes in {features_csv}, found {len(makes)}")
    col = lambda k: np.array([float(r[k]) for r in makes])
    ref = {a: {"mean": float(col(f"release_{a}").mean()), "std": float(col(f"release_{a}").std() + 1.0)}
           for a in ANGLES}  # +1° std floor so tiny samples don't flag noise
    ref[TIMING] = {"mean": float(col(TIMING).mean()), "std": float(col(TIMING).std())}
    return ref


def timing(dt, ref):
    """Dip-to-release time vs your makes: PERFECT inside your makes' spread, EARLY = quicker, LATE = slower."""
    m, sd = ref[TIMING]["mean"], max(ref[TIMING]["std"], 0.02)  # 0.02 s floor ~ 2 frames at 120 fps
    return "PERFECT" if abs(dt - m) <= sd else "EARLY" if dt < m else "LATE"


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
    """Mocap-suit look: glowing bones, marker dots on every joint."""
    ok = lambda p: np.isfinite(p).all() and p[0] > 0 and p[1] > 0
    pt = lambda j: tuple(map(int, xy[j]))
    arm = set(JOINTS[hand][:3])
    bones = [(a, b, ACCENT if a in arm and b in arm else WHITE) for a, b in BONES if ok(xy[a]) and ok(xy[b])]
    glow = np.zeros_like(img)
    for a, b, c in bones:
        cv2.line(glow, pt(a), pt(b), c, int(10 * s), cv2.LINE_AA)
    img[:] = cv2.add(img, (cv2.GaussianBlur(glow, (0, 0), 8 * s) * 0.8).astype(np.uint8))
    for a, b, c in bones:
        cv2.line(img, pt(a), pt(b), c, max(1, int(2 * s)), cv2.LINE_AA)
    for j in range(5, 17):
        if ok(xy[j]):
            c = RED if j == bad else ACCENT if j in arm else WHITE
            r = int((14 if j == bad else 8) * s)
            cv2.circle(img, pt(j), r + int(3 * s), DARK, -1, cv2.LINE_AA)
            cv2.circle(img, pt(j), r, WHITE, -1, cv2.LINE_AA)
            cv2.circle(img, pt(j), r + int(6 * s), c, max(1, int(2 * s)), cv2.LINE_AA)


def draw_meter(img, x, y, mh, mw, fill, band, color, s):
    """Vertical shot meter: fills bottom-up from the dip; green band = your makes' timing window."""
    roi = img[y:y + mh, x:x + mw]
    roi[:] = (roi * 0.3).astype(np.uint8)
    b0, b1 = (int(y + mh * (1 - min(f, 1))) for f in band)
    zone = img[b1:b0, x:x + mw]
    zone[:] = (zone * 0.5 + np.array(GREEN) * 0.5).astype(np.uint8)
    top = int(y + mh * (1 - min(fill, 1)))
    cv2.rectangle(img, (x + int(4 * s), top), (x + mw - int(4 * s), y + mh), color, -1)
    for yy in (b0, b1):
        cv2.line(img, (x - int(6 * s), yy), (x + mw + int(6 * s), yy), GREEN, max(1, int(2 * s)), cv2.LINE_AA)
    cv2.rectangle(img, (x, y), (x + mw, y + mh), WHITE, max(1, int(2 * s)), cv2.LINE_AA)


def label(img, text, org, color, size, s):
    th = max(1, int(2 * s))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, size * s, DARK, th + int(4 * s), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_DUPLEX, size * s, color, th, cv2.LINE_AA)


def render(video, hand, prob, ref, out):
    frames, xys, _ = pose(video)
    kpts = dict(zip(frames.tolist(), xys))
    f = shot(video, hand)
    rel = {a: f[f"release_{a}"] for a in ANGLES}
    brk = breakdown(rel, ref) if ref else None
    bad = JOINTS[hand][VERTEX[brk[0]]] if brk else None
    dt = f[TIMING]
    verdict = timing(dt, ref) if ref else None

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    rel_i, dip_i = round(f["release_t"] * fps), round(f["dip_t"] * fps)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, cw = 0, w
    if w > h:  # landscape -> 9:16 crop centered on the shooter's hips
        cw = int(h * 9 / 16) // 2 * 2
        hip_x = np.median([k[JOINTS[hand][3]][0] for k in kpts.values()])
        x0 = int(np.clip(hip_x - cw / 2, 0, w - cw))
    s = h / 1080

    # meter beside the shooter, on the side away from the shooting arm; fixed per clip so it doesn't jitter
    sh, _, wri, hipj, _, an = JOINTS[hand]
    med = lambda j, c: float(np.nanmedian(xys[:, j, c]))
    body = med(an, 1) - med(sh, 1)
    side = 1 if med(hipj, 0) >= kpts[min(kpts, key=lambda k: abs(k - rel_i))][wri][0] else -1
    mw, mh = int(26 * s), int(body * 0.8)
    mx = int(np.clip(med(hipj, 0) - x0 + side * body * 0.35 - (mw if side < 0 else 0), 10 * s, cw - mw - 10 * s))
    my = int(med(sh, 1))
    span = (ref[TIMING]["mean"] + 3 * max(ref[TIMING]["std"], 0.02)) if ref else dt * 1.6  # full meter, seconds
    sd = max(ref[TIMING]["std"], 0.02) if ref else 0
    band = ((ref[TIMING]["mean"] - sd) / span, (ref[TIMING]["mean"] + sd) / span) if ref else (0, 0)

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
        if dip_i - fps * 0.1 <= i <= rel_i + fps * 1.2:
            el = min(i, rel_i) / fps - f["dip_t"]
            col = VERDICT.get(verdict, ACCENT) if after else WHITE
            draw_meter(img, mx, my, mh, mw, max(el, 0) / span, band, col, s)
            label(img, f"{max(el, 0):.2f}s", (mx - int(20 * s), my + mh + int(40 * s)), col, 0.9, s)
            if after and verdict:
                label(img, verdict, (mx - int(30 * s), my - int(20 * s)), col, 1.0, s)
        if xy is not None:
            trail = (trail + [tuple(map(int, xy[JOINTS[hand][2]]))])[-int(fps * 0.4):]
            if len(trail) > 1:
                cv2.polylines(img, [np.array(trail)], False, ACCENT, max(2, int(3 * s)), cv2.LINE_AA)
            draw_pose(img, xy, hand, bad if after else None, s)
        if after:
            if brk:
                banner(img, "FORM BREAK", int(h * 0.12 + 195 * s), RED, s)
                banner(img, describe(*brk), int(h * 0.12 + 250 * s), WHITE, s * 0.7)
            elif ref:
                banner(img, "FORM: matches your makes", int(h * 0.12 + 195 * s), GREEN, s * 0.8)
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
            banner(frz, f"{verdict} RELEASE" if verdict else "RELEASE", int(h * 0.12), VERDICT.get(verdict, ACCENT),
                   s * 1.3)
            banner(frz, f"DIP TO RELEASE {dt:.2f}s" + (f"  (makes {ref[TIMING]['mean']:.2f}s)" if ref else ""),
                   int(h * 0.12 + 70 * s), WHITE, s * 0.75)
            banner(frz, f"elbow {rel['elbow']:.0f}  knee {rel['knee']:.0f}  shoulder {rel['shoulder']:.0f}",
                   int(h * 0.12 + 125 * s), WHITE, s * 0.65)
            for _ in range(int(fps * 0.8)):
                wr.write(frz)
        i += 1
    cap.release()
    wr.release()
    # H.264 + yuv420p: what Instagram/TikTok accept without complaint
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(out)], check=True)
    print(f"release frame {rel_i}, dip-to-release {dt:.2f}s {verdict or ''}" + (f", {describe(*brk)}" if brk else "")
          + f" -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--hand", default="R", choices=["R", "L"])
    p.add_argument("--prob", type=float, help="make probability 0-1 (from the model, once trained)")
    p.add_argument("--ref", help="ref.json from --build-ref; enables the form-break callout")
    p.add_argument("--build-ref", metavar="FEATURES_CSV")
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
