"""Split a long session video into one clip per shot, plus a rim thumbnail for labeling.

usage:
  python split.py data/IMG_6277.MOV [--hand L]   # -> shots/<video>_s01.mp4 ... + shots/labels.csv
  python split.py --apply shots/labels.csv       # rename to *_make / *_miss, delete *skip*
"""
import argparse
import csv
import subprocess
import tempfile
from pathlib import Path

from shotform import JOINTS, analyze

PROXY_FPS = 15
PRE, POST = 2.0, 1.5  # seconds kept before / after the wrist peak


def events(hits, gap):
    """hits: {frame: wrist_y} for frames with wrist above head. Groups frames closer than `gap`
    and returns the peak (highest-wrist) frame of each group."""
    out, group = [], []
    for f in sorted(hits):
        if group and f - group[-1] > gap:
            out.append(min(group, key=hits.get))
            group = []
        group.append(f)
    if group:
        out.append(min(group, key=hits.get))
    return out


def ff(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *map(str, args)], check=True)


def split(video, hand):
    stem = Path(video).stem
    proxy = Path(tempfile.mkdtemp()) / "proxy.mp4"
    ff("-i", video, "-vf", f"fps={PROXY_FPS},scale=-2:640", "-an", "-c:v", "libx264", "-preset", "veryfast", proxy)
    kpts, _ = analyze(str(proxy), hand)

    wr = JOINTS[hand][2]
    # ponytail: "wrist above nose" = shot; catches overhead rebounds too, mark those skip when labeling.
    hits = {f: k[wr][1] for f, k in kpts.items() if k[wr][1] > 0 and k[0][1] > 0 and k[wr][1] < k[0][1]}
    peaks = events(hits, gap=int(PROXY_FPS * 1.5))

    out = Path("shots")
    out.mkdir(exist_ok=True)
    rows = []
    for n, f in enumerate(peaks, 1):
        t = f / PROXY_FPS
        name = f"{stem}_s{n:02d}"
        ss = max(0.0, t - PRE)
        ff("-ss", f"{ss:.2f}", "-i", video, "-t", PRE + POST, "-an", "-c:v", "libx264", "-crf", "18",
           "-pix_fmt", "yuv420p", out / f"{name}.mp4")
        # rim check: 3 frames after release side by side (ball reaches the rim ~1-1.3 s later)
        ff("-ss", f"{t + 0.8:.2f}", "-i", video, "-vf", "fps=3,scale=-2:480,tile=3x1", "-frames:v", 1,
           out / f"{name}.jpg")
        rows.append({"file": f"{name}.mp4", "time_s": round(t, 1), "label": ""})

    labels = out / "labels.csv"
    old = list(csv.DictReader(labels.open())) if labels.exists() else []
    with labels.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "time_s", "label"])
        w.writeheader()
        w.writerows([r for r in old if not r["file"].startswith(stem + "_")] + rows)
    print(f"{len(peaks)} shots -> {out}/ (fill label in {labels}: make / miss / skip)")


def apply(labels):
    d = Path(labels).parent
    for r in csv.DictReader(Path(labels).open()):
        lab, mp4 = r["label"].strip().lower(), d / r["file"]
        lab = "skip" if lab == "n/a" else lab
        if lab not in ("make", "miss", "skip") or not mp4.exists():
            continue
        if lab == "skip":
            mp4.unlink()
        else:
            mp4.rename(mp4.with_name(f"{mp4.stem}_{lab}.mp4"))
        mp4.with_suffix(".jpg").unlink(missing_ok=True)
    print("labels applied")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", nargs="?")
    p.add_argument("--hand", default="R", choices=["R", "L"])
    p.add_argument("--apply", metavar="LABELS_CSV")
    a = p.parse_args()
    if a.apply:
        return apply(a.apply)
    if not a.video:
        p.error("video required")
    split(a.video, a.hand)


if __name__ == "__main__":
    main()
