# basketball-flick-off-the-wrist

Jump-shot form analysis from phone video. YOLO pose (PyTorch) finds your joints in every frame. The script turns them into elbow, shoulder, knee and hip angles and estimates the release frame.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe shotform.py data/shot01.mp4 --save   # --hand L if you're a lefty
```

Writes `out/shot01.csv` (per-frame angles). With `--save`, it also writes an annotated video to `runs/`.

## Filming guide

- **Side view, shooting-arm side**, perpendicular to the shot, about 4–6 m away. Get your whole body in frame, feet to ball at release.
- **Phone fixed** on a tripod, a bag or the bleachers, landscape. Shoot at 60 fps or higher (slo-mo is better), because release only lasts a few frames.
- **One shot per clip.** Start just before the dip and stop after the follow-through. Trimming later is fine too.
- **Only you in the foreground.** The script tracks the biggest person in the frame.
- **Label each clip make or miss** in the filename: `shot01_make.mp4`, `shot02_miss.mp4`. Those labels are the training data.
- Aim for 50+ shots from the same spot to start, then add other spots.

## Roadmap

1. ✅ Pose → angles → release estimate
2. Sequence features per shot (dip depth, elbow path, release timing)
3. PyTorch classifier: make/miss from form, so you can see which features matter
4. Demo GIF + write-up
