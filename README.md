# basketball-flick-off-the-wrist

Jump-shot form analysis from phone video. YOLO pose (PyTorch) finds your joints in every frame. The script turns them into elbow, shoulder, knee and hip angles and estimates the release frame.

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe shotform.py data/shot01.mp4 --save   # --hand L if you're a lefty
```

Writes `out/shot01.csv` (per-frame angles). With `--save`, it also writes an annotated video to `runs/`.

## Splitting long sessions

```
.venv/Scripts/python.exe split.py data/IMG_6277.MOV          # -> shots/IMG_6277_s01.mp4 ... + .jpg rim check
.venv/Scripts/python.exe split.py --apply shots/labels.csv   # after filling label: make / miss / skip
```

A shot is counted whenever your wrist goes above your nose, and the clip runs from 2 s before that to 1.5 s after. Each `.jpg` shows 3 frames after release so you can call make or miss. Overhead catches also get picked up, so label those `skip`.

## Shot features

```
.venv/Scripts/python.exe features.py   # shots/*_make.mp4, *_miss.mp4 -> out/features.csv
```

Each row in `out/features.csv` is one shot:
- **release** (elbow at full extension just after the wrist tops out): elbow, shoulder, knee and hip angles, plus wrist height in body lengths
- **dip**: deepest knee bend, and hip angle at that point
- **set**: most bent elbow before the arm goes up
- **timing**: seconds from dip to release and from set to release, plus knee and elbow extension speed (deg/s)

The pose model runs once per clip and is cached in `out/pose/`, so re-running only recomputes features.

## Ball flight

```
.venv/Scripts/python.exe ball.py      # needs out/features.csv -> out/ball.csv
```

YOLO11x finds the ball in every frame after release, and the tracker follows it along its arc. The rim is located from its red bracket in a median background frame. Pixels per meter come from gravity, one value per session. Per shot you get where the ball crosses rim height (+ = long), launch angle and speed, arc height above the rim, and entry angle, plus the same launch numbers from only the first 0.3 s of flight. The camera is closer to you than to the hoop, so offsets carry a constant per-camera bias: compare them against your makes, not against zero. Only short vs long is visible from the side; left vs right needs a front camera.

## Make probability

```
.venv/Scripts/python.exe predict.py   # -> out/predictions.csv
```

Logistic regression (PyTorch) compares feature sets, each scored by repeated 5-fold cross-validation so no shot is scored by a model that saw it. On the Dec 16 sessions, form alone scored AUC 0.45 (no signal). Distance from your usual landing spot scored 0.79. The first 0.3 s of flight doesn't predict the result yet; the score only climbs once the ball is past its peak.

## Social clips

```
.venv/Scripts/python.exe clip.py data/shot01_make.mp4 --prob 0.73 --ref ref.json
```

Writes `out/shot01_make_social.mp4`. It's vertical 9:16, cropped around you, and encoded as H.264 that Instagram and TikTok accept. It shows:
- a skeleton with the shooting arm highlighted, and a wrist trail (the flick)
- a 0.8 s freeze on release, with elbow, knee and shoulder angles
- a make-probability bar (`--prob`; this will come from the trained model)
- a form-break callout: the joint furthest off your own makes turns red, with a caption saying how far off it is (`--ref`)

Build `ref.json` from your makes: run `shotform.py` on each `*_make` clip, then `clip.py --build-ref out/`.

## Filming guide

- **Side view, shooting-arm side**, perpendicular to the shot, about 4–6 m away. Get your whole body in frame, feet to ball at release.
- **Phone fixed** on a tripod, a bag or the bleachers, landscape. Shoot at 60 fps or higher (slo-mo is better), because release only lasts a few frames.
- **One shot per clip.** Start just before the dip and stop after the follow-through. Trimming later is fine too.
- **Only you in the foreground.** The script tracks the biggest person in the frame.
- **Label each clip make or miss** in the filename: `shot01_make.mp4`, `shot02_miss.mp4`. Those labels are the training data.
- Aim for 50+ shots from the same spot to start, then add other spots.

## Roadmap

1. ✅ Pose → angles → release estimate
2. ✅ Sequence features per shot (`features.py`)
3. ✅ PyTorch classifier (`predict.py`) plus ball tracking (`ball.py`)
4. ✅ Social clip renderer (`clip.py`)
5. Demo GIF + write-up
