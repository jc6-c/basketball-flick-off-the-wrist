from shotform import angle, frame_row
import numpy as np

assert round(angle((1, 0), (0, 0), (0, 1))) == 90
assert round(angle((1, 0), (0, 0), (-1, 0))) == 180
assert round(angle((1, 0), (0, 0), (1, 0))) == 0

# straight standing pose, right side: arm straight down, legs straight
xy = np.zeros((17, 2))
xy[[6, 8, 10]] = [(0, 0), (0, 10), (0, 20)]    # shoulder, elbow, wrist
xy[[12, 14, 16]] = [(0, 30), (0, 40), (0, 50)]  # hip, knee, ankle
r = frame_row(0, xy, "R")
assert r["elbow"] == 180 and r["knee"] == 180 and r["shoulder"] == 0


from clip import breakdown, describe
ref = {a: {"mean": 90.0, "std": 5.0} for a in ("elbow", "shoulder", "knee", "hip")}
rel = {"elbow": 92, "shoulder": 88, "knee": 105, "hip": 91}
assert breakdown(rel, ref) == ("knee", 15)                      # z=3, worst
assert breakdown({**rel, "knee": 94}, ref) is None              # all within 1.5 std
assert describe("knee", 15) == "knee 15 deg straighter than your makes"
assert describe("shoulder", -8) == "shoulder 8 deg lower than your makes"
print("clip ok")


from split import events
# two shots (frames 10-12 and 40-41) with a peak each, gap 5
assert events({10: 300, 11: 250, 12: 280, 40: 310, 41: 290}, gap=5) == [11, 41]
assert events({}, gap=5) == []
print("split ok")


import numpy as np
from features import features, smooth
assert list(smooth(np.array([1, 1, 9, 1, 1.]))) == [1, 1, 1, 1, 1]  # one-frame glitch gone
t = np.arange(0, 3.5, 0.01)  # 100 fps synthetic shot, release at 2.0 s
lerp = lambda pts: np.interp(t, *zip(*pts))
ang = {"knee": lerp([(0, 170), (1.6, 120), (2.0, 175), (3.5, 175)]),
       "elbow": lerp([(0, 150), (1.8, 60), (2.0, 120), (2.1, 170), (2.3, 150), (3.5, 150)]),
       "shoulder": lerp([(0, 20), (3.5, 20)]), "hip": lerp([(0, 170), (3.5, 170)])}
height = lerp([(0, 1.0), (2.0, 1.5), (2.4, 1.1), (3.2, 1.9), (3.5, 1.0)])  # 3.2 s = overhead catch, ignored
f = features(t, ang, height)
# wrist tops out at 2.0 s with the elbow still bent; release = full extension 0.1 s later
assert f["release_elbow"] == 170 and f["release_height"] == 1.4 and f["dip_knee"] == 120
assert f["dip_to_release_s"] == 0.5 and f["set_elbow"] == 60 and f["set_to_release_s"] == 0.3
assert f["dip_t"] == 1.6 and f["release_t"] == 2.1
print("features ok")


from clip import timing
tref = {"dip_to_release_s": {"mean": 0.35, "std": 0.04}}
assert timing(0.36, tref) == "PERFECT" and timing(0.28, tref) == "EARLY" and timing(0.42, tref) == "LATE"
print("meter ok")


# catch-and-shoot: deeper catch crouch at 1.0 s, real shooting dip at 1.7 s
ang2 = {**ang, "knee": lerp([(0, 170), (1.0, 115), (1.3, 150), (1.7, 125), (2.05, 175), (3.5, 175)])}
assert features(t, ang2, height)["dip_t"] == 1.7
print("catch dip ok")
