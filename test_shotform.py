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
print("ok")
