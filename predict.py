"""Make probability per shot: out/features.csv (+ out/ball.csv) -> out/predictions.csv

usage: python predict.py
Compares feature sets: form only; at release (form + first 0.3 s of ball flight, what a live coach could
know before the ball gets there); full flight (where it arrives: the ceiling, not a prediction).
Each shot is scored by a model that never saw it (repeated 5-fold cross-validation), so the
probabilities are honest; training on everything and scoring the same shots would just memorize them.
"""
import csv
from pathlib import Path

import numpy as np
import torch

SKIP = ("file", "label", "dip_t", "release_t")  # ids and clip timestamps, not form
EARLY = ("early_rim_offset_m", "early_launch_angle", "early_launch_speed", "early_landing_miss_m")
FULL = ("rim_offset_m", "launch_angle", "launch_speed", "apex_above_rim_m", "entry_angle", "landing_miss_m")
CAP = {"landing_miss_m": 1.0, "early_landing_miss_m": 2.0}  # m; airballs/tracking slips would swamp the fit


def add_landing_miss(rows):
    """Distance from your usual landing spot (median of all shots, no labels used). Misses are short OR long,
    so the model needs distance, not signed offset; capped so a few wild ones don't dominate."""
    for k, src in (("landing_miss_m", "rim_offset_m"), ("early_landing_miss_m", "early_rim_offset_m")):
        mid = float(np.median([float(r[src]) for r in rows]))
        for r in rows:
            r[k] = min(abs(float(r[src]) - mid), CAP[k])


def fit(X, y, wd=0.1, steps=300):
    """L2-regularized logistic regression. -> (w, b). 105 rows: CPU, GPU would only add overhead."""
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(steps):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ w + b, y) + wd * (w @ w)
        loss.backward()
        opt.step()
    return w.detach().numpy(), float(b.detach())


def prob(X, w, b):
    return 1 / (1 + np.exp(-(X @ w + b)))


def auc(p, y):
    """Chance a random make scores above a random miss (0.5 = coin flip)."""
    m, x = p[y == 1], p[y == 0]
    return float((m[:, None] > x[None]).mean() + 0.5 * (m[:, None] == x[None]).mean())


def cv_probs(X, y, folds=5, repeats=20, seed=0):
    """Out-of-fold make probability per row, averaged over repeats."""
    rng, out = np.random.default_rng(seed), np.zeros(len(y))
    for _ in range(repeats):
        fold = rng.permutation(len(y)) % folds
        for k in range(folds):
            tr, te = fold != k, fold == k
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9  # scale from the training part only
            w, b = fit((X[tr] - mu) / sd, y[tr])
            out[te] += prob((X[te] - mu) / sd, w, b) / repeats
    return out


def main():
    rows = list(csv.DictReader(open("out/features.csv")))
    form = [k for k in rows[0] if k not in SKIP]
    sets = {"form only": form}
    if Path("out/ball.csv").exists():  # keep shots the ball tracker followed, so every set sees the same shots
        ball = {r["file"]: r for r in csv.DictReader(open("out/ball.csv"))}
        rows = [{**r, **ball[r["file"]]} for r in rows if r["file"] in ball]
        rows = [r for r in rows if all(r[c] not in ("", "nan") for c in ("rim_offset_m", "early_rim_offset_m",
                                                                           "entry_angle"))]
        add_landing_miss(rows)
        sets |= {"at release": form + list(EARLY), "ball first 0.3 s": list(EARLY),
                 "landing spot only": ["landing_miss_m"], "full flight": list(FULL)}
    y = np.array([r["label"] == "make" for r in rows], dtype=float)
    base = y.mean()
    ll = lambda q: float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))
    print(f"{len(y)} shots, {int(y.sum())} makes (base rate {base:.0%}); guessing {base:.0%} every shot: "
          f"log loss {ll(np.full_like(y, base)):.3f}\n")
    print(f"{'features':22s} {'AUC':>5s} {'log loss':>9s}   (AUC 0.50 = coin flip)")
    probs = {}
    for name, cols in sets.items():
        X = np.array([[float(r[c]) for c in cols] for r in rows])
        probs[name] = p = cv_probs(X, y)
        print(f"{name:22s} {auc(p, y):5.2f} {ll(np.clip(p, 1e-6, 1 - 1e-6)):9.3f}")

    cols = sets["at release"] if "at release" in sets else form
    X = np.array([[float(r[c]) for c in cols] for r in rows])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    w, _ = fit((X - mu) / sd, y)
    print(f"\nweights, '{'at release' if 'at release' in sets else 'form only'}' model on all shots "
          "(per 1 std; + = more makes):")
    for c, v in sorted(zip(cols, w), key=lambda t: -abs(t[1]))[:8]:
        print(f"  {c:20s} {v:+.2f}")

    dst = Path("out/predictions.csv")
    with dst.open("w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["file", "label", *probs])
        wr.writerows((r["file"], r["label"], *(round(float(probs[k][i]), 3) for k in probs)) for i, r in enumerate(rows))
    print(f"\n-> {dst}")


if __name__ == "__main__":
    main()
