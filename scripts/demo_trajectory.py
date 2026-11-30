"""Offline demo of force-guided trajectory following on the mock robot.

A recorded X+ drag trial is replayed; the servo target only advances along a
B-spline path while the tangential force exceeds the push threshold and the
recognised intent is a valid drag (not STOP / ABNORMAL).

    python scripts/demo_trajectory.py --ckpt checkpoints/dualbranch_fusion_fold0.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgintent.control import FollowerConfig, ForceGuidedFollower, plan_bspline_path  # noqa: E402
from surgintent.hardware import ReplayFTSensor  # noqa: E402
from surgintent.inference import StreamingIntentPredictor  # noqa: E402
from surgintent.postprocess import State  # noqa: E402


def resolve_replay(path: str, synthetic: str) -> Path:
    """Use the real recording if present, else fall back to the synthetic dataset."""
    p = ROOT / path
    if p.exists():
        return p
    q = ROOT / synthetic
    if not q.exists():
        raise SystemExit(f"{p} not found (real data is not public). Run: python scripts/make_synthetic_data.py")
    print(f"[info] {path} not available, replaying synthetic recording {synthetic}")
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--replay", default="data/raw/session2/X+/labeled_20250322161427_data.csv")
    ap.add_argument("--out", default="results/trajectory_demo.png")
    a = ap.parse_args()

    # planned path: start, two via points, goal (m) – mostly along +X
    wps = np.array([[0.50, 0.00, 0.40], [0.54, -0.006, 0.400], [0.58, -0.010, 0.395], [0.62, -0.008, 0.390]])
    path = plan_bspline_path(wps, n=600)
    follower = ForceGuidedFollower(path, FollowerConfig(push_threshold=1.0, smooth_alpha=0.8))
    pred = StreamingIntentPredictor(str(ROOT / a.ckpt))

    executed, gated = [], 0
    for s in ReplayFTSensor(resolve_replay(a.replay, "data/synthetic/session2/X+/synthetic_0.csv")):
        r = pred.update(s)
        if r is None:
            continue
        ok = r.state not in (State.STOP, State.ABNORMAL)
        gated += not ok
        executed.append(follower(s[:3], allowed=ok))
    executed = np.array(executed)
    err = follower.tracking_error(executed) * 1000
    print(f"progress {follower.idx / (len(path) - 1):.0%} | tracking error mean {err.mean():.3f} mm, "
          f"max {err.max():.3f} mm | frames gated by intent: {gated}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(*path.T, c="0.6", lw=3, label="planned B-spline")
    ax.plot(*executed.T, c="C3", lw=1.2, label="executed (servo target)")
    ax.scatter(*wps.T, c="k", s=20, label="way-points")
    ax.set_xlabel("x (m)"), ax.set_ylabel("y (m)"), ax.set_zlabel("z (m)"), ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / a.out, dpi=150)
    print("figure ->", ROOT / a.out)


if __name__ == "__main__":
    main()
