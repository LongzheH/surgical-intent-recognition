"""Closed-loop sensing → intent recognition → robot control.

Offline demo (no hardware) – replays a recorded trial through the full stack
with a kinematic mock robot and saves a timeline figure::

    python scripts/run_realtime.py --ckpt checkpoints/dualbranch_fusion_fold0.pt \
        --sensor replay --replay data/raw/session2/Z-/labeled_20250326161034_data.csv --robot mock

On the real platform::

    python scripts/run_realtime.py --ckpt <model.pt> --sensor serial --port COM4 \
        --robot diana --diana-api <path/to/DianaApi/bin> --mode 1
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from surgintent.constants import CLASS_NAMES  # noqa: E402
from surgintent.control import ControllerConfig, DianaRobot, IntentController, MockRobot  # noqa: E402
from surgintent.hardware import ReplayFTSensor, SerialFTSensor, UdpFTSensor  # noqa: E402
from surgintent.inference import StreamingIntentPredictor, ZeroOffsetCalibrator  # noqa: E402
from surgintent.postprocess import STATE_TO_COARSE  # noqa: E402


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
    ap.add_argument("--sensor", choices=["replay", "serial", "udp"], default="replay")
    ap.add_argument("--replay", default="data/raw/session2/Z-/labeled_20250326161034_data.csv")
    ap.add_argument("--port", default="COM4")
    ap.add_argument("--robot", choices=["mock", "diana"], default="mock")
    ap.add_argument("--diana-ip", default="192.168.10.75")
    ap.add_argument("--diana-api", default=None)
    ap.add_argument("--mode", type=int, default=1)
    ap.add_argument("--decision-every", type=int, default=1, help="run the network every k packets")
    ap.add_argument("--calib", type=int, default=0, help="zero-offset samples (use 1000 on hardware)")
    ap.add_argument("--out", default="results/realtime_demo")
    a = ap.parse_args()

    sensor = {"replay": lambda: ReplayFTSensor(resolve_replay(a.replay, "data/synthetic/session2/Z-/synthetic_0.csv")), "serial": lambda: SerialFTSensor(a.port),
              "udp": UdpFTSensor}[a.sensor]()
    robot = MockRobot() if a.robot == "mock" else DianaRobot(a.diana_ip, a.diana_api)
    predictor = StreamingIntentPredictor(str(ROOT / a.ckpt) if not Path(a.ckpt).is_absolute() else a.ckpt,
                                         decision_every=a.decision_every)
    controller = IntentController(robot, ControllerConfig(mode=a.mode))
    calib = ZeroOffsetCalibrator(a.calib) if a.calib else None

    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows, lat = [], []
    sensor.start()
    print("running... Ctrl+C to stop", flush=True)
    try:
        while True:
            try:
                samples = sensor.read()
            except StopIteration:
                break
            for s in samples:
                if calib is not None:
                    s = calib(s)
                    if s is None:
                        continue
                r = predictor.update(s)
                if isinstance(robot, MockRobot):
                    robot.step()
                if r is None:
                    continue
                cmd = controller(r.state)
                lat.append(r.latency_ms)
                rows.append([*s[:3], r.label, int(r.state), int(cmd), *robot.tcp_pose()[:3]])
            if a.sensor != "replay":
                time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        robot.stop()
        sensor.stop()

    rows = np.array(rows, dtype=float)
    with open(out / "log.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Fx", "Fy", "Fz", "coarse", "state", "command", "tcp_x", "tcp_y", "tcp_z"])
        w.writerows(rows.tolist())
    lat = np.array(lat)
    print(f"{len(lat)} predictions | latency p50 {np.median(lat):.3f} ms  p99 {np.percentile(lat, 99):.3f} ms "
          f"| robot commands issued: {controller.commands}")

    if a.sensor == "replay" and sensor.labels is not None:
        _plot(rows, sensor.labels, predictor.window, out / "timeline.png")
        print("figure ->", out / "timeline.png")


def _plot(rows, labels, window, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(rows)) + window - 1
    true = labels[t]
    cmd = np.vectorize(lambda s: STATE_TO_COARSE[s])(rows[:, 5].astype(int))
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
    for i, n in enumerate(["Fx", "Fy", "Fz"]):
        ax[0].plot(t, rows[:, i], lw=1, label=n)
    ax[0].axhline(0.5, ls=":", c="gray"), ax[0].axhline(-0.5, ls=":", c="gray")
    ax[0].set_ylabel("force (N)"), ax[0].legend(loc="upper right", ncol=3)
    ax[1].step(t, true, where="post", lw=2, c="0.6", label="ground truth")
    ax[1].step(t, rows[:, 3], where="post", lw=1, label="model (raw)")
    ax[1].step(t, cmd, where="post", lw=1.2, label="robot command")
    ax[1].set_yticks(range(7), CLASS_NAMES), ax[1].legend(loc="upper right", ncol=3)
    disp = rows[:, 6:9] - rows[0, 6:9]
    for i, n in enumerate("xyz"):
        ax[2].plot(t, disp[:, i] * 1000, label=f"tcp {n}")
    ax[2].set_ylabel("TCP disp. (mm)"), ax[2].set_xlabel("frame (≈ms)"), ax[2].legend(loc="upper left", ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
