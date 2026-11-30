"""Robot abstraction: the real Diana 7 Med arm or a kinematic mock for offline demos."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Protocol

import numpy as np

AXES = {"X": 0, "Y": 1, "Z": 2}


class Robot(Protocol):
    def move_tcp(self, axis: str, sign: int, vel: float, acc: float) -> None: ...
    def rotate_tcp(self, axis: str, sign: int, vel: float, acc: float) -> None: ...
    def servo_pose(self, pose: np.ndarray) -> None: ...
    def stop(self) -> None: ...
    def tcp_pose(self) -> np.ndarray: ...


class MockRobot:
    """Integrates commanded TCP velocities; lets the whole pipeline run without hardware."""

    def __init__(self, dt: float = 1e-3, pose=(0.5, 0.0, 0.4, 0.0, 0.0, 0.0)):
        self.dt, self.pose, self.vel = dt, np.array(pose, dtype=float), np.zeros(6)
        self.log: list[np.ndarray] = []

    def move_tcp(self, axis, sign, vel, acc):
        self.vel[:] = 0
        self.vel[AXES[axis]] = sign * vel

    def rotate_tcp(self, axis, sign, vel, acc):
        self.vel[:] = 0
        self.vel[3 + AXES[axis]] = sign * vel

    def servo_pose(self, pose):
        self.vel[:] = 0
        self.pose = np.asarray(pose, dtype=float).copy()

    def stop(self):
        self.vel[:] = 0

    def step(self):
        self.pose = self.pose + self.vel * self.dt
        self.log.append(self.pose.copy())

    def tcp_pose(self):
        return self.pose.copy()


class DianaRobot:
    """Thin wrapper over the vendor ``DianaApi`` (Windows DLL + Python binding)."""

    def __init__(self, ip: str = "192.168.10.75", api_dir: str | None = None):
        if api_dir:
            sys.path.insert(0, str(Path(api_dir)))
        import DianaApi  # vendor SDK, not redistributed

        self.api = DianaApi
        if not DianaApi.initSrv((ip, 0, 0, 0, 0, 0)):
            raise RuntimeError("DianaApi.initSrv failed")
        e = DianaApi.tcp_direction_e
        self._dir = {("X", 1): e.T_MOVE_X_UP, ("X", -1): e.T_MOVE_X_DOWN,
                     ("Y", 1): e.T_MOVE_Y_UP, ("Y", -1): e.T_MOVE_Y_DOWN,
                     ("Z", 1): e.T_MOVE_Z_UP, ("Z", -1): e.T_MOVE_Z_DOWN}

    def move_tcp(self, axis, sign, vel, acc):
        self.api.moveTCP(self._dir[(axis, sign)], vel, acc)

    def rotate_tcp(self, axis, sign, vel, acc):
        self.api.rotationTCP(self._dir[(axis, sign)], vel, acc)

    def servo_pose(self, pose, t=0.01, ah_t=0.1, gain=100, scale=0.8):  # tuned on the Diana 7 Med
        self.api.servoL_ex(list(pose), t=t, ah_t=ah_t, gain=gain, scale=scale)

    def stop(self):
        self.api.stop()

    def tcp_pose(self):
        p = [0.0] * 6
        self.api.getTcpPos(p)
        return np.array(p)
