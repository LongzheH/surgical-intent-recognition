"""Map recognised intent states to robot motion commands.

Mode 1 (translation): the TCP follows the recognised drag direction.
Mode 2 (orientation): lateral X/Y drags rotate the tool, Z keeps drilling in/out.
A command is only issued after ``debounce`` identical consecutive states; any
STOP / ABNORMAL immediately stops the arm (fail-safe).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..postprocess import Debouncer, State
from .robot import Robot

_TRANSLATE = {
    State.X_POS_SMALL: ("X", 1), State.X_POS_LARGE: ("X", 1),
    State.X_NEG_SMALL: ("X", -1), State.X_NEG_LARGE: ("X", -1),
    State.Y_POS_SMALL: ("Y", 1), State.Y_POS_LARGE: ("Y", 1),
    State.Y_NEG_SMALL: ("Y", -1), State.Y_NEG_LARGE: ("Y", -1),
    State.DRILL_IN: ("Z", -1), State.DRILL_OUT: ("Z", 1),
}
# lateral force -> rotation about the orthogonal axis
_ROTATE = {("X", 1): ("Y", 1), ("X", -1): ("Y", -1), ("Y", 1): ("X", -1), ("Y", -1): ("X", 1)}
_LARGE = {State.X_POS_LARGE, State.X_NEG_LARGE, State.Y_POS_LARGE, State.Y_NEG_LARGE}


@dataclass
class ControllerConfig:
    mode: int = 1
    debounce: int = 5
    vel_small: float = 0.05   # m/s
    vel_large: float = 0.10
    acc: float = 0.1
    rot_vel: float = 0.1      # rad/s
    rot_acc: float = 0.2


class IntentController:
    def __init__(self, robot: Robot, cfg: ControllerConfig = ControllerConfig()):
        self.robot, self.cfg = robot, cfg
        self.debouncer = Debouncer(cfg.debounce, int(State.STOP))
        self.active: State = State.STOP
        self.commands = 0

    def __call__(self, state: State) -> State:
        s = State(self.debouncer(int(state)))
        if s == self.active:
            return s
        self.active = s
        self.commands += 1
        if s not in _TRANSLATE:
            self.robot.stop()
            return s
        axis, sign = _TRANSLATE[s]
        if self.cfg.mode == 2 and axis in ("X", "Y"):
            raxis, rsign = _ROTATE[(axis, sign)]
            self.robot.rotate_tcp(raxis, rsign, self.cfg.rot_vel, self.cfg.rot_acc)
        else:
            vel = self.cfg.vel_large if s in _LARGE else self.cfg.vel_small
            self.robot.move_tcp(axis, sign, vel, self.cfg.acc)
        return s
