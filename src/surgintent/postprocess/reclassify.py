"""Physics-guided re-classification (stage 2 of the recognition pipeline).

The network outputs a coarse 7-way direction. Stage 2 combines it with the
measured force vector to produce a 12-state, control-oriented intent:
STOP / ABNORMAL / {X,Y}±{small,large} drag / drill-in / drill-out.
A direction-consistency check (angle between force and predicted axis)
rejects predictions that contradict the measured force.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from ..constants import CLASS_UNIT_VECTORS, STOP


class State(IntEnum):
    STOP = 0
    ABNORMAL = 1
    X_POS_SMALL = 2
    X_NEG_SMALL = 3
    X_POS_LARGE = 4
    X_NEG_LARGE = 5
    Y_POS_SMALL = 6
    Y_NEG_SMALL = 7
    Y_POS_LARGE = 8
    Y_NEG_LARGE = 9
    DRILL_IN = 10   # Z-
    DRILL_OUT = 11  # Z+


STATE_NAMES_ZH = {
    State.STOP: "停止", State.ABNORMAL: "异常",
    State.X_POS_SMALL: "X轴正向小力拖动", State.X_NEG_SMALL: "X轴负向小力拖动",
    State.X_POS_LARGE: "X轴正向大力拖动", State.X_NEG_LARGE: "X轴负向大力拖动",
    State.Y_POS_SMALL: "Y轴正向小力拖动", State.Y_NEG_SMALL: "Y轴负向小力拖动",
    State.Y_POS_LARGE: "Y轴正向大力拖动", State.Y_NEG_LARGE: "Y轴负向大力拖动",
    State.DRILL_IN: "进钻", State.DRILL_OUT: "退钻",
}

# coarse label -> (small, large) state
_DRAG = {2: (State.X_POS_SMALL, State.X_POS_LARGE), 1: (State.X_NEG_SMALL, State.X_NEG_LARGE),
         4: (State.Y_POS_SMALL, State.Y_POS_LARGE), 3: (State.Y_NEG_SMALL, State.Y_NEG_LARGE),
         5: (State.DRILL_IN, State.DRILL_IN), 6: (State.DRILL_OUT, State.DRILL_OUT)}
# fine state -> coarse label (for comparable 7-class evaluation)
STATE_TO_COARSE = {State.STOP: 0, State.ABNORMAL: 0, **{s: c for c, ss in _DRAG.items() for s in ss}}


@dataclass
class ReclassifyConfig:
    low: float = 0.5          # N, below -> no deliberate action
    high: float = 3.0         # N, small/large drag boundary
    max_force: float = 15.0   # N, above -> abnormal (safety)
    max_angle_deg: float = 75.0  # allowed deviation between force vector and predicted axis


def reclassify(coarse: int, f_xyz, cfg: ReclassifyConfig = ReclassifyConfig()) -> State:
    f = np.asarray(f_xyz, dtype=float)[:3]
    mag = float(np.linalg.norm(f))
    if coarse == STOP:
        return State.STOP if mag < cfg.low else State.ABNORMAL
    if mag > cfg.max_force:
        return State.ABNORMAL
    if mag < 1e-9:
        return State.ABNORMAL
    cos = float(np.dot(f / mag, CLASS_UNIT_VECTORS[coarse]))
    if np.degrees(np.arccos(np.clip(cos, -1, 1))) > cfg.max_angle_deg:
        return State.ABNORMAL
    small, large = _DRAG[coarse]
    return large if mag > cfg.high else small


class AbnormalVoter:
    """Report ABNORMAL only if the last ``n`` states were all abnormal; otherwise
    hold the last non-abnormal state."""

    def __init__(self, n: int = 10):
        self.n, self.buf, self.last_ok = n, [], State.STOP

    def __call__(self, s: State) -> State:
        self.buf = (self.buf + [s])[-self.n:]
        if s != State.ABNORMAL:
            self.last_ok = s
        if len(self.buf) == self.n and all(b == State.ABNORMAL for b in self.buf):
            return State.ABNORMAL
        return self.last_ok


def reclassify_sequence(coarse: np.ndarray, forces: np.ndarray, cfg: ReclassifyConfig = ReclassifyConfig(),
                        vote_n: int = 10) -> np.ndarray:
    voter = AbnormalVoter(vote_n)
    return np.array([voter(reclassify(int(c), f, cfg)) for c, f in zip(coarse, forces)], dtype=np.int64)
