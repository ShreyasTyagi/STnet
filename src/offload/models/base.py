"""Common output structures and multi-person target selection for server pose models."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Protocol, Sequence

import numpy as np


@dataclass(frozen=True)
class PoseCandidate:
    """Single detected person mapped into Crazyflie body frame [m, rad]."""

    x: float
    y: float
    z: float
    phi: float
    score: float
    head_mm: tuple[float, float, float]
    lsho_mm: tuple[float, float, float]
    rsho_mm: tuple[float, float, float]


@dataclass(frozen=True)
class PosePrediction:
    """Per-frame server model inference record."""

    detected: bool
    x: float
    y: float
    z: float
    phi: float
    infer_ms: float
    num_detections: int
    score: float
    raw_head_mm: tuple[float, float, float]
    raw_lsho_mm: tuple[float, float, float]
    raw_rsho_mm: tuple[float, float, float]

    @classmethod
    def empty(cls, infer_ms: float) -> "PosePrediction":
        nan3 = (float("nan"), float("nan"), float("nan"))
        return cls(
            detected=False,
            x=float("nan"),
            y=float("nan"),
            z=float("nan"),
            phi=float("nan"),
            infer_ms=float(infer_ms),
            num_detections=0,
            score=0.0,
            raw_head_mm=nan3,
            raw_lsho_mm=nan3,
            raw_rsho_mm=nan3,
        )


def select_target_person(
    candidates: Sequence[PoseCandidate],
    prev_xy: Optional[tuple[float, float]] = None,
    gate_m: float = 1.2,
    min_x_m: float = 0.2,
    max_x_m: float = 6.0,
    max_abs_y_m: float = 4.0,
) -> Optional[PoseCandidate]:
    """Select the tracked subject among plausible indoor candidates (handles clutter and Clip 3 crossing)."""
    plausible = [
        c
        for c in candidates
        if math.isfinite(c.x)
        and math.isfinite(c.y)
        and min_x_m <= c.x <= max_x_m
        and abs(c.y) <= max_abs_y_m
    ]
    if not plausible:
        return None
    if len(plausible) == 1:
        return plausible[0]

    if prev_xy is not None and math.isfinite(prev_xy[0]) and math.isfinite(prev_xy[1]):
        px, py = prev_xy
        in_gate = [
            (math.hypot(c.x - px, c.y - py), -c.score, c)
            for c in plausible
            if math.hypot(c.x - px, c.y - py) <= gate_m
        ]
        if in_gate:
            in_gate.sort(key=lambda item: (item[0], item[1]))
            return in_gate[0][2]

    # On initialization or after track loss: prefer higher score, break ties by closer to optical axis.
    ranked = sorted(
        plausible,
        key=lambda c: (-round(c.score, 2), abs(c.y), c.x),
    )
    return ranked[0]


class PoseEstimator(Protocol):
    """Protocol implemented by all offline server pose estimation backends."""

    name: str

    def predict(
        self,
        frame_gray: np.ndarray,
        K: np.ndarray,
        prev_xy: Optional[tuple[float, float]] = None,
    ) -> PosePrediction:
        ...
