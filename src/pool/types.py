"""Shared data types: the contract between detection, geometry and tracking."""
from __future__ import annotations

from dataclasses import dataclass

EASY_CLASSES = ("cue", "black", "red", "yellow")
HARD_CLASSES = ("cue",) + tuple(str(i) for i in range(1, 16))  # "8" is the black ball

DETECTION_CSV_COLUMNS = ("frame", "t", "cls", "u", "v", "r_px", "score")


@dataclass
class Detection:
    frame: int      # frame index in the video
    t: float        # time in seconds
    cls: str        # one of EASY_CLASSES or HARD_CLASSES
    u: float        # x in the RAW (distorted) image, pixels, to the right
    v: float        # y in the RAW (distorted) image, pixels, downwards
    r_px: float     # apparent radius in pixels
    score: float = 1.0
