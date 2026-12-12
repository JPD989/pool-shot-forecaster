"""Display helpers for the notebooks: show a function's source, show images, draw fitted lines and labels."""
from __future__ import annotations

import inspect

import cv2
import matplotlib.pyplot as plt
import numpy as np


def show_source(*objs) -> None:
    """Display the source code of library functions (or constants' modules) in the notebook, with
    syntax highlighting, so the maths is read right above the cell that runs it."""
    from IPython.display import Markdown, display
    for obj in objs:
        src = inspect.getsource(obj)
        mod = inspect.getmodule(obj).__name__
        display(Markdown(f"`{mod}.{obj.__name__}`\n```python\n{src}```"))


def show(img: np.ndarray, title: str = "", width: float = 14, ax=None) -> None:
    """Show a BGR (OpenCV) or grey/boolean image with matplotlib, downscaled for display only."""
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if max(img.shape[:2]) > 1920:                       # keep the notebook light
        s = 1920 / max(img.shape[:2])
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    own = ax is None
    if own:
        _, ax = plt.subplots(figsize=(width, width * img.shape[0] / img.shape[1]))
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
    ax.set_title(title)
    ax.axis("off")
    if own:
        plt.tight_layout()
        plt.show()


def crop(img: np.ndarray, centre, half: int = 150) -> np.ndarray:
    """Square crop of side 2*half around a pixel (u, v), clipped to the image."""
    u, v = int(round(centre[0])), int(round(centre[1]))
    h, w = img.shape[:2]
    return img[max(v - half, 0):min(v + half, h), max(u - half, 0):min(u + half, w)]


LINE_COLOURS = {"y0": (0, 0, 255), "xL": (0, 200, 0), "yW": (255, 0, 0), "x0": (0, 200, 255)}  # BGR


def draw_line(img: np.ndarray, line: np.ndarray, colour, thick: int = 3) -> None:
    """Draw the homogeneous line a u + b v + c = 0 across the whole image (in place)."""
    a, b, c = line
    h, w = img.shape[:2]
    if abs(b) > abs(a):            # mostly horizontal: intersect with the left and right borders
        p0, p1 = (0, -c / b), (w, -(a * w + c) / b)
    else:                          # mostly vertical: top and bottom borders
        p0, p1 = (-c / a, 0), (-(b * h + c) / a, h)
    cv2.line(img, tuple(np.int32(np.round(p0))), tuple(np.int32(np.round(p1))), colour, thick, cv2.LINE_AA)


def label(img: np.ndarray, text: str, org, scale: float = 2.0, colour=(255, 255, 255), thick: int = 4) -> None:
    """Text with a black outline, readable on any background (in place)."""
    org = tuple(int(v) for v in org)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def grid_polylines(L: float, W: float, step: float = 0.25, n: int = 60) -> list[np.ndarray]:
    """Table grid lines (m) every `step`, as densely sampled polylines (they curve slightly with
    distortion once projected into the raw frame)."""
    s = np.linspace(0, 1, n)[:, None]
    lines = [np.hstack([np.full_like(s, x), s * W]) for x in np.arange(0, L + 1e-9, step)]
    lines += [np.hstack([s * L, np.full_like(s, y)]) for y in np.arange(0, W + 1e-9, step)]
    return lines


def draw_fit(img: np.ndarray, fit: dict, cam=None, L: float | None = None, W: float | None = None,
             points: bool = True, labels: bool = True) -> np.ndarray:
    """Copy of the frame with a table_fit.fit_table result drawn: nose lines, edge points (black =
    RANSAC outliers), corners C0..C3, and a 25 cm grid on the cloth if cam, L, W are given."""
    from pool import geometry as g
    vis = img.copy()
    if cam is not None and L is not None:
        for xy in grid_polylines(L, W):
            p = g.table_to_pixel(xy, cam, fit["pose"], 0.0)
            cv2.polylines(vis, [np.int32(p)], False, (255, 255, 255), 2, cv2.LINE_AA)
    for name, line in fit["raw_lines"].items():
        draw_line(vis, line, LINE_COLOURS[name])
        if points and name in fit.get("pts", {}):          # a session fit has no edge points
            for pt, ok in zip(fit["pts"][name], fit["inl"][name]):
                cv2.circle(vis, tuple(np.int32(np.round(pt))), 8, LINE_COLOURS[name] if ok else (0, 0, 0), -1)
    for k, (u, v) in enumerate(fit["c_raw"]):
        cv2.circle(vis, (int(u), int(v)), 18, (255, 255, 255), 4)
        if labels:
            label(vis, f"C{k}", (u + 24, v - 24))
    return vis
