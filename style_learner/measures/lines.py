"""Straight lines in the picture, and how crooked they are.

The picture is first made straight, because a lens bends lines. Then every straight
line is found. Lines that are nearly level or nearly upright say how much the photo
has to be turned. Every tilt is given as the angle Lightroom would need to show.
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from . import opcodes
from .photo import Photo
from .shot import lean
from ..exiftool import plain_number

VERSION = 1
SHORTEST = 0.025  # of the long edge
REACH = 12.0  # degrees; lines more crooked than this say nothing about the tilt
MOST = 8.0  # the largest tilt that is looked for
GRID = np.arange(-MOST, MOST + 0.05, 0.1, dtype=np.float32)
WIDTH = 0.4  # degrees; how exactly lines must agree
# Looking up or down makes upright lines lean towards each other: degrees per long edge.
CONVERGE = np.arange(-30, 30.1, 3.0, dtype=np.float32)
# Small tilts are much more likely than large ones, and more so if the camera's own
# level says where to look.
LIKELY, LIKELY_LEVEL, LIKELY_CONVERGE = 2.5, 1.5, 25.0
LEVEL_PART = 0.25  # how much level lines count beside upright ones
TABLE = 1024


def bending(photo: Photo):
    """How far out (r, 1 is the corner) a straight picture must look, or None.

    The file's own data comes first: that is what Lightroom uses.
    """
    terms = opcodes.bend(photo.corrections)
    if terms:
        k0, k1, k2, k3 = terms
        return lambda r: k0 + r**2 * (k1 + r**2 * (k2 + r**2 * k3))
    own = [plain_number(photo.dump, f"RadialDistortionCoefficient{i}") for i in (1, 2, 3)]
    if all(v is not None for v in own) and any(own):
        # Found by comparing with the corrections Lightroom wrote into denoised DNGs.
        return lambda r: 1 + r**2 * (own[2] + r * (own[1] + r * own[0]))
    known = photo.lens.get("distortion")
    if not known or photo.image is None:
        return None
    height, width = photo.image.shape[:2]
    short = min(height, width) / float(np.hypot(height, width))  # lensfun's 1 is the short side
    crop = photo.lens.get("crop") or photo.camera.crop
    scale = (photo.lens["lens"]["crop"] / crop) / short
    terms = [*known["terms"], 0.0, 0.0, 0.0]
    if "PTLENS" in known["model"]:
        a, b, c = terms[:3]
        return lambda r: ((a * r * scale + b) * r * scale + c) * r * scale + 1 - a - b - c
    if "POLY3" in known["model"]:
        return lambda r: 1 - terms[0] + terms[0] * (r * scale) ** 2
    if "POLY5" in known["model"]:
        return lambda r: 1 + terms[0] * (r * scale) ** 2 + terms[1] * (r * scale) ** 4
    return None


@lru_cache(maxsize=8)
def _places(height: int, width: int):
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    x, y = x - (width - 1) / 2, y - (height - 1) / 2
    corner = np.hypot((width - 1) / 2, (height - 1) / 2)
    radius = np.sqrt(x * x + y * y) / corner * (TABLE - 1)
    return x, y, np.minimum(np.rint(radius), TABLE - 1).astype(np.int32)


def straight(grey: np.ndarray, bend) -> np.ndarray:
    """The picture as an ideal lens would have drawn it."""
    if bend is None:
        return grey
    factors = np.array([bend(r) for r in np.linspace(0, 1, TABLE)], float)
    largest = factors.max()
    if not (np.isfinite(largest) and 0.5 < largest < 2 and np.ptp(factors) < 0.5):
        return grey  # not a lens correction that can be right
    height, width = grey.shape[:2]
    x, y, step = _places(height, width)
    # A little closer, so that no empty border comes into the picture.
    factor = np.take((factors / largest).astype(np.float32), step)
    return cv2.remap(grey, x * factor + np.float32((width - 1) / 2),
                     y * factor + np.float32((height - 1) / 2),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def picture(photo: Photo) -> np.ndarray:
    """Grey, as on a screen, and as bright as needed."""
    top = np.float32(max(photo.share(98), -13 + photo.lift))
    shown = np.exp2(np.minimum(photo.stops - top, 0) / np.float32(2.2)) * 255
    return straight(shown.astype(np.uint8), bending(photo))


def segments(grey: np.ndarray) -> np.ndarray:
    """Straight lines: x1, y1, x2, y2, as parts of the long edge, from the middle."""
    found = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(grey)[0]
    if found is None:
        return np.zeros((0, 4), np.float32)
    height, width = grey.shape
    found = found.reshape(-1, 4) - np.array([width, height, width, height]) / 2
    found = found / max(height, width)
    length = np.hypot(found[:, 2] - found[:, 0], found[:, 3] - found[:, 1])
    return found[length >= SHORTEST].astype(np.float32)


def near(lines: np.ndarray, upright: bool):
    """Tilt, length and place (left to right) of the lines that are nearly upright or level."""
    dx, dy = lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]
    angle = (np.degrees(np.arctan2(dy, dx)) + 90) % 180 - 90  # plus goes down to the right
    if upright:
        angle = np.where(angle > 0, angle - 90, angle + 90)
    close = np.abs(angle) <= REACH
    # A photo that leans to the right needs a minus angle in Lightroom.
    return (-angle[close], np.hypot(dx, dy)[close], ((lines[:, 0] + lines[:, 2]) / 2)[close])


def density(tilt: np.ndarray, length: np.ndarray) -> np.ndarray:
    """For every possible tilt: how much line there is that agrees with it."""
    if not len(tilt):
        return np.zeros(len(GRID), np.float32)
    return np.exp(-(((GRID[:, None] - tilt[None, :]) / WIDTH) ** 2) / 2) @ length


def bell(values: np.ndarray, middle: float, width: float) -> np.ndarray:
    return np.exp(-(((values - middle) / width) ** 2) / 2)


def highest(agree: np.ndarray, likely: np.ndarray) -> tuple[float | None, float]:
    """The best tilt, and how much line agrees with it."""
    both = agree * likely
    best = int(np.argmax(both))
    return (float(GRID[best]), float(agree[best])) if both[best] > 1e-4 else (None, 0.0)


def second(agree: np.ndarray, first: float | None) -> tuple[float | None, float]:
    """The best other tilt, at least 1 degree away from the first."""
    if first is None:
        return None, 0.0
    return highest(np.where(np.abs(GRID - first) >= 1, agree, 0), np.ones_like(GRID))


def longest(tilt: np.ndarray, length: np.ndarray) -> tuple[float | None, float]:
    if not len(tilt):
        return None, 0.0
    best = int(np.argmax(length))
    return float(tilt[best]), float(length[best])


def measure(photo: Photo) -> dict:
    return from_lines(segments(picture(photo)), lean(photo))


def from_lines(lines: np.ndarray, level: float | None) -> dict:
    """level: how crooked the camera says it was held, if it says so."""
    if level is not None and abs(level) > MOST:
        level = None  # held like that on purpose
    length_all = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1])
    result = {"count": len(lines), "length": float(length_all.sum())}
    up, up_length, up_place = near(lines, True)
    flat, flat_length, _ = near(lines, False)
    result["upright_length"], result["level_length"] = up_length.sum(), flat_length.sum()

    likely = {"": bell(GRID, 0, LIKELY)}
    likely["_by_camera"] = likely[""] if level is None else bell(GRID, level, LIKELY_LEVEL)
    agree_up, agree_flat = density(up, up_length), density(flat, flat_length)
    # Upright lines may also lean towards each other. Each amount of that is tried.
    leaning = np.stack([density(up + part * up_place, up_length) for part in CONVERGE])
    leaning *= bell(CONVERGE, 0, LIKELY_CONVERGE)[:, None]

    for name, chance in likely.items():
        result[f"upright{name}"], result[f"upright{name}_agree"] = highest(agree_up, chance)
        result[f"level{name}"], result[f"level{name}_agree"] = highest(agree_flat, chance)
        result[f"both{name}"], result[f"both{name}_agree"] = highest(
            agree_up + LEVEL_PART * agree_flat, chance)
        row, column = np.unravel_index(np.argmax(leaning * chance), leaning.shape)
        some = leaning[row, column] > 1e-4
        result[f"leaning{name}"] = float(GRID[column]) if some else None
        result[f"leaning{name}_agree"] = float(leaning[row, column])
        result[f"leaning{name}_amount"] = float(CONVERGE[row]) if some else None
    result["upright_second"], result["upright_second_agree"] = second(
        agree_up, result["upright"])
    result["level_second"], result["level_second_agree"] = second(agree_flat, result["level"])
    result["upright_longest"], result["upright_longest_length"] = longest(up, up_length)
    result["level_longest"], result["level_longest_length"] = longest(flat, flat_length)
    for name in ("leaning", "level"):
        tilt = result[f"{name}_by_camera"]
        result[f"{name}_from_camera"] = (
            tilt - level if tilt is not None and level is not None else None)
    return result
