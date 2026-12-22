"""Sharpness, haze, smooth areas, and where in the picture the sharp subject is."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .photo import Photo

VERSION = 1
LEVELS = 6
FLOOR = -10.0  # darker differences are noise
BLOCKS = 32  # the sharpness map is this many blocks along the long edge
SMOOTH = 0.03  # average difference in stops below which a block counts as smooth


@dataclass
class Maps:
    sharp: np.ndarray  # fine detail per block
    subject: np.ndarray  # weight per block: 1 is the sharpest
    sky: np.ndarray  # smooth blocks that hang together with the top edge


def finest(stops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The smallest detail, and what is left without it."""
    down = cv2.pyrDown(stops)
    return stops - cv2.pyrUp(down, dstsize=stops.shape[1::-1]), down


def block_size(shape) -> tuple[int, int]:
    height, width = shape[:2]
    scale = BLOCKS / max(height, width)
    return max(2, round(width * scale)), max(2, round(height * scale))


def maps(photo: Photo) -> Maps:
    stops = np.maximum(photo.stops, FLOOR)
    fine, _ = finest(stops)
    size = block_size(stops.shape)
    sharp = cv2.resize(np.abs(fine), size, interpolation=cv2.INTER_AREA)
    above = np.maximum(sharp - np.percentile(sharp, 75), 0)
    subject = above / max(float(above.max()), 1e-6)
    count, labels = cv2.connectedComponents((sharp < SMOOTH).astype(np.uint8), connectivity=4)
    touching = [label for label in np.unique(labels[0]) if label]
    return Maps(sharp, subject, np.isin(labels, touching))


def haze(photo: Photo) -> np.ndarray:
    """Haze hides the darkest colour of every small area. Share of the brightest light."""
    darkest = np.maximum(photo.small.min(axis=2), 0)
    darkest = cv2.erode(darkest, np.ones((15, 15), np.uint8))
    top = max(2.0 ** (photo.share(99) - photo.lift), 1e-4)
    return darkest / top


def measure(photo: Photo) -> dict:
    result = {}
    level = np.maximum(photo.stops, FLOOR)
    for number in range(LEVELS):
        if min(level.shape) < 4:
            result[f"detail_{number}"] = result[f"detail_{number}_strong"] = None
            continue
        fine, level = finest(level)
        fine = np.abs(fine)
        result[f"detail_{number}"] = float(fine.mean())
        result[f"detail_{number}_strong"] = float(np.percentile(fine, 95))

    found = maps(photo)
    sharp, rows, columns = found.sharp, *found.sharp.shape
    middle, top = np.percentile(sharp, (50, 95))
    result["sharp_middle"], result["sharp_top"] = middle, top
    # A big difference: sharp subject, blurred background.
    result["sharp_ratio"] = float(np.log2((top + 1e-3) / (middle + 1e-3)))
    total = float(found.subject.sum())
    y, x = np.mgrid[0:rows, 0:columns]
    if total > 0:
        cx = float((x * found.subject).sum() / total)
        cy = float((y * found.subject).sum() / total)
        away = (((x - cx) ** 2 + (y - cy) ** 2) * found.subject).sum() / total
        result["subject_x"], result["subject_y"] = (cx + 0.5) / columns, (cy + 0.5) / rows
        result["subject_spread"] = float(np.sqrt(away)) / max(rows, columns)
    else:
        result["subject_x"] = result["subject_y"] = result["subject_spread"] = None
    result["subject_share"] = float((found.subject > 0.25).mean())

    smooth = sharp < SMOOTH
    result["smooth_share"] = float(smooth.mean())
    result["smooth_top"] = float(smooth[: rows // 2].mean())
    result["smooth_bottom"] = float(smooth[rows // 2:].mean())
    result["grain"] = float(np.median(sharp[smooth])) if smooth.any() else None

    sky = found.sky
    result["sky_share"] = float(sky.mean())
    size = (columns, rows)
    blocks = {
        "stops": cv2.resize(photo.stops, size, interpolation=cv2.INTER_AREA),
        "red": cv2.resize(photo.tint[:, :, 0], size, interpolation=cv2.INTER_AREA),
        "yellow": cv2.resize(photo.tint[:, :, 1], size, interpolation=cv2.INTER_AREA),
    }
    for name, values in blocks.items():
        result[f"sky_{name}"] = float(values[sky].mean()) if sky.any() else None
        rest = values[~sky]
        result[f"below_sky_{name}"] = float(rest.mean()) if sky.any() and rest.size else None

    veil = haze(photo)
    for share in (10, 50, 90):
        result[f"haze_p{share}"] = float(np.percentile(veil, share))
    result["haze_top"] = float(veil[: max(1, len(veil) // 3)].mean())
    return result
