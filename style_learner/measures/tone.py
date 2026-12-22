"""Brightness and contrast, in stops below Lightroom's white."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from .photo import LOWEST, STEPS, Photo
from .shot import scene_light

VERSION = 1
SHARES = (0.1, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9)
FIRST, LAST = -12, 1  # shares are counted per stop between these
CENTRES = LOWEST + (np.arange(STEPS) + 0.5) / 100


def two_groups(counts: np.ndarray) -> tuple[float, float]:
    """Splits the photo into a dark and a bright part, as well as possible.

    Says how far apart they are and how much is bright. Against the light, the two are
    far apart.
    """
    total, weight = counts.sum(), np.cumsum(counts)
    sums = np.cumsum(counts * CENTRES)
    inside = (weight > 0) & (weight < total)
    if not inside.any():
        return 0.0, 0.0
    weight, part = weight[inside], sums[inside]
    apart = (sums[-1] - part) / (total - weight) - part / weight
    best = int(np.argmax(weight * (total - weight) * apart**2))
    return float(apart[best]), float((total - weight[best]) / total)


@lru_cache(maxsize=8)
def centre_weight(height: int, width: int) -> np.ndarray:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    return np.exp(-(((x / width - 0.5) / 0.25) ** 2 + ((y / height - 0.5) / 0.25) ** 2) / 2)


def measure(photo: Photo) -> dict:
    stops, counts = photo.stops, photo.counts.astype(np.float64)
    total = counts.sum()
    shares = {share: photo.share(share) for share in SHARES}
    result = {f"p{str(share).replace('.', '_')}": v for share, v in shares.items()}
    mean = float((counts * CENTRES).sum() / total)
    spread = float(np.sqrt((counts * (CENTRES - mean) ** 2).sum() / total))
    result["mean"], result["spread"] = mean, spread
    result["lopsided"] = float((counts * ((CENTRES - mean) / max(spread, 1e-3)) ** 3).sum() / total)
    result["contrast_middle"] = shares[75] - shares[25]
    result["contrast_most"] = shares[95] - shares[5]
    result["contrast_all"] = shares[99.9] - shares[0.1]
    result["apart"], result["bright_share"] = two_groups(counts)

    per_stop = np.add.reduceat(counts, np.arange(0, STEPS, 100)) / total  # one number per stop
    first, last = int(FIRST - LOWEST), int(LAST - LOWEST)
    per_stop[first] += per_stop[:first].sum()
    per_stop[last] += per_stop[last + 1:].sum()
    for number in range(first, last + 1):
        name = f"share_{int(LOWEST) + number}".replace("-", "m")
        result[name] = per_stop[number]

    names = ("red", "green", "blue")
    for channel, name in enumerate(names):
        result[f"full_{name}"] = float(photo.full[:, :, channel].mean())
    result["full_any"] = float(photo.full.any(axis=2).mean())
    result["full_all"] = float(photo.full.all(axis=2).mean())
    sensor = cv2.resize(photo.sensor, photo.small.shape[1::-1], interpolation=cv2.INTER_AREA)
    for channel, name in enumerate(names):
        top = np.percentile(sensor[:, :, channel], 99.5)
        result[f"room_{name}"] = float(-np.log2(max(top, 1e-4)))

    small = photo.small_stops
    height, width = small.shape
    centre = centre_weight(height, width)
    inside = float((small * centre).sum() / centre.sum())
    outside = float((small * (1 - centre)).sum() / (1 - centre).sum())
    result["centre"], result["centre_more"] = inside, inside - outside
    third = max(1, height // 3)
    result["top_more"] = float(small[:third].mean() - small[-third:].mean())
    side = max(1, width // 3)
    result["sides_differ"] = float(abs(small[:, :side].mean() - small[:, -side:].mean()))

    # Is the bright part spread out (a light sky) or small (lamps, reflections)?
    tiny = cv2.resize(stops, (24, 24), interpolation=cv2.INTER_AREA)
    result["tiny_max"], result["tiny_min"] = float(tiny.max()), float(tiny.min())

    scene = scene_light(photo.dump)
    result["scene"] = None if scene is None else scene + shares[50] - photo.lift
    return result
