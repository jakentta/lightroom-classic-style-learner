"""White balance, colour casts and how strong the colours are."""

from __future__ import annotations

import cv2
import numpy as np

from . import balance
from .photo import Photo, oklab

VERSION = 1
NAMES = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
# The pure colours that Lightroom's Color Mixer names, as red, green, blue.
_PURE = ((1, 0, 0), (1, 0.21, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1),
         (0.21, 0, 1), (1, 0, 1))
GREY = 0.05  # weaker than this is grey
CLEAR = 0.15  # stronger than this is a clear colour


def _centres() -> np.ndarray:
    lab = oklab(np.array([_PURE], np.float32))[0]
    return np.sort(np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360)


CENTRES = _centres()


def belongs(hue: np.ndarray) -> np.ndarray:
    """How much each hue belongs to each of the 8 colours. Adds up to 1."""
    edges = np.concatenate([CENTRES, [CENTRES[0] + 360]])
    hue = (hue - CENTRES[0]) % 360 + CENTRES[0]
    left = np.clip(np.searchsorted(edges, hue, side="right") - 1, 0, 7)
    part = (hue - edges[left]) / (edges[left + 1] - edges[left])
    result = np.zeros((*hue.shape, 8), np.float32)
    np.put_along_axis(result, left[..., None], (1 - part)[..., None], -1)
    right = (left + 1) % 8
    result[..., :] += np.eye(8, dtype=np.float32)[right] * part[..., None]
    return result


def average(values: np.ndarray, weights: np.ndarray) -> float | None:
    total = float(weights.sum())
    return float((values * weights).sum() / total) if total > 1e-6 else None


def guesses(photo: Photo, sensor: np.ndarray) -> dict:
    """What the light could have been, judged from the picture itself."""
    good = photo.good
    found = {}
    if good.sum() < 100:
        return found
    found["average"] = sensor[good].mean(axis=0)
    across = cv2.absdiff(sensor[:, 1:], sensor[:, :-1])[good[:, 1:] & good[:, :-1]]
    down = cv2.absdiff(sensor[1:], sensor[:-1])[good[1:] & good[:-1]]
    if len(across) + len(down) > 100:
        found["edges"] = across.sum(axis=0) + down.sum(axis=0)
    bright = photo.small_stops >= np.percentile(photo.small_stops[good], 97)
    found["brightest"] = sensor[good & bright].mean(axis=0)
    greyish = good & (photo.strength < GREY)
    if greyish.sum() >= 100:
        found["grey"] = sensor[greyish].mean(axis=0)
    return found


def measure(photo: Photo) -> dict:
    kelvin, tint = balance.temperature(
        balance.white_point(photo.neutral, photo.camera, photo.calibration))
    result = {"as_shot_temperature": kelvin, "as_shot_tint": tint, "as_shot_warmth": 1e6 / kelvin}

    sensor = cv2.resize(photo.sensor, photo.small.shape[1::-1], interpolation=cv2.INTER_AREA)
    seen = guesses(photo, sensor)
    for name in ("average", "edges", "brightest", "grey"):
        # Plus: the picture looks warmer (or greener) than the camera's white balance.
        warmer = greener = None
        if name in seen and (seen[name] > 0).all():
            other = balance.white_point(seen[name] / seen[name].max(), photo.camera,
                                        photo.calibration)
            kelvin2, tint2 = balance.temperature(other)
            warmer, greener = 1e6 / kelvin2 - 1e6 / kelvin, tint2 - tint
            ratio = np.log2(seen[name] / photo.neutral)
            result[f"{name}_red"] = float(ratio[0] - ratio[1])
            result[f"{name}_blue"] = float(ratio[2] - ratio[1])
        else:
            result[f"{name}_red"] = result[f"{name}_blue"] = None
        result[f"{name}_warmer"], result[f"{name}_greener"] = warmer, greener

    good = photo.good.astype(np.float32)
    result["good_share"] = float(good.mean())
    a, b, strength, stops = (photo.tint[:, :, 0], photo.tint[:, :, 1], photo.strength,
                             photo.small_stops)
    usable = photo.good.any()
    low, high = np.percentile(stops[photo.good], (25, 75)) if usable else (0, 0)
    for name, where in (("all", good), ("dark", good * (stops <= low)),
                        ("middle", good * (stops > low) * (stops < high)),
                        ("light", good * (stops >= high))):
        result[f"cast_red_{name}"] = average(a, where)
        result[f"cast_yellow_{name}"] = average(b, where)
        result[f"strength_{name}"] = average(strength, where)
    values = strength[photo.good] if usable else np.zeros(1)
    for share in (10, 50, 90, 99):
        result[f"strength_p{share}"] = float(np.percentile(values, share))
    result["grey_share"] = float((values < GREY).mean())
    result["clear_share"] = float((values > CLEAR).mean())
    result["colour_spread"] = float(np.hypot(a[photo.good].std(), b[photo.good].std())
                                    if usable else 0)

    hue = np.degrees(np.arctan2(b, a)) % 360
    # Grey places have a hue too, but it means nothing. They fade out of the count.
    weight = good * np.clip(strength / CLEAR, 0, 1)
    parts = belongs(hue)
    middle = float(np.median(stops[photo.good])) if usable else 0.0
    for number, name in enumerate(NAMES):
        here = parts[..., number] * weight
        result[f"{name}_share"] = float(here.sum() / good.size)
        result[f"{name}_strength"] = average(strength, here) if here.sum() > 50 else None
        result[f"{name}_light"] = average(stops - middle, here) if here.sum() > 50 else None
    return result
