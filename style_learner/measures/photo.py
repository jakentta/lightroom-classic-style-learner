"""One photo, made ready to measure.

The neutral image is turned into what Lightroom would start from: 1.0 is white for
Lightroom, the as-shot white balance is used, and the colours are normal ones. Things
are only calculated when a measurement asks for them.
"""

from __future__ import annotations

from functools import cached_property

import cv2
import numpy as np

from . import balance, cameras, opcodes
from ..exiftool import plain_number, value

FULL = 0.985  # from here on a channel counts as full
DARKEST = -14.0  # stops below white; anything darker is only noise
DARK = -9.0  # colours darker than this are not trusted

# LibRaw's number for how the photo was turned -> quarter turns to the left.
QUARTERS = {0: 0, 3: 2, 5: 1, 6: 3}
# The same for the number in the camera information.
ORIENTATIONS = {1: 0, 3: 2, 8: 1, 6: 3}

LOWEST, STEPS = -17.0, 2300  # brightness steps: from -17 stops up to 6
_LUMA = np.array([[0.2126, 0.7152, 0.0722]], np.float32)
# OKLab: colours as the eye sees them (Björn Ottosson, free to use).
_TO_CONES = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                      [0.2119034982, 0.6806995451, 0.1073969566],
                      [0.0883024619, 0.2817188376, 0.6299787005]], np.float32)
_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660]], np.float32)


def times(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Every pixel times a 3 by 3 matrix."""
    return cv2.transform(image, np.asarray(matrix, np.float32))


def half(image: np.ndarray) -> np.ndarray:
    size = (max(1, image.shape[1] // 2), max(1, image.shape[0] // 2))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def in_stops(rgb: np.ndarray) -> np.ndarray:
    light = cv2.transform(rgb, _LUMA)
    return np.log2(np.maximum(light, np.float32(2.0**DARKEST)))


def oklab(rgb: np.ndarray) -> np.ndarray:
    return times(np.cbrt(times(rgb, _TO_CONES)), _TO_LAB)


def upright(x: float, y: float, quarters: int) -> tuple[float, float]:
    """A place on the sensor (0 to 1) -> the place in the upright photo."""
    for _ in range(quarters % 4):
        x, y = y, 1 - x
    return x, y


class Photo:
    def __init__(self, image: np.ndarray | None, info: dict, dump: dict, path: str,
                 corrections: bytes | None = None, lens: dict | None = None):
        self.image, self.info, self.dump, self.path = image, info or {}, dump, path
        self.lens = lens or {}
        self.corrections = opcodes.read(corrections)

    @cached_property
    def model(self) -> str:
        return cameras.same_as(value(self.dump, "Model"))

    @cached_property
    def camera(self) -> cameras.Camera:
        return cameras.camera_for(self.model, self.info)

    @cached_property
    def lift(self) -> float:
        return cameras.lift(self.camera, self.dump)

    @cached_property
    def calibration(self) -> np.ndarray:
        return cameras.calibration(self.camera, self.dump)

    @cached_property
    def quarters(self) -> int:
        """How far the photo was turned to stand upright, in quarter turns to the left."""
        if "sizes" in self.info:
            return QUARTERS.get(int(self.info["sizes"].get("flip", 0)), 0)
        return ORIENTATIONS.get(plain_number(self.dump, "Orientation"), 0)

    @cached_property
    def neutral(self) -> np.ndarray:
        """What grey looks like to the sensor, by the camera's own white balance."""
        levels = np.array(self.info["as_shot"][:3], float)
        if not (levels > 0).all():
            levels = np.array(self.info["balance"][:3], float)
        grey = 1 / levels
        return grey / grey.max()

    @cached_property
    def _sensor(self) -> np.ndarray:
        """Camera colours in straight proportion to the light. 1.0 is white for Lightroom."""
        scale = cameras.brightness_scale(self.camera, self.info, cameras.is_dng(self.path))
        parts = scale / (65535 * np.array(self.info["applied"][:3], np.float32))
        return np.minimum(self.image.astype(np.float32) * parts.astype(np.float32), 1.0)

    @cached_property
    def full(self) -> np.ndarray:
        """Where a channel holds no more detail, for red, green and blue."""
        return self._sensor >= FULL

    @cached_property
    def sensor(self) -> np.ndarray:
        """The same, with the dark corners of the drone's lens made even."""
        height, width = self._sensor.shape[:2]
        if self.quarters % 2:
            height, width = width, height
        gain = opcodes.gain(self.corrections, height, width)
        if gain is None:
            return self._sensor
        return self._sensor * np.ascontiguousarray(np.rot90(gain, self.quarters))

    @cached_property
    def rgb(self) -> np.ndarray:
        """Normal colours (sRGB, in proportion to the light). Grey has three equal numbers."""
        return times(self.sensor, balance.to_srgb(self.neutral, self.camera, self.calibration))

    @cached_property
    def stops(self) -> np.ndarray:
        """Brightness in stops. 0 is white in Lightroom, -1 is half of it."""
        return in_stops(self.rgb) + np.float32(self.lift)

    @cached_property
    def counts(self) -> np.ndarray:
        """How many places have each brightness, in steps of a hundredth of a stop."""
        found = cv2.calcHist([self.stops], [0], None, [STEPS], [LOWEST, LOWEST + STEPS / 100])
        return found.ravel()

    def share(self, percent: float) -> float:
        """So much of the photo is darker than this, in stops."""
        total = np.cumsum(self.counts, dtype=np.float64)
        wanted = percent / 100 * total[-1]
        step = int(np.searchsorted(total, wanted))
        before = total[step - 1] if step else 0.0
        inside = total[step] - before
        return LOWEST + (step + ((wanted - before) / inside if inside else 0.5)) / 100

    # Colours are measured in half the size: fast, and less noise.

    @cached_property
    def small(self) -> np.ndarray:
        return half(self.rgb)

    @cached_property
    def small_stops(self) -> np.ndarray:
        return in_stops(self.small) + np.float32(self.lift)

    @cached_property
    def good(self) -> np.ndarray:
        """Where the colour can be trusted: nothing is full, and not too dark."""
        any_full = half(self.full.any(axis=2).astype(np.float32))
        return (any_full <= 0) & (self.small_stops > DARK)

    @cached_property
    def tint(self) -> np.ndarray:
        """Colour of each place, apart from its brightness: green-red and blue-yellow.

        Making a photo brighter does not change these, so they say the same about a dark
        photo and a light one.
        """
        lab = oklab(self.small)
        return lab[:, :, 1:] / np.maximum(lab[:, :, :1], 0.02)

    @cached_property
    def strength(self) -> np.ndarray:
        """How strong the colour of each place is. 0 is grey."""
        return np.hypot(self.tint[:, :, 0], self.tint[:, :, 1])


def rounded(values: dict) -> dict:
    """Plain numbers with five digits, which is enough and keeps the file small."""
    result = {}
    for name, number in values.items():
        if number is None or isinstance(number, str):
            result[name] = number
            continue
        number = float(number)
        result[name] = float(f"{number:.5g}") if np.isfinite(number) else None
    return result
