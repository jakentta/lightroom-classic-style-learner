"""Where in the picture it is dark, light and colourful: in 9 parts, and on the subject."""

from __future__ import annotations

import cv2
import numpy as np

from . import detail
from .photo import Photo
from .shot import focus_point

VERSION = 1
PARTS = ("top_left", "top", "top_right", "left", "middle", "right",
         "bottom_left", "bottom", "bottom_right")
AROUND = 0.08  # the focus area reaches this far, as a share of the long edge


def measure(photo: Photo) -> dict:
    result = {}
    size = photo.small_stops.shape[1::-1]
    found = detail.maps(photo)
    sharp = cv2.resize(found.sharp, size, interpolation=cv2.INTER_LINEAR)
    middle = float(np.median(photo.small_stops))
    planes = {
        "light": photo.small_stops - middle,
        "red": photo.tint[:, :, 0],
        "yellow": photo.tint[:, :, 1],
        "strength": photo.strength,
        "detail": sharp,
    }
    for plane, values in planes.items():
        # Full or black places have no colour that can be trusted.
        weights = (np.ones_like(values) if plane in ("light", "detail")
                   else photo.good.astype(np.float32))
        top = cv2.resize(values * weights, (3, 3), interpolation=cv2.INTER_AREA)
        bottom = cv2.resize(weights, (3, 3), interpolation=cv2.INTER_AREA)
        for name, value, weight in zip(PARTS, top.ravel(), bottom.ravel()):
            result[f"{name}_{plane}"] = float(value / weight) if weight > 0.01 else None

    subject = cv2.resize(found.subject, size, interpolation=cv2.INTER_LINEAR)
    areas = {"subject": subject}
    place = focus_point(photo)
    if place:
        height, width = photo.small_stops.shape
        y, x = np.mgrid[0:height, 0:width]
        reach = AROUND * max(height, width)
        areas["focus"] = ((abs(x - place[0] * width) <= reach)
                          & (abs(y - place[1] * height) <= reach)).astype(np.float32)
    for area in ("subject", "focus"):
        for plane, values in planes.items():
            value = None
            if area in areas:
                weights = areas[area]
                if plane not in ("light", "detail"):
                    weights = weights * photo.good
                total = float(weights.sum())
                if total > 5:
                    value = float((values * weights).sum() / total)
            result[f"{area}_{plane}"] = value
    return result
