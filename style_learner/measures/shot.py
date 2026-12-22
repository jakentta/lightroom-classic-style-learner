"""What the camera wrote down: settings, the light of the scene, how it was held."""

from __future__ import annotations

import math
import re

from .photo import Photo, upright
from ..exiftool import plain_number, value

VERSION = 1
# The D7200 names its focus points by row (A to E) and column (1 to 11).
_POINT = re.compile(r"\b([A-E])(\d{1,2})\b")


def number(dump: dict, *names: str) -> float | None:
    for name in names:
        found = plain_number(dump, name)
        if found is not None and math.isfinite(found):
            return found
    return None


def positive(dump: dict, *names: str) -> float | None:
    found = number(dump, *names)
    return found if found and found > 0 else None


def log2(amount: float | None) -> float | None:
    return math.log2(amount) if amount and amount > 0 else None


def scene_light(dump: dict) -> float | None:
    """How bright the scene was by the camera's settings (exposure value at ISO 100).

    About 15 is full sun, 12 a cloudy day, 5 a lit room.
    """
    iso = positive(dump, "ISO", "RecommendedExposureIndex")
    time = positive(dump, "ExposureTime")
    aperture = positive(dump, "FNumber")
    if not (iso and time and aperture):
        return None
    return math.log2(aperture**2 / time) - math.log2(iso / 100)


def lean(photo: Photo) -> float | None:
    """How crooked the camera was held, in degrees, by its own sensor.

    Plus means that the photo needs a plus angle in Lightroom to become level.
    """
    dump = photo.dump
    if "Nikon:RollAngle" in dump:
        roll = plain_number(dump, "RollAngle")
        if roll is None:
            return None
        # Nikon counts from the camera's normal position, also for an upright photo.
        home = {0: 0.0, 1: 90.0, 3: -90.0, 2: 180.0}[photo.quarters]
        turned = (roll - home + 180) % 360 - 180
        return -turned if abs(turned) < 45 else None
    if "Olympus:RollAngle" in dump:
        roll = plain_number(dump, "RollAngle")
        return roll if roll is not None and abs(roll) < 45 else None
    return None


def pitch(photo: Photo) -> float | None:
    """How much the camera looked up (plus) or down (minus), in degrees."""
    dump = photo.dump
    gimbal = plain_number(dump, "GimbalPitchDegree")
    if gimbal is not None:
        return gimbal
    if "Nikon:PitchAngle" in dump and photo.quarters in (1, 3):
        return None  # with the camera turned, this number does not mean that any more
    return plain_number(dump, "PitchAngle")


def focus_point(photo: Photo) -> tuple[float, float] | None:
    """Where the camera focused, from 0 to 1 in the upright photo."""
    dump = photo.dump
    x, y = number(dump, "AFAreaXPosition"), number(dump, "AFAreaYPosition")
    width, height = positive(dump, "AFImageWidth"), positive(dump, "AFImageHeight")
    if x and y and width and height:
        place = x / width, y / height
    elif "Olympus:AFPointSelected" in dump:
        entry = dump["Olympus:AFPointSelected"]
        parts = str(entry.get("num", "") if isinstance(entry, dict) else entry).split()
        try:
            place = float(parts[0]), float(parts[1])
        except (ValueError, IndexError):
            return None
    else:
        found = _POINT.search(value(dump, "PrimaryAFPoint"))
        if not found or photo.model != "NIKON D7200":
            return None
        row, column = "ABCDE".index(found.group(1)), int(found.group(2))
        place = 0.5 + (column - 6) * 0.066, 0.5 + (row - 2) * 0.1
    if not all(0 <= part <= 1 for part in place):
        return None
    return upright(*place, photo.quarters)


def time_of_day(dump: dict) -> tuple[float | None, float | None]:
    """Hour and month, with a decimal part."""
    taken = re.match(r"\d{4}:(\d\d):(\d\d) (\d\d):(\d\d)", value(dump, "DateTimeOriginal"))
    if not taken:
        return None, None
    month, day, hour, minute = map(int, taken.groups())
    return hour + minute / 60, month + (day - 1) / 31


def measure(photo: Photo) -> dict:
    dump = photo.dump
    focal = positive(dump, "FocalLength")
    hour, month = time_of_day(dump)
    place = focus_point(photo)
    flash = number(dump, "Flash")
    lens = photo.lens.get("lens") or {}
    names = photo.lens.get("names") or [""]
    height, width = photo.image.shape[:2] if photo.image is not None else (0, 0)
    return {
        "iso": log2(positive(dump, "ISO", "RecommendedExposureIndex")),
        "time": log2(positive(dump, "ExposureTime")),
        "aperture": positive(dump, "FNumber"),
        "focal": log2(focal),
        "focal_full_frame": log2(
            positive(dump, "FocalLengthIn35mmFormat") or (focal and focal * photo.camera.crop)),
        "scene_light": scene_light(dump),
        "compensation": number(dump, "ExposureCompensation"),
        "bracket": number(dump, "ExposureBracketValue"),
        "flash": None if flash is None else int(flash) & 1,
        "lean": lean(photo),
        "pitch": pitch(photo),
        "height_above_start": number(dump, "RelativeAltitude"),
        "focus_x": place[0] if place else None,
        "focus_y": place[1] if place else None,
        "camera_temperature": positive(dump, "ColorTemperatureAuto", "WhiteBalanceCCT"),
        "lift": photo.lift,
        "shape": width / height if height else None,
        "hour": hour,
        "month": month,
        # words, not numbers
        "camera": photo.model,
        "lens": lens.get("model") or names[0],
        "program": value(dump, "ExposureProgram"),
        "metering": value(dump, "MeteringMode"),
        "balance_mode": value(dump, "WhiteBalance2", "WhiteBalance").strip(),
        "picture_style": value(dump, "PictureControlName", "PictureMode").split(";")[0],
        "shadow_help": value(dump, "ActiveD-Lighting", "Gradation").split(";")[0],
        "drive": value(dump, "ShootingMode", "DriveMode").split(",")[0].split(";")[0],
        "focus_area": value(dump, "AFAreaMode", "FocusMode").split(";")[0],
    }
