"""What Lightroom itself sets at import, following settings in the camera.

Without an XMP file Lightroom uses your raw defaults ("Camera Settings"): for the
Z6 for example the sharpening of the Picture Control and noise reduction by ISO. With
an XMP file, whatever the file leaves out gets Adobe's general defaults instead (seen
in the Lightroom test). So the XMP file must hold these values itself. They are learned
from the settings at import of the newest photos of each camera.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter, defaultdict

from .archive import unpack
from .exiftool import plain_number, values
from .lua_table import parse
from .survey import CAMERA_DNG, CAMERA_RAW

# Camera settings that decide them, as far as seen.
KEY_TAGS = ("PictureControlName", "Sharpness", "HighISONoiseReduction", "ActiveD-Lighting",
            "PictureMode", "AspectRatio")
WANTED = (
    "Sharpness", "SharpenRadius", "SharpenDetail", "SharpenEdgeMasking", "LuminanceSmoothing",
    "LuminanceNoiseReductionDetail", "LuminanceNoiseReductionContrast", "ColorNoiseReduction",
    "ColorNoiseReductionDetail", "ColorNoiseReductionSmoothness",
    "CropTop", "CropLeft", "CropBottom", "CropRight",
)
NEWEST = 1500  # photos per camera; Adobe changes its defaults now and then


def key_of(dump: dict) -> list[str]:
    return ["|".join(values(dump, tag)) for tag in KEY_TAGS]


def iso_of(dump: dict) -> float:
    found = plain_number(dump, "ISO")
    return float(found) if found and found > 0 else 100.0


def learn(index: sqlite3.Connection, cameras: set[str] | None = None) -> dict:
    """camera -> list of [key, ISO, values]: one entry per camera setting and ISO."""
    newest = defaultdict(list)
    for row in index.execute(
            "SELECT i.camera, i.taken, i.before_settings, f.exif FROM images i "
            "JOIN files f ON f.sha256 = i.sha256 WHERE i.kind IN (?, ?) AND i.virtual = 0 "
            "AND i.before_settings IS NOT NULL ORDER BY i.taken DESC",
            (CAMERA_RAW, CAMERA_DNG)):
        camera = row["camera"]
        if (cameras is None or camera in cameras) and len(newest[camera]) < NEWEST:
            newest[camera].append(row)
    result = {}
    for camera, rows in newest.items():
        groups = defaultdict(list)
        for row in rows:
            dump = json.loads(unpack(row["exif"]) or "{}")
            start = parse(unpack(row["before_settings"]) or "")
            groups[json.dumps(key_of(dump)), iso_of(dump)].append(start)
        entries = []
        for (key, iso), starts in sorted(groups.items()):
            found = {}
            for name in WANTED:
                seen = Counter(json.dumps(s[name]) for s in starts if name in s)
                if seen and seen.most_common(1)[0][1] * 2 > len(starts):
                    found[name] = json.loads(seen.most_common(1)[0][0])
            entries.append([json.loads(key), iso, found])
        result[camera] = entries
    return result


def lookup(learned: dict, camera: str, key: list[str], iso: float) -> dict:
    """The values for a new photo: the same camera settings and the nearest ISO.

    key and iso: from key_of and iso_of. If the camera settings were never seen, the
    entry that shares most of them. Nothing for a camera that was never seen.
    """
    entries = learned.get(camera)
    if not entries:
        return {}

    def distance(entry) -> tuple:
        same = sum(a == b for a, b in zip(entry[0], key))
        return -same, abs(math.log2(max(entry[1], 1) / iso))

    return dict(min(entries, key=distance)[2])


def picture_size(dump: dict, fallback: tuple[float, float]) -> tuple[float, float]:
    """Width and height as Lightroom counts them for a crop, the way the sensor lies."""
    crop = values(dump, "DefaultCropSize")
    if crop:
        parts = crop[0].split()
        if len(parts) == 2 and all(float(p) > 0 for p in parts):
            return float(parts[0]), float(parts[1])
    frame = values(dump, "AspectFrame")  # Olympus: x0 y0 x1 y1 of the chosen shape
    if frame:
        parts = [float(p) for p in frame[0].split()]
        if len(parts) == 4 and parts[2] > 0:
            return parts[2] + 1, parts[1] + parts[3] + 1
    size = values(dump, "ImageSize")
    if size:
        parts = size[0].replace("x", " ").split()
        if len(parts) == 2 and all(float(p) > 0 for p in parts):
            return float(parts[0]), float(parts[1])
    return fallback


def learn_areas(index: sqlite3.Connection) -> dict:
    """camera -> [width, height, top, left, bottom, right]: the part of the RAW picture that
    Lightroom shows by default, as its own Denoise filters give it."""
    seen = defaultdict(Counter)
    for camera, text in index.execute(
            "SELECT camera, settings FROM images WHERE kind IN (?, ?) AND settings IS NOT NULL "
            "ORDER BY taken DESC LIMIT 20000", (CAMERA_RAW, CAMERA_DNG)):
        if "FilterList" not in (unpack(text) or ""):
            continue
        for one in (parse(unpack(text)).get("FilterList") or {}).get("Filters") or []:
            values = [one.get(f"SrcBounds{side}") for side in ("Right", "Bottom")]
            values += [one.get(f"SrcDefaultCropArea{side}")
                       for side in ("Top", "Left", "Bottom", "Right")]
            if all(isinstance(v, (int, float)) for v in values):
                seen[camera][json.dumps([int(v) for v in values])] += 1
    return {camera: [json.loads(key) for key, _ in counts.most_common()]
            for camera, counts in seen.items()}


def area(learned: dict, camera: str, width: int, height: int) -> tuple[int, int, int, int]:
    """top, left, bottom, right for a RAW picture of this size. All of it if not known."""
    for found in learned.get(camera, []):
        if found[:2] == [width, height]:
            return tuple(found[2:])
    return 0, 0, height, width
