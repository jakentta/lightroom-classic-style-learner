"""Makes the small neutral "before" image from a RAW file.

The image is kept as raw material, so nothing is thrown away that a later step
could want:
- linear 16 bits, no automatic brightness
- one fixed daylight white balance per camera
- in the camera's own colours, because turning them into normal screen colours
  would cut off strong ones. The matrix for that is stored beside it.
- highlights are not cut to white
- brightness is never stretched to fit the photo (LibRaw does that unless told
  not to), so photos can be compared with each other
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import cv2
import numpy as np
import rawpy

# Raise the version when a change makes what was collected before wrong or
# incomplete. Everything is then collected again.
# 2: DNG correction data as numbers, and lenses of Olympus cameras.
SETTINGS = {
    "version": 2,
    "long_edge": 1024,
    "half_size": True,
    "gamma": [1, 1],
    "bits": 16,
    "colours": "camera",
    "highlights": "kept",
    "auto_bright": False,
    "adjust_maximum": 0,
    "resize": "area",
    "format": "png",
}


def stamp() -> dict:
    """What made the image, for the record."""
    return {
        **SETTINGS,
        "rawpy": rawpy.__version__,
        "libraw": ".".join(map(str, rawpy.libraw_version)),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
    }


@dataclass
class Neutral:
    image: np.ndarray  # height, width, 3 in the order red, green, blue
    info: dict


def daylight_of(data: bytes) -> list[float]:
    with rawpy.imread(io.BytesIO(data)) as raw:
        return [float(v) for v in raw.daylight_whitebalance]


def numbers(values) -> list:
    return np.asarray(values).tolist()


def neutral(data: bytes, balance: list[float] | None = None) -> Neutral:
    with rawpy.imread(io.BytesIO(data)) as raw:
        own = [float(v) for v in raw.daylight_whitebalance]
        used = [float(v) for v in (balance or own)]
        if not any(used):
            raise ValueError("no daylight white balance is known for this file")
        sizes = raw.sizes
        info = {
            "as_shot": numbers(raw.camera_whitebalance),
            "daylight": own,
            "balance": used,
            "applied": [v / max(used) for v in used[:3]],
            "black": numbers(raw.black_level_per_channel),
            "white": raw.white_level,
            "camera_white": (
                None if raw.camera_white_level_per_channel is None
                else numbers(raw.camera_white_level_per_channel)
            ),
            "type": raw.raw_type.name,
            "colours": raw.num_colors,
            "colour_order": raw.color_desc.decode("ascii", "replace"),
            "pattern": None if raw.raw_pattern is None else numbers(raw.raw_pattern),
            "xyz_to_camera": numbers(raw.rgb_xyz_matrix),
            "camera_to_srgb": numbers(raw.color_matrix),
            "sizes": {name: getattr(sizes, name) for name in sizes._fields
                      if isinstance(getattr(sizes, name), (int, float))},
        }
        rgb = raw.postprocess(
            user_wb=used,
            half_size=SETTINGS["half_size"],
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            highlight_mode=rawpy.HighlightMode.Ignore,
            adjust_maximum_thr=0.0,
        )
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("the file does not hold a colour photo")
    info["decoded"] = [int(rgb.shape[1]), int(rgb.shape[0])]
    return Neutral(smaller(rgb[:, :, :3]), info)


def smaller(image: np.ndarray, long_edge: int = SETTINGS["long_edge"]) -> np.ndarray:
    height, width = image.shape[:2]
    scale = long_edge / max(height, width)
    if scale >= 1:
        return np.ascontiguousarray(image)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def to_png(image: np.ndarray) -> bytes:
    done, png = cv2.imencode(".png", np.ascontiguousarray(image[:, :, ::-1]))
    if not done:
        raise ValueError("the small image could not be packed")
    return png.tobytes()


def from_png(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.dtype != np.uint16:
        raise ValueError("not a 16-bit colour image")
    return np.ascontiguousarray(image[:, :, ::-1])


def viewable(image: np.ndarray, info: dict) -> np.ndarray:
    """Normal 8-bit screen colours, only for people to look at.

    Uses the as-shot white balance, so that it looks like an unedited photo.
    """
    picture = image.astype(np.float32) / 65535
    applied = np.array(info["applied"], np.float32)
    as_shot = np.array(info["as_shot"][:3], np.float32)
    if not as_shot.all():
        as_shot = np.array(info["balance"][:3], np.float32)
    picture = picture / applied * (as_shot / as_shot.min())
    picture = np.clip(picture, 0, 1)
    matrix = np.array(info["xyz_to_camera"], np.float64)[:3]
    if matrix.any():
        srgb_to_xyz = np.array([[0.412453, 0.357580, 0.180423],
                                [0.212671, 0.715160, 0.072169],
                                [0.019334, 0.119193, 0.950227]])
        to_camera = matrix @ srgb_to_xyz
        to_camera /= to_camera.sum(axis=1, keepdims=True)
        picture = picture @ np.linalg.inv(to_camera).T.astype(np.float32)
    picture = np.clip(picture, 0, 1)
    picture = np.where(
        picture <= 0.0031308, picture * 12.92, 1.055 * np.power(picture, 1 / 2.4) - 0.055
    )
    return (picture * 255 + 0.5).astype(np.uint8)
