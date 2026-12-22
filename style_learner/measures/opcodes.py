"""Corrections that a DNG file carries for its own lens: dark corners and bending."""

from __future__ import annotations

import json
import struct

import cv2
import numpy as np

from ..archive import unpack

WARP, GAIN_MAP = 1, 9


def read(blob: bytes | None) -> list[tuple[int, bytes]]:
    """What is done last when the file is developed, in order: number and contents.

    Only for the main picture. The other pictures in a DNG have their own.
    """
    if not blob:
        return []
    for key, text in json.loads(unpack(blob)).items():
        if key in ("SubIFD:OpcodeList3", "IFD0:OpcodeList3"):
            return _split(bytes.fromhex(text))
    return []


def _split(data: bytes) -> list[tuple[int, bytes]]:
    count, = struct.unpack_from(">I", data)
    at, found = 4, []
    for _ in range(count):
        number, _version, _flags, size = struct.unpack_from(">IIII", data, at)
        found.append((number, data[at + 16:at + 16 + size]))
        at += 16 + size
    return found


def gain(found: list[tuple[int, bytes]], height: int, width: int) -> np.ndarray | None:
    """How much each place must be brightened, for red, green and blue.

    Lies the way the sensor saw the photo.
    """
    result = None
    for number, body in found:
        if number != GAIN_MAP:
            continue
        plane, planes = struct.unpack_from(">II", body, 16)
        rows, columns = struct.unpack_from(">II", body, 32)
        step_v, step_h, start_v, start_h = struct.unpack_from(">4d", body, 40)
        layers, = struct.unpack_from(">I", body, 72)
        values = np.frombuffer(body, ">f4", rows * columns * layers, 76)
        values = values.reshape(rows, columns, layers).astype(np.float32)
        y = ((np.arange(height) + 0.5) / height - start_v) / (step_v or 1)
        x = ((np.arange(width) + 0.5) / width - start_h) / (step_h or 1)
        map_x, map_y = np.meshgrid(
            np.clip(x, 0, columns - 1).astype(np.float32),
            np.clip(y, 0, rows - 1).astype(np.float32))
        if result is None:
            result = np.ones((height, width, 3), np.float32)
        for channel in range(plane, min(3, plane + planes)):
            layer = np.ascontiguousarray(values[:, :, min(channel - plane, layers - 1)])
            result[:, :, channel] *= cv2.remap(
                layer, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return result


def bend(found: list[tuple[int, bytes]]) -> tuple[float, ...] | None:
    """Lens bending for green: a straight picture's radius r comes from
    r * (k0 + k1 r^2 + k2 r^4 + k3 r^6), where r is 1 in the corner."""
    for number, body in found:
        if number == WARP:
            planes, = struct.unpack_from(">I", body)
            terms = struct.unpack_from(f">{planes * 6}d", body, 4)
            middle = min(1, planes - 1) * 6
            return terms[middle:middle + 4]
    return None
