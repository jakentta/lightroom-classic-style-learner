"""Builds a very small but real RAW file (DNG), so tests need no photos."""

import struct

import numpy as np


def _rational(values, signed=False):
    code = "<ii" if signed else "<II"
    return b"".join(struct.pack(code, round(v * 10000), 10000) for v in values)


def tiny_dng(level=0.5, width=64, height=48, black=256, white=4096, neutral=(0.5, 1.0, 0.6),
             orientation=1, opcodes=b""):
    """A flat grey-ish picture. level 1 is as bright as the sensor can see."""
    value = round(black + level * (white - black))
    pixels = np.full((height, width), value, "<u2").tobytes()
    matrix = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    short, long, byte, ascii_, rational, srational = 3, 4, 1, 2, 5, 10
    tags = {
        254: (long, struct.pack("<I", 0)),
        256: (long, struct.pack("<I", width)),
        257: (long, struct.pack("<I", height)),
        258: (short, struct.pack("<H", 16)),
        259: (short, struct.pack("<H", 1)),
        262: (short, struct.pack("<H", 32803)),
        271: (ascii_, b"Tiny\0"),
        272: (ascii_, b"Tiny One\0"),
        273: (long, b"OFFS"),
        274: (short, struct.pack("<H", orientation)),
        277: (short, struct.pack("<H", 1)),
        278: (long, struct.pack("<I", height)),
        279: (long, struct.pack("<I", len(pixels))),
        306: (ascii_, b"2025:03:01 10:00:00\0"),
        33421: (short, struct.pack("<HH", 2, 2)),
        33422: (byte, bytes((0, 1, 1, 2))),
        50706: (byte, bytes((1, 4, 0, 0))),
        50707: (byte, bytes((1, 1, 0, 0))),
        50708: (ascii_, b"Tiny One\0"),
        50714: (short, struct.pack("<H", black)),
        50717: (short, struct.pack("<H", white)),
        50721: (srational, _rational(matrix, True)),
        50728: (rational, _rational(neutral)),
        50778: (short, struct.pack("<H", 21)),
    }
    if opcodes:
        tags[51022] = (7, opcodes)  # correction data, "OpcodeList3"
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 10: 8}
    start = 8
    data_at = start + 2 + 12 * len(tags) + 4
    entries, extra = b"", b""
    offset_place = None
    for tag in sorted(tags):
        kind, payload = tags[tag]
        count = len(payload) // sizes[kind]
        if tag == 273:
            offset_place = len(entries) + 8
        if len(payload) <= 4:
            entries += struct.pack("<HHI", tag, kind, count) + payload.ljust(4, b"\0")
        else:
            entries += struct.pack("<HHII", tag, kind, count, data_at + len(extra))
            extra += payload + b"\0" * (len(payload) % 2)
    pixel_at = data_at + len(extra)
    entries = (entries[:offset_place] + struct.pack("<I", pixel_at)
               + entries[offset_place + 4:])
    return (b"II*\0" + struct.pack("<I", start) + struct.pack("<H", len(tags)) + entries
            + struct.pack("<I", 0) + extra + pixels)
