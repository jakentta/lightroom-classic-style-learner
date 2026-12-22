"""Measures how long collecting will take and how much space it needs.

Reads a small sample of photos into memory, does what collecting will do with each,
and throws the result away. Writes nothing next to the photos or in the archive.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import subprocess
import time
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .check_setup import find_exiftool
from .survey import NOWHERE, Photo, Table

LONG_EDGE = 1024
WORKERS = 5  # leaves one processor core free for other work


@dataclass
class Sample:
    extension: str
    drive: str
    size: int
    read_seconds: float = 0
    work_seconds: float = 0
    image_bytes: int = 0
    problem: str = ""


def pick(photos: list[Photo], amount: int, seed: int | None = None) -> list[Photo]:
    """A random sample, with a few of every file type.

    A new sample every time: Windows keeps recently read files in memory, so
    reading the same photos again would look 20 times faster than it is.
    """
    groups = defaultdict(list)
    for photo in photos:
        if photo.place != NOWHERE:
            groups[photo.path[:2].upper(), photo.extension].append(photo)
    rng = random.Random(seed)
    total = sum(map(len, groups.values()))
    chosen = []
    for group in groups.values():
        share = max(3, round(amount * len(group) / total))
        chosen += rng.sample(group, min(share, len(group)))
    rng.shuffle(chosen)
    return chosen


def neutral_image(data: bytes) -> bytes:
    """The "before" image: fixed daylight balance, linear, 16 bits."""
    import cv2
    import numpy as np
    import rawpy

    with rawpy.imread(io.BytesIO(data)) as raw:
        balance = list(raw.daylight_whitebalance)
        rgb = raw.postprocess(
            user_wb=balance if any(balance) else None,
            half_size=True,
            gamma=(1, 1),
            no_auto_bright=True,
            output_bps=16,
        )
    height, width = rgb.shape[:2]
    scale = LONG_EDGE / max(height, width)
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    done, png = cv2.imencode(".png", np.ascontiguousarray(rgb[:, :, ::-1]))
    if not done:
        raise ValueError("the small image could not be packed")
    return png.tobytes()


def measure(photo: Photo) -> Sample:
    sample = Sample(photo.extension, photo.path[:2].upper(), photo.size)
    try:
        start = time.perf_counter()
        data = Path(photo.path).read_bytes()
        sample.read_seconds = time.perf_counter() - start
        start = time.perf_counter()
        hashlib.sha256(data).hexdigest()
        sample.image_bytes = len(neutral_image(data))
        sample.work_seconds = time.perf_counter() - start
    except Exception as error:  # one unreadable photo must not stop the test
        sample.problem = f"{type(error).__name__}: {error}".replace(photo.path, "(photo)")
    return sample


def exif(paths: list[str]) -> tuple[list[dict], float]:
    """Everything ExifTool knows about the photos, and the seconds it took."""
    start = time.perf_counter()
    result = subprocess.run(
        [find_exiftool(), "-json", "-G1", "-a", "-u", "-charset", "filename=utf8", "-@", "-"],
        input="\n".join(paths).encode("utf-8"),
        capture_output=True,
    )
    tags = json.loads(result.stdout or b"[]")
    return tags, time.perf_counter() - start


def average(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def plan(learn: list[Photo], stored_text: int, amount: int = 60) -> tuple[list[Table], Counter]:
    """Estimate for the edited photos. stored_text: settings and history, in bytes."""
    chosen = pick(learn, amount)
    samples = [measure(photo) for photo in chosen]
    good = [s for s in samples if not s.problem]
    tags, exif_seconds = exif([photo.path for photo in chosen])
    exif_bytes = average([len(zlib.compress(json.dumps(t).encode())) for t in tags])
    models = Counter(
        next((str(v) for k, v in t.items() if k.endswith("IFD0:Model")), "?") for t in tags
    )

    todo = [p for p in learn if p.place != NOWHERE]
    counts = Counter((p.path[:2].upper(), p.extension) for p in todo)
    sizes = Counter()
    for photo in todo:
        sizes[photo.path[:2].upper(), photo.extension] += photo.size

    read = work = images = 0.0
    rows = []
    for key, count in counts.most_common():
        mine = [s for s in good if (s.drive, s.extension) == key]
        tested = sum((s.drive, s.extension) == key for s in samples)
        if not mine:
            rows.append([f"{key[1]} on {key[0]}", count, round(sizes[key] / 1e9), tested, 0,
                         "-", "-", "-"])
            continue
        speed = sum(s.size for s in mine) / sum(s.read_seconds for s in mine)
        read += sizes[key] / speed
        work += count * average([s.work_seconds for s in mine])
        images += count * average([s.image_bytes for s in mine])
        rows.append([
            f"{key[1]} on {key[0]}", count, round(sizes[key] / 1e9), tested, len(mine),
            f"{speed / 1e6:.0f} MB/s", f"{average([s.work_seconds for s in mine]):.2f} s",
            f"{average([s.image_bytes for s in mine]) / 1e6:.1f} MB",
        ])
    details = Table(
        "Test on a small sample",
        ["File type and drive", "Photos to do", "GB to read", "Tested", "Worked",
         "Reading speed", "Work per photo", "Small image"],
        rows,
        "Photos that could not be read: "
        + (", ".join(f"{text} ({n})" for text, n in
                     Counter(f"{s.extension}: {s.problem}" for s in samples if s.problem).items())
           or "none"),
    )

    exif_total = len(todo) * exif_seconds / max(1, len(chosen))
    # Reading is one long queue from the drive. The other work is shared.
    hours = (max(read, (work + exif_total) / WORKERS) / 3600, (read + work + exif_total) / 3600)
    space = [
        ("Small neutral images", images),
        ("Camera information (ExifTool)", len(todo) * exif_bytes),
        ("Edit settings and history", stored_text),
        ("Lightroom previews, small JPEG (a guess, at most)", 0.15e6 * len(todo)),
    ]
    summary = Table(
        "Estimate for collecting",
        ["What", "Estimate"],
        [
            ["Photos to collect", f"{len(todo):,}"],
            ["RAW data to read", f"{sum(sizes.values()) / 1e12:.2f} TB"],
            ["Time, if all goes well", f"{hours[0]:.1f} hours"],
            ["Time, if nothing can be done side by side", f"{hours[1]:.1f} hours"],
            *[[name, f"{size / 1e9:.1f} GB"] for name, size in space],
            ["Disk space in total", f"{sum(size for _, size in space) / 1e9:.0f} GB"],
        ],
        f"Based on {len(good)} photos read from your drives. The real time depends on "
        "what else the PC is doing.",
    )
    return [summary, details], models
