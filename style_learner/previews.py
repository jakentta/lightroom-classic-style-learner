"""Finds the pictures Lightroom has already rendered ("after" the edit).

Lightroom keeps them as ordinary JPEG files next to the catalogue, named
<file id>-<edit fingerprint>_<size>. They are only copied, never changed.

They always lie the way the sensor saw the photo. An upright photo lies on its
side, and nothing in the file says so: Lightroom's own orientation does.
"""

from __future__ import annotations

import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

NAME = re.compile(r"([0-9A-F]{8}(?:-[0-9A-F]{4}){3}-[0-9A-F]{12})-([0-9A-F]{32})_(\d+)", re.I)
GOOD_SIZE = 800  # long edge that is big enough to judge an edit


# Lightroom's orientation -> how far to turn the preview to the left, in degrees.
TURN = {"AB": 0, "DA": 90, "CD": 180, "BC": 270}


@dataclass(frozen=True)
class Preview:
    path: str
    digest: str  # fingerprint of the edit it shows
    size: int  # long edge
    current: bool  # does it show the edit the catalogue has now?


def previews_folder(catalogue: Path) -> Path:
    return catalogue.with_name(f"{catalogue.stem} Previews.lrdata")


def index(folder: Path) -> dict[str, list[tuple[str, int, str]]]:
    """File id -> list of (edit fingerprint, size, path)."""
    found = defaultdict(list)
    for path, _, files in os.walk(folder):
        for file in files:
            match = NAME.fullmatch(file)
            if match:
                uuid, digest, size = match.groups()
                found[uuid.upper()].append((digest.lower(), int(size), os.path.join(path, file)))
    return found


def choose(options: list[tuple[str, int, str]], digest: str | None) -> Preview | None:
    """The one that shows the current edit if possible, not bigger than needed."""
    if not options:
        return None
    digest = (digest or "").lower()
    current = [option for option in options if option[0] == digest]
    pool = current or options
    enough = [option for option in pool if option[1] >= GOOD_SIZE]
    best = min(enough, key=lambda o: o[1]) if enough else max(pool, key=lambda o: o[1])
    return Preview(best[2], best[0], best[1], bool(current))


def read_whole(path: str) -> bytes | None:
    """The JPEG, or None if it is gone or Lightroom is just writing it."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    whole = data.startswith(b"\xff\xd8") and data.rstrip(b"\0").endswith(b"\xff\xd9")
    return data if whole else None
