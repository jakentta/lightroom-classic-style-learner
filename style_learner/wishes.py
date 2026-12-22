"""Remembers which wish for Vibrance ([adjust] in config.toml) was in use when.

The plugin adds the wish on top of your usual change. When a photo that it styled is
learned from, the wish has to come off again. Otherwise it would become part of the habit
and be added once more after every time of learning. config.toml only holds the wish of
today, so each new wish is written down here with its time.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

FILE = "plugin-wishes.json"


def load(folder: Path) -> list[dict]:
    """From old to new. Empty if nothing is known, also when the file is damaged."""
    try:
        found = json.loads((folder / FILE).read_text(encoding="utf-8"))
        return sorted(({"from": float(w["from"]), "vibrance": float(w["vibrance"])}
                       for w in found), key=lambda w: w["from"])
    except (OSError, ValueError, TypeError, KeyError):
        return []


def note(folder: Path, vibrance: float) -> None:
    """Write the wish down if it is new. The first one also counts for the time before."""
    if not folder.is_dir():
        return  # no archive yet; the next step says so in better words
    known = load(folder)
    if known and known[-1]["vibrance"] == vibrance:
        return
    file = folder / FILE
    # A damaged file says nothing about the time before it, so then only from now on.
    first = not known and not file.exists()
    known.append({"from": 0.0 if first else time.time(), "vibrance": float(vibrance)})
    part = file.with_name(file.name + ".part")
    part.write_text(json.dumps(known, indent=1), encoding="utf-8")
    part.replace(file)


def at(known: list[dict], moment: float) -> float:
    """The wish at that time (seconds since 1970). Not a number if it is not known."""
    before = [w["vibrance"] for w in known if w["from"] <= moment]
    return before[-1] if before else float("nan")
