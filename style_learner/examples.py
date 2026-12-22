"""The photos to learn from: what was measured in them, and what you did.

Reads only the archive and the measurements.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from . import measure, wishes
from .archive import unpack
from .lua_table import parse
from .lua_table import unpack as unpack_step
from .measures.cameras import learned_profile, same_as
from .survey import CAMERA_DNG, CAMERA_RAW, DENOISED, auto_values

# Photos belong to one shoot if they share a folder, or if there is no longer break
# than this between them. A weekend event is then one shoot.
BREAK = 36 * 3600
# The names StyleRun.lua gives its history steps, in order.
PLUGIN_STEPS = ("My style", "Auto Settings", "My usual changes")
LIGHTROOM_ZERO = 978307200  # Lightroom counts seconds from 2001 and not from 1970
SET_ASIDE = 0.10  # share of each camera's photos that the models never see
NEWEST = 0.08  # share of the photos, from the end, that is never seen either
BIG = 0.03  # a shoot with a bigger share than this is not set aside

LEARN, TEST, LATEST = "learn", "test", "latest"


@dataclass
class Examples:
    """One entry per photo that you edited, in the order it was taken."""

    uuid: list[str]
    sha256: list[str]
    camera: np.ndarray
    taken: np.ndarray  # seconds
    folder: list[str]
    path: list[str]
    settings: list[dict]  # the edit
    edited: list[str]  # the photo in the catalogue that holds the edit
    start: list[dict]  # as it was at import
    auto: list[dict | None]  # what Lightroom's Auto button had given
    after: list[str | None]  # Lightroom's picture of this very edit
    orientation: list[str | None]
    numbers: np.ndarray  # measurements
    names: list[str]  # of the measurements
    words: dict[str, list[str]]
    shoot: np.ndarray = field(default=None)
    part: np.ndarray = field(default=None)
    # The settings the Lightroom plugin left, for a photo it styled.
    plugin: list[dict | None] = field(default=None)
    # The wish for Vibrance that the plugin added on top of the habit (see wishes.py). It
    # is still in the edit. Zero for all other photos, not a number if it is not known.
    wished: np.ndarray = field(default=None)

    def __len__(self) -> int:
        return len(self.uuid)

    @property
    def by_plugin(self) -> np.ndarray:
        return np.array([p is not None for p in self.plugin or [None] * len(self)], bool)

    @property
    def wish(self) -> np.ndarray:
        return np.zeros(len(self)) if self.wished is None else self.wished

    def get(self, name: str) -> np.ndarray:
        return self.numbers[:, self.names.index(name)]


def seconds(taken: str | None) -> float:
    try:
        return datetime.fromisoformat((taken or "")[:19]).timestamp()
    except (ValueError, OSError):
        return 0.0


def base_name(path: str) -> str:
    """Without ending, and without what Lightroom adds to a denoised copy."""
    return path.rsplit(".", 1)[0].lower().split("-enhanced")[0]


def histories(index: sqlite3.Connection, wanted: set[str]) -> tuple[dict, dict, dict, dict]:
    """When each photo was last worked on, what Auto gave it, what the plugin left, and when
    the plugin did that, if its changes are the ones that came after Auto."""
    last, auto, plugin, changed_at = {}, {}, {}, {}

    def state(image: str, position: int) -> tuple[str, str | None, dict]:
        row = index.execute("SELECT name, change, text FROM history WHERE image = ? "
                            "ORDER BY position LIMIT 1 OFFSET ?", (image, position)).fetchone()
        return row["name"] or "", row["change"], parse(unpack_step(row["text"]))

    steps, times = defaultdict(list), defaultdict(list)
    for image, name, created in index.execute(
            "SELECT image, name, created FROM history ORDER BY image, position"):
        if image in wanted:
            steps[image].append(name or "")
            times[image].append(created or 0.0)
            if not (name or "").startswith(("Export", "Print", "Import")):
                last[image] = max(last.get(image, 0.0), created or 0.0)
    for image, names in steps.items():
        at = styled = None
        for position, name in enumerate(names):
            if name == "Auto Settings":
                at = position
            if name == PLUGIN_STEPS[0]:
                styled = position
            if name.startswith("Reset Settings"):
                at = styled = None
        if styled is not None:
            end = styled
            for name in PLUGIN_STEPS[1:]:  # each once: a second Auto is your own
                if names[end + 1:end + 2] == [name]:
                    end += 1
            plugin[image] = state(image, end)[2]
        if at is None:
            continue
        if styled is not None and at == styled + 1:
            # The plugin's Auto step holds the real values. The step after it is already
            # changed, without saying by how much.
            auto[image] = auto_values("", None, state(image, at)[2])
            changed_at[image] = times[image][styled] + LIGHTROOM_ZERO
            continue
        if at + 1 == len(names):
            auto[image] = "final"  # Auto was the last thing done
            continue
        auto[image] = auto_values(*state(image, at + 1))
    return last, auto, plugin, changed_at


def read(folder: Path) -> Examples:
    index = measure.open_index(folder)
    try:
        return _read(index, measure.load(folder), wishes.load(folder))
    finally:
        index.close()


def _read(index: sqlite3.Connection, table: measure.Table, known_wishes: list[dict]) -> Examples:
    raw, copies = [], {}
    for row in index.execute(
            "SELECT uuid, sha256, camera, kind, taken, edited, virtual, expected, orientation, "
            "settings, before_settings, after, after_current FROM images ORDER BY uuid"):
        if row["virtual"]:
            continue
        if row["kind"] == DENOISED:
            if row["edited"]:
                copies.setdefault(base_name(row["expected"]), row)
        elif row["kind"] in (CAMERA_RAW, CAMERA_DNG) and row["sha256"] in table.row:
            raw.append(row)
    last, auto, plugin, changed_at = histories(
        index, {row["uuid"] for row in raw} | {row["uuid"] for row in copies.values()})

    chosen = []
    for row in raw:
        # You may have gone on with the denoised copy. The edit worked on last counts,
        # but the measurements are of the RAW file, because that is what a new photo is.
        copy, holder = copies.get(base_name(row["expected"])), row
        if copy is not None and (not row["edited"] or last.get(copy["uuid"], 0)
                                 > last.get(row["uuid"], 0)):
            holder = copy
        if holder["edited"]:
            chosen.append((row, holder))
    chosen.sort(key=lambda pair: (seconds(pair[0]["taken"]), pair[0]["uuid"]))

    def values_of(row: sqlite3.Row, name: str) -> dict:
        found = parse(unpack(row[name]) or "")
        if found.get("CameraProfile"):
            found["CameraProfile"] = learned_profile(row["camera"], found["CameraProfile"])
        return found

    settings = [values_of(holder, "settings") for _, holder in chosen]
    places = np.array([table.row[row["sha256"]] for row, _ in chosen], int)
    known, wished = [], []
    for (row, holder), values in zip(chosen, settings):
        # A denoised copy starts with the edit of the RAW file, but without its history.
        owner = holder if holder["uuid"] in auto else row
        found = auto.get(owner["uuid"])
        if found == "final":
            found = auto_values("", None, values if owner is holder
                                else parse(unpack(row["settings"]) or ""))
        known.append(found)
        when = changed_at.get(owner["uuid"])
        wished.append(0.0 if when is None else wishes.at(known_wishes, when))
    examples = Examples(
        uuid=[row["uuid"] for row, _ in chosen],
        sha256=[row["sha256"] for row, _ in chosen],
        # The Z6 II is learned as the Z6, so its edits keep the Z6's habits up to date.
        camera=np.array([same_as(row["camera"]) for row, _ in chosen], dtype=object),
        taken=np.array([seconds(row["taken"]) for row, _ in chosen], float),
        folder=[row["expected"].rsplit("/", 1)[0] for row, _ in chosen],
        path=[row["expected"] for row, _ in chosen],
        settings=settings,
        edited=[holder["uuid"] for _, holder in chosen],
        start=[values_of(row, "before_settings") for row, _ in chosen],
        auto=known,
        after=[holder["after"] if holder["after_current"] else None for _, holder in chosen],
        orientation=[holder["orientation"] for _, holder in chosen],
        numbers=table.numbers[places],
        names=list(table.names),
        words={name: [values[p] for p in places] for name, values in table.words.items()},
        plugin=[plugin.get(holder["uuid"], plugin.get(row["uuid"])) for row, holder in chosen],
        wished=np.array(wished, float),
    )
    examples.shoot = shoots(examples.taken, examples.folder)
    examples.part = parts(examples)
    return examples


def shoots(taken: np.ndarray, folder: list[str]) -> np.ndarray:
    """A number per photo. The photos are in the order they were taken."""
    group = np.concatenate([[0], np.cumsum(np.diff(taken) > BREAK)]) if len(taken) else taken
    parent = list(range(int(group.max()) + 1 if len(taken) else 0))

    def top(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for number, name in zip(group, folder):
        a, b = top(int(number)), top(first.setdefault(name, int(number)))
        parent[max(a, b)] = min(a, b)
    return np.array([top(int(number)) for number in group], int)


def parts(examples: Examples) -> np.ndarray:
    """Which photos to learn from, and which two groups to keep for testing.

    Whole shoots are set aside, because photos of one shoot look alike and were often
    edited alike. Learning from half a shoot and testing on the other half would make
    the result look better than it is. Shoots that the plugin styled are not used for
    testing: the tool would be compared with itself.
    """
    total = len(examples)
    part = np.full(total, LEARN, dtype=object)
    sizes = Counter(examples.shoot.tolist())
    ours = Counter(examples.shoot[examples.by_plugin].tolist())
    by_hand = [s for s in sizes if ours[s] < sizes[s] / 2]
    ends = {s: examples.taken[examples.shoot == s].max() for s in sizes}
    latest = 0
    for s in sorted(by_hand, key=lambda s: -ends[s]):
        if latest >= NEWEST * total:
            break
        part[examples.shoot == s] = LATEST
        latest += sizes[s]

    def lot(s: int) -> str:
        first = min(u for u, number in zip(examples.uuid, examples.shoot) if number == s)
        return hashlib.sha256(f"test {first}".encode()).hexdigest()

    left = [s for s in by_hand if not (part[examples.shoot == s] == LATEST).any()]
    order = sorted((s for s in left if sizes[s] <= BIG * total), key=lot)
    main = {s: Counter(examples.camera[examples.shoot == s].tolist()).most_common(1)[0][0]
            for s in order}
    for camera in sorted(set(examples.camera.tolist())):
        mine = (examples.camera == camera) & (part != LATEST)
        want = SET_ASIDE * mine.sum()
        for s in order:
            here = examples.shoot == s
            if main[s] == camera and (mine & (here | (part == TEST))).sum() <= max(
                    1.15 * want, 1):
                part[here] = TEST
    return part
