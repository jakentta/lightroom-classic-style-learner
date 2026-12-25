"""Learns how you edit, and guesses settings for other photos.

Most of the edits start with Lightroom's Auto button and go on from there. So the
brightness sliders are learned in two steps. First what Auto gives: one model per
slider, from the measurements. Then what you usually change after that. If Lightroom
itself can do Auto for a new photo, the first step is not needed and the result is much
closer.

Straightening has its own model. For the rest your recent habits are the best guess:
no model came closer (see the report).

    python -m style_learner.learn
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np

from . import defaults, measure, wishes
from . import settings as S
from .archive import ArchiveError, now
from .collect import duration
from .config import ConfigError, load_config
from .examples import LATEST, LEARN, TEST, Examples, read
from .survey import AUTO_KEYS

VERSION = 3  # 2: what Lightroom sets at import, its version. 3: the area Denoise uses
FOLDER = "learned"  # inside the archive folder, because it is private too
RARE = 20  # a lens or a mode on fewer photos than this is not told apart
STYLE_SHOOTS = 16  # what is changed after Auto comes from this many of the newest shoots
CHOICE_SHOOTS = 8  # profile and lens corrections, from shoots with the same camera
FEW_SHOOTS, FEW_PHOTOS = 3, 20  # fewer than this say too little
# Cameras with a style of their own. In the author's photos only the drone differed clearly.
# For the other cameras one style together was as good or better.
OWN_STYLE = ("FC8482",)
# The angle model aims at the middle of what you would do. The author mostly turns a photo
# fully or not at all, so its guesses were too timid there. In folds of whole shoots, 1.25
# times the guess and no turn below a quarter of a degree came closest.
BOLD = 1.25
SMALL = 0.25  # degrees; a smaller turn is left out
STEEP = 8.0  # degrees; more than this is not straightening
# A photo that you left as the plugin made it was close enough, not exactly right: smaller
# corrections than these are hardly ever made.
CLOSE = {"Exposure2012": 0.1}
CLOSE_ELSE = 5.0  # all other sliders
PROFILE = "profile"  # Auto depends on the camera profile, so it is an input too
AS_SHOT = "As Shot"

SLIDER = {s.key: s for s in S.SLIDERS}
ANGLE = "angle"
# Only tested, to see if they could be learned.
EXTRAS = {"SharpenEdgeMasking": "Sharpening: Masking",
          "LuminanceSmoothing": "Noise Reduction: Luminance"}

# L1: aims at the middle of what you would do, so odd photos do not pull it away.
COMMON = {
    "objective": "l1", "num_leaves": 31, "feature_fraction": 0.3, "bagging_fraction": 0.7,
    "bagging_freq": 1, "lambda_l2": 5, "seed": 1, "deterministic": True,
    "force_col_wise": True, "verbose": -1, "num_threads": 6,
}
AUTO_WAY = ({"learning_rate": 0.03, "min_data_in_leaf": 40}, 1000)
ANGLE_WAY = ({"learning_rate": 0.05, "min_data_in_leaf": 100}, 600)
EXTRA_WAY = ({"learning_rate": 0.03, "min_data_in_leaf": 100, "num_leaves": 15}, 250)

ANGLE_INPUTS = (
    "shot.lean", "shot.pitch", "shot.focal_full_frame", "shot.shape", "shot.iso", "shot.time",
    "shot.aperture", "shot.scene_light", "shot.focus_x", "shot.focus_y", "shot.camera",
    "shot.lens", "shot.drive", "shot.focus_area", "detail.sky_share", "detail.smooth_share",
    "detail.smooth_top", "detail.sharp_ratio", "detail.subject_x", "detail.subject_spread",
    "tone.top_more",
)


# -------------------------------------------------------- what you did


def level_turn(settings: dict) -> float:
    """The angle that Lightroom's own Level (Upright) turned the photo by."""
    if S.upright_mode(settings) != "Level":
        return 0.0
    try:
        m = [float(v) for v in str(settings.get("UprightTransform_3", "")).split(",")]
        # Stored for a picture stretched to a square, so the two parts differ by its shape.
        sine = math.copysign(math.sqrt(max(0.0, -m[1] * m[3])), m[3])
        return math.degrees(math.atan2(sine, m[0]))
    except (ValueError, IndexError):
        return 0.0


def angle(settings: dict) -> float | None:
    """The whole turn, as Lightroom shows it. None if it says nothing about straightening."""
    if S.upright_mode(settings) not in ("Off", "Level"):
        return None
    turned = level_turn(settings) - float(settings.get("CropAngle") or 0)
    return turned if abs(turned) <= STEEP else None


def turned_again(examples: Examples, i: int) -> bool:
    """Did you change the turn after the plugin?"""
    left, now = angle(examples.plugin[i]), angle(examples.settings[i])
    return left != now and (left is None or now is None or abs(left - now) > 0.005)


def after_plugin(examples: Examples) -> list[str]:
    """What you changed on photos that the plugin had styled, in words."""
    ours = np.flatnonzero(examples.by_plugin)
    if not len(ours):
        return []
    lines = [f"{len(ours):,} photos were styled by the plugin. After it, you changed:"]
    turned = sum(turned_again(examples, i) for i in ours)
    lines.append(f"  the turn on {turned:,}")
    for key in AUTO_KEYS:
        moved = [S.slider_value(examples.settings[i], SLIDER[key])
                 - S.slider_value(examples.plugin[i], SLIDER[key]) for i in ours]
        moved = [m for m in moved if abs(m) > 1e-6]
        if moved:
            up = sum(m > 0 for m in moved)
            lines.append(f"  {SLIDER[key].name} on {len(moved):,} ({up:,} up, "
                         f"{len(moved) - up:,} down), mostly by "
                         f"{np.median(moved):+.{2 if key == 'Exposure2012' else 0}f}")
    return lines


def warmer(examples: Examples) -> tuple[np.ndarray, np.ndarray]:
    """White balance compared with as shot: warmth in mired, and Tint.

    Mired (a million divided by the Temperature) is used because a step of it looks the
    same everywhere: 8 is about 200 K at 5000 K.
    """
    kelvin = examples.get("colour.as_shot_temperature")
    tint = examples.get("colour.as_shot_tint")
    warmth, more = np.full(len(examples), np.nan), np.full(len(examples), np.nan)
    for i, s in enumerate(examples.settings):
        if S.white_balance(s) == AS_SHOT:
            warmth[i] = more[i] = 0
        elif s.get("Temperature") and s.get("CameraProfile") != "Embedded":
            # Another profile has other colours, so there its numbers cannot be compared.
            warmth[i] = 1e6 / kelvin[i] - 1e6 / float(s["Temperature"])
            more[i] = float(s.get("Tint") or 0) - tint[i]
    return warmth, more


def real(examples: Examples) -> dict[str, np.ndarray]:
    """What you did, as numbers."""
    found = {s.key: np.array([S.slider_value(t, s) for t in examples.settings], float)
             for s in S.SLIDERS}
    angles = [angle(s) for s in examples.settings]
    for i in np.flatnonzero(examples.by_plugin):
        if not turned_again(examples, i):
            angles[i] = None  # the tool's own guess: learning it would only repeat it
    found[ANGLE] = np.array([np.nan if a is None else a for a in angles], float)
    for key in EXTRAS:
        found[key] = np.array([float(s.get(key) or 0) for s in examples.settings], float)
    found["warmer"], found["more_tint"] = warmer(examples)
    return found


def auto(examples: Examples) -> dict[str, np.ndarray]:
    """What Lightroom's Auto had given, where the history tells."""
    return {key: np.array([np.nan if a is None else a.get(key, np.nan) for a in examples.auto],
                          float) for key in AUTO_KEYS}


def profile_of(settings: dict) -> str:
    return str(settings.get("CameraProfile") or "")


def look_of(settings: dict) -> dict | None:
    look = settings.get("Look")
    return look if isinstance(look, dict) and look.get("Name") else None


# --------------------------------------------------------------- habits


@dataclass
class Habits:
    """What you usually did lately with a camera."""

    camera: str
    shoots: int  # that the choices come from
    photos: int
    change: dict[str, float]  # on top of Auto
    profile: str
    look: dict | None
    lens_profile: dict[str, int]  # per lens; "" for a lens that is new
    remove_fringes: int  # Remove Chromatic Aberration

    def lens(self, name: str) -> int:
        return self.lens_profile.get(name, self.lens_profile[""])


def most(values) -> object:
    return Counter(values).most_common(1)[0][0]


def recent(examples: Examples, usable: np.ndarray, before: float | None,
           count: int) -> np.ndarray:
    """Photos of the newest shoots. If too few came before, the nearest later ones."""
    first, groups = {}, {}
    for i in np.flatnonzero(usable):
        shoot = int(examples.shoot[i])
        first[shoot] = min(first.get(shoot, math.inf), examples.taken[i])
        groups.setdefault(shoot, []).append(i)
    if before is None:
        order = sorted(groups, key=lambda s: -first[s])
    else:
        order = sorted(groups, key=lambda s: (first[s] >= before, abs(first[s] - before)))
        early = [s for s in order if first[s] < before]
        order = early if len(early) >= FEW_SHOOTS else order[:FEW_SHOOTS]
    return np.array([i for s in order[:count] for i in groups[s]], int)


def same_style(examples: Examples, camera: str) -> np.ndarray:
    """Photos that are edited in the same style as those of this camera."""
    if camera in OWN_STYLE:
        return examples.camera == camera
    return ~np.isin(examples.camera, OWN_STYLE)


def change_after_auto(examples: Examples, i: int, key: str) -> float:
    """Without the wish from config.toml, since the plugin adds that again."""
    return (S.slider_value(examples.settings[i], SLIDER[key]) - examples.auto[i][key]
            - (examples.wish[i] if key == "Vibrance" else 0))


def after_corrections(examples: Examples, places, key: str) -> float:
    """The usual change that the corrections of the plugin's photos ask for.

    The plain middle would stay where it is until more than half of the photos were corrected,
    also if all corrections go the same way. So the photos left alone are spread evenly over
    what is close enough: then the change moves by how many more went up than down. With no
    corrections, or as many up as down, it stays. A very small change is left out.
    """
    known = [i for i in places if key in (examples.auto[i] or {})]
    if not known:
        return 0.0
    values = np.array([change_after_auto(examples, i, key) for i in known], float)
    alone = np.array([abs(S.slider_value(examples.settings[i], SLIDER[key])
                          - S.slider_value(examples.plugin[i], SLIDER[key])) < 1e-6
                      for i in known], bool)
    close = CLOSE.get(key, CLOSE_ELSE)
    for given in np.unique(np.round(values[alone], 4)):
        here = np.flatnonzero(alone & (np.abs(values - given) < 1e-3))
        values[here] = given + close * np.linspace(-1, 1, 2 * len(here) + 1)[1::2]
    middle = round(float(np.median(values)), 2 if key == "Exposure2012" else 0)
    return middle if abs(middle) >= close / 2 else 0.0


def usual_change(examples: Examples, places) -> dict[str, float]:
    """What was mostly changed after Auto.

    Once there are enough photos that the plugin styled, only those count. What the plugin
    gave them already came from the older ones, so these would count twice, and would pull
    the change back although nobody corrected it that way.
    """
    ours = [i for i in places if examples.plugin is not None and examples.plugin[i] is not None]
    if len(ours) >= FEW_PHOTOS and len({int(examples.shoot[i]) for i in ours}) >= FEW_SHOOTS:
        return {key: after_corrections(examples, ours, key) for key in AUTO_KEYS}
    result = {}
    for key in AUTO_KEYS:
        values = [change_after_auto(examples, i, key)
                  for i in places if key in (examples.auto[i] or {})]
        result[key] = float(np.median(values)) if values else 0.0
    return result


def habits(examples: Examples, usable: np.ndarray, camera: str,
           before: float | None = None) -> Habits:
    """From the newest shoots, before the given time.

    The profile and the lens corrections are never taken from another camera: they must
    fit this one.
    """
    if not usable.any():
        raise ArchiveError("There are no photos to learn from.")
    # Without knowing the wish in a photo, it would be taken for a habit and added again.
    with_auto = (usable & ~np.isnan(examples.wish)
                 & np.array([bool(a) for a in examples.auto], bool))
    styled = recent(examples, with_auto & same_style(examples, camera), before, STYLE_SHOOTS)
    if len(styled) < FEW_PHOTOS:
        styled = recent(examples, with_auto, before, STYLE_SHOOTS)
    change = usual_change(examples, styled)
    own = recent(examples, usable & (examples.camera == camera), before, CHOICE_SHOOTS)
    if not len(own):
        return Habits(camera, 0, 0, change, "", None, {"": 0}, 1)
    profile = most(profile_of(examples.settings[i]) for i in own)
    looks = [look_of(examples.settings[i]) for i in own
             if profile_of(examples.settings[i]) == profile]
    look_name = most((look or {}).get("Name", "") for look in looks)
    look = next((k for k in looks if k and k["Name"] == look_name), None)
    switches = {i: int(examples.settings[i].get("LensProfileEnable") or 0) for i in own}
    lens = examples.words["shot.lens"]
    per_lens = {name: most(switches[i] for i in own if lens[i] == name)
                for name in {lens[i] for i in own}}
    per_lens[""] = most(switches.values())
    return Habits(
        camera, len({int(examples.shoot[i]) for i in own}), len(own), change, profile, look,
        per_lens,
        most(int(examples.settings[i].get("AutoLateralCA") or 0) for i in own))


# --------------------------------------------------------------- models


@dataclass
class Inputs:
    """Turns measurements into the table of numbers that the models read."""

    names: list[str]
    words: dict[str, list[str]]  # the known values of each

    @classmethod
    def learn(cls, examples: Examples, usable: np.ndarray) -> Inputs:
        words = {**examples.words, PROFILE: [profile_of(s) for s in examples.settings]}
        known = {}
        for name, values in words.items():
            counts = Counter(v for v, use in zip(values, usable) if use and v)
            known[name] = [v for v, n in counts.most_common() if n >= RARE]
        return cls(list(examples.names), known)

    @property
    def columns(self) -> list[str]:
        return self.names + list(self.words)

    def table(self, names: list[str], numbers: np.ndarray, words: dict[str, list[str]],
              profiles: list[str]) -> np.ndarray:
        place = {name: n for n, name in enumerate(names)}
        result = np.full((len(numbers), len(self.columns)), np.nan)
        for n, name in enumerate(self.names):
            if name in place:
                result[:, n] = numbers[:, place[name]]
        for n, (name, known) in enumerate(self.words.items(), len(self.names)):
            code = {value: number for number, value in enumerate(known)}
            values = profiles if name == PROFILE else words.get(name, [""] * len(numbers))
            result[:, n] = [code.get(value, np.nan) for value in values]
        return result

    def for_angle(self) -> list[int]:
        return [n for n, name in enumerate(self.columns)
                if name.startswith("lines.") or name in ANGLE_INPUTS]


def mirrored(columns: list[str], table: np.ndarray) -> np.ndarray:
    """The measurements as they would be in a mirror: every tilt the other way."""
    result = table.copy()
    for n, name in enumerate(columns):
        key = name.partition(".")[2]
        if name in ("shot.focus_x", "detail.subject_x"):
            result[:, n] = 1 - result[:, n]
        elif name == "shot.lean" or (name.startswith("lines.") and not key.endswith(
                ("count", "length", "_agree", "_amount"))):
            result[:, n] = -result[:, n]
    return result


@dataclass
class Models:
    inputs: Inputs
    boosters: dict[str, lgb.Booster]

    def table(self, examples: Examples, profiles: list[str]) -> np.ndarray:
        return self.inputs.table(examples.names, examples.numbers, examples.words, profiles)

    def guess(self, table: np.ndarray) -> dict[str, np.ndarray]:
        """Auto's sliders as the models imitate them, and the angle."""
        found = {}
        for key, booster in self.boosters.items():
            if key == ANGLE:
                use = self.inputs.for_angle()
                columns = [self.inputs.columns[n] for n in use]
                found[key] = (booster.predict(table[:, use])
                              - booster.predict(mirrored(columns, table[:, use]))) / 2
            else:
                found[key] = booster.predict(table)
        return found


def train(table: np.ndarray, target: np.ndarray, columns: list[str], words, way) -> lgb.Booster:
    known = ~np.isnan(target)
    if known.sum() < FEW_PHOTOS:
        raise ArchiveError("There are too few photos to learn from.")
    data = lgb.Dataset(table[known], target[known], feature_name=[c.replace(".", "_")
                                                                  for c in columns],
                       categorical_feature=[n for n, c in enumerate(columns) if c in words])
    return lgb.train({**COMMON, **way[0]}, data, way[1])


def fit(examples: Examples, usable: np.ndarray, say=print, extras: bool = False) -> Models:
    """One model per setting, from the usable photos only."""
    inputs = Inputs.learn(examples, usable)
    models = Models(inputs, {})
    table = models.table(examples, [profile_of(s) for s in examples.settings])[usable]
    columns = inputs.columns
    given, done = auto(examples), real(examples)
    for key in AUTO_KEYS:
        say(f"  learning {SLIDER[key].name}")
        models.boosters[key] = train(table, given[key][usable], columns, inputs.words, AUTO_WAY)
    say("  learning straightening")
    use = inputs.for_angle()
    names = [columns[n] for n in use]
    part, target = table[:, use], done[ANGLE][usable]
    # Each photo is also learned from in a mirror, where it needs the opposite angle.
    models.boosters[ANGLE] = train(np.vstack([part, mirrored(names, part)]),
                                   np.concatenate([target, -target]), names, inputs.words,
                                   ANGLE_WAY)
    for key, name in EXTRAS.items() if extras else ():
        say(f"  learning {name}")
        models.boosters[key] = train(table, done[key][usable], columns, inputs.words, EXTRA_WAY)
    return models


# ---------------------------------------------------------------- guess


def tidy(key: str, value: np.ndarray) -> np.ndarray:
    """Rounded and limited the way Lightroom's slider is."""
    if key == "Exposure2012":
        return np.clip(np.round(value, 2), -5, 5)
    low = 0 if key in EXTRAS else -100
    return np.clip(np.round(value), low, 100)


def tidy_angle(value: np.ndarray) -> np.ndarray:
    value = value * BOLD
    return np.where(np.abs(value) < SMALL, 0.0, np.round(value, 2))


@dataclass
class Guess:
    """Guessed settings, one entry per photo."""

    alone: dict[str, np.ndarray] = field(default_factory=dict)  # from the photo alone
    after_auto: dict[str, np.ndarray] = field(default_factory=dict)  # Lightroom did Auto
    profile: list[str] = field(default_factory=list)
    look: list[str] = field(default_factory=list)
    lens_profile: np.ndarray = None
    remove_fringes: np.ndarray = None


def guess(examples: Examples, models: Models, usual: list[Habits]) -> Guess:
    """usual: the habits that belong to each photo."""
    lens = examples.words["shot.lens"]
    result = Guess(profile=[h.profile for h in usual],
                   look=[(h.look or {}).get("Name", "") for h in usual],
                   lens_profile=np.array([h.lens(name) for h, name in zip(usual, lens)], int),
                   remove_fringes=np.array([h.remove_fringes for h in usual], int))
    found = models.guess(models.table(examples, result.profile))
    given = auto(examples)
    for key in AUTO_KEYS:
        change = np.array([h.change[key] for h in usual])
        result.alone[key] = tidy(key, found[key] + change)
        result.after_auto[key] = tidy(key, given[key] + change)
    for key in EXTRAS:
        if key in found:
            result.alone[key] = tidy(key, found[key])
    result.alone[ANGLE] = tidy_angle(found[ANGLE])
    return result


def habits_for(examples: Examples, usable: np.ndarray) -> list[Habits]:
    """For each photo what your habits were before its shoot, as far as usable."""
    known, result = {}, []
    start = {s: examples.taken[examples.shoot == s].min() for s in set(examples.shoot.tolist())}
    for shoot, camera in zip(examples.shoot.tolist(), examples.camera.tolist()):
        key = shoot, camera
        if key not in known:
            known[key] = habits(examples, usable & (examples.shoot != shoot), camera,
                                start[shoot])
        result.append(known[key])
    return result


# -------------------------------------------------------- save and load


def save(folder: Path, models: Models, usual: dict[str, Habits], about: dict) -> None:
    """Written next to the old one first, so a stopped run never leaves half of it."""
    fresh = folder.with_name(folder.name + ".part")
    if fresh.exists():
        shutil.rmtree(fresh)
    fresh.mkdir(parents=True)
    for key, booster in models.boosters.items():
        # Not booster.save_model: that cannot handle every folder name.
        (fresh / f"{key}.txt").write_text(booster.model_to_string(), encoding="utf-8")
    (fresh / "learned.json").write_text(json.dumps({
        "version": VERSION, "made": now(), **about,
        "names": models.inputs.names, "words": models.inputs.words,
        "models": list(models.boosters),
        "habits": {camera: asdict(h) for camera, h in usual.items()},
    }, indent=1), encoding="utf-8")
    if folder.exists():
        shutil.rmtree(folder)
    fresh.rename(folder)


def load(folder: Path) -> tuple[Models, dict[str, Habits], dict]:
    try:
        about = json.loads((folder / "learned.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ArchiveError("Nothing is learned yet. Run:  python -m style_learner.learn") from None
    if about["version"] != VERSION:
        raise ArchiveError("This was learned by another version of the tool. Learn again.")
    boosters = {key: lgb.Booster(model_str=(folder / f"{key}.txt").read_text(encoding="utf-8"))
                for key in about["models"]}
    usual = {camera: Habits(**h) for camera, h in about.pop("habits").items()}
    return Models(Inputs(about["names"], about["words"]), boosters), usual, about


def version_number(text) -> tuple[int, ...]:
    try:
        return tuple(int(part) for part in str(text).split("."))
    except ValueError:
        return ()


def newest_versions(examples: Examples) -> dict[str, str]:
    """The newest Lightroom settings version seen, so an XMP file looks like Lightroom's."""
    found = max((s for s in examples.settings if s.get("Version") and s.get("ProcessVersion")),
                key=lambda s: version_number(s["Version"]), default={})
    return {"Version": str(found.get("Version", "19.0.1")),
            "ProcessVersion": str(found.get("ProcessVersion", "15.4"))}


def newest(examples: Examples, usable: np.ndarray) -> dict[str, Habits]:
    """Habits now, per camera. The one called "" is for a camera that is not known yet."""
    return {camera: habits(examples, usable, camera)
            for camera in ["", *sorted(set(examples.camera[usable].tolist()))]}


# ----------------------------------------------------------------- main


def check_enough(examples: Examples, usable: np.ndarray) -> None:
    """Say what is missing, instead of stopping somewhere halfway."""
    started = sum(bool(a) for a in examples.auto)
    left = int((usable & np.array([bool(a) for a in examples.auto], bool)).sum())
    if left >= FEW_PHOTOS:
        return
    text = (f"There are too few photos to learn from. Of your {len(examples):,} edited photos "
            f"in {len(set(examples.shoot.tolist())):,} shoots, {started:,} started with "
            f"Lightroom's Auto button. Without the shoots kept for testing {left:,} of those "
            f"are left, and at least {FEW_PHOTOS} are needed. ")
    raise ArchiveError(text + (
        "Edit more shoots that way and run this again." if started else
        "If you do use Auto: this tool only understands Lightroom in English."))


def learn(folder: Path, report: str, say=print) -> int:
    from . import learn_check  # only this command needs it

    started = time.monotonic()
    say("Reading measurements and edits...")
    examples = read(folder)
    if not len(examples):
        raise ArchiveError("There are no edited photos in the archive.")
    usable = examples.part == LEARN
    counts = Counter(examples.part.tolist())
    say(f"{len(examples):,} edited photos in {len(set(examples.shoot.tolist())):,} shoots: "
        f"{counts[LEARN]:,} to learn from, {counts[TEST]:,} kept for testing, and the newest "
        f"{counts[LATEST]:,} kept for a second test.")
    for line in after_plugin(examples):
        say(line)
    check_enough(examples, usable)
    say("Learning what Lightroom sets at import...")
    index = measure.open_index(folder)
    try:
        common = {"defaults": defaults.learn(index), "versions": newest_versions(examples),
                  "areas": defaults.learn_areas(index)}
    finally:
        index.close()
    say("Learning, without the photos kept for testing:")
    models = fit(examples, usable, say, extras=True)
    about = {"photos": int(usable.sum()), "left_out": "the photos kept for testing", **common}
    save(folder / FOLDER / "test", models, newest(examples, usable), about)
    say("Testing...")
    learn_check.check(folder, examples, models, report, say)
    say("Learning once more, now from all photos, for real use:")
    everything = np.ones(len(examples), bool)
    save(folder / FOLDER / "all", fit(examples, everything, say), newest(examples, everything),
         {"photos": len(examples), "left_out": "", **common})
    say(f"Finished in {duration(time.monotonic() - started)}.")
    return 0


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    argparse.ArgumentParser(
        description="Learn from the archive, test honestly, and write a report."
    ).parse_args(arguments)
    try:
        config = load_config()
        wishes.note(config.archive, config.vibrance_change)
        return learn(config.archive, "learning", lambda text: print(text, flush=True))
    except (ConfigError, ArchiveError, OSError, sqlite3.Error) as problem:
        print(f"Stopped: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
