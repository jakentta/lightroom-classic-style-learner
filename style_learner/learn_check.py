"""Compares guessed settings with your real ones, and makes a local page.

Only photos of shoots that the models never saw are used.
"""

from __future__ import annotations

import base64
import io
import json
import random
import sqlite3
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from . import learn, measure
from . import settings as S
from .archive import unpack
from .archive_check import REPORTS
from .examples import LATEST, LEARN, TEST, Examples
from .learn import ANGLE, EXTRAS, SLIDER
from .measure_check import number
from .previews import TURN
from .report import write_report
from .survey import AUTO_KEYS, Table

# A difference this small is hard to see in the photo.
ROOM = {
    "Exposure2012": 0.2, "Contrast2012": 5, "Highlights2012": 10, "Shadows2012": 10,
    "Whites2012": 10, "Blacks2012": 5, "Vibrance": 5, "Saturation": 3,
    "SharpenEdgeMasking": 10, "LuminanceSmoothing": 10, ANGLE: 0.5, "warmer": 8, "more_tint": 4,
}
TURNED = 0.15  # degrees; less is not called straightened
CLEARLY = 0.2  # degrees; a difference worth counting
ENOUGH = 10  # with fewer photos than this, a number says nothing
GROUPS = {TEST: "shoots kept for testing", LATEST: "the newest shoots"}


def digits(key: str) -> int:
    return 2 if key in ("Exposure2012", ANGLE) else 1


def miss(guessed, wanted, where) -> float:
    """How far off on average."""
    off = np.abs(np.asarray(guessed, float) - wanted)[where]
    off = off[~np.isnan(off)]
    return float(off.mean()) if len(off) >= ENOUGH else float("nan")


def close(guessed, wanted, where, room: float) -> float:
    """How often the difference is hard to see, in percent."""
    off = np.abs(np.asarray(guessed, float) - wanted)[where]
    off = off[~np.isnan(off)]
    return 100 * float(np.mean(off <= room + 1e-9)) if len(off) >= ENOUGH else float("nan")


@dataclass
class Comparison:
    examples: Examples
    guess: learn.Guess
    real: dict[str, np.ndarray]
    auto: dict[str, np.ndarray]
    start: dict[str, np.ndarray]
    usual: dict[str, float]  # Your usual value, from the photos that were learned from
    twins: list[tuple[int, int]]

    @classmethod
    def make(cls, examples: Examples, models: learn.Models) -> Comparison:
        usable = examples.part == LEARN
        usual = learn.habits_for(examples, usable)
        real = learn.real(examples)
        start = {s.key: np.array([S.slider_value(t, s) for t in examples.start], float)
                 for s in S.SLIDERS}
        for key in EXTRAS:
            start[key] = np.array([float(s.get(key) or 0) for s in examples.start], float)
        return cls(examples, learn.guess(examples, models, usual), real, learn.auto(examples),
                   start, {k: float(np.nanmedian(v[usable])) for k, v in real.items()},
                   twins(examples))

    def part(self, name: str) -> np.ndarray:
        return self.examples.part == name

    @property
    def tested(self) -> np.ndarray:
        # Not the plugin's photos: the tool would be compared with itself.
        return (self.part(TEST) | self.part(LATEST)) & ~self.examples.by_plugin

    @property
    def with_auto(self) -> np.ndarray:
        return ~np.isnan(np.stack([self.auto[k] for k in AUTO_KEYS])).any(axis=0)


def twins(examples: Examples) -> list[tuple[int, int]]:
    """Photos taken within 2 seconds that look nearly the same."""
    if len(examples) < 2:
        return []
    a, b = np.arange(len(examples) - 1), np.arange(1, len(examples))
    same = (examples.taken[b] - examples.taken[a] <= 2) & (examples.camera[a] == examples.camera[b])
    for name, room in (("tone.p5", 0.06), ("tone.p50", 0.03), ("tone.p95", 0.03),
                       ("shot.focal", 0.01)):
        values = examples.get(name)
        same &= np.abs(values[a] - values[b]) < room
    return list(zip(a[same].tolist(), b[same].tolist()))


# --------------------------------------------------------------- tables


def summary_table(c: Comparison) -> Table:
    """The whole report in a few lines."""
    def both(values) -> str:
        """The two tests, as "71% (newest shoots 65%)"."""
        first, second = (values(c.part(part)) for part in (TEST, LATEST))
        text = f"{number(first, 0)}%"
        return text + (f" (newest shoots {number(second, 0)}%)" if np.isfinite(second) else "")

    def sliders(source):
        return lambda here: float(np.mean([
            close(source[k], c.real[k], here & c.with_auto, ROOM[k]) for k in AUTO_KEYS]))

    def exposure(source):
        return lambda here: close(source["Exposure2012"], c.real["Exposure2012"],
                                  here & c.with_auto, ROOM["Exposure2012"])

    def share(flags, where):
        return lambda here: (100 * float(np.mean(flags[here & where]))
                             if (here & where).sum() >= ENOUGH else float("nan"))

    zero = np.zeros(len(c.examples))
    wanted, guessed = c.real[ANGLE], c.guess.alone[ANGLE]
    turns = (guessed != 0) & ~np.isnan(wanted)
    right = np.array([a == learn.profile_of(s) for a, s in zip(c.guess.profile,
                                                               c.examples.settings)])
    everything = np.ones(len(zero), bool)
    angle = (f"It turns {both(share(guessed != 0, ~np.isnan(wanted)))} of the photos. Of these, "
             f"{both(share(np.abs(guessed - wanted) < np.abs(wanted) - 0.1, turns))} come closer "
             "to your angle, and "
             f"{both(share(np.abs(guessed - wanted) > np.abs(wanted) + 0.1, turns))} further away.")
    return Table(
        "In short", ["Part", "How close", "What the tool does"], [
            ["Brightness and colour sliders, if Lightroom does Auto first",
             f"A slider is close enough in {both(sliders(c.guess.after_auto))} of the photos, "
             f"Exposure in {both(exposure(c.guess.after_auto))}.",
             "Adds your usual changes to Auto's values."],
            ["The same, by the tool alone",
             f"A slider is close enough in {both(sliders(c.guess.alone))} of the photos, "
             f"Exposure in {both(exposure(c.guess.alone))}.",
             "Guesses what Auto would give, and adds your usual changes."],
            ["White balance",
             f"As Shot is close enough in warmth in "
             f"{both(lambda here: close(zero, c.real['warmer'], here, ROOM['warmer']))} of the "
             "photos.", "Leaves it As Shot."],
            ["Straightening", angle,
             f"Turns only if it is at least {learn.SMALL} degree."],
            ["Camera profile", f"Right in {both(share(right, everything))} of the photos.",
             "Uses the one you used lately with the camera."],
            ["Texture, Clarity, Dehaze, Tone Curve, Color Mixer, Color Grading, Calibration",
             "You use these too seldom to learn from.", "Leaves them at zero."]],
        "Close enough means a difference that is hard to see. The limits are in the tables.")


def parts_table(c: Comparison) -> Table:
    e, rows = c.examples, []
    for camera in [*sorted(set(e.camera.tolist())), "All cameras"]:
        mine = np.ones(len(e), bool) if camera == "All cameras" else e.camera == camera
        row = [camera]
        for part in (LEARN, TEST, LATEST):
            here = mine & (e.part == part)
            row += [int(here.sum()), len(set(e.shoot[here].tolist()))]
        rows.append(row)
    return Table(
        "Which photos were used", ["Camera", "Learned from", "Shoots", "Kept for testing",
                                   "Shoots", "The newest", "Shoots"], rows,
        "Whole shoots are kept for testing, never half a shoot, because photos of one shoot look "
        "alike. The newest shoots are a second test, the way the tool will be used: it has "
        "only seen older photos.")


def sliders_table(c: Comparison, part: str) -> Table:
    here = c.part(part) & c.with_auto
    a, b = (np.array(side, int) for side in zip(*c.twins)) if c.twins else ([], [])
    rows = []
    for key in AUTO_KEYS:
        wanted, n = c.real[key], digits(key)
        own = np.abs(wanted[a] - wanted[b]).mean() if len(a) >= ENOUGH else float("nan")
        rows.append([
            SLIDER[key].name,
            number(miss(c.start[key], wanted, here), n),
            number(miss(np.full(len(wanted), c.usual[key]), wanted, here), n),
            number(miss(c.guess.alone[key], wanted, here), n),
            number(miss(c.auto[key], wanted, here), n),
            number(miss(c.guess.after_auto[key], wanted, here), n),
            number(own, n)])
    return Table(
        f"Brightness and colour: how far off on average ({GROUPS[part]})",
        ["Slider", "As imported", "Always your usual value", "The tool alone",
         "Lightroom's Auto", "Auto, then your usual changes",
         "Two nearly identical photos of yours"], rows,
        f"{int(here.sum()):,} photos where the history tells what Auto gave. The last column "
        "shows how much your own edits differ between photos taken within 2 seconds. Nobody "
        "can be expected to come closer than that.")


def close_table(c: Comparison, part: str) -> Table:
    here = c.part(part) & c.with_auto
    rows = []
    for key in AUTO_KEYS:
        wanted, room = c.real[key], ROOM[key]
        rows.append([f"{SLIDER[key].name}, within {room:g}"] + [
            number(close(values, wanted, here, room), 0) for values in (
                c.start[key], np.full(len(wanted), c.usual[key]), c.guess.alone[key],
                c.auto[key], c.guess.after_auto[key])])
    return Table(
        f"The same, as how often it is close enough, % ({GROUPS[part]})",
        ["Slider, and what counts as close", "As imported", "Always your usual value",
         "The tool alone", "Lightroom's Auto", "Auto, then your usual changes"], rows)


def without_auto_table(c: Comparison) -> Table | None:
    here = c.tested & ~c.with_auto
    if here.sum() < ENOUGH:
        return None
    rows = [[SLIDER[key].name,
             number(miss(c.start[key], c.real[key], here), digits(key)),
             number(miss(np.full(len(here), c.usual[key]), c.real[key], here), digits(key)),
             number(miss(c.guess.alone[key], c.real[key], here), digits(key))]
            for key in AUTO_KEYS]
    return Table(
        "Photos you edited without Auto, or where it is not known: how far off on average",
        ["Slider", "As imported", "Always your usual value", "The tool alone"], rows,
        f"{int(here.sum()):,} photos of both tests together.")


def changes_table(c: Comparison) -> Table:
    known = c.with_auto & ~np.isnan(c.examples.wish)
    habits = learn.newest(c.examples, np.ones(len(known), bool))
    rows = []
    for key in AUTO_KEYS:
        wish = c.examples.wish if key == "Vibrance" else 0  # added by the plugin, not by habit
        change = (c.real[key] - c.auto[key] - wish)[known]
        moved = np.abs(change) > 1e-6
        n = digits(key) if key == "Exposure2012" else 0
        now = {camera: h.change[key] for camera, h in habits.items() if camera}
        values = ", ".join(f"{camera} {number(v, n, True)}" for camera, v in now.items()
                           if abs(v) > 1e-9)
        rows.append([SLIDER[key].name, number(100 * moved.mean(), 0),
                     number(np.median(change[moved]), n, True) if moved.any() else "-",
                     number(np.percentile(change[moved], 10), n, True) if moved.any() else "-",
                     number(np.percentile(change[moved], 90), n, True) if moved.any() else "-",
                     values or "leave it"])
    return Table(
        "What you change after Auto",
        ["Slider", "Changed in, % of photos", "Usual change", "Low end", "High end",
         "Your habit now, per camera"], rows,
        f"{int(known.sum()):,} photos. 8 out of 10 changes lie between the low and the high "
        "end. How much you change differs from shoot to shoot, but not in a way that shows "
        "in the photos: models that tried to guess it were worse than simply using your "
        f"habit in the last {learn.STYLE_SHOOTS} shoots.")


def balance_table(c: Comparison) -> Table:
    rows, e = [], c.examples
    mode = np.array([S.white_balance(s) for s in e.settings], dtype=object)
    for name, here in _groups(c):
        warm, tint = c.real["warmer"], c.real["more_tint"]
        zero = np.zeros(len(e))
        known = here & ~np.isnan(warm)
        if known.sum() < ENOUGH:
            continue
        rows.append([name, int(known.sum()), number(100 * np.mean(mode[known] == learn.AS_SHOT), 0),
                     number(close(zero, warm, known, ROOM["warmer"]), 0),
                     number(close(zero, tint, known, ROOM["more_tint"]), 0),
                     number(miss(zero, warm, known), 1), number(miss(zero, tint, known), 1)])
    return Table(
        "White balance, if it is left As Shot",
        ["Photos", "Number", "You left As Shot, %", "Warmth close enough, %",
         "Tint close enough, %", "Warmth off on average", "Tint off on average"], rows,
        "Warmth is counted in mired: 8 is about 200 K at 5000 K, and counts as close. When you "
        "do change it, the change is mostly small, and whether you change it differs from "
        "shoot to shoot. No model came closer than leaving it As Shot, so the tool does that.")


def _groups(c: Comparison):
    yield "Shoots kept for testing", c.part(TEST)
    yield "The newest shoots", c.part(LATEST)
    for camera in sorted(set(c.examples.camera.tolist())):
        yield f"{camera}, both tests", c.tested & (c.examples.camera == camera)


def angle_table(c: Comparison) -> Table:
    wanted, guessed = c.real[ANGLE], c.guess.alone[ANGLE]
    zero, rows = np.zeros(len(wanted)), []
    for name, here in _groups(c):
        here = here & ~np.isnan(wanted)
        if here.sum() < ENOUGH:
            continue
        off, before = np.abs(guessed - wanted)[here], np.abs(wanted)[here]
        turned = np.abs(wanted[here]) >= TURNED
        rows.append([
            name, int(here.sum()), number(100 * turned.mean(), 0),
            number(miss(zero, wanted, here), 2), number(miss(guessed, wanted, here), 2),
            number(close(zero, wanted, here, ROOM[ANGLE]), 0),
            number(close(guessed, wanted, here, ROOM[ANGLE]), 0),
            number(100 * np.mean(guessed[here] != 0), 0),
            number(100 * np.mean(off < before - CLEARLY), 0),
            number(100 * np.mean(off > before + CLEARLY), 0)])
    return Table(
        "Straightening",
        ["Photos", "Number", "You turned, %", "Left alone: off by", "The tool: off by",
         "Left alone: within 0.5 degree, %", "The tool: within 0.5 degree, %",
         "The tool turns, %", "Clearly better, %", "Clearly worse, %"], rows,
        f"Off by: in degrees, on average. Clearly: by more than {CLEARLY} degree. The tool "
        f"leaves a photo alone if it would turn it less than {learn.SMALL} degree.")


def sure_table(c: Comparison) -> Table:
    wanted, guessed = c.real[ANGLE], c.guess.alone[ANGLE]
    here = c.tested & ~np.isnan(wanted)
    rows = []
    for low, high in ((0, 0.01), (0.01, 0.5), (0.5, 0.8), (0.8, 1.2), (1.2, 2), (2, 9)):
        mine = here & (np.abs(guessed) >= low) & (np.abs(guessed) < high)
        if mine.sum() < ENOUGH:
            continue
        turned = np.abs(wanted[mine]) >= TURNED
        same = np.sign(wanted[mine][turned]) == np.sign(guessed[mine][turned])
        off, before = np.abs(guessed - wanted)[mine], np.abs(wanted)[mine]
        rows.append([
            "left alone" if low == 0 else f"{max(low, learn.SMALL):g} to {high:g} degrees"
            if high < 9 else f"more than {low:g} degrees", int(mine.sum()),
            number(100 * turned.mean(), 0),
            number(100 * same.mean(), 0) if low and turned.any() else "-",
            number(100 * np.mean(off < before - 0.1), 0),
            number(100 * np.mean(off > before + 0.1), 0)])
    return Table(
        "Straightening: how sure is the tool?",
        ["The tool turns", "Photos", "You turned too, %", "Then in the same direction, %",
         "Better than leaving alone, %", "Worse, %"], rows, "Both tests together.")


def level_table(c: Comparison) -> Table | None:
    wanted, guessed = c.real[ANGLE], c.guess.alone[ANGLE]
    level = np.array([learn.level_turn(s) for s in c.examples.settings])
    used = c.tested & ~np.isnan(wanted) & np.array(
        [S.upright_mode(s) == "Level" for s in c.examples.settings])
    corrected = used & (np.abs(wanted - level) > 0.02)
    rows = []
    for name, here in (("All photos with Level", used),
                       ("Those that you then turned yourself", corrected)):
        if here.sum() < ENOUGH:
            continue
        rows.append([name, int(here.sum())] + [
            text for values in (np.zeros(len(wanted)), level, guessed)
            for text in (number(miss(values, wanted, here), 2),
                         number(close(values, wanted, here, ROOM[ANGLE]), 0))])
    return Table(
        "Compared with Lightroom's own Level (the Auto button of the Crop tool)",
        ["Photos", "Number", "Left alone: off by", "Within 0.5 degree, %",
         "Level: off by", "Within 0.5 degree, %", "The tool: off by", "Within 0.5 degree, %"],
        rows,
        "The first row favours Level: where you accepted it, it counts as exactly right, even "
        "if you did not look. The second row favours the tool, because Level was wrong there."
    ) if rows else None


def choices_table(c: Comparison) -> Table:
    e = c.examples
    usable = e.part == LEARN
    real = {
        "Camera profile": [learn.profile_of(s) for s in e.settings],
        "Enable Profile Corrections (lens)": [int(s.get("LensProfileEnable") or 0)
                                              for s in e.settings],
        "Remove Chromatic Aberration": [int(s.get("AutoLateralCA") or 0) for s in e.settings]}
    start = [[learn.profile_of(s) for s in e.start],
             [int(s.get("LensProfileEnable") or 0) for s in e.start],
             [int(s.get("AutoLateralCA") or 0) for s in e.start]]
    guessed = [c.guess.profile, c.guess.lens_profile.tolist(), c.guess.remove_fringes.tolist()]
    rows = []
    for (name, values), before, mine in zip(real.items(), start, guessed):
        # The usual choice with the camera, over all years.
        per_camera = {camera: Counter(v for v, cam, use in zip(values, e.camera, usable)
                                      if use and cam == camera).most_common(1)
                      for camera in set(e.camera.tolist())}
        for part in (TEST, LATEST):
            here = np.flatnonzero(c.part(part))
            if len(here) < ENOUGH:
                continue

            def right(options):
                return number(100 * np.mean([options[i] == values[i] for i in here]), 0)

            always = [per_camera[cam][0][0] if per_camera[cam] else None for cam in e.camera]
            rows.append([f"{name} ({GROUPS[part]})", len(here), right(before), right(always),
                         right(mine)])
    return Table(
        "Choices: how often right, %",
        ["Choice", "Photos", "As imported", "Your usual with the camera",
         f"Your habit in the last {learn.CHOICE_SHOOTS} shoots"], rows,
        "You choose these for a whole shoot at a time, and it changes over the years.")


def extras_table(c: Comparison) -> Table:
    rows = []
    for key, name in EXTRAS.items():
        for part in (TEST, LATEST):
            here, wanted = c.part(part), c.real[key]
            if here.sum() < ENOUGH:
                continue
            rows.append([
                f"{name} ({GROUPS[part]})", int(here.sum()),
                number(miss(c.start[key], wanted, here), 1),
                number(miss(np.full(len(wanted), c.usual[key]), wanted, here), 1),
                number(miss(c.guess.alone[key], wanted, here), 1),
                number(close(c.start[key], wanted, here, ROOM[key]), 0),
                number(close(c.guess.alone[key], wanted, here, ROOM[key]), 0)])
    return Table(
        "Not on your list, but could it be learned?",
        ["Slider", "Photos", "As imported: off by", "Always your usual: off by",
         "The tool: off by", "As imported: within 10, %", "The tool: within 10, %"], rows)


def unused_table(c: Comparison) -> Table:
    rows, e = [], c.examples
    total = len(e)

    def add(name, flags):
        used = np.array(flags, bool)
        rows.append([name, int(used.sum()), number(100 * used.mean(), 1),
                     len(set(e.shoot[used].tolist()))])

    for key in ("Texture", "Clarity2012", "Dehaze"):
        add(SLIDER[key].name, np.abs(c.real[key]) > 1e-6)
    add("Tone Curve", [S.has_tone_curve(s) or any(
        S.is_moved(s, x) for x in S.SLIDERS if x.key.startswith("Parametric"))
        for s in e.settings])
    for text, start in (("Color Mixer (HSL)", "Color Mixer"), ("Color Grading", "Color Grading"),
                        ("Calibration", "Calibration"),
                        ("Transform sliders", "Transform")):
        sliders = [x for x in S.SLIDERS if x.name.startswith(start)]
        add(text, [any(S.is_moved(s, x) for x in sliders) for s in e.settings])
    add("Black and white", [bool(s.get("ConvertToGrayscale")) for s in e.settings])
    return Table(
        "Settings you use too seldom to learn",
        ["Setting", "Photos", "% of all", "Shoots"], rows,
        f"Of {total:,} edited photos. The tool leaves these at zero. Calibration has enough "
        "photos only within very few shoots, so it cannot be told what they have in common.")


def kinds(e: Examples) -> np.ndarray:
    """A rough guess at the subject, from the camera, the lens and the picture."""
    focal, sky, scene = (e.get(n) for n in ("shot.focal_full_frame", "detail.sky_share",
                                            "shot.scene_light"))
    result = np.full(len(e), "Other photos", dtype=object)
    long = focal >= np.log2(180)
    result[long] = "Long lens"
    result[long & (sky > 0.45)] = "Long lens, mostly sky"
    result[scene < 6] = "Dark place"
    result[e.camera == "FC8482"] = "Drone"
    return result


def bad_table(c: Comparison) -> Table:
    e, rows = c.examples, []
    kind = kinds(e)
    groups = [(camera, e.camera == camera) for camera in sorted(set(e.camera.tolist()))]
    groups += [(name, kind == name) for name in sorted(set(kind.tolist()))]
    for name, mine in groups:
        here = c.tested & mine
        if here.sum() < ENOUGH:
            continue
        known = here & c.with_auto
        rows.append([name, int(here.sum())] + [
            number(miss(c.guess.alone[k], c.real[k], here), digits(k))
            for k in ("Exposure2012", "Highlights2012", "Shadows2012", "Whites2012")]
            + [number(miss(c.guess.after_auto[k], c.real[k], known), digits(k))
               for k in ("Exposure2012", "Highlights2012", "Shadows2012")]
            + [number(miss(c.guess.alone[ANGLE], c.real[ANGLE], here), 2)])
    return Table(
        "Where it does well and badly: how far off on average",
        ["Photos", "Number", "Alone: Exposure", "Alone: Highlights", "Alone: Shadows",
         "Alone: Whites", "After Auto: Exposure", "After Auto: Highlights",
         "After Auto: Shadows", "Straightening"], rows,
        "Both tests together. A photo is in its camera's row and in one of the other rows. "
        "Long lens: 180 mm or more as on full frame.")


def shoots_table(c: Comparison) -> Table | None:
    e, rows = c.examples, []
    sizes = Counter(e.shoot[c.tested].tolist())
    big = [s for s, n in sizes.items() if n >= ENOUGH]
    if len(big) < 4:
        return None
    for name, guessed, keys in (("The tool alone", c.guess.alone, AUTO_KEYS),
                                ("Auto, then your usual changes", c.guess.after_auto, AUTO_KEYS)):
        for key in keys:
            if key not in ("Exposure2012", "Highlights2012", "Vibrance"):
                continue
            values = np.array([miss(guessed[key], c.real[key], c.tested & (e.shoot == s))
                               for s in big])
            values = values[~np.isnan(values)]
            if len(values) < 4:
                continue
            rows.append([f"{SLIDER[key].name}: {name.lower()}", len(values)] + [
                number(v, digits(key)) for v in np.percentile(values, [10, 50, 90])])
    return Table(
        "Good and bad shoots: how far off on average",
        ["Slider", "Shoots", "One of the best (1 in 10)", "Middle", "One of the worst (1 in 10)"],
        rows, f"Both tests together, shoots with at least {ENOUGH} photos.") if rows else None


def styles_table(c: Comparison, only: str = "") -> Table | None:
    """Would separate styles help? The habits are taken per group instead of for all."""
    e = c.examples
    usable = (e.part == LEARN) & c.with_auto
    kind = kinds(e)
    own = np.isin(e.camera, learn.OWN_STYLE)
    groupings = {
        "One style for everything": np.full(len(e), "", dtype=object),
        "The drone on its own, the rest together (the tool)": np.where(own, e.camera, ""),
        "A style per camera": e.camera,
        "A style per kind of photo": kind,
        "A style per camera and kind": np.array(
            [f"{a} {b}" for a, b in zip(e.camera, kind)], dtype=object)}
    start = {s: e.taken[e.shoot == s].min() for s in set(e.shoot.tolist())}
    here = np.flatnonzero(c.tested & c.with_auto & ((kind == only) if only else True))
    if len(here) < ENOUGH:
        return None
    keys = ("Exposure2012", "Highlights2012", "Shadows2012", "Blacks2012", "Vibrance")
    rows = []
    for name, group in groupings.items():
        known, off = {}, {k: [] for k in keys}
        for i in here:
            place = int(e.shoot[i]), group[i]
            if place not in known:
                pool = learn.recent(e, usable & (group == group[i]), start[place[0]],
                                    learn.STYLE_SHOOTS)
                if len(pool) < learn.FEW_PHOTOS:
                    pool = learn.recent(e, usable, start[place[0]], learn.STYLE_SHOOTS)
                known[place] = learn.usual_change(e, pool)
            for k in keys:
                off[k].append(abs(c.real[k][i] - c.auto[k][i] - known[place][k]))
        rows.append([name] + [number(np.mean(off[k]), 2 if k == "Exposure2012" else 1)
                              for k in keys])
    title = "Are separate styles needed? How far off after Auto"
    return Table(
        f"{title}, {only.lower()} photos only" if only else title,
        ["Your usual changes are taken from", *(SLIDER[k].name for k in keys)], rows,
        f"{len(here):,} test photos. " + ("" if only else
        "If some kinds of photos had their own style, the lower rows would be "
        "clearly better than the first one. Kinds of photo are told apart by the camera, the "
        "focal length, the light and the sky in the picture."))


def telling_table(c: Comparison, index: sqlite3.Connection) -> Table:
    """What there is to tell subjects apart by."""
    keywords = collections = rated = 0
    wanted = set(c.examples.uuid)
    for uuid, metadata in index.execute("SELECT uuid, metadata FROM images"):
        if uuid in wanted:
            found = json.loads(unpack(metadata) or "{}")
            keywords += bool(found.get("keywords"))
            collections += bool(found.get("collections"))
            image = (found.get("tables", {}).get("Adobe_images") or [{}])[0]
            rated += bool(image.get("rating"))
    total = max(len(c.examples), 1)
    folders = [f.rsplit("/", 1)[-1] for f in c.examples.folder]
    dates = sum(not any(ch.isalpha() for ch in name) for name in folders)
    rows = [["Photos with a keyword", keywords, number(100 * keywords / total, 1)],
            ["Photos in a collection", collections, number(100 * collections / total, 1)],
            ["Photos with a star rating", rated, number(100 * rated / total, 1)],
            ["Photos in a folder named with words", total - dates,
             number(100 * (total - dates) / total, 1)],
            ["Camera, focal length, light and content known", total, "100.0"]]
    return Table("How could subjects be told apart?", ["By", "Photos", "% of all"], rows)


def tables(c: Comparison, index: sqlite3.Connection | None) -> list[Table]:
    made = [summary_table(c), parts_table(c)]
    for part in (TEST, LATEST):
        if (c.part(part) & c.with_auto).sum() >= ENOUGH:
            made += [sliders_table(c, part), close_table(c, part)]
    made += [without_auto_table(c), changes_table(c), balance_table(c), angle_table(c),
             sure_table(c), level_table(c), choices_table(c), bad_table(c), shoots_table(c),
             styles_table(c), styles_table(c, "Drone")]
    if index is not None:
        made.append(telling_table(c, index))
    made += [extras_table(c), unused_table(c)]
    return [t for t in made if t and t.rows]


# ------------------------------------------------------------- pictures


def chosen_photos(c: Comparison, limit: int = 48) -> list[int]:
    """Some test photos with Lightroom's picture: every camera, and some of the worst."""
    e = c.examples
    able = [i for i in np.flatnonzero(c.tested) if e.after[i]]
    off = np.abs(c.guess.alone["Exposure2012"] - c.real["Exposure2012"])
    worst = sorted(able, key=lambda i: -off[i])[:limit // 6]
    rest, rng = [i for i in able if i not in set(worst)], random.Random(5)
    by_camera = {camera: [i for i in rest if e.camera[i] == camera]
                 for camera in sorted(set(e.camera[rest].tolist()))} if rest else {}
    picked = []
    share = max(1, (limit - len(worst)) // max(1, len(by_camera)) // 2)
    for mine in by_camera.values():
        picked += rng.sample(mine, min(share, len(mine)))
    left = [i for i in rest if i not in set(picked)]
    picked += rng.sample(left, min(len(left), max(0, limit - len(worst) - len(picked))))
    return sorted(picked) + sorted(worst)


def picture(path: Path, orientation: str | None) -> str:
    with Image.open(path) as image:
        shown = image.convert("RGB").rotate(TURN.get(orientation or "AB", 0), expand=True)
    shown.thumbnail((640, 640))
    data = io.BytesIO()
    shown.save(data, "JPEG", quality=82, icc_profile=image.info.get("icc_profile"))
    return "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")


def gallery(c: Comparison, folder: Path) -> str:
    e, parts = c.examples, []
    for i in chosen_photos(c):
        try:
            source = picture(folder / e.after[i], e.orientation[i])
        except OSError:
            continue
        rows = []
        for key in (*AUTO_KEYS, ANGLE):
            n = 2 if key in ("Exposure2012", ANGLE) else 0
            name = "Angle" if key == ANGLE else SLIDER[key].name
            mine, real = c.guess.alone[key][i], c.real[key][i]
            second = c.guess.after_auto[key][i] if key != ANGLE else mine

            def cell(value):
                far = np.isfinite(value) and np.isfinite(real) and abs(
                    value - real) > ROOM[key] + 1e-9
                return f"<td class='{'far' if far else 'n'}'>{number(value, n, True)}</td>"

            rows.append(f"<tr><th>{name}</th><td class='n'>{number(real, n, True)}</td>"
                        f"{cell(mine)}{cell(second)}</tr>")
        s = e.settings[i]
        balance = S.white_balance(s)
        if balance != learn.AS_SHOT:
            balance += f", {s.get('Temperature', '-')} K, Tint {s.get('Tint', '-')}"
        words = (("White balance", balance, learn.AS_SHOT),
                 ("Profile", learn.profile_of(s), c.guess.profile[i]),
                 ("Lens corrections", "on" if s.get("LensProfileEnable") else "off",
                  "on" if c.guess.lens_profile[i] else "off"))
        for name, real, mine in words:
            far = real != mine
            rows.append(f"<tr><th>{name}</th><td>{escape(real)}</td>"
                        f"<td class='{'far' if far else ''}' colspan='2'>{escape(mine)}</td></tr>")
        if c.part(LATEST)[i]:
            which = "newest shoots"
        else:
            which = "kept for testing"
        parts.append(
            f"<section class='shot'><img src='{source}' alt=''><div>"
            f"<h3>{escape(Path(e.path[i]).name)}</h3>"
            f"<p>{escape(e.camera[i])}, {which}</p>"
            "<table><thead><tr><th></th><th>Yours</th><th>Tool alone</th>"
            "<th>Auto, then your changes</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div></section>")
    if not parts:
        return ""
    return (
        "<style>.shot{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:16px;"
        "margin:28px 0;align-items:start}.shot img{width:100%;height:auto;border-radius:6px;"
        "display:block}.shot h3{margin:0;font-size:16px;overflow-wrap:anywhere}.shot table{"
        "font-size:14px}.shot th,.shot td{padding:3px 8px}.shot th{font-weight:400;color:"
        "var(--soft);text-align:left}.shot .far{font-weight:600;color:#c2410c}.shot td.far{"
        "text-align:right;font-variant-numeric:tabular-nums}.shot td[colspan]{text-align:left}"
        "@media(prefers-color-scheme:dark){.shot .far{color:#fb923c}}"
        "@media(max-width:700px){.shot{grid-template-columns:1fr}}</style>"
        "<h2>Some test photos</h2><p>The picture is Lightroom's own, with your edit. Orange: "
        "further from yours than is hard to see. The last ones are where the tool alone was "
        "furthest off in Exposure.</p>" + "".join(parts))


# ----------------------------------------------------------------- main


def check(folder: Path, examples: Examples, models: learn.Models, name: str,
          say=print) -> Comparison:
    comparison = Comparison.make(examples, models)
    index = measure.open_index(folder)
    try:
        made = tables(comparison, index)
    finally:
        index.close()
    write_report(REPORTS / f"{name}.html", "Training and testing",
                 "How close the guessed settings are to your real ones, in photos of shoots "
                 "that the tool never learned from.", made, gallery(comparison, folder))
    for t in made:
        say(f"\n{t.title}")
        say("  " + " | ".join(t.headers))
        for row in t.rows:
            say("  " + " | ".join(str(v) for v in row))
    say(f"\nReport: {REPORTS / f'{name}.html'}")
    return comparison
