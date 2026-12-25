"""Gives new RAW photos your style, as an XMP file next to each.

    python -m style_learner.apply "D:\\Photos\\New shoot"

Lightroom reads the XMP file when the photo is imported. Lightroom itself works out
Auto (tested: it does, when the file asks for it), and the tool adds the rest: Vibrance,
straightening, profile, lens corrections, and the camera-based sharpening and noise
reduction that Lightroom would otherwise lose.

Only reads the photos. Never overwrites an XMP file, and leaves alone photos that are
already in Lightroom.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import multiprocessing.util
import os
import signal
import sqlite3
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import defaults, denoise, learn, measure, xmp
from .archive import ArchiveError
from .collect import duration, short
from .config import Config, ConfigError, load_config
from .measures.cameras import profile_for, same_as
from .measures.lines import MOST
from .exiftool import value

ENDINGS = {".nef", ".nrw", ".orf", ".dng", ".arw", ".cr2", ".cr3", ".raf", ".rw2", ".pef", ".srw"}
# Made by Lightroom from other photos, so not new photos from a camera.
MADE = ("-enhanced", "-hdr", "-pano")
WORKERS = max(1, min(6, (os.cpu_count() or 2) // 2))
# These the tool works out itself. The rest of what Auto sets is left to Lightroom: its own
# Auto is much closer to what you do than an imitation.
OWN_TONE = ("Vibrance",)


@dataclass
class Photo:
    """A new photo, and what is known about it."""

    path: Path
    sha256: str = ""
    camera: str = ""  # as it is learned: the Z6 II is read as the Z6
    model: str = ""  # the camera's own name
    key: list = field(default_factory=list)  # camera settings that decide the defaults
    iso: float = 100.0
    size: tuple[float, float] = (3.0, 2.0)  # as Lightroom counts it for a crop
    raw_size: tuple[int, int] = (0, 0)  # the whole RAW picture, for Denoise
    numbers: dict = field(default_factory=dict)
    words: dict = field(default_factory=dict)
    measured: bool = False
    skip: str = ""  # why it is left alone
    note: str = ""  # something to say about it
    settings: dict = field(default_factory=dict)
    summary: str = ""
    angle: float = 0.0  # the tool's own straightening, also when Lightroom's Level is used
    turned_by: str = ""  # when asked to straighten by the camera's level: "level" or "no level"
    # The crop Lightroom makes at import (left, top, right, bottom): not all for a 3:2 Olympus.
    frame: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


# ------------------------------------------------------------- finding


def raw_files(folder: Path, below: bool) -> list[Path]:
    found = folder.rglob("*") if below else folder.iterdir()
    return sorted(p for p in found if p.is_file() and p.suffix.lower() in ENDINGS)


def first_look(path: Path) -> str:
    """Why a file is left alone before it is even read. Empty: it is not."""
    if any(mark in path.stem.lower() for mark in MADE):
        return "made by Lightroom from other photos"
    there = xmp.existing(path)
    if there is not None:
        return f"has an XMP file already ({there.name})"
    return ""


def in_lightroom(index: sqlite3.Connection) -> tuple[set[str], set[str]]:
    """Files and places that the catalogue knew when it was last copied."""
    contents = {row[0] for row in index.execute("SELECT sha256 FROM files")}
    places = {os.path.normcase(os.path.normpath(row[0])) for row in index.execute(
        "SELECT expected FROM images WHERE expected IS NOT NULL")}
    places |= {os.path.normcase(os.path.normpath(row[0])) for row in index.execute(
        "SELECT path FROM files WHERE path IS NOT NULL")}
    return contents, places


# ------------------------------------------------- reading (in workers)


_worker: dict = {}


def start_worker(daylight: dict) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _worker["daylight"] = daylight


def exif_tool():
    if "exif" not in _worker:
        from .exiftool import ExifTool

        _worker["exif"] = ExifTool()
        multiprocessing.util.Finalize(None, _worker["exif"].close, exitpriority=10)
    return _worker["exif"]


def look(path: str) -> dict:
    """Everything the guess needs, from the RAW file. Only reads the file."""
    from . import decode, lens
    from .measures.photo import Photo as Measured

    try:
        data = Path(path).read_bytes()
    except OSError as error:  # only this photo is left alone, not all of them
        return {"sha256": "", "problem": f"reading the file: {short(error)}"}
    found = {"sha256": hashlib.sha256(data).hexdigest()}
    try:
        dump = exif_tool().everything(path)
    except Exception as error:
        return {**found, "problem": f"reading camera information: {short(error)}"}
    model = value(dump, "Model")
    found.update(camera=same_as(model), model=model, key=defaults.key_of(dump),
                 iso=defaults.iso_of(dump))
    try:
        corrections = None
        if path.lower().endswith(".dng"):
            codes = exif_tool().opcodes(path)
            if codes:
                text = json.dumps({key: code.hex() for key, code in codes.items()})
                corrections = zlib.compress(text.encode("ascii"))
        daylight = _worker.get("daylight", {})
        # As the archive has it: the camera's own once a photo of it has been collected.
        image = decode.neutral(data, daylight.get(model) or daylight.get(found["camera"]))
        sizes = image.info.get("sizes", {})
        found["raw_size"] = [int(sizes.get("width", 0)), int(sizes.get("height", 0))]
        found["size"] = defaults.picture_size(
            dump, (float(sizes.get("width", 3)), float(sizes.get("height", 2))))
        photo = Measured(image.image, image.info, dump, path, corrections, lens.describe(dump))
        parts = measure.measure_parts(photo, measure.PARTS)
    except Exception as error:
        return {**found, "problem": f"measuring: {short(error)}"}
    numbers, words = {}, {}
    for part, values in parts.items():
        if isinstance(values, Exception):
            return {**found, "problem": f"measuring {part}: {short(values)}"}
        for key, measured in values.items():
            (words if isinstance(measured, str) else numbers)[f"{part}.{key}"] = measured
    return {**found, "numbers": numbers, "words": words}


def read_all(photos: list[Photo], daylight: dict, workers: int, say=print) -> None:
    def keep(photo: Photo, found: dict) -> None:
        photo.sha256 = found["sha256"]
        photo.camera = found.get("camera", "")
        photo.model = found.get("model", photo.camera)
        photo.key, photo.iso = found.get("key", []), found.get("iso", 100.0)
        photo.size = tuple(found.get("size", photo.size))
        photo.raw_size = tuple(found.get("raw_size", photo.raw_size))
        photo.numbers, photo.words = found.get("numbers", {}), found.get("words", {})
        photo.measured = "numbers" in found
        if "problem" in found:
            photo.note = found["problem"]

    started, done = time.monotonic(), 0
    if workers <= 1:
        start_worker(daylight)
        for photo in photos:
            keep(photo, look(str(photo.path)))
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=start_worker,
                             initargs=(daylight,)) as pool:
        for photo, found in zip(photos, pool.map(look, [str(p.path) for p in photos])):
            keep(photo, found)
            done += 1
            if done % 25 == 0:
                left = (time.monotonic() - started) / done * (len(photos) - done)
                say(f"  {done:,} of {len(photos):,} read, about {duration(left)} left")


# -------------------------------------------------------------- deciding


def guess(photos: list[Photo], models: learn.Models, usual: dict[str, learn.Habits]) -> None:
    """The models' guesses for the photos that could be measured."""
    measured = [p for p in photos if p.measured]
    if not measured:
        return
    names = sorted({name for p in measured for name in p.numbers})
    numbers = np.array([[np.nan if p.numbers.get(n) is None else p.numbers[n] for n in names]
                        for p in measured], float)
    words = {name: [p.words.get(name, "") for p in measured]
             for name in {name for p in measured for name in p.words}}
    profiles = [habit_for(usual, p.camera).profile for p in measured]
    found = models.guess(models.inputs.table(names, numbers, words, profiles))
    for n, photo in enumerate(measured):
        photo.numbers["guess"] = {key: float(values[n]) for key, values in found.items()}


def habit_for(usual: dict[str, learn.Habits], camera: str) -> learn.Habits:
    return usual.get(camera) or usual[""]


# You choose per shoot whether to straighten by the camera's own level; the tool cannot tell
# which shoots. Where the author followed the level, the middle between the level and the
# lines found near it came closer to the chosen angles than either alone.
# With a quarter of the tool's own guess it came closer still, in nearly all such shoots.
OWN_SHARE = 0.25
LEVEL_SMALL = 0.1  # degrees; a smaller turn is left out


def by_level(numbers: dict) -> float | None:
    """The turn that makes the photo level by the camera's own level and the lines near it,
    with a little of the tool's own guess. None: the camera has no level, or was tilted on
    purpose."""

    def known(name: str) -> float | None:
        found = numbers.get(name)
        return None if found is None or np.isnan(found) else float(found)

    lean = known("shot.lean")
    if lean is None or abs(lean) > MOST:
        return None
    lines = known("lines.both_by_camera")
    angle = (lean + (lean if lines is None else lines)) / 2
    own = numbers.get("guess", {}).get(learn.ANGLE)
    if own is not None:
        own = float(learn.tidy_angle(np.array([own]))[0])
        angle += OWN_SHARE * (own - angle)
    return 0.0 if abs(angle) < LEVEL_SMALL else round(angle, 2)


def decide(photo: Photo, usual: dict[str, learn.Habits], about: dict, level: bool,
           balance: str = learn.AS_SHOT, rules: Config | None = None,
           camera_level: bool = False) -> None:
    """The settings for one photo, and a few words about them.

    level: Lightroom's own Level straightens. camera_level: the camera's level does."""
    habit = habit_for(usual, photo.camera)
    # What Lightroom sets at import follows the camera's own raw defaults, once they are known.
    known = about.get("defaults", {})
    found = defaults.lookup(known, photo.model if photo.model in known else photo.camera,
                            photo.key, photo.iso)
    crop = {k: found.pop(k) for k in ("CropTop", "CropLeft", "CropBottom", "CropRight")
            if k in found}
    photo.frame = tuple(float(crop.get(k, d)) for k, d in (
        ("CropLeft", 0), ("CropTop", 0), ("CropRight", 1), ("CropBottom", 1)))
    settings = {**about["versions"], "WhiteBalance": balance, "AutoTone": True}
    words = []
    guessed = photo.numbers.get("guess")
    if guessed:
        exposure = learn.tidy("Exposure2012", np.array([guessed["Exposure2012"]
                                                        + habit.change["Exposure2012"]]))[0]
        words.append(f"Auto (about {exposure:+.2f} Exposure)")
        for key in OWN_TONE:
            # Your own wish on top of the habit: Auto sets Vibrance too high.
            extra = rules.vibrance_change if rules and key == "Vibrance" else 0
            amount = learn.tidy(key, np.array([guessed[key] + habit.change[key] + extra]))[0]
            settings[key] = amount
            words.append(f"{learn.SLIDER[key].name} {amount:+.0f}")
    else:
        words.append("Auto")
    settings.update(found)
    settings["AutoLateralCA"] = habit.remove_fringes
    lens_name = photo.words.get("shot.lens", "")
    settings["LensProfileEnable"] = habit.lens(lens_name)
    if settings["LensProfileEnable"]:
        settings["LensProfileSetup"] = "LensDefaults"
        words.append("lens corrections")
    if habit.profile:
        profile = profile_for(photo.model or photo.camera, habit.profile)
        settings["CameraProfile"] = profile
        words.append(profile + (f" + {habit.look['Name']}" if habit.look else ""))
    if habit.look:
        settings["Look"] = habit.look
    if guessed:
        photo.angle = float(learn.tidy_angle(np.array([guessed[learn.ANGLE]]))[0])
    how = ""
    if camera_level and not level:
        levelled = by_level(photo.numbers)
        photo.turned_by = "no level" if levelled is None else "level"
        if levelled is None:
            words.append("no usable level from the camera, so the tool's own straightening")
        else:
            photo.angle, how = levelled, " by the camera's level"
            if not levelled:
                words.append("straight by the camera's level")
    if level:
        settings["PerspectiveUpright"] = 3
        words.append("Lightroom's Level")
    elif photo.angle:
        settings.update(xmp.crop(photo.angle, *photo.size, photo.frame))
        words.append(f"turned {photo.angle:+.1f} degrees{how}")
    if balance != learn.AS_SHOT:
        words.append(f"white balance {balance}")
    # Your own rules for noisy photos.
    masking = rules.masking(photo.iso) if rules else 0
    if masking:
        settings["SharpenEdgeMasking"] = masking
        words.append(f"Masking {masking}")
    amount = rules.denoise(photo.camera, photo.iso) if rules else 0
    if amount and all(photo.raw_size):
        width, height = photo.raw_size
        area = defaults.area(about.get("areas", {}), photo.camera, width, height)
        settings.update(denoise.settings(amount, width, height, area))
        words.append(f"Denoise {amount}")
        if rules.denoise_label:
            # Lightroom only runs Denoise when asked, so these must be easy to find.
            settings[xmp.LABEL] = rules.denoise_label
            words.append(f"{rules.denoise_label.lower()} label")
    photo.settings, photo.summary = settings, ", ".join(words)


# ------------------------------------------------------------------ main


@dataclass
class Outcome:
    written: list[Photo]
    skipped: list[Photo]


def apply(folder: Path, archive: Path, learned: str = "all", below: bool = False,
          level: bool = False, write: bool = True, allow_known: bool = False,
          balance: str = learn.AS_SHOT, rules: Config | None = None,
          workers: int = WORKERS, say=print, camera_level: bool = False) -> Outcome:
    models, usual, about = learn.load(archive / learn.FOLDER / learned)
    if not folder.is_dir():
        raise ArchiveError(f"There is no folder {folder}.")
    photos = [Photo(path) for path in raw_files(folder, below)]
    for photo in photos:
        photo.skip = first_look(photo.path)
    to_read = [p for p in photos if not p.skip]
    say(f"{len(photos):,} RAW files, {len(to_read):,} to read.")
    index = measure.open_index(archive)
    try:
        contents, places = in_lightroom(index)
        daylight = {row[0]: json.loads(row[1]) for row in index.execute(
            "SELECT camera, daylight FROM cameras")}
    finally:
        index.close()
    read_all(to_read, daylight, workers, say)
    for photo in to_read:
        place = os.path.normcase(os.path.normpath(str(photo.path)))
        if not allow_known and (photo.sha256 in contents or place in places):
            photo.skip = "already in Lightroom"
        elif not photo.camera:
            photo.skip = photo.note or "the camera is not known"
        elif photo.camera not in usual:
            photo.skip = (f"{photo.camera} is not learned yet, so its camera-based sharpening "
                          "and noise reduction are not known")
    ready = [p for p in to_read if not p.skip]
    guess(ready, models, usual)
    written = []
    for photo in ready:
        decide(photo, usual, about, level, balance, rules, camera_level)
        if write:
            try:
                xmp.write(photo.path, photo.settings)
            except xmp.XmpExists as there:
                photo.skip = f"has an XMP file already ({there})"
                continue
        written.append(photo)
    return Outcome(written, [p for p in photos if p.skip])


def report(outcome: Outcome, write: bool, say=print) -> None:
    for photo in outcome.written:
        note = f"  ({photo.note})" if photo.note else ""
        say(f"{photo.path.name}: {photo.summary}{note}")
    for photo in outcome.skipped:
        say(f"{photo.path.name}: left alone, {photo.skip}")
    done = "XMP files written" if write else "would get an XMP file (nothing was written)"
    say(f"\n{len(outcome.written):,} {done}, {len(outcome.skipped):,} left alone.")


def main(arguments: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # a strange letter in a name must not stop it
    parser = argparse.ArgumentParser(
        description="Write an XMP file with your style next to each new RAW photo.")
    parser.add_argument("folder", type=Path, help="the folder with the new photos")
    parser.add_argument("--below", action="store_true", help="also the folders inside it")
    straighten = parser.add_mutually_exclusive_group()
    straighten.add_argument("--level", action="store_true",
                            help="let Lightroom's own Level straighten, instead of the tool")
    straighten.add_argument("--camera-level", action="store_true",
                            help="straighten by the camera's own level, for a shoot where you "
                                 "want that")
    parser.add_argument("--look", action="store_true",
                        help="only show what would be done, write nothing")
    options = parser.parse_args(arguments)
    say = lambda text: print(text, flush=True)  # noqa: E731
    try:
        started = time.monotonic()
        config = load_config()
        outcome = apply(options.folder, config.archive, below=options.below, rules=config,
                        level=options.level, write=not options.look, workers=WORKERS, say=say,
                        camera_level=options.camera_level)
        report(outcome, not options.look, say)
        say(f"Finished in {duration(time.monotonic() - started)}.")
        return 0
    except (ConfigError, ArchiveError, OSError, sqlite3.Error) as problem:
        print(f"Stopped: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
