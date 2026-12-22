"""The tool's side of the Lightroom plugin.

The plugin writes the paths of the selected photos into a file and starts this. This
reads the photos (only reads them), works out your style for each, and writes the
answer for the plugin as JSON. The plugin then applies it inside Lightroom:

1. the settings below (profile, lens corrections, masking, a turn),
2. Lightroom's own Auto,
3. Your usual changes on top of Auto, which an XMP file cannot do,
4. Denoise and the purple label for noisy photos.

    python -m style_learner.plugin_bridge <list of photos> <answer.json> [camera-level]

With camera-level the photos are straightened by the camera's own level (the plugin's
second menu item), instead of by the tool's guess.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import traceback
from pathlib import Path

from . import apply, denoise, learn, measure, wishes, xmp
from .archive import ArchiveError
from .collect import short
from .config import Config, ConfigError, load_config
from .survey import AUTO_KEYS

CAMERA_LEVEL = "camera-level"

# What the plugin sets before Auto. Sharpening and noise reduction are left out: the
# photo already has Lightroom's camera-based values from the import.
BEFORE_AUTO = (
    "WhiteBalance", "CameraProfile", "Look", "LensProfileEnable", "LensProfileSetup",
    "AutoLateralCA", "SharpenEdgeMasking", "PerspectiveUpright",
    "CropTop", "CropLeft", "CropBottom", "CropRight", "CropAngle", "HasCrop",
    "CropConstrainToWarp",
)


def changes(habit: learn.Habits, rules: Config | None) -> dict[str, float]:
    """What to add to Lightroom's Auto: your usual changes, and the wish for Vibrance."""
    found = {key: habit.change[key] for key in AUTO_KEYS if abs(habit.change[key]) > 1e-9}
    if rules and rules.vibrance_change:
        found["Vibrance"] = found.get("Vibrance", 0) + rules.vibrance_change
    return found


def straight(photo: apply.Photo) -> dict:
    """The crop of a photo that is not turned, as Lightroom makes it at import."""
    left, top, right, bottom = photo.frame
    return {"CropLeft": left, "CropTop": top, "CropRight": right, "CropBottom": bottom,
            "CropAngle": 0.0, "HasCrop": photo.frame != (0.0, 0.0, 1.0, 1.0)}


def answer(photo: apply.Photo, usual: dict, rules: Config | None) -> dict:
    found = {"path": str(photo.path), "skip": photo.skip, "note": photo.note}
    if photo.skip:
        return found
    habit = apply.habit_for(usual, photo.camera)
    settings = photo.settings
    before = {k: settings[k] for k in BEFORE_AUTO if k in settings}
    if not (rules and rules.masking(photo.iso)):
        before.pop("SharpenEdgeMasking", None)  # the import's own value stays
    added = changes(habit, rules)
    # Auto, then the changes, as the plugin does it; the rest as for an XMP file.
    words = ["Auto" + (", then " + ", ".join(
        f"{learn.SLIDER[k].name} {v:+g}" for k, v in added.items()) if added else "")]
    words += [w for w in photo.summary.split(", ") if not w.startswith(("Auto", "Vibrance"))]
    found.update(
        summary=", ".join(words),
        before=before,
        changes=added,
        turned_by=photo.turned_by,
        label="",
    )
    if "CropAngle" not in before:
        # An earlier run may have given the photo a turn, which must go now. The plugin can
        # tell it from one made by hand if it knows what the other menu item does here.
        found["straight"] = straight(photo)
        levelled = apply.by_level(photo.numbers)
        if levelled:
            found["level_turn"] = xmp.crop(levelled, *photo.size, photo.frame)
    # Lightroom runs Denoise itself, so this works too if the tool could not read the picture.
    amount = rules.denoise(photo.camera, photo.iso) if rules else 0
    if amount:
        found["label"] = rules.denoise_label
        found["amount"] = {"value": amount, "digest": denoise.table(amount)[0]}
    return found


def run(paths: list[Path], archive: Path, rules: Config | None, workers: int = apply.WORKERS,
        say=print, camera_level: bool = False) -> list[dict]:
    models, usual, about = learn.load(archive / learn.FOLDER / "all")
    photos = [apply.Photo(path) for path in paths]
    for photo in photos:
        if any(mark in photo.path.stem.lower() for mark in apply.MADE):
            photo.skip = "made by Lightroom from other photos"
        elif photo.path.suffix.lower() not in apply.ENDINGS:
            photo.skip = "not a RAW photo"
        elif not photo.path.is_file():
            photo.skip = "the file is not there"
    to_read = [p for p in photos if not p.skip]
    index = measure.open_index(archive)
    try:
        daylight = {row[0]: json.loads(row[1]) for row in index.execute(
            "SELECT camera, daylight FROM cameras")}
    finally:
        index.close()
    apply.read_all(to_read, daylight, workers, say)
    for photo in to_read:
        if not photo.camera:
            photo.skip = photo.note or "the camera is not known"
        elif photo.camera not in usual:
            photo.skip = f"{photo.camera} is not learned yet"
    ready = [p for p in to_read if not p.skip]
    apply.guess(ready, models, usual)
    for photo in ready:
        apply.decide(photo, usual, about, level=False, rules=rules, camera_level=camera_level)
    return [answer(photo, usual, rules) for photo in photos]


def main(arguments: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if arguments is None else arguments
    if len(arguments) not in (2, 3) or arguments[2:] not in ([], [CAMERA_LEVEL]):
        print("Use: python -m style_learner.plugin_bridge <list of photos> <answer.json> "
              f"[{CAMERA_LEVEL}]")
        return 2
    listing, target = Path(arguments[0]), Path(arguments[1])
    camera_level = arguments[2:] == [CAMERA_LEVEL]
    try:
        paths = [Path(line.strip()) for line in
                 listing.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        config = load_config()
        wishes.note(config.archive, config.vibrance_change)
        found = run(paths, config.archive, config, workers=apply.WORKERS,
                    camera_level=camera_level)
        result = {"photos": found, "problem": ""}
        code = 0
    except (ConfigError, ArchiveError, OSError, sqlite3.Error) as problem:
        result, code = {"photos": [], "problem": str(problem)}, 1
    except Exception as problem:  # a fault in the tool itself
        # The details go to the log that run.cmd keeps. Without an answer the plugin could
        # only guess that the project folder had moved.
        traceback.print_exc()
        result, code = {"photos": [], "problem": f"The tool stopped ({short(problem)}). "
                        r"The details are in reports\plugin-tool-log.txt."}, 1
    part = target.with_name(target.name + ".part")
    part.write_text(json.dumps(result, ensure_ascii=True), encoding="utf-8")
    part.replace(target)
    return code


if __name__ == "__main__":
    sys.exit(main())
