"""Checks the archive, and makes a local page to look at the collected photos.

Everything on the page comes from the archive alone. That proves the archive can
be used without the RAW files.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

from . import decode, exiftool
from .archive import Archive, unpack
from .catalogue_copy import WORK_DIR, CopyRefused, open_copy
from .collect import TEST_FOLDER, right_photo
from .config import PROJECT_DIR, ConfigError, load_config
from .lua_table import parse
from .previews import TURN
from .lua_table import unpack as unpack_step
from .report import write_report
from .survey import Table

REPORTS = PROJECT_DIR / "reports"
READERS = 8  # how many images are opened at the same time


class Tally:
    """Counts what is right and what is not, per question."""

    def __init__(self):
        self.good, self.bad = Counter(), Counter()
        self.order: dict[str, None] = {}

    def add(self, question: str, right: bool) -> None:
        self.order[question] = None
        (self.good if right else self.bad)[question] += 1

    def table(self) -> Table:
        return Table("Checks", ["What was checked", "Right", "Wrong"],
                     [[q, self.good[q], self.bad[q]] for q in self.order])


def works(action) -> bool:
    try:
        return bool(action())
    except Exception:
        return False


def check_images(archive: Archive, db, tally: Tally) -> None:
    """Compare with the catalogue copy, word for word."""
    keys = {r[0]: r[1] for r in db.execute("SELECT upper(id_global), id_local FROM Adobe_images")}
    for row in archive.db.execute("SELECT * FROM images"):
        key = keys.get(row["uuid"])
        tally.add("Photo is in the catalogue copy", key is not None)
        if key is None:
            continue
        text, digest = db.execute(
            "SELECT text, digest FROM Adobe_imageDevelopSettings WHERE image = ?", (key,)
        ).fetchone()
        tally.add("Edit settings are word for word the same", unpack(row["settings"]) == text)
        tally.add("Edit settings can be read", works(lambda: parse(text) or not text))
        xmp = db.execute(
            "SELECT xmp FROM Adobe_AdditionalMetadata WHERE image = ?", (key,)).fetchone()[0]
        tally.add("Lightroom's XMP text is the same", row["xmp"] == xmp)
        wanted = [tuple(r) for r in db.execute(
            "SELECT id_global, text FROM Adobe_libraryImageDevelopHistoryStep WHERE image = ? "
            "ORDER BY dateCreated, id_local", (key,))]
        stored = [tuple(r) for r in archive.db.execute(
            "SELECT uuid, text FROM history WHERE image = ? ORDER BY position", (row["uuid"],))]
        tally.add("All history steps are the same, in order", wanted == stored)
        tally.add("History steps can be read",
                  all(works(lambda: parse(unpack_step(t)) is not None) for _, t in stored))
        details = json.loads(unpack(row["metadata"]))
        real = db.execute("SELECT rating, pick, captureTime FROM Adobe_images "
                          "WHERE id_local = ?", (key,)).fetchone()
        mine = details["tables"]["Adobe_images"][0]
        tally.add("Rating, flag and time are the same",
                  all(mine[name] == real[name] for name in real.keys()))


def check_files(archive: Archive, db, tally: Tally) -> None:
    times = defaultdict(set)
    for uuid, *values in db.execute(
        "SELECT upper(id_global), captureTime, originalCaptureTime FROM Adobe_images"
    ):
        times[uuid] |= {value[:19] for value in values if value}
    daylight = archive.daylight()
    shapes = {}  # virtual copies share one image, which is opened once
    for row in archive.db.execute(
        "SELECT f.*, i.uuid, i.camera FROM files f JOIN images i ON i.sha256 = f.sha256"
    ):
        dump = json.loads(unpack(row["exif"]))
        tally.add("Camera information is there (100 tags or more)", len(dump) >= 100)
        tally.add("Date and camera in the file match the catalogue",
                  right_photo(dump, row["camera"], frozenset(times[row["uuid"]])))
        tally.add("Lens lookup is stored", works(lambda: "lens" in json.loads(row["lens"])))
        tally.add("Version stamp is stored", bool(row["decoder"] and row["tool"]))
        if row["before"] is None:
            tally.add("Reason is stored if there is no small image", bool(row["problem"]))
            continue
        shapes[archive.folder / row["before"]] = (row["height"], row["width"], 3)
        info = json.loads(row["raw_info"])
        tally.add("As-shot and daylight white balance are stored",
                  len(info["as_shot"]) >= 3 and any(info["as_shot"]) and any(info["balance"]))
        tally.add("Camera's fixed daylight values were used",
                  daylight.get(row["camera"], info["balance"]) == info["balance"])
    with ThreadPoolExecutor(READERS) as readers:
        for checks in readers.map(look_at, shapes, shapes.values()):
            for question, right in checks:
                tally.add(question, right)


def look_at(path: Path, shape: tuple[int, int, int]) -> list[tuple[str, bool]]:
    try:
        image = decode.from_png(path.read_bytes())
    except (OSError, ValueError):
        return [("Small image opens and has 16 bits", False)]
    return [("Small image opens and has 16 bits", True),
            ("Small image has the stored size, 1024 at most",
             image.shape == shape and max(shape) <= 1024),
            ("Small image is not empty", image.max() > 500 and image.std() > 10)]


def check_previews(archive: Archive, tally: Tally) -> None:
    def opens(name):
        with Image.open(archive.folder / name) as picture:
            picture.load()
            return max(picture.size) > 0

    rows = archive.db.execute("SELECT after, after_current, after_digest, digest FROM images "
                              "WHERE after IS NOT NULL").fetchall()
    with ThreadPoolExecutor(READERS) as readers:
        for right in readers.map(lambda row: works(lambda: opens(row["after"])), rows):
            tally.add("Lightroom preview opens", right)
    for row in rows:
        tally.add("Preview marked as current fits the edit",
                  not row["after_current"] or
                  row["after_digest"] == (row["digest"] or "").lower())


def check_folder(archive: Archive, tally: Tally) -> None:
    listed = {r[0] for r in archive.db.execute("SELECT before FROM files WHERE before IS NOT NULL")}
    listed |= {r[0] for r in archive.db.execute("SELECT after FROM images WHERE after IS NOT NULL")}
    for path, _, files in os.walk(archive.folder):
        for file in files:
            full = Path(path) / file
            name = full.relative_to(archive.folder).as_posix()
            if name.startswith(("before/", "after/")):
                tally.add("Every image file belongs to a photo", name in listed)


def summary(archive: Archive) -> list[Table]:
    rows = archive.db.execute(
        "SELECT camera, kind, count(*) n, count(sha256) f, "
        "sum((SELECT f.before IS NOT NULL FROM files f WHERE f.sha256 = images.sha256)) b, "
        "sum(after IS NOT NULL) a, sum(coalesce(after_current, 0)) c "
        "FROM images GROUP BY 1, 2 ORDER BY 1, 2").fetchall()
    by_kind = Table(
        "What was collected",
        ["Camera", "Kind", "Photos", "File found", "Small image", "Preview", "Shows current edit"],
        [[r["camera"], r["kind"], r["n"], r["f"], r["b"] or 0, r["a"], r["c"]] for r in rows],
    )
    sizes = Counter()
    for path, _, files in os.walk(archive.folder):
        for file in files:
            top = Path(path).relative_to(archive.folder).parts[:1]
            sizes[top[0] if top else "index"] += os.path.getsize(os.path.join(path, file))
    photos = max(1, sum(r["n"] for r in rows))
    space = Table("Disk space", ["Part", "MB now", "MB per photo"], [
        [name, f"{size / 1e6:.1f}", f"{size / 1e6 / photos:.2f}"] for name, size in sizes.items()])
    lenses = Counter()
    for row in archive.db.execute("SELECT i.camera, f.lens, f.exif, f.opcodes FROM files f "
                                  "JOIN images i ON i.sha256 = f.sha256"):
        found = json.loads(row["lens"])
        dump = json.loads(unpack(row["exif"]))
        own = bool(exiftool.values(dump, "RadialDistortionCoefficient1")) or bool(
            row["opcodes"] and "OpcodeList3" in unpack(row["opcodes"]))
        source = []
        if own:
            source.append("the file itself")
        if found.get("distortion"):
            source.append("lens database")
        lenses[row["camera"], " and ".join(source) or "none"] += 1
    distortion = Table("Where lens distortion data comes from", ["Camera", "Source", "Files"],
                       [[c, s, n] for (c, s), n in sorted(lenses.items())])
    problems = Table("Problems", ["Step", "What", "Photos"],
                     [list(r) for r in archive.problem_counts()])
    return [by_kind, distortion, space] + ([problems] if problems.rows else [])


def problem_list(archive: Archive) -> list[Table]:
    """Every photo with a problem, by name. Only for the report, never printed."""
    rows = archive.db.execute(
        "SELECT i.expected, i.camera, p.stage, p.message FROM problems p "
        "JOIN images i ON i.uuid = p.image ORDER BY p.stage, i.expected").fetchall()
    if not rows:
        return []
    return [Table("Photos with a problem", ["Photo", "Folder in Lightroom", "Camera", "Problem"],
                  [[Path(r["expected"]).name, str(Path(r["expected"]).parent), r["camera"],
                    f"{r['stage']}: {r['message']}"] for r in rows])]


SHOWN = (("Exposure2012", "Exposure"), ("Highlights2012", "Highlights"),
         ("Shadows2012", "Shadows"), ("Whites2012", "Whites"), ("Blacks2012", "Blacks"),
         ("Vibrance", "Vibrance"), ("CropAngle", "Angle"))


def gallery(archive: Archive, limit: int = 60) -> str:
    """Small pictures side by side, made from the archive. They are in the page itself."""
    rows = archive.db.execute(
        "SELECT i.*, f.before, f.raw_info FROM images i LEFT JOIN files f ON f.sha256 = i.sha256 "
        "ORDER BY i.camera, i.kind, i.taken").fetchall()
    if len(rows) > limit:
        rows = random.Random(1).sample(rows, limit)
    parts = []
    for row in rows:
        pictures = []
        for label, make in (("Before (from the RAW file)", before_picture),
                            ("After (Lightroom's preview)", after_picture)):
            picture = make(archive, row)
            if picture is None:
                pictures.append(f"<figure><div class='none'>none</div><figcaption>{label}"
                                "</figcaption></figure>")
                continue
            picture.thumbnail((640, 640))
            data = io.BytesIO()
            picture.convert("RGB").save(data, "JPEG", quality=85,
                                        icc_profile=picture.info.get("icc_profile"))
            source = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
            old = " (an older edit)" if make is after_picture and not row["after_current"] else ""
            pictures.append(f"<figure><img src='{source}' alt=''>"
                            f"<figcaption>{label}{old}</figcaption></figure>")
        settings = parse(unpack(row["settings"]) or "")
        values = ", ".join(
            f"{name} {-settings[key] if key == 'CropAngle' else settings[key]:+g}"
            for key, name in SHOWN if settings.get(key))
        title = Path(row["expected"]).name
        parts.append(
            f"<section><h3>{escape(title)}</h3><p>{escape(row['camera'])}, {escape(row['kind'])}. "
            f"White balance {escape(str(settings.get('WhiteBalance', '-')))}. {escape(values)}</p>"
            f"<div class='pair'>{''.join(pictures)}</div></section>")
    return (
        "<style>.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}"
        "figure{margin:0}figure img{width:100%;height:auto;border-radius:6px;display:block}"
        "figcaption{font-size:14px;color:var(--soft);padding-top:4px}"
        ".none{display:grid;place-items:center;min-height:120px;border:1px dashed var(--line);"
        "border-radius:6px;color:var(--soft)}h3{margin:28px 0 0;font-size:16px}"
        "section p{margin-bottom:8px}</style><h2>The photos</h2>" + "".join(parts))


def before_picture(archive: Archive, row) -> Image.Image | None:
    if not row["before"]:
        return None
    image = decode.from_png((archive.folder / row["before"]).read_bytes())
    return Image.fromarray(np.ascontiguousarray(decode.viewable(image, json.loads(row["raw_info"]))))


def after_picture(archive: Archive, row) -> Image.Image | None:
    if not row["after"]:
        return None
    picture = Image.open(io.BytesIO((archive.folder / row["after"]).read_bytes()))
    profile = picture.info.get("icc_profile")
    picture = picture.rotate(TURN.get(row["orientation"], 0), expand=True)
    if profile:
        picture.info["icc_profile"] = profile
    return picture


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Check the archive.")
    parser.add_argument("--test", action="store_true", help="the archive of the 50-photo test")
    options = parser.parse_args(arguments)
    try:
        config = load_config()
        db = open_copy(WORK_DIR / config.catalogue.name)
    except (ConfigError, CopyRefused) as problem:
        print(f"Stopped: {problem}")
        return 1
    folder = config.archive / TEST_FOLDER if options.test else config.archive
    if not (folder / "index.sqlite").is_file():
        print(f"Stopped: there is no archive in {folder} yet.")
        return 1
    archive = Archive(folder)
    tally = Tally()
    try:
        print("Comparing with the catalogue copy...", flush=True)
        check_images(archive, db, tally)
        print("Opening the small images...", flush=True)
        check_files(archive, db, tally)
        print("Opening Lightroom's previews...", flush=True)
        check_previews(archive, tally)
        check_folder(archive, tally)
        print("Writing the report...", flush=True)
        tables = [tally.table(), *summary(archive)]
        name = "archive-test" if options.test else "archive"
        write_report(REPORTS / f"{name}.html", "Collected photos",
                     "Made from the archive alone, without the RAW files.",
                     tables + problem_list(archive), gallery(archive))
    finally:
        archive.close()
        db.close()
    for table in tables:
        print(f"\n{table.title}")
        for row in table.rows:
            print("  " + " | ".join(str(value) for value in row))
    print(f"\nReport: {REPORTS / f'{name}.html'}")
    return 1 if tally.bad else 0


if __name__ == "__main__":
    sys.exit(main())
