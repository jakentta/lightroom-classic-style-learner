"""Lists the photos that are not where Lightroom expects them, and where they are.

Only looks: it reads folder listings, and the date and camera inside files that
could be the missing ones. It moves nothing and changes nothing. The list is
written to reports/, which stays on this PC. The screen shows totals only.
"""

from __future__ import annotations

import csv
import json
import os
import string
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .catalogue_copy import WORK_DIR, CopyRefused, open_copy
from .check_setup import find_exiftool
from .config import PROJECT_DIR, ConfigError, load_config
from .report import write_report
from .survey import VIDEO, Folder, Photo, Table, other_places, read_photos

REPORT = PROJECT_DIR / "reports" / "missing-photos.html"
CHUNK = 400

# Places that hold programs or other people's bookkeeping, never photo folders.
SKIP = {
    "$recycle.bin", "$sysreset", "$windows.~ws", "$windows.~bt", "appdata",
    "config.msi", "node_modules", "perflogs", "program files",
    "program files (x86)", "programdata", "recovery", "steamlibrary",
    "system volume information", "windows", "xboxgames", ".git", ".venv",
}


@dataclass
class Missing:
    photo: Photo
    times: set[str]  # when it was taken, as the catalogue knows it
    path: str = ""  # where it was found
    checked: bool = False  # date and camera agree, not just the name

    @property
    def name(self) -> str:
        return f"{self.photo.base}.{self.photo.extension}".lower()

    @property
    def home(self) -> str:
        return (self.photo.root + self.photo.folder).rstrip("/")

    @property
    def new_home(self) -> str:
        return self.path.rpartition("/")[0]


def clean(path: str) -> str:
    return path.replace("\\", "/")


# ------------------------------------------------------------- searching


class Folders:
    """Remembers folder listings, so each folder is read once."""

    def __init__(self):
        self._known: dict[str, Folder] = {}

    def get(self, path: str) -> Folder:
        if path not in self._known:
            self._known[path] = Folder(path)
        return self._known[path]


def not_in_place(photos: list[Photo], times: dict[int, set[str]], folders: Folders) -> list[Missing]:
    result = []
    for photo in photos:
        item = Missing(photo, times.get(photo.id, set()))
        if not photo.virtual and item.name not in folders.get(photo.root + photo.folder).files:
            result.append(item)
    return result


def nearby(item: Missing, folders: Folders, others: dict[str, list[str]]) -> list[str]:
    """One folder lower, or in the same folder on another drive."""
    root, folder = item.photo.root, item.photo.folder
    if root not in others:
        others[root] = other_places(root)
    found = []
    for place in [root] + others[root]:
        here = folders.get(place + folder)
        for path, files in [(here.path, here.files)] + here.below():
            if item.name in files:
                found.append(f"{clean(path)}/{item.photo.base}.{item.photo.extension}")
    return found


def search_drives(drives: list[str], names: set[str]) -> dict[str, list[str]]:
    """Every file on the drives with one of these names."""
    found = defaultdict(list)
    for drive in drives:
        for path, inside, files in os.walk(drive):
            inside[:] = [
                d for d in inside
                if d.lower() not in SKIP and not d.lower().endswith((".lrdata", ".lrcat-data"))
            ]
            for file in files:
                if file.lower() in names:
                    found[file.lower()].append(f"{clean(path).rstrip('/')}/{file}")
    return found


def fixed_drives() -> list[str]:
    return [f"{d}:/" for d in string.ascii_uppercase if os.path.isdir(f"{d}:/")]


# -------------------------------------------------------------- checking


def read_dates(paths: list[str]) -> dict[str, dict]:
    """Date and camera inside each file, read with ExifTool."""
    result = subprocess.run(
        [find_exiftool(), "-json", "-fast2", "-DateTimeOriginal", "-CreateDate", "-Model",
         "-charset", "filename=utf8", "-@", "-"],
        input="\n".join(paths).encode("utf-8"),
        capture_output=True,
    )
    return {
        clean(entry["SourceFile"]).lower(): entry for entry in json.loads(result.stdout or b"[]")
    }


def plain(text: str) -> str:
    return "".join(str(text).lower().split())


def agrees(item: Missing, tags: dict) -> bool:
    """True only if the date is known and equal, and the camera is not different."""
    taken = {
        str(tags[key])[:19].replace(":", "-", 2).replace(" ", "T")
        for key in ("DateTimeOriginal", "CreateDate")
        if tags.get(key)
    }
    if not taken & item.times:
        return False
    camera = item.photo.camera
    return (
        not tags.get("Model") or camera == "Not recorded" or plain(tags["Model"]) == plain(camera)
    )


def check(candidates: list[tuple[Missing, list[str]]], order, say=print, read=read_dates) -> None:
    """Pick, for each photo, the best file whose date and camera agree."""
    paths = sorted({path for _, options in candidates for path in options})
    tags: dict[str, dict] = {}
    for start in range(0, len(paths), CHUNK):
        tags.update(read(paths[start:start + CHUNK]))
        say(f"  checked {min(start + CHUNK, len(paths)):,} of {len(paths):,} files")
    for item, options in candidates:
        good = [path for path in options if agrees(item, tags.get(path.lower(), {}))]
        if good:
            item.path, item.checked = min(good, key=lambda path: order(item, path)), True
        elif len(options) == 1 and not item.path:
            item.path = options[0]  # same name, but not confirmed


def preference(photos: list[Photo]):
    """Prefer the drive Lightroom expects, then the drive it uses most."""
    use = Counter(photo.root[:2].upper() for photo in photos)

    def order(item: Missing, path: str):
        drive = path[:2].upper()
        return (
            drive != item.photo.root[:2].upper(),
            -use[drive],
            not path.lower().startswith(item.home.lower() + "/"),
            path.count("/"),
            path.lower(),
        )

    return order


def find(photos: list[Photo], times: dict[int, set[str]], drives: list[str],
         say=print, read=read_dates) -> list[Missing]:
    folders, others = Folders(), {}
    missing = not_in_place(photos, times, folders)
    say(f"{len(missing):,} photos are not where Lightroom expects them.")
    order = preference(photos)

    say("Looking nearby...")
    near = [(item, nearby(item, folders, others)) for item in missing]
    check([(item, options) for item, options in near if options], order, say, read)

    left = [item for item in missing if not item.checked]
    say(f"{len(left):,} still to find. Searching all drives by name...")
    index = search_drives(drives, {item.name for item in left})
    check([(item, index[item.name]) for item in left if index.get(item.name)], order, say, read)
    return missing


# ---------------------------------------------------------------- report


def show(path: str) -> str:
    return path.replace("/", "\\")


def by_folder(items: list[Missing]) -> list[list]:
    groups = defaultdict(list)
    for item in items:
        groups[item.home, item.new_home].append(item)
    return [
        [show(home), show(new), len(group), sum(m.checked for m in group),
         sum(m.photo.marked_edited for m in group)]
        for (home, new), group in sorted(groups.items())
    ]


def tables(missing: list[Missing]) -> list[Table]:
    found = [m for m in missing if m.path]
    unplugged = [m for m in found if not m.photo.connected]
    moved = [m for m in found if m.photo.connected]
    gone = [m for m in missing if not m.path]
    headers = ["Lightroom expects", "Files are now in", "Photos", "Checked", "Edited"]
    result = [
        Table(
            "Summary",
            ["What", "Photos"],
            [
                ["Not where Lightroom expects them", len(missing)],
                ["On a drive that is not connected, but found elsewhere", len(unplugged)],
                ["Moved to another folder, found", len(moved)],
                ["Found, and date and camera checked", sum(m.checked for m in missing)],
                ["Found by name only, not confirmed", sum(not m.checked for m in found)],
                ["Not found anywhere", len(gone)],
            ],
            "Before you fix anything, let Lightroom make a backup of the catalogue, and "
            "try one folder first. Do not use Synchronize Folder on these folders: it can "
            "remove the missing photos from the catalogue, and their edits with them.",
        )
    ]
    if unplugged:
        result.append(
            Table(
                "Step 1: folders on a drive that is not connected",
                headers,
                by_folder(unplugged),
                steps=[
                    "In Lightroom, open the Library and look at the Folders panel on the left.",
                    "Find the folder in the first column. It has a question mark.",
                    "Right-click it and choose Find Missing Folder.",
                    "Pick the folder in the second column.",
                    "If Lightroom says anything unexpected, press Cancel. Nothing is changed then.",
                ],
            )
        )
    if moved:
        result.append(
            Table(
                "Step 2: folders whose files were moved",
                headers,
                by_folder(moved),
                steps=[
                    "In Lightroom, open the folder in the first column.",
                    "Click the exclamation mark on one photo and choose Locate.",
                    "Pick the file with the same name in the folder in the second column.",
                    "Keep Find nearby missing photos ticked. Lightroom then fixes the others too.",
                ],
            )
        )
    if gone:
        groups = defaultdict(list)
        for item in gone:
            groups[item.home].append(item)
        result.append(
            Table(
                "Not found on any connected drive",
                ["Lightroom expects", "Photos", "Edited", "Drive connected"],
                [
                    [show(home), len(group), sum(m.photo.marked_edited for m in group),
                     "yes" if group[0].photo.connected else "no"]
                    for home, group in sorted(groups.items())
                ],
                "These may be on a drive that is not plugged in, or deleted. The file "
                "names are in missing-photos.csv.",
            )
        )
    return result


def write_list(path: Path, missing: list[Missing]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["Lightroom expects", "Found at", "Date and camera checked", "Edited"])
        for item in sorted(missing, key=lambda m: (m.home, m.name)):
            writer.writerow([
                show(f"{item.home}/{item.photo.base}.{item.photo.extension}"),
                show(item.path),
                "yes" if item.checked else "no",
                "yes" if item.photo.marked_edited else "no",
            ])


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    try:
        connection = open_copy(WORK_DIR / load_config().catalogue.name)
    except (ConfigError, CopyRefused) as problem:
        print(f"Stopped: {problem}")
        return 1
    try:
        photos = read_photos(connection)
        times = {
            row[0]: {value[:19] for value in row[1:] if value}
            for row in connection.execute(
                "SELECT id_local, captureTime, originalCaptureTime FROM Adobe_images"
            )
        }
    finally:
        connection.close()
    for photo in photos:
        photo.connected = os.path.isdir(photo.root)
    missing = find(photos, times, fixed_drives())

    result = tables(missing)
    write_report(REPORT, "Missing photos",
                 "Photos that are not where Lightroom expects them, from a copy of the catalogue.",
                 result)
    write_list(REPORT.with_suffix(".csv"), missing)
    for what, count in result[0].rows:
        print(f"  {what}: {count:,}")
    for table in result[1:]:
        print(f"  folders in the list '{table.title}': {len(table.rows)}")
    print("  kinds not found:", dict(Counter(m.photo.kind for m in missing if not m.path)))
    print("  videos found by name only:",
          sum(m.photo.kind == VIDEO and bool(m.path) and not m.checked for m in missing))
    print(f"List: {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
