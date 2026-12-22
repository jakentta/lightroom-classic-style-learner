"""Reads the copy of the catalogue and counts what is in it.

Looks at folder listings on disk (names and sizes) to see which photos are still
there. Does not open any photo.
"""

from __future__ import annotations

import os
import sqlite3
import string
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from . import settings as S
from .lua_table import parse, unpack

RAW_KINDS = (
    "RAW from camera",
    "DNG from drone or phone",
    "Denoised DNG made by Lightroom",
    "Merged HDR DNG",
    "Merged panorama DNG",
    "Time-lapse frame",
)
CAMERA_RAW, CAMERA_DNG, DENOISED, HDR, PANORAMA, TIMELAPSE = RAW_KINDS
PICTURE, VIDEO = "JPG, PNG or TIFF", "Video"
KINDS = RAW_KINDS + (PICTURE, VIDEO)

# Enough for learning the style. Merged photos are a separate question, and
# time-lapse frames get their edits from the LRTimelapse program.
LEARNING_KINDS = (CAMERA_RAW, CAMERA_DNG, DENOISED)

# Where a photo's file was found.
IN_PLACE, SUBFOLDER, OTHER_DRIVE, NOWHERE = "in place", "subfolder", "other drive", ""

# Lightroom writes this number while it has not worked out the Auto value yet.
PLACEHOLDER = -999999

# Sliders the Auto button sets, by the name used in the edit history.
AUTO_STEPS = {
    "Exposure": "Exposure2012", "Contrast": "Contrast2012",
    "Highlights": "Highlights2012", "Shadows": "Shadows2012",
    "Whites": "Whites2012", "White Clipping": "Whites2012",
    "Blacks": "Blacks2012", "Black Clipping": "Blacks2012",
    "Vibrance": "Vibrance", "Saturation": "Saturation",
}
AUTO_KEYS = tuple(dict.fromkeys(AUTO_STEPS.values()))
# After one of these steps the values no longer come from Auto.
NOT_AUTO_ANY_MORE = (
    "Synchronize", "Sync ", "Paste", "Reset", "Preset", "Import", "From ", "Snapshot",
)


@dataclass
class Photo:
    id: int
    kind: str
    extension: str
    camera: str
    year: str
    taken: str
    root: str
    folder: str
    base: str
    marked_edited: bool  # Lightroom's own opinion
    virtual: bool
    settings: dict
    start: dict | None = None  # settings at import, None if not known
    start_by_preset: bool = False
    auto: dict | None = None  # values the last Auto click gave, where known
    used_auto: bool = False
    copied_edit: bool = False  # edit came from Synchronize or Paste at some point
    groups: set[str] = field(default_factory=set)
    connected: bool = False  # is the drive Lightroom remembers there?
    place: str = NOWHERE
    path: str = ""  # where the file is now
    size: int = 0
    uuid: str = ""  # Lightroom's own id of the photo
    file_uuid: str = ""  # and of its file
    digest: str = ""  # fingerprint of the edit
    has_xmp: bool = False
    has_jpg: bool = False

    @property
    def edited(self) -> bool:
        return bool(self.groups)

    @property
    def auto_unfinished(self) -> bool:
        """Auto was pressed, but Lightroom never worked out the values."""
        return any(self.settings.get(key) == PLACEHOLDER for key in AUTO_KEYS)


# ------------------------------------------------------------- reading


def kind_of(file_format: str, base: str, folder: str = "") -> str:
    if file_format == "VIDEO":
        return VIDEO
    if file_format in ("RAW", "DNG") and "lrtimelapse" in folder.lower():
        return TIMELAPSE
    if file_format == "DNG":
        name = base.lower()
        if "-pano" in name:
            return PANORAMA
        if "-hdr" in name:
            return HDR
        return DENOISED if "-enhanced" in name else CAMERA_DNG
    return CAMERA_RAW if file_format == "RAW" else PICTURE


def keep(settings: dict) -> dict:
    """Only what the survey looks at, so a large catalogue fits in memory."""
    return {key: settings[key] for key in _KEEP if key in settings}


_KEEP = (
    {s.key for s in S.SLIDERS}
    | {s.switch for s in S.SLIDERS if s.switch}
    | set(S.CURVES)
    | {
        "WhiteBalance", "Temperature", "Tint", "IncrementalTemperature",
        "IncrementalTint", "PerspectiveUpright", "ConvertToGrayscale",
        "CropLeft", "CropRight", "CropTop", "CropBottom", "CameraProfile",
        "LensProfileEnable", "AutoLateralCA", "PostCropVignetteAmount",
        "Sharpness", "SharpenRadius", "SharpenDetail", "SharpenEdgeMasking",
        "LuminanceSmoothing", "ColorNoiseReduction", "ProcessVersion",
    }
)


def read_photos(connection: sqlite3.Connection) -> list[Photo]:
    photos = []
    for row in connection.execute(
        """
        SELECT i.id_local AS id, i.fileFormat, i.captureTime, i.masterImage,
               i.id_global AS uuid, f.id_global AS fileUuid,
               f.baseName, f.extension, fo.pathFromRoot, r.absolutePath,
               m.value AS camera, d.text, d.digest, d.hasDevelopAdjustmentsEx AS marked
        FROM Adobe_images i
        JOIN AgLibraryFile f ON f.id_local = i.rootFile
        JOIN AgLibraryFolder fo ON fo.id_local = f.folder
        JOIN AgLibraryRootFolder r ON r.id_local = fo.rootFolder
        LEFT JOIN Adobe_imageDevelopSettings d ON d.image = i.id_local
        LEFT JOIN AgHarvestedExifMetadata x ON x.image = i.id_local
        LEFT JOIN AgInternedExifCameraModel m ON m.id_local = x.cameraModelRef
        ORDER BY i.id_local
        """
    ):
        photos.append(
            Photo(
                id=row["id"],
                kind=kind_of(
                    row["fileFormat"],
                    row["baseName"],
                    row["absolutePath"] + row["pathFromRoot"],
                ),
                extension=(row["extension"] or "").upper(),
                camera=row["camera"] or "Not recorded",
                year=(row["captureTime"] or "")[:4] or "Not recorded",
                taken=(row["captureTime"] or "")[:19],
                root=row["absolutePath"],
                folder=row["pathFromRoot"],
                base=row["baseName"],
                marked_edited=row["marked"] == 1,
                virtual=row["masterImage"] is not None,
                settings=keep(parse(row["text"])),
                uuid=(row["uuid"] or "").upper(),
                file_uuid=(row["fileUuid"] or "").upper(),
                digest=row["digest"] or "",
            )
        )
    return photos


def auto_values(step_name: str, change: str | None, after: dict) -> dict | None:
    """What Auto had set, worked out from the first step after it.

    The Auto step itself holds only placeholders. The next step holds real
    values, with one slider already moved by you: that one is moved back.
    """
    if step_name.startswith(NOT_AUTO_ANY_MORE):
        return None
    values = {key: after.get(key, 0) for key in AUTO_KEYS}
    if any(value == PLACEHOLDER for value in values.values()):
        return None
    moved = AUTO_STEPS.get(step_name)
    if moved:
        try:
            values[moved] -= float((change or "").replace("\u2212", "-"))
        except ValueError:
            del values[moved]
    return values


def read_history(connection: sqlite3.Connection, photos: list[Photo]) -> None:
    """Fill in the state at import, and what the last Auto click gave."""
    first: dict[int, tuple[int, str]] = {}
    last_auto: dict[int, tuple | None] = {}  # None until the next step is seen
    used_auto, copied = set(), set()
    # Names first, without the bulky settings.
    for step, image, name, change in connection.execute(
        """SELECT id_local, image, name, relValueString
           FROM Adobe_libraryImageDevelopHistoryStep
           ORDER BY image, dateCreated, id_local"""
    ):
        name = name or ""
        first.setdefault(image, (step, name))
        if name == "Auto Settings":
            used_auto.add(image)
            last_auto[image] = None
        elif image in last_auto and last_auto[image] is None:
            last_auto[image] = (step, name, change)
        if name.startswith("Reset Settings"):
            last_auto.pop(image, None)
        if name.startswith(("Synchronize", "Paste", "Sync ")):
            copied.add(image)

    def state(step: int) -> dict:
        row = connection.execute(
            "SELECT text FROM Adobe_libraryImageDevelopHistoryStep WHERE id_local = ?",
            (step,),
        ).fetchone()
        return keep(parse(unpack(row[0])))

    by_name = {}
    for photo in photos:
        photo.used_auto = photo.id in used_auto
        photo.copied_edit = photo.id in copied
        if photo.id in last_auto:
            following = last_auto[photo.id]
            if following is None:  # Auto was the last thing done
                photo.auto = auto_values("", None, photo.settings)
            else:
                step, name, change = following
                photo.auto = auto_values(name, change, state(step))
        step, name = first.get(photo.id, (0, ""))
        if name.startswith("Import"):
            photo.start = state(step)
            photo.start_by_preset = name.startswith("Import/")
        if photo.kind != DENOISED and not photo.virtual:
            by_name[photo.root, photo.folder, photo.base.lower()] = photo

    for photo in photos:
        if photo.start is None and photo.kind == DENOISED:
            # A denoised DNG begins as a copy of its RAW file's edit, so the
            # RAW file's import state is the honest starting point.
            original = photo.base.lower().split("-enhanced")[0]
            source = by_name.get((photo.root, photo.folder, original))
            if source is not None:
                photo.start = source.start
        photo.groups = S.changed_groups(photo.settings, photo.start or {})


# --------------------------------------------------------------- disk


def list_folder(path: str) -> tuple[dict[str, int], list[str]]:
    """File names (small letters) with sizes, and the folders inside."""
    files, folders = {}, []
    try:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_file():
                    files[entry.name.lower()] = entry.stat().st_size
                elif entry.is_dir():
                    folders.append(entry.path)
    except OSError:
        pass
    return files, folders


class Folder:
    """One folder and, only when needed, the folders directly inside it."""

    def __init__(self, path: str):
        self.path = path.rstrip("/\\")
        self.files, self._inside = list_folder(path)
        self._below: list[tuple[str, dict[str, int]]] | None = None

    def below(self) -> list[tuple[str, dict[str, int]]]:
        if self._below is None:
            self._below = [(path, list_folder(path)[0]) for path in self._inside]
        return self._below

    def find(self, name: str) -> tuple[str, dict[str, int]] | None:
        if name in self.files:
            return self.path, self.files
        # More than one match would be a guess, so that counts as not found.
        matches = [(path, files) for path, files in self.below() if name in files]
        return matches[0] if len(matches) == 1 else None


def other_places(root: str) -> list[str]:
    """The same folder on the other drives, for photos that were moved."""
    drive, rest = root[:1].upper(), root[1:]
    return [
        letter + rest
        for letter in string.ascii_uppercase
        if letter != drive and os.path.isdir(letter + rest)
    ]


def check_disk(photos: list[Photo]) -> None:
    by_folder: dict[tuple[str, str], list[Photo]] = defaultdict(list)
    for photo in photos:
        by_folder[photo.root, photo.folder].append(photo)
    connected = {root: os.path.isdir(root) for root, _ in by_folder}
    others = {root: other_places(root) for root in connected}

    for (root, folder), group in by_folder.items():
        home = Folder(root + folder) if connected[root] else None
        spares: list[Folder] | None = None
        for photo in group:
            photo.connected = connected[root]
            base = photo.base.lower()
            name = f"{base}.{photo.extension.lower()}"
            hit = home.find(name) if home else None
            if hit:
                photo.place = IN_PLACE if hit[0] == home.path else SUBFOLDER
            else:
                if spares is None:
                    spares = [Folder(place + folder) for place in others[root]]
                hit = next(filter(None, (spare.find(name) for spare in spares)), None)
                if hit:
                    photo.place = OTHER_DRIVE
            if hit:
                path, files = hit
                photo.path = f"{path}/{photo.base}.{photo.extension}"
                photo.size = files[name]
                photo.has_xmp = f"{base}.xmp" in files
                photo.has_jpg = f"{base}.jpg" in files


# ------------------------------------------------------------- tables


@dataclass
class Table:
    title: str
    headers: list[str]
    rows: list[list]
    note: str = ""
    steps: list[str] = field(default_factory=list)  # what to do, in order


def spread(values: list[float]) -> tuple[float, float, float]:
    """Middle value, and the range that holds 8 out of 10 photos."""
    ordered = sorted(values)
    last = len(ordered) - 1
    return tuple(ordered[round(last * part)] for part in (0.5, 0.1, 0.9))


def percent(part: int, whole: int) -> str:
    if not whole:
        return "-"
    value = 100 * part / whole
    return f"{value:.1f}%" if 0 < value < 10 else f"{value:.0f}%"


def number(value: float) -> str:
    return f"{value:+.2f}" if abs(value) < 10 and value != int(value) else f"{value:+.0f}"


def learning_set(photos: list[Photo]) -> list[Photo]:
    """Edited photos that could teach the tool something."""
    return [
        p for p in photos
        if p.kind in LEARNING_KINDS and p.edited and not p.virtual and not p.auto_unfinished
    ]


def totals(photos: list[Photo]) -> Table:
    rows = []
    for kind in KINDS + ("All",):
        group = [p for p in photos if kind in ("All", p.kind)]
        rows.append(
            [kind, len(group), sum(p.marked_edited for p in group),
             sum(p.edited for p in group)]
        )
    return Table(
        "Photos in the catalogue",
        ["Kind", "Photos", "Edited, says Lightroom", "Edited, stricter count"],
        rows,
        "Lightroom counts a photo as edited even if only the lens profile, "
        "sharpening or crop changed. The stricter count needs a change to tone, "
        "white balance, straightening or colour, compared with how the photo was "
        "at import.",
    )


def grouped(photos: list[Photo], title: str, header: str, key, smallest: int = 1,
            order=None) -> Table:
    groups = defaultdict(list)
    for photo in photos:
        groups[key(photo)].append(photo)
    small = [name for name, group in groups.items() if len(group) < smallest]
    rest = [p for name in small for p in groups.pop(name)]
    rows = [
        [name, len(group), sum(p.edited for p in group),
         percent(sum(p.edited for p in group), len(group)),
         _years(group)]
        for name, group in sorted(
            groups.items(), key=order or (lambda item: -len(item[1]))
        )
    ]
    if rest:
        rows.append([f"{len(small)} others, fewer than {smallest} photos each", len(rest),
                     sum(p.edited for p in rest),
                     percent(sum(p.edited for p in rest), len(rest)), _years(rest)])
    return Table(title, [header, "Photos", "Edited", "Share", "Years"], rows)


def _years(group: list[Photo]) -> str:
    years = sorted(p.year for p in group if p.year.isdigit())
    if not years:
        return "-"
    return years[0] if years[0] == years[-1] else f"{years[0]}-{years[-1]}"


def on_disk(photos: list[Photo]) -> Table:
    rows = []
    for root in sorted({p.root for p in photos}, key=lambda r: -sum(p.root == r for p in photos)):
        group = [p for p in photos if p.root == root]
        # Lightroom's own folder for phone photos has a long, meaningless name.
        label = "Lightroom mobile folder" if "Mobile Downloads" in root else root
        rows.append([label, len(group)] + places(group)
                    + ["yes" if group[0].connected else "no"])
    for label, group in (
        ("All", photos),
        ("All that are edited and usable", learning_set(photos)),
    ):
        rows.append([label, len(group)] + places(group) + [""])
    return Table(
        "RAW and DNG files on disk",
        ["Folder in Lightroom", "Photos", "Where Lightroom expects", "One folder lower",
         "Same folder, another drive", "Not found", "Drive connected"],
        rows,
        "Files found one folder lower or on another drive are matched by file name "
        "only. Before one is used, the tool checks that the camera and the "
        "capture time match too.",
    )


def places(group: list[Photo]) -> list[int]:
    return [
        sum(p.place == place for p in group)
        for place in (IN_PLACE, SUBFOLDER, OTHER_DRIVE, NOWHERE)
    ]


def xmp_files(photos: list[Photo]) -> Table:
    return Table(
        "Files next to the photos",
        ["What", "Photos"],
        [
            ["RAW or DNG with an XMP file next to it", sum(p.has_xmp for p in photos)],
            ["RAW or DNG with a JPG of the same name next to it", sum(p.has_jpg for p in photos)],
        ],
    )


def sliders(learn: list[Photo]) -> Table:
    rows = []
    for slider in S.SLIDERS:
        changed = [
            S.slider_value(p.settings, slider)
            for p in learn
            if S.is_changed(p.settings, p.start or {}, slider)
        ]
        if len(changed) < 50:
            continue
        # Lightroom's panel shows the crop angle with the opposite sign.
        if slider.key == "CropAngle":
            changed = [-value for value in changed]
        middle, low, high = spread(changed)
        rows.append([slider.group, slider.name, len(changed), percent(len(changed), len(learn)),
                     number(middle), f"{number(low)} to {number(high)}"])
    rows.sort(key=lambda row: -row[2])
    return Table(
        "Sliders you change most",
        ["Group", "Slider", "Photos", "Share", "Middle value", "8 out of 10 are between"],
        rows,
        "Counted on the edited photos, only where the slider differs from its value "
        "at import. Sliders changed on fewer than 50 photos are not listed.",
    )


def rarely_used(learn: list[Photo]) -> Table:
    rows = []
    for group in S.GROUPS:
        names = []
        for slider in S.SLIDERS:
            if slider.group != group:
                continue
            count = sum(S.is_changed(p.settings, p.start or {}, slider) for p in learn)
            if count < 50:
                names.append(f"{slider.name} ({count})")
        if names:
            rows.append([group, ", ".join(names)])
    return Table("Sliders with too few examples to learn from", ["Group", "Slider (photos)"], rows)


def balance(learn: list[Photo]) -> Table:
    counts = Counter(S.white_balance(p.settings) for p in learn)
    return Table(
        "White balance you ended with",
        ["Setting", "Photos", "Share"],
        [[name, n, percent(n, len(learn))] for name, n in counts.most_common()],
    )


def straightening(learn: list[Photo]) -> list[Table]:
    angles = [
        abs(p.settings.get("CropAngle", 0)) for p in learn
        if abs(p.settings.get("CropAngle", 0)) > 1e-6
    ]
    edges = [(0, 0.25), (0.25, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 360)]
    rows = [
        [f"{low} to {high} degrees" if high < 360 else f"more than {low} degrees",
         sum(low < a <= high for a in angles),
         percent(sum(low < a <= high for a in angles), len(angles))]
        for low, high in edges
    ]
    modes = Counter(S.upright_mode(p.settings) for p in learn)
    return [
        Table("How much you rotate (photos you rotated)", ["Rotation", "Photos", "Share"], rows,
              f"{len(angles):,} of {len(learn):,} edited photos are rotated."),
        Table("Upright mode", ["Mode", "Photos", "Share"],
              [[name, n, percent(n, len(learn))] for name, n in modes.most_common()]),
    ]


def auto_button(learn: list[Photo]) -> Table:
    used = [p for p in learn if p.auto is not None]
    rows = []
    for slider in S.SLIDERS:
        shifts = [
            S.slider_value(p.settings, slider) - p.auto[slider.key]
            for p in used
            if slider.key in p.auto
        ]
        if slider.key not in AUTO_KEYS or not shifts:
            continue
        moved = [value for value in shifts if abs(value) > 0.006]
        kept = len(shifts) - len(moved)
        middle, low, high = spread(moved) if moved else (0, 0, 0)
        rows.append([slider.name, kept, percent(kept, len(shifts)), number(middle),
                     f"{number(low)} to {number(high)}"])
    return Table(
        "What you do after pressing Auto",
        ["Slider", "Left as Auto set it", "Share", "Middle change if moved",
         "8 out of 10 changes"],
        rows,
        f"You pressed Auto on {sum(p.used_auto for p in learn):,} of {len(learn):,} "
        f"edited photos. For {len(used):,} of them the values Auto gave could be "
        "worked out, and those are counted here.",
    )


def profiles(learn: list[Photo]) -> Table:
    counts = Counter(p.settings.get("CameraProfile") or "Not recorded" for p in learn)
    return Table("Camera profiles", ["Profile", "Photos", "Share"],
                 [[name, n, percent(n, len(learn))] for name, n in counts.most_common(12)])


def outside_plan(learn: list[Photo]) -> Table:
    """Settings the tool does not learn that still change often."""
    rows = []
    for key, name, neutral in (
        ("SharpenEdgeMasking", "Sharpening: Masking", 0),
        ("SharpenRadius", "Sharpening: Radius", 1),
        ("Sharpness", "Sharpening: Amount", 40),
        ("SharpenDetail", "Sharpening: Detail", 25),
        ("LuminanceSmoothing", "Noise Reduction: Luminance", 0),
        ("ColorNoiseReduction", "Noise Reduction: Color", 25),
        ("PostCropVignetteAmount", "Vignette (after crop)", 0),
        ("LensProfileEnable", "Lens profile switched", 0),
        ("AutoLateralCA", "Remove Chromatic Aberration switched", 0),
    ):
        values = [
            p.settings.get(key, neutral) for p in learn
            if p.settings.get(key, neutral) != (p.start or {}).get(key, neutral)
        ]
        if values:
            middle, low, high = spread(values)
            rows.append([name, len(values), percent(len(values), len(learn)),
                         f"{middle:g}", f"{low:g} to {high:g}"])
    cropped = sum(S.is_cropped(p.settings) for p in learn)
    rows.append(["Cropped", cropped, percent(cropped, len(learn)), "-", "-"])
    rows.sort(key=lambda row: -row[1])
    return Table("Other things you change", ["What", "Photos", "Share", "Middle value",
                                             "8 out of 10 are between"], rows)


def same_photo_twice(photos: list[Photo]) -> int:
    edited = {
        (p.root, p.folder, p.base.lower())
        for p in photos
        if p.kind in (CAMERA_RAW, CAMERA_DNG) and p.edited
    }
    return sum(
        (p.root, p.folder, p.base.lower().split("-enhanced")[0]) in edited
        for p in photos
        if p.kind == DENOISED and p.edited
    )


BURST_SECONDS = 3


def in_bursts(photos: list[Photo]) -> int:
    """Photos taken within a few seconds of the one before, with the same camera."""
    times = defaultdict(list)
    for photo in photos:
        try:
            times[photo.camera].append(datetime.fromisoformat(photo.taken))
        except ValueError:
            continue
    count = 0
    for taken in times.values():
        taken.sort()
        count += sum(
            (later - earlier).total_seconds() <= BURST_SECONDS
            for earlier, later in zip(taken, taken[1:])
        )
    return count


def other_facts(connection: sqlite3.Connection, photos: list[Photo],
                learn: list[Photo]) -> Table:
    def count(sql: str) -> int:
        return connection.execute(sql).fetchone()[0]

    develop = "SELECT count(*) FROM Adobe_imageDevelopSettings WHERE "
    steps = count("SELECT count(*) FROM Adobe_libraryImageDevelopHistoryStep")
    rows = [
        ["Virtual copies", sum(p.virtual for p in photos)],
        ["Edit history steps stored", steps],
        ["Edited photos with Synchronize or Paste in their history",
         sum(p.copied_edit for p in learn)],
        ["Edited photos imported with a preset", sum(p.start_by_preset for p in learn)],
        ["Edited photos whose import state is unknown", sum(p.start is None for p in learn)],
        ["Edited photos left out because Auto never finished",
         sum(p.kind in LEARNING_KINDS and p.edited and p.auto_unfinished for p in photos)],
        ["Denoised DNGs whose RAW file is also edited (same photo twice)",
         same_photo_twice(photos)],
        ["Different days with edited photos", len({p.taken[:10] for p in learn})],
        [f"Edited photos taken within {BURST_SECONDS} seconds of the one before",
         in_bursts([p for p in learn if p.kind != DENOISED])],
        ["Photos with masks", count(develop + "hasMasks = 1")],
        ["Photos with AI masks", count(develop + "hasAIMasks = 1")],
        ["Photos with Point Color", count(develop + "hasPointColor = 1")],
        ["Photos in HDR edit mode", count(develop + "isHdrEditMode = 1")],
        ["Photos with a star rating",
         count("SELECT count(*) FROM Adobe_images WHERE rating > 0")],
        ["Photos flagged as picked", count("SELECT count(*) FROM Adobe_images WHERE pick = 1")],
        ["Photos flagged as rejected",
         count("SELECT count(*) FROM Adobe_images WHERE pick = -1")],
        ["Photos with a colour label",
         count("SELECT count(*) FROM Adobe_images WHERE coalesce(colorLabels, '') != ''")],
        ["Photos with a keyword",
         count("SELECT count(DISTINCT image) FROM AgLibraryKeywordImage")],
        ["Photos in a collection",
         count("SELECT count(DISTINCT image) FROM AgLibraryCollectionImage")],
        ["Photos with GPS",
         count("SELECT count(*) FROM AgHarvestedExifMetadata WHERE hasGPS = 1")],
    ]
    return Table("Other facts", ["What", "Photos"], rows)


def all_tables(connection: sqlite3.Connection, photos: list[Photo]) -> list[Table]:
    raw = [p for p in photos if p.kind in RAW_KINDS]
    learn = learning_set(photos)
    used = Counter(group for p in learn for group in p.groups)
    parts = Table(
        "Settings you used",
        ["Part", "Photos", "Share"],
        [[group, used[group], percent(used[group], len(learn))] for group in S.GROUPS],
        f"The {len(learn):,} edited photos the tool could learn from: RAW files, "
        "camera DNG files and denoised DNG files. Merged HDR photos and panoramas "
        "are left out for now.",
    )
    return [
        totals(photos),
        grouped(raw, "RAW and DNG photos by camera", "Camera", lambda p: p.camera, 50),
        grouped(raw, "RAW and DNG photos by file type", "Type", lambda p: p.extension),
        grouped(raw, "RAW and DNG photos by year", "Year", lambda p: p.year,
                order=lambda item: item[0]),
        on_disk(raw),
        xmp_files(raw),
        parts,
        sliders(learn),
        rarely_used(learn),
        balance(learn),
        *straightening(learn),
        auto_button(learn),
        profiles(learn),
        outside_plan(learn),
        other_facts(connection, photos, learn),
    ]


def run(connection: sqlite3.Connection, say=print) -> tuple[list[Photo], list[Table]]:
    say("Reading photos and settings...")
    photos = read_photos(connection)
    say(f"  {len(photos):,} photos")
    say("Reading edit history...")
    read_history(connection, photos)
    say("Looking for the files on disk (names only)...")
    check_disk(photos)
    return photos, all_tables(connection, photos)
