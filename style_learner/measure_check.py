"""Checks the measurements, and makes a local page about them.

Everything comes from the archive and the measurements. Nothing is learned here yet:
the tables only show which measurements go together with which edits.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import sqlite3
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms

from . import measure
from . import settings as S
from .archive import ArchiveError, unpack
from .archive_check import REPORTS, Tally
from .collect import TEST_FOLDER
from .config import ConfigError, load_config
from .lua_table import parse
from .measures import colour, lines
from .measures.names import PARTS, describe
from .measures.photo import Photo, oklab, times
from .measures.shot import focus_point
from .previews import TURN
from .report import write_report
from .survey import CAMERA_DNG, CAMERA_RAW, DENOISED, Table

READERS = 8
TURNED = 0.05  # degrees; a smaller angle does not count as straightened

_ADOBE_RGB = np.array([[0.5767309, 0.1855540, 0.1881852], [0.2973769, 0.6273491, 0.0752741],
                       [0.0270343, 0.0706872, 0.9911085]])
_XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]])


class Edits:
    """The photos with their edits, in the same order as the rows of the measurements."""

    def __init__(self, index: sqlite3.Connection, table: measure.Table):
        self.rows, self.settings, self.start, places = [], [], [], []
        for row in index.execute(
            "SELECT i.uuid, i.sha256, i.camera, i.kind, i.edited, i.virtual, i.expected, "
            "i.orientation, i.settings, i.before_settings, i.after, i.after_current, f.path "
            "FROM images i JOIN files f ON f.sha256 = i.sha256 ORDER BY i.uuid"):
            if row["sha256"] in table.row:
                self.rows.append(row)
                self.settings.append(parse(unpack(row["settings"]) or ""))
                self.start.append(parse(unpack(row["before_settings"]) or ""))
                places.append(table.row[row["sha256"]])
        self.table = table
        self.places = np.array(places, int)
        self.camera = np.array([row["camera"] for row in self.rows])
        self.kind = np.array([row["kind"] for row in self.rows])
        # New photos arrive straight from the camera. The denoised copies of the same
        # photos, and virtual copies, would count an edit twice.
        self.own = np.array([
            bool(row["edited"]) and not row["virtual"] and row["kind"] in (CAMERA_RAW, CAMERA_DNG)
            for row in self.rows], bool)

    def get(self, name: str) -> np.ndarray:
        return self.table.get(name)[self.places]

    def slider(self, key: str, missing: float = 0.0) -> np.ndarray:
        values = [s.get(key, missing) for s in self.settings]
        return np.array([v if isinstance(v, (int, float)) and v > -900000 else np.nan
                         for v in values], float)

    def balance(self) -> np.ndarray:
        return np.array([S.white_balance(s) for s in self.settings])


# ------------------------------------------------------------ the checks


def check_complete(index, results, table, tally: Tally) -> None:
    with_image = {row[0] for row in index.execute(
        "SELECT sha256 FROM files WHERE before IS NOT NULL "
        "AND sha256 IN (SELECT sha256 FROM images)")}
    for sha in with_image:
        tally.add("Photo has every measurement", sha in table.row)
    for name in table.names:
        values = table.get(name)
        tally.add("Measurement is there for at least some photos", not np.isnan(values).all())
        tally.add("Measurement is not the same for every photo",
                  np.ptp(values[~np.isnan(values)]) > 0 if not np.isnan(values).all() else False)


def check_sense(table, tally: Tally) -> None:
    order = [f"tone.p{p}" for p in ("0_1", "1", "5", "10", "25", "50", "75", "90", "95", "99",
                                    "99_9")]
    rising = np.diff(np.stack([table.get(name) for name in order]), axis=0)
    for right in (rising >= -1e-3).all(axis=0):
        tally.add("Dark, middle and bright parts come in the right order", bool(right))
    for name in table.names:
        if name.endswith("_share") or "share_" in name:
            values = table.get(name)
            values = values[~np.isnan(values)]
            tally.add("Shares lie between 0 and 1",
                      bool(((values >= -1e-6) & (values <= 1 + 1e-6)).all()))


def check_balance(edits: Edits, tally: Tally) -> None:
    """Lightroom wrote its own as-shot values into photos left on As Shot."""
    kelvin, tint = edits.slider("Temperature", np.nan), edits.slider("Tint", np.nan)
    mine, mine_tint = edits.get("colour.as_shot_temperature"), edits.get("colour.as_shot_tint")
    for i in np.flatnonzero((edits.balance() == "As Shot") & ~np.isnan(kelvin)):
        if edits.settings[i].get("CameraProfile") == "Embedded":
            continue  # another profile has other colours, and so another number
        # Lightroom rounds to 50, and cold light more coarsely.
        room = 30 if kelvin[i] < 8000 else 55 if kelvin[i] < 10000 else 300
        tally.add("As-shot Temperature is what Lightroom shows", abs(mine[i] - kelvin[i]) <= room)
        tally.add("As-shot Tint is what Lightroom shows", abs(mine_tint[i] - tint[i]) <= 0.7)


def pairs(edits: Edits) -> list[tuple[int, int]]:
    """A RAW file and the denoised DNG made from it."""
    home, found = {}, []
    for i, row in enumerate(edits.rows):
        if edits.kind[i] in (CAMERA_RAW, CAMERA_DNG) and not row["virtual"]:
            home[row["expected"].rsplit(".", 1)[0].lower()] = i
    for i, row in enumerate(edits.rows):
        if edits.kind[i] == DENOISED and not row["virtual"]:
            raw = home.get(row["expected"].rsplit(".", 1)[0].lower().split("-enhanced")[0])
            if raw is not None:
                found.append((raw, i))
    return found


def pairs_table(edits: Edits) -> Table | None:
    """The same photo measured twice. Noise is the only real difference between the two."""
    both = pairs(edits)
    if len(both) < 20:
        return None
    a, b = np.array(both).T
    # Denoising changes what is left in a nearly black photo, so those say nothing.
    lit = edits.get("tone.p50")[a] > -7
    a, b = a[lit], b[lit]
    agree = edits.get("lines.both_by_camera_agree")
    clear = (agree[a] > 1) & (agree[b] > 1)
    rows = []
    for name, room, what, where in (
        ("tone.p50", 0.05, "Middle brightness, 0.05 stop", None),
        ("tone.p90", 0.05, "Bright parts, 0.05 stop", None),
        ("tone.p10", 0.1, "Dark parts, 0.1 stop", None),
        ("colour.as_shot_temperature", 5, "As-shot Temperature, 5 K", None),
        ("colour.cast_yellow_all", 0.01, "Colour cast", None),
        ("colour.strength_all", 0.01, "Strength of colour", None),
        ("shot.lean", 0.001, "Camera's own level", None),
        ("lines.both_by_camera", 0.5, "Tilt where lines are clear, 0.5 degree", clear),
    ):
        difference = np.abs(edits.get(name)[a] - edits.get(name)[b])
        difference = difference[clear] if where is not None else difference
        difference = difference[~np.isnan(difference)]
        if len(difference):
            rows.append([what, len(difference), f"{100 * np.mean(difference <= room):.1f}"])
    return Table("The same photo measured twice: the RAW file and its denoised DNG",
                 ["What, and the room for difference", "Pairs", "Same, %"], rows,
                 "Nearly black photos are left out, because noise decides there.")


# ---------------------------------------- compared with Lightroom's pictures


def ranks(values: np.ndarray) -> np.ndarray:
    """Place in the order, from 0. Equal values share the middle of their places."""
    _, place, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts + 1) / 2)[place]


def match(a: np.ndarray, b: np.ndarray) -> float:
    """1: the same order, 0: nothing in common, -1: the opposite order."""
    known = ~(np.isnan(a) | np.isnan(b))
    if known.sum() < 30:
        return float("nan")
    x, y = ranks(a[known]), ranks(b[known])
    if not (x.std() and y.std()):
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def look(path: Path) -> dict | None:
    """Brightness and colours of one of Lightroom's finished pictures."""
    with Image.open(path) as picture:
        data = picture.info.get("icc_profile")
        if not data:
            return None
        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(data)))
        if "Adobe RGB" not in name:
            return None
        picture.thumbnail((512, 512))
        shown = np.asarray(picture.convert("RGB"), np.float32) / 255
    rgb = times(np.power(shown, 2.19921875), _XYZ_TO_SRGB @ _ADOBE_RGB)
    light = np.maximum(rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32), 2.0**-12)
    lab = oklab(rgb)
    tint = lab[:, :, 1:] / np.maximum(lab[:, :, :1], 0.02)
    good = (np.log2(light) > -7) & (shown.max(axis=2) < 0.99)
    if good.sum() < 500:
        return None
    strength = np.hypot(tint[:, :, 0], tint[:, :, 1])
    hue = np.degrees(np.arctan2(tint[:, :, 1], tint[:, :, 0])) % 360
    parts = colour.belongs(hue) * (good * np.clip(strength / colour.CLEAR, 0, 1))[..., None]
    return {
        "middle": float(np.median(np.log2(light))),
        "cast_red": float(tint[:, :, 0][good].mean()),
        "cast_yellow": float(tint[:, :, 1][good].mean()),
        "strength": float(strength[good].mean()),
        **{name: float(parts[..., n].sum() / good.size) for n, name in enumerate(colour.NAMES)},
    }


def compared(edits: Edits, folder: Path, limit: int = 2500) -> Table | None:
    """Do photos come in the same order as in Lightroom's own pictures?"""
    chosen = [i for i, row in enumerate(edits.rows)
              if row["after"] and row["after_current"] and not row["virtual"]
              and not S.is_cropped(edits.settings[i])
              and not edits.settings[i].get("ConvertToGrayscale")]
    chosen = sorted(random.Random(7).sample(chosen, min(limit, len(chosen))))
    with ThreadPoolExecutor(READERS) as readers:
        seen = list(readers.map(lambda i: look(folder / edits.rows[i]["after"]), chosen))
    keep = [(i, s) for i, s in zip(chosen, seen) if s]
    if len(keep) < 50:
        return None
    here = np.array([i for i, _ in keep])
    after = {name: np.array([s[name] for _, s in keep]) for name in keep[0][1]}
    exposure = edits.slider("Exposure2012")[here]
    same_balance = edits.balance()[here] == "As Shot"
    rows = [
        ["Brightness, before your edit", len(here), match(edits.get("tone.p50")[here],
                                                          after["middle"])],
        ["Brightness, with your Exposure added", len(here),
         match(edits.get("tone.p50")[here] + exposure, after["middle"])],
    ]
    for name, measured, what in (
        ("cast_red", "colour.cast_red_all", "Colour cast, green to red"),
        ("cast_yellow", "colour.cast_yellow_all", "Colour cast, blue to yellow"),
        ("strength", "colour.strength_all", "Strength of colour"),
        *((n, f"colour.{n}_share", f"How much {n}") for n in colour.NAMES),
    ):
        rows.append([f"{what} (white balance left As Shot)", int(same_balance.sum()),
                     match(edits.get(measured)[here][same_balance], after[name][same_balance])])
    return Table(
        "Compared with Lightroom's own pictures", ["What", "Photos", "Match"],
        [[what, n, f"{value:.2f}"] for what, n, value in rows],
        "1 means that photos come in exactly the same order as in Lightroom's finished "
        "pictures, 0 that there is nothing in common. It cannot be 1, because your edits "
        "change the pictures.")


# --------------------------------------------------------------- tables


def number(value: float, digits: int = 1, plus: bool = False) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{value:+.{digits}f}" if plus else f"{value:.{digits}f}"


def parts_table(table: measure.Table) -> Table:
    rows = []
    for part, text in PARTS.items():
        numbers = sum(n.startswith(part + ".") for n in table.names)
        words = sum(n.startswith(part + ".") for n in table.words)
        rows.append([text, numbers + words])
    return Table("What is measured in every photo", ["Group", "Measurements"], rows,
                 f"{len(table.files):,} photos were measured.")


def cameras_table(edits: Edits) -> Table:
    rows = []
    for camera in sorted(set(edits.camera)):
        mine = edits.own & (edits.camera == camera)
        if not mine.any():
            continue

        def middle(name):
            values = edits.get(name)[mine]
            return np.nanmedian(values) if (~np.isnan(values)).any() else np.nan

        rows.append([camera, int(mine.sum()), number(middle("tone.p50")),
                     number(middle("tone.contrast_most")),
                     number(100 * np.mean(edits.get("tone.full_any")[mine] > 0.005), 0),
                     number(middle("tone.scene")),
                     number(middle("colour.as_shot_temperature"), 0),
                     number(middle("colour.as_shot_tint"), 0, True)])
    return Table(
        "Typical photo per camera, before your edit",
        ["Camera", "Photos", "Middle brightness, stops from white", "Contrast in stops",
         "Photos with cut-off highlights, %", "Scene brightness", "As-shot Temperature",
         "As-shot Tint"], rows,
        "Scene brightness: about 12 is bright sun, 9 a cloudy day, 2 a dim room.")


SHOWN = [s for s in S.SLIDERS if s.group == S.TONE and not s.key.startswith("Parametric")]


def links_table(edits: Edits) -> Table:
    """For each slider: the measurements that go with it the most."""
    own = edits.own
    values = edits.table.numbers[edits.places][own]
    names = edits.table.names
    known = ~np.isnan(values)
    # Photos without a value get the middle rank, so they say nothing either way.
    order = np.zeros_like(values)
    for c in range(values.shape[1]):
        k = known[:, c]
        order[k, c] = ranks(values[k, c]) - (k.sum() - 1) / 2
    order /= np.maximum(np.sqrt((order**2).sum(axis=0)), 1e-9)

    targets = [(s.name, np.array([S.slider_value(t, s) for t in edits.settings], float)[own])
               for s in SHOWN]
    changed_balance = np.isin(edits.balance(), ("Custom", "Daylight", "Cloudy", "Flash", "Auto"))
    kelvin, tint = edits.slider("Temperature", np.nan), edits.slider("Tint", np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        warmer = np.where(changed_balance, 1e6 / edits.get("colour.as_shot_temperature")
                          - 1e6 / kelvin, np.nan)
    more_tint = np.where(changed_balance, tint - edits.get("colour.as_shot_tint"), np.nan)
    targets += [("Temperature, made warmer", warmer[own]), ("Tint, made more magenta",
                                                           more_tint[own])]
    angle = -edits.slider("CropAngle")
    angle[np.abs(angle) < TURNED] = np.nan
    targets.append(("Straightening angle", angle[own]))

    rows = []
    for name, wanted in targets:
        have = ~np.isnan(wanted)
        moved = have & (np.abs(wanted) > 1e-6)
        if moved.sum() < 50:
            continue
        y = ranks(wanted[have]) - (have.sum() - 1) / 2
        y /= max(np.sqrt((y**2).sum()), 1e-9)
        x = order[have]
        length = np.sqrt((x**2).sum(axis=0))
        together = (x.T @ y) / np.maximum(length, 1e-9)
        together[length < 0.2] = 0
        texts, taken = [], []
        for c in np.argsort(-np.abs(together)):
            # Not three times nearly the same.
            if any(abs(order[:, c] @ order[:, other]) > 0.7 for other in taken):
                continue
            if abs(together[c]) < 0.05 or len(texts) == 3:
                break
            taken.append(c)
            direction = "more" if together[c] > 0 else "less"
            texts.append(f"{direction} with: {describe(names[c])} ({abs(together[c]):.2f})")
        rows.append([name, int(moved.sum()), *(texts + ["-"] * 3)[:3]])
    return Table(
        "Which measurements go with your edits",
        ["Slider", "Photos where it was used", "Strongest", "Second", "Third"], rows,
        "The number says how closely the two go together: 0 not at all, 1 completely. Alone, "
        "0.3 is clearly useful. The models use all measurements together.")


def tilt_tables(edits: Edits) -> list[Table]:
    angle = -edits.slider("CropAngle")
    plain = np.array([S.upright_mode(s) == "Off" and not s.get("PerspectiveRotate")
                      for s in edits.settings], bool)
    usable = edits.own & plain & (np.abs(angle) < 10)
    level, camera_level = edits.get("lines.both"), edits.get("shot.lean")
    best = edits.get("lines.leaning_by_camera")
    sure = edits.get("lines.leaning_by_camera_agree")

    def close(guess, where):
        good = where & ~np.isnan(guess)
        if good.sum() < 20:
            return "-"
        # Photos without a guess would be left as they are.
        error = np.abs(np.where(np.isnan(guess), 0, guess) - angle)[where]
        return number(100 * np.mean(error <= 0.5), 0)

    rows = []
    for camera in [*sorted(set(edits.camera[usable])), "All cameras"]:
        turned = usable & (np.abs(angle) >= TURNED)
        if camera != "All cameras":
            turned = turned & (edits.camera == camera)
        if turned.sum() < 20:
            continue
        clear = turned & (sure >= np.nanmedian(sure[turned]))
        rows.append([camera, int(turned.sum()), number(np.median(np.abs(angle[turned])), 2),
                     close(np.zeros_like(angle), turned), close(camera_level, turned),
                     close(level, turned), close(best, turned), close(best, clear)])
    first = Table(
        "Straightening: how often a measured tilt is within 0.5 degree of your angle (%)",
        ["Camera", "Photos you turned", "Your usual angle", "Doing nothing",
         "Camera's level only", "Lines only", "Lines and level", "The same, clearest half"], rows,
        "Only photos that you turned yourself, without Upright. The learning combines "
        "these, and learns when to leave a photo alone.")

    sizes = []
    clear = usable & ~np.isnan(best) & (sure >= 1)
    for low, high in ((0, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, 1), (1, 1.5), (1.5, 2), (2, 3),
                      (3, 8.1)):
        here = clear & (np.abs(best) >= low) & (np.abs(best) < high)
        if here.sum() < 20:
            continue
        turned = np.abs(angle[here]) >= TURNED
        sizes.append([f"{low} to {min(high, 8):g} degrees", int(here.sum()),
                      number(100 * turned.mean(), 0)])
    second = Table(
        "How crooked a photo must be before you straighten it",
        ["Measured tilt", "Photos with clear lines", "You turned, %"], sizes)
    return [first, second]


def balance_table(edits: Edits) -> Table:
    mode = edits.balance()
    kelvin, tint = edits.slider("Temperature", np.nan), edits.slider("Tint", np.nan)
    shift = kelvin - edits.get("colour.as_shot_temperature")
    more = tint - edits.get("colour.as_shot_tint")
    rows = []
    for camera in sorted(set(edits.camera)):
        mine = edits.own & (edits.camera == camera)
        custom = mine & (mode == "Custom") & ~np.isnan(shift)
        if custom.sum() < 10:
            continue
        rows.append([camera, int(mine.sum()), number(100 * np.mean(mode[mine] == "As Shot"), 0),
                     int(custom.sum()), number(100 * np.mean(shift[custom] > 0), 0),
                     number(np.median(shift[custom]), 0, True),
                     number(np.percentile(shift[custom], 10), 0, True),
                     number(np.percentile(shift[custom], 90), 0, True),
                     number(np.median(more[custom]), 0, True)])
    return Table(
        "White balance you set yourself, compared with as shot",
        ["Camera", "Photos", "Left As Shot, %", "Set by you", "Made warmer, %",
         "Usual change, K", "Low end", "High end", "Usual Tint change"], rows,
        "8 out of 10 changes lie between the low and the high end. Until now only the "
        "result was known, because Lightroom does not store what the camera had chosen.")


# ------------------------------------------------------------- pictures


def drawn(photo: Photo, values: dict) -> np.ndarray:
    """The photo as it starts in Lightroom, with what was found drawn on it."""
    light = np.clip(photo.rgb * 2.0**photo.lift, 0, 1)
    shown = np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)
    picture = lines.straight((shown * 255).astype(np.uint8), lines.bending(photo))
    picture = np.ascontiguousarray(picture)
    height, width = picture.shape[:2]
    scale, middle = max(height, width), np.array([width, height]) / 2
    tilt = values.get("lines.leaning_by_camera")
    lean = values.get("lines.leaning_by_camera_amount") or 0
    for x1, y1, x2, y2 in lines.segments(lines.picture(photo)):
        for upright, shade in ((True, (255, 210, 0)), (False, (0, 220, 255))):
            found, _, place = lines.near(np.array([[x1, y1, x2, y2]], np.float32), upright)
            if not len(found) or tilt is None:
                continue
            if abs(found[0] + (lean * place[0] if upright else 0) - tilt) <= 1.5 * lines.WIDTH:
                a = tuple(int(v) for v in np.array([x1, y1]) * scale + middle)
                b = tuple(int(v) for v in np.array([x2, y2]) * scale + middle)
                cv2.line(picture, a, b, shade, 2, cv2.LINE_AA)
    place = focus_point(photo)
    if place:
        centre = (int(place[0] * width), int(place[1] * height))
        cv2.circle(picture, centre, 22, (255, 0, 160), 2, cv2.LINE_AA)
    return picture


def gallery(edits: Edits, index, folder: Path, limit: int = 60) -> str:
    chosen = [i for i in np.flatnonzero(edits.own)]
    by_camera = defaultdict(list)
    for i in chosen:
        by_camera[edits.camera[i]].append(i)
    rng, picked = random.Random(11), []
    for camera in sorted(by_camera):
        picked += rng.sample(by_camera[camera], min(limit // max(1, len(by_camera)),
                                                    len(by_camera[camera])))
    parts = []
    for i in picked:
        row = index.execute("SELECT * FROM files WHERE sha256 = ?",
                            (edits.rows[i]["sha256"],)).fetchone()
        photo = measure.photo_from(folder, row)
        values = {name: edits.get(name)[i] for name in edits.table.names}
        values = {name: None if np.isnan(v) else float(v) for name, v in values.items()}
        picture = Image.fromarray(drawn(photo, values))
        picture.thumbnail((760, 760))
        data = io.BytesIO()
        picture.save(data, "JPEG", quality=85)
        source = "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")
        s = edits.settings[i]
        angle = -float(s.get("CropAngle", 0) or 0)

        def v(name, digits=1, plus=False):
            return number(values.get(name), digits, plus)

        facts = [
            ("Middle brightness", f"{v('tone.p50')} stops from white"),
            ("Your Exposure", number(float(s.get("Exposure2012", 0) or 0), 2, True)),
            ("Contrast", f"{v('tone.contrast_most')} stops"),
            ("As shot", f"{v('colour.as_shot_temperature', 0)} K, "
                        f"Tint {v('colour.as_shot_tint', 0, True)}"),
            ("Yours", f"{S.white_balance(s)}, {s.get('Temperature', '-')} K, "
                      f"Tint {s.get('Tint', '-')}"),
            ("Camera's level", f"{v('shot.lean', 1, True)} degrees"),
            ("Lines", f"{v('lines.leaning_by_camera', 1, True)} degrees"),
            ("Your angle", f"{number(angle, 1, True)} degrees"),
            ("Sky", f"{100 * (values['detail.sky_share'] or 0):.0f}%"),
        ]
        name = Path(edits.rows[i]["expected"]).name
        parts.append(
            f"<section class='shot'><img src='{source}' alt=''><div><h3>{escape(name)}</h3>"
            f"<p>{escape(edits.camera[i])}</p><dl>"
            + "".join(f"<dt>{escape(a)}</dt><dd>{escape(str(b))}</dd>" for a, b in facts)
            + "</dl></div></section>")
    return (
        "<style>.shot{display:grid;grid-template-columns:minmax(0,2fr) minmax(200px,1fr);"
        "gap:16px;margin:24px 0;align-items:start}.shot img{width:100%;height:auto;"
        "border-radius:6px;display:block}.shot h3{margin:0;font-size:16px;overflow-wrap:anywhere}"
        "dl{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;margin:0;font-size:14px}"
        "dt{color:var(--soft)}dd{margin:0}@media(max-width:640px){.shot{grid-template-columns:1fr}}"
        "</style><h2>Some photos, with what was found in them</h2>"
        "<p>Unedited, as they start in Lightroom, but with the lens bending removed. "
        "Yellow: upright lines that agree with the measured tilt. Blue: level lines that "
        "agree. Pink circle: where the camera focused.</p>" + "".join(parts))


# ----------------------------------------------------------------- main


def check(folder: Path, name: str, say=print) -> int:
    index = measure.open_index(folder)
    results = measure.open_results(folder)
    try:
        say("Reading measurements and edits...")
        table = measure.load(folder)
        if not table.files:
            raise ArchiveError("Nothing is measured yet.")
        edits = Edits(index, table)
        tally = Tally()
        check_complete(index, results, table, tally)
        check_sense(table, tally)
        check_balance(edits, tally)
        say("Comparing with Lightroom's pictures...")
        pictures = compared(edits, folder)
        say("Making the tables...")
        tables = [tally.table(), parts_table(table), pairs_table(edits), pictures,
                  cameras_table(edits), links_table(edits), balance_table(edits),
                  *tilt_tables(edits)]
        tables = [t for t in tables if t and t.rows]
        say("Writing the report...")
        write_report(REPORTS / f"{name}.html", "Measurements",
                     "What was measured in the photos before any edit. Made from the archive "
                     "alone.", tables, gallery(edits, index, folder))
    finally:
        results.close()
        index.close()
    for t in tables:
        say(f"\n{t.title}")
        for row in t.rows:
            say("  " + " | ".join(str(v) for v in row))
    say(f"\nReport: {REPORTS / f'{name}.html'}")
    return 1 if tally.bad else 0


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Check the measurements.")
    parser.add_argument("--test", action="store_true", help="the archive of the 50-photo test")
    options = parser.parse_args(arguments)
    try:
        config = load_config()
        folder = config.archive / TEST_FOLDER if options.test else config.archive
        return check(folder, "measurements-test" if options.test else "measurements",
                     lambda text: print(text, flush=True))
    except (ConfigError, ArchiveError, OSError, sqlite3.Error) as problem:
        print(f"Stopped: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
