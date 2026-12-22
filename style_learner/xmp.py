"""Writes settings in the form Lightroom reads: an XMP file next to the photo.

Never overwrites a file, and never leaves half of one.
"""

from __future__ import annotations

import math
import os
from html import escape
from pathlib import Path

CRS = "http://ns.adobe.com/camera-raw-settings/1.0/"
XMP = "http://ns.adobe.com/xap/1.0/"
LABEL = "xmp:Label"  # the colour label, as Lightroom writes it
# Lightroom writes these with a plus sign. It reads them either way.
SIGNED = (
    "Exposure2012", "Contrast2012", "Highlights2012", "Shadows2012", "Whites2012", "Blacks2012",
    "Texture", "Clarity2012", "Dehaze", "Vibrance", "Saturation", "Tint",
)
DECIMALS = {"Exposure2012": 2, "SharpenRadius": 1, "PerspectiveRotate": 1, "CropAngle": 6,
            "CropTop": 6, "CropLeft": 6, "CropBottom": 6, "CropRight": 6}


class XmpExists(Exception):
    """There is already an XMP file. It is left as it is."""


def beside(photo: Path) -> Path:
    return photo.with_suffix(".xmp")


def existing(photo: Path) -> Path | None:
    """An XMP file that belongs to the photo, also if it is named photo.NEF.xmp."""
    for path in (beside(photo), photo.with_name(photo.name + ".xmp")):
        if os.path.lexists(path):
            return path
    return None


def value_text(key: str, value) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            raise ValueError(f"{key} is not a number")
        decimals = DECIMALS.get(key)
        if decimals is None:
            text = f"{round(value)}"
        else:
            text = f"{value:.{decimals}f}"
            if decimals == 6:
                text = text.rstrip("0").rstrip(".")
        if float(text) == 0:
            return "0"
        return f"+{text}" if key in SIGNED and value > 0 else text
    return str(value)


def _curve(name: str, points: list, indent: str) -> list[str]:
    """A tone curve: [0, 0, 255, 255] is a straight line."""
    lines = [f"{indent}<crs:{name}>", f"{indent} <rdf:Seq>"]
    lines += [f"{indent}  <rdf:li>{round(x)}, {round(y)}</rdf:li>"
              for x, y in zip(points[::2], points[1::2])]
    return lines + [f"{indent} </rdf:Seq>", f"{indent}</crs:{name}>"]


def _look(look: dict) -> list[str]:
    """A profile such as Adobe Color is a camera profile with a look on top of it."""
    plain, inside = {}, {}
    for key, value in look.items():
        if isinstance(value, (str, int, float, bool)):
            plain[key] = value
    for key, value in (look.get("Parameters") or {}).items():
        if isinstance(value, (str, int, float, bool)) and value != "":
            inside[key] = value
    group = look.get("Group")
    if isinstance(group, dict):
        group = next((v for v in group.values() if isinstance(v, str)), None)
    group = group if isinstance(group, str) else None
    plain.pop("Group", None)
    lines = ["   <crs:Look>", "    <rdf:Description"]
    lines += [f'     crs:{k}="{escape(_look_value(v))}"' for k, v in plain.items()]
    lines[-1] += ">"
    if group:
        lines += ["    <crs:Group>", "     <rdf:Alt>",
                  f'      <rdf:li xml:lang="x-default">{escape(group)}</rdf:li>',
                  "     </rdf:Alt>", "    </crs:Group>"]
    lines += ["    <crs:Parameters>", "     <rdf:Description"]
    lines += [f'      crs:{k}="{escape(value_text(k, v))}"' for k, v in inside.items()]
    lines[-1] += ">"
    for key, value in (look.get("Parameters") or {}).items():
        if isinstance(value, list) and value and key.startswith("ToneCurve"):
            lines += _curve(key, value, "     ")
    return lines + ["     </rdf:Description>", "    </crs:Parameters>",
                    "    </rdf:Description>", "   </crs:Look>"]


def _look_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return f"{value:g}" if isinstance(value, float) else str(value)


def _description(values: dict, indent: str) -> list[str]:
    """One rdf:Description: plain values as attributes, lists and tables inside it."""
    plain = {k: v for k, v in values.items() if not isinstance(v, (list, dict))}
    inside = {k: v for k, v in values.items() if isinstance(v, (list, dict))}
    lines = [f"{indent}<rdf:Description"]
    lines += [f'{indent} crs:{k}="{escape(value_text(k, v))}"' for k, v in plain.items()]
    if not inside:
        lines[-1] += "/>"
        return lines
    lines[-1] += ">"
    for key, value in inside.items():
        lines.append(f"{indent} <crs:{key}>")
        if isinstance(value, dict):
            lines += _description(value, indent + "  ")
        else:
            lines.append(f"{indent}  <rdf:Seq>")
            for item in value:
                if isinstance(item, dict):
                    lines += [f"{indent}   <rdf:li>", *_description(item, indent + "    "),
                              f"{indent}   </rdf:li>"]
                else:
                    lines.append(f"{indent}   <rdf:li>{escape(value_text(key, item))}</rdf:li>")
            lines.append(f"{indent}  </rdf:Seq>")
        lines.append(f"{indent} </crs:{key}>")
    return lines + [f"{indent}</rdf:Description>"]


def _filters(filters: list[dict]) -> list[str]:
    """Filters such as AI Denoise, in the form Lightroom writes them."""
    lines = ['   <crs:FilterList rdf:parseType="Resource">', "    <crs:Filters>", "     <rdf:Seq>"]
    for one in filters:
        lines += ["      <rdf:li>", *_description(one, "       "), "      </rdf:li>"]
    return lines + ["     </rdf:Seq>", "    </crs:Filters>", "   </crs:FilterList>"]


def text(settings: dict, extension: str) -> str:
    """The whole XMP file. Lists are tone curves, and Look is a profile's look.

    Everything is a Camera Raw setting, except the colour label (LABEL).
    """
    plain, curves, look, filters = [], [], [], []
    label = settings.get(LABEL)
    for key, value in settings.items():
        if key == LABEL:
            continue
        if key == "Look":
            look = _look(value) if value else []
        elif key == "FilterList":
            filters = _filters(value)
        elif isinstance(value, list):
            curves += _curve(key, value, "   ")
        else:
            plain.append(f'   crs:{key}="{escape(value_text(key, value))}"')
    extension = extension.lstrip(".").upper()
    return "\n".join([
        '<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Lightroom Style Learner">',
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">',
        '  <rdf:Description rdf:about=""',
        '    xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"',
        f'    xmlns:xmp="{XMP}"',
        f'    xmlns:crs="{CRS}"',
        f'   photoshop:SidecarForExtension="{escape(extension)}"',
        *([f'   {LABEL}="{escape(label)}"'] if label else []),
        *plain,
        '   crs:HasSettings="True"',
        '   crs:AlreadyApplied="False">',
        *curves, *look, *filters,
        "  </rdf:Description>",
        " </rdf:RDF>",
        "</x:xmpmeta>", ""])


def write(photo: Path, settings: dict) -> Path:
    """Writes the XMP file of a photo. Refuses if there is one already."""
    there = existing(photo)
    if there is not None:
        raise XmpExists(there.name)
    target = beside(photo)
    data = text(settings, photo.suffix).encode("utf-8")
    part = target.with_name(f"{target.name}.{os.getpid()}.part")
    try:
        with part.open("wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        # Unlike replace, rename on Windows fails if the name has been taken meanwhile.
        os.rename(part, target)
    except FileExistsError:
        raise XmpExists(target.name) from None
    finally:
        part.unlink(missing_ok=True)
    return target


# ------------------------------------------------------------ turned crop


def crop(angle: float, width: float, height: float,
         frame: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)) -> dict:
    """The frame Lightroom makes when a photo is only turned: as big as fits.

    angle: as Lightroom shows it. width and height: of the photo as the sensor lies.
    frame: the crop it had before (left, top, right, bottom), for example the one that
    the camera made for a 3:2 photo. Its shape and its middle stay.

    Lightroom stores the top left and bottom right corner of the turned frame, as parts
    of the width and height, and the angle with the opposite sign. This gives the same
    numbers as Lightroom's own (checked on photos that were only turned).
    """
    stored = -angle
    turn = math.radians(stored)
    left, top, right, bottom = frame
    w, h = (right - left) * width, (bottom - top) * height
    x, y = (left + right) / 2 * width, (top + bottom) / 2 * height
    cos, sin = math.cos(turn), abs(math.sin(turn))
    room_x, room_y = min(x, width - x), min(y, height - y)
    # No corner may stick out of the photo.
    scale = min(1.0, 2 * room_x / (w * cos + h * sin), 2 * room_y / (w * sin + h * cos))
    half_w, half_h = w * scale / 2, h * scale / 2
    sine = math.sin(turn)
    dx, dy = half_w * cos - half_h * sine, half_w * sine + half_h * cos

    def part(value: float) -> float:
        return min(1.0, max(0.0, value))

    return {
        "CropTop": part((y - dy) / height), "CropLeft": part((x - dx) / width),
        "CropBottom": part((y + dy) / height), "CropRight": part((x + dx) / width),
        "CropAngle": stored, "CropConstrainToWarp": 0, "HasCrop": True}
