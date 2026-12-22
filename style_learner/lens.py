"""What the free lens database (lensfun) knows about the lens of a photo.

The camera's own correction data is kept separately, in the ExifTool details and
the DNG opcodes. Which of the two to trust is decided later, not here.
"""

from __future__ import annotations

from functools import lru_cache

import lensfunpy

from .exiftool import plain_number, value, values


@lru_cache(maxsize=1)
def database() -> lensfunpy.Database:
    return lensfunpy.Database()


def same(text: str) -> str:
    return "".join(text.lower().split())


def find_camera(maker: str, model: str):
    """This camera, or None. A loose search would offer unrelated cameras too.

    The database and the camera do not always spell the maker the same way
    (OLYMPUS CORPORATION or Olympus Imaging Corp.), so its first word is enough
    as long as the model is exactly right.
    """
    if not maker.split() or not model.strip():
        return None  # an empty search would give just any camera
    exact = database().find_cameras(maker, model)
    if exact:
        return exact[0]
    for camera in database().cameras:
        if same(camera.model) == same(model) and (
            camera.maker.split()[:1] and same(camera.maker.split()[0]) == same(maker.split()[0])
        ):
            return camera
    return None


def describe(dump: dict) -> dict:
    """Always says what was looked for, and what was found if anything."""
    maker, model = value(dump, "Make"), value(dump, "Model")
    focal = plain_number(dump, "FocalLength")
    names = list(dict.fromkeys(
        name
        for tag in ("LensID", "LensModel", "LensType", "Lens")
        for name in values(dump, tag)
        if "unknown" not in name.lower()
    ))
    result = {"maker": maker, "camera": model, "names": names, "focal": focal,
              "aperture": plain_number(dump, "FNumber"), "lens": None}
    camera = find_camera(maker, model)
    if camera is None:
        return result
    result["crop"] = camera.crop_factor
    for loose in (False, True):
        for name in names:
            lenses = database().find_lenses(camera, None, name, loose_search=loose)
            if not lenses:
                continue
            lens = lenses[0]
            result["lens"] = {
                "maker": lens.maker, "model": lens.model, "crop": lens.crop_factor,
                "score": lens.score, "exact": not loose, "searched": name,
            }
            bend = lens.interpolate_distortion(focal) if focal else None
            if bend is not None:
                result["distortion"] = {"model": bend.model.name, "terms": list(bend.terms)}
            return result
    return result
