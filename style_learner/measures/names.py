"""Says in plain words what a measurement is."""

from __future__ import annotations

import re

PARTS = {
    "shot": "What the camera wrote down: settings, scene brightness, how crooked it was held",
    "tone": "Brightness and contrast: dark, middle and bright parts, what is full white or black",
    "colour": "White balance as shot, colour casts, how strong each colour is",
    "detail": "Sharpness, haze, smooth areas such as sky, where the sharp subject is",
    "layout": "Brightness and colour in 9 parts of the picture, on the subject and the focus point",
    "lines": "Straight lines, and how crooked they are",
}

EXACT = {
    "shot.iso": "ISO",
    "shot.time": "exposure time",
    "shot.aperture": "aperture (f-number)",
    "shot.focal": "focal length",
    "shot.focal_full_frame": "focal length as on full frame",
    "shot.scene_light": "how bright the scene was, by the camera's settings",
    "shot.compensation": "exposure compensation set on the camera",
    "shot.bracket": "bracketing step",
    "shot.flash": "flash fired",
    "shot.lean": "how crooked the camera says it was held",
    "shot.pitch": "camera looking up or down",
    "shot.height_above_start": "drone height",
    "shot.focus_x": "focus point, left to right",
    "shot.focus_y": "focus point, top to bottom",
    "shot.camera_temperature": "the camera's own colour temperature",
    "shot.lift": "brightening built into the file",
    "shot.shape": "wide or upright photo",
    "shot.hour": "time of day",
    "shot.month": "time of year",
    "tone.mean": "average brightness",
    "tone.spread": "how much brightness varies",
    "tone.lopsided": "brightness leans to dark or light",
    "tone.contrast_middle": "contrast of the middle half",
    "tone.contrast_most": "contrast without the extremes",
    "tone.contrast_all": "contrast from darkest to brightest",
    "tone.apart": "how far apart the dark and bright parts are",
    "tone.bright_share": "size of the bright part",
    "tone.full_any": "share with a full (cut off) colour",
    "tone.full_all": "share that is completely white",
    "tone.centre": "brightness of the centre",
    "tone.centre_more": "centre brighter than the rest",
    "tone.top_more": "top brighter than the bottom",
    "tone.sides_differ": "left and right differ in brightness",
    "tone.tiny_max": "brightest area",
    "tone.tiny_min": "darkest area",
    "tone.scene": "real brightness of the scene",
    "colour.as_shot_temperature": "as-shot Temperature",
    "colour.as_shot_tint": "as-shot Tint",
    "colour.as_shot_warmth": "warmth of the light, by the camera",
    "colour.good_share": "share with colour that can be trusted",
    "colour.grey_share": "share that is grey",
    "colour.clear_share": "share with clear colours",
    "colour.colour_spread": "how much colours vary",
    "detail.sharp_middle": "ordinary sharpness",
    "detail.sharp_top": "sharpness of the sharpest parts",
    "detail.sharp_ratio": "sharp subject against a blurred background",
    "detail.subject_x": "sharp subject, left to right",
    "detail.subject_y": "sharp subject, top to bottom",
    "detail.subject_spread": "how spread out the sharp parts are",
    "detail.subject_share": "size of the sharp part",
    "detail.smooth_share": "share of smooth areas",
    "detail.smooth_top": "smooth areas in the top half",
    "detail.smooth_bottom": "smooth areas in the bottom half",
    "detail.grain": "grain in smooth areas",
    "detail.sky_share": "size of the sky (smooth area at the top)",
    "detail.sky_stops": "brightness of the sky",
    "detail.below_sky_stops": "brightness below the sky",
    "detail.sky_red": "sky: green to red",
    "detail.sky_yellow": "sky: blue to yellow",
    "detail.below_sky_red": "below the sky: green to red",
    "detail.below_sky_yellow": "below the sky: blue to yellow",
    "detail.haze_top": "haze in the top third",
    "lines.count": "number of straight lines",
    "lines.length": "length of all straight lines",
    "lines.upright_length": "length of nearly upright lines",
    "lines.level_length": "length of nearly level lines",
}

PLANES = {"light": "brightness", "red": "green to red", "yellow": "blue to yellow",
          "strength": "strength of colour", "detail": "fine detail"}
GUESS = {"average": "average colour", "edges": "colour at edges", "brightest": "brightest parts",
         "grey": "greyish parts"}
LINES = {"upright": "tilt of upright lines", "level": "tilt of level lines",
         "both": "tilt of upright and level lines",
         "leaning": "tilt of upright lines, allowing for looking up or down"}


def describe(name: str) -> str:
    if name in EXACT:
        return EXACT[name]
    part, _, key = name.partition(".")
    if part == "tone":
        if found := re.fullmatch(r"p(\d+)(?:_(\d+))?", key):
            share = found[1] + (f".{found[2]}" if found[2] else "")
            return "middle brightness" if share == "50" else (
                f"brightness that {share}% of the photo is below")
        if found := re.fullmatch(r"share_(m?)(\d+)", key):
            stop = -int(found[2]) if found[1] else int(found[2])
            return f"share at {stop} to {stop + 1} stops from white"
        if found := re.fullmatch(r"(full|room)_(\w+)", key):
            return (f"share with full {found[2]}" if found[1] == "full"
                    else f"room left above the brightest {found[2]}")
    if part == "colour":
        if found := re.fullmatch(r"cast_(red|yellow)_(\w+)", key):
            return f"colour cast, {PLANES[found[1]]} ({found[2]} parts)".replace("all parts", "all")
        if found := re.fullmatch(r"strength_p(\d+)", key):
            return f"strength of colour that {found[1]}% is below"
        if found := re.fullmatch(r"strength_(\w+)", key):
            return f"strength of colour ({found[1]} parts)".replace("all parts", "all")
        if found := re.fullmatch(r"(average|edges|brightest|grey)_(\w+)", key):
            what = {"warmer": "warmer than the white balance",
                    "greener": "greener than the white balance",
                    "red": "red against green", "blue": "blue against green"}[found[2]]
            return f"{GUESS[found[1]]}: {what}"
        if found := re.fullmatch(r"(\w+)_(share|strength|light)", key):
            what = {"share": "how much {}", "strength": "how strong the {} is",
                    "light": "how bright the {} is"}[found[2]]
            return what.format(found[1])
    if part == "detail":
        if found := re.fullmatch(r"detail_(\d)(_strong)?", key):
            size = ("finest", "fine", "small", "medium", "large", "largest")[int(found[1])]
            return f"{size} detail" + (", strongest parts" if found[2] else "")
        if found := re.fullmatch(r"haze_p(\d+)", key):
            return f"haze ({found[1]}% is below)"
    if part == "layout":
        if found := re.fullmatch(r"(\w+)_(light|red|yellow|strength|detail)", key):
            where = {"subject": "sharp subject", "focus": "focus point"}.get(
                found[1], found[1].replace("_", " ") + " part")
            return f"{where}: {PLANES[found[2]]}"
    if part == "lines":
        if found := re.fullmatch(
                r"(upright|level|both|leaning)(_second|_longest)?(_by_camera)?"
                r"(_agree|_amount|_length)?", key):
            text = LINES[found[1]]
            text += {"_second": ", second best", "_longest": ", longest line", None: ""}[found[2]]
            text += ", near the camera's own level" if found[3] else ""
            return {"_agree": "how many lines agree: ", "_length": "length: ",
                    "_amount": "how much lines lean together: ", None: ""}[found[4]] + text
        if found := re.fullmatch(r"(upright|level|both|leaning)_from_camera", key):
            return f"{LINES[found[1]]}, against the camera's own level"
    return name
