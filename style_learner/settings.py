"""The Lightroom settings the tool cares about, and their untouched values."""

from __future__ import annotations

from dataclasses import dataclass

TONE = "Tone and exposure"
BALANCE = "White balance"
STRAIGHT = "Straightening"
COLOUR = "Colour"
GROUPS = (TONE, BALANCE, STRAIGHT, COLOUR)

COLOURS = ("Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta")


@dataclass(frozen=True)
class Slider:
    key: str  # Lightroom's internal name
    name: str  # the name you see in Lightroom
    group: str
    neutral: float = 0
    switch: str = ""  # panel on/off switch: when off, the slider does nothing


def _sliders() -> tuple[Slider, ...]:
    result = [
        Slider("Exposure2012", "Exposure", TONE),
        Slider("Contrast2012", "Contrast", TONE),
        Slider("Highlights2012", "Highlights", TONE),
        Slider("Shadows2012", "Shadows", TONE),
        Slider("Whites2012", "Whites", TONE),
        Slider("Blacks2012", "Blacks", TONE),
        Slider("Texture", "Texture", TONE),
        Slider("Clarity2012", "Clarity", TONE),
        Slider("Dehaze", "Dehaze", TONE),
        Slider("Vibrance", "Vibrance", TONE),
        Slider("Saturation", "Saturation", TONE),
    ]
    for key, name in (
        ("ParametricShadows", "Tone curve: Shadows"),
        ("ParametricDarks", "Tone curve: Darks"),
        ("ParametricLights", "Tone curve: Lights"),
        ("ParametricHighlights", "Tone curve: Highlights"),
    ):
        result.append(Slider(key, name, TONE, switch="EnableToneCurve"))

    result.append(Slider("CropAngle", "Crop angle", STRAIGHT))
    for key, name, neutral in (
        ("PerspectiveVertical", "Transform: Vertical", 0),
        ("PerspectiveHorizontal", "Transform: Horizontal", 0),
        ("PerspectiveRotate", "Transform: Rotate", 0),
        ("PerspectiveAspect", "Transform: Aspect", 0),
        ("PerspectiveScale", "Transform: Scale", 100),
        ("PerspectiveX", "Transform: X Offset", 0),
        ("PerspectiveY", "Transform: Y Offset", 0),
    ):
        result.append(Slider(key, name, STRAIGHT, neutral, "EnableTransform"))

    for kind in ("Hue", "Saturation", "Luminance"):
        for colour in COLOURS:
            result.append(
                Slider(
                    f"{kind}Adjustment{colour}",
                    f"Color Mixer: {colour} {kind}",
                    COLOUR,
                    switch="EnableColorAdjustments",
                )
            )
    for key, name in (
        ("SplitToningShadowHue", "Shadows Hue"),
        ("SplitToningShadowSaturation", "Shadows Saturation"),
        ("ColorGradeShadowLum", "Shadows Luminance"),
        ("ColorGradeMidtoneHue", "Midtones Hue"),
        ("ColorGradeMidtoneSat", "Midtones Saturation"),
        ("ColorGradeMidtoneLum", "Midtones Luminance"),
        ("SplitToningHighlightHue", "Highlights Hue"),
        ("SplitToningHighlightSaturation", "Highlights Saturation"),
        ("ColorGradeHighlightLum", "Highlights Luminance"),
        ("ColorGradeGlobalHue", "Global Hue"),
        ("ColorGradeGlobalSat", "Global Saturation"),
        ("ColorGradeGlobalLum", "Global Luminance"),
    ):
        result.append(
            Slider(key, f"Color Grading: {name}", COLOUR, switch="EnableSplitToning")
        )
    for key, name in (
        ("ShadowTint", "Shadows Tint"),
        ("RedHue", "Red Primary Hue"),
        ("RedSaturation", "Red Primary Saturation"),
        ("GreenHue", "Green Primary Hue"),
        ("GreenSaturation", "Green Primary Saturation"),
        ("BlueHue", "Blue Primary Hue"),
        ("BlueSaturation", "Blue Primary Saturation"),
    ):
        result.append(
            Slider(key, f"Calibration: {name}", COLOUR, switch="EnableCalibration")
        )
    return tuple(result)


SLIDERS = _sliders()
CURVES = ("ToneCurvePV2012", "ToneCurvePV2012Red", "ToneCurvePV2012Green", "ToneCurvePV2012Blue")
STRAIGHT_CURVE = [0, 0, 255, 255]

UPRIGHT_MODES = {0: "Off", 1: "Auto", 2: "Full", 3: "Level", 4: "Vertical", 5: "Guided"}


def slider_value(settings: dict, slider: Slider) -> float:
    if slider.switch and settings.get(slider.switch) is False:
        return slider.neutral
    value = settings.get(slider.key, slider.neutral)
    return value if isinstance(value, (int, float)) else slider.neutral


def is_moved(settings: dict, slider: Slider) -> bool:
    return abs(slider_value(settings, slider) - slider.neutral) > 1e-6


def has_tone_curve(settings: dict) -> bool:
    if settings.get("EnableToneCurve") is False:
        return False
    return any(settings.get(key, STRAIGHT_CURVE) != STRAIGHT_CURVE for key in CURVES)


def upright_mode(settings: dict) -> str:
    if settings.get("EnableTransform") is False:
        return "Off"
    mode = settings.get("PerspectiveUpright", 0)
    return UPRIGHT_MODES.get(mode, f"Mode {mode}")


def white_balance(settings: dict) -> str:
    return settings.get("WhiteBalance") or "As Shot"


def is_cropped(settings: dict) -> bool:
    return any(
        abs(settings.get(key, neutral) - neutral) > 1e-6
        for key, neutral in (
            ("CropLeft", 0), ("CropTop", 0), ("CropRight", 1), ("CropBottom", 1),
        )
    )


def is_changed(settings: dict, start: dict, slider: Slider) -> bool:
    return abs(slider_value(settings, slider) - slider_value(start, slider)) > 1e-6


def balance_changed(settings: dict, start: dict) -> bool:
    now, before = white_balance(settings), white_balance(start)
    if now != before:
        return True
    if now == "As Shot":
        return False  # the numbers are filled in later by Lightroom, not by you
    keys = ("Temperature", "Tint", "IncrementalTemperature", "IncrementalTint")
    return any(
        key in start and settings.get(key) != start[key] for key in keys
    )


def _curves(settings: dict) -> list:
    if settings.get("EnableToneCurve") is False:
        return [STRAIGHT_CURVE] * len(CURVES)
    return [settings.get(key, STRAIGHT_CURVE) for key in CURVES]


def changed_groups(settings: dict, start: dict) -> set[str]:
    """Which settings differ from how the photo was at import.

    Comparing with zero would be wrong: Lightroom itself sets some sliders at
    import, following settings in the camera (seen on the Z6).

    Camera profile and lens correction are left out on purpose: they are often
    set automatically, so they do not show that you worked on the photo.
    """
    groups = {s.group for s in SLIDERS if is_changed(settings, start, s)}
    if _curves(settings) != _curves(start):
        groups.add(TONE)
    if balance_changed(settings, start):
        groups.add(BALANCE)
    if upright_mode(settings) != upright_mode(start):
        groups.add(STRAIGHT)
    if bool(settings.get("ConvertToGrayscale")) != bool(start.get("ConvertToGrayscale")):
        groups.add(COLOUR)
    return groups
