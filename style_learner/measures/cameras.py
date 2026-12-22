"""What Lightroom knows about the colours and the brightness of each camera.

The numbers are Adobe's own. They were read from denoised DNG files, where Lightroom
writes them, and for the drone from the colour profile installed with Lightroom. Only
numbers about the camera model, nothing about any photo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..exiftool import plain_number, value


@dataclass(frozen=True)
class Camera:
    warm: tuple[float, ...]  # how the sensor sees colours in lamp light (2856 K)
    cool: tuple[float, ...]  # and in daylight (6504 K)
    top: float = 1.0  # Lightroom counts the sensor as full at this part of its range
    lift: float = 0.0  # Lightroom brightens every photo by this many stops
    crop: float = 1.0  # how much smaller the sensor is than full frame
    reference: tuple[float, float] | None = None  # Olympus: the model's own red and blue


CAMERAS = {
    "NIKON Z 6": Camera(
        (1.1395, -0.5115, 0.0263, -0.4486, 1.2207, 0.2568, -0.045, 0.1207, 0.8802),
        (0.9943, -0.3269, -0.0839, -0.5323, 1.3269, 0.2259, -0.1198, 0.2083, 0.7557),
        top=15520 / 16383, lift=0.20),
    "NIKON D7200": Camera(
        (0.8693, -0.3745, -0.0467, -0.5349, 1.2601, 0.3098, -0.0367, 0.0752, 0.7041),
        (0.8322, -0.3112, -0.1047, -0.6367, 1.4342, 0.2179, -0.0988, 0.1638, 0.6394),
        top=15892 / 16383, lift=0.35, crop=1.53),
    "E-M1MarkII": Camera(
        (1.0881, -0.4662, -0.0158, -0.3528, 1.2064, 0.1622, -0.0322, 0.0955, 0.6189),
        (0.9383, -0.317, -0.0763, -0.2457, 1.0702, 0.202, -0.0384, 0.1236, 0.5552),
        top=4000 / 4095, lift=0.81, crop=2.0, reference=(490, 446)),
    "E-P2": Camera(
        (0.8873, -0.2728, -0.0574, -0.6505, 1.4211, 0.2498, -0.1065, 0.1726, 0.8029),
        (0.8343, -0.205, -0.1021, -0.7715, 1.5705, 0.2103, -0.1831, 0.238, 0.8235),
        lift=0.16, crop=2.0, reference=(480.2, 345.4)),
    # The drone writes its own lift into each file.
    "FC8482": Camera(
        (1.234, -0.7246, 0.0109, -0.4125, 1.2363, 0.1957, -0.025, 0.1454, 0.6182),
        (1.082, -0.4941, -0.1002, -0.4331, 1.2438, 0.2107, -0.0292, 0.1603, 0.5312),
        crop=3.57),
}


# Cameras read as another one, because they have the same sensor.
SAME_AS = {"NIKON Z 6_2": "NIKON Z 6"}
# Lightroom has no "v2" profiles for these, only the first ones (Camera Standard,
# Adobe Standard...). Seen in C:/ProgramData/Adobe/CameraRaw/CameraProfiles.
NO_V2_PROFILES = {"NIKON Z 6_2"}


def same_as(model: str) -> str:
    return SAME_AS.get(model, model)


def profile_for(model: str, profile: str) -> str:
    """The name of this profile for this camera, which may lack the newer version."""
    if model in NO_V2_PROFILES and profile.endswith(" v2"):
        return profile[: -len(" v2")]
    return profile


def learned_profile(model: str, profile: str) -> str:
    """The other way round: what the camera it is learned as calls this profile. Otherwise
    "Camera Standard" of the Z6 II would push out "Camera Standard v2" of the Z6."""
    plain = profile.startswith(("Camera ", "Adobe Standard")) and not profile.endswith(" v2")
    if model in NO_V2_PROFILES and plain:
        return profile + " v2"
    return profile


def camera_for(model: str, info: dict) -> Camera:
    """A camera that is not listed gets the one matrix LibRaw has for it."""
    if model in CAMERAS:
        return CAMERAS[model]
    matrix = np.array(info.get("xyz_to_camera") or np.eye(3), float)[:3]
    if not matrix.any():
        matrix = np.eye(3)
    numbers = tuple(matrix.ravel())
    return Camera(numbers, numbers)


def is_dng(path: str) -> bool:
    return path.lower().endswith(".dng")


def brightness_scale(camera: Camera, info: dict, dng: bool) -> float:
    """Turns "1 is the most the file can hold" into "1 is white for Lightroom".

    A DNG made by Lightroom already says what Lightroom counts as white. A RAW file
    from the camera does not, so the two would differ by 3 to 6%.
    """
    black = float(np.mean(info["black"]))
    white = float(info["white"])
    top = white if dng else white * camera.top
    return (white - black) / (top - black) if top > black else 1.0


def lift(camera: Camera, dump: dict) -> float:
    own = plain_number(dump, "BaselineExposure")
    return camera.lift if own is None else own


def calibration(camera: Camera, dump: dict) -> np.ndarray:
    """How this one camera body differs from its model. Only Olympus stores it.

    A DNG made by Lightroom holds it ready. In an ORF file it follows from the white
    balance the body was set to at the factory.
    """
    found = value(dump, "CameraCalibration1").split()
    if len(found) == 9:
        return np.array([float(v) for v in found]).reshape(3, 3)
    levels = value(dump, "WB_RBLevels5300K").split()
    if camera.reference and len(levels) >= 2 and float(levels[0]) and float(levels[1]):
        return np.diag([camera.reference[0] / float(levels[0]), 1.0,
                        camera.reference[1] / float(levels[1])])
    return np.eye(3)
