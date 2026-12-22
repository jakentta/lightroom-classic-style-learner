"""Temperature and Tint, calculated the way Lightroom does.

Follows Adobe's public DNG description. Checked against the photos where Lightroom
itself wrote the as-shot values: the results are the same after rounding.
"""

from __future__ import annotations

import numpy as np

from .cameras import Camera

# Colours of glowing bodies, from hot to cold (Robertson 1968, as used by Adobe):
# 1 million / kelvin, u, v, slope.
_TABLE = (
    (0, 0.18006, 0.26352, -0.24341), (10, 0.18066, 0.26589, -0.25479),
    (20, 0.18133, 0.26846, -0.26876), (30, 0.18208, 0.27119, -0.28539),
    (40, 0.18293, 0.27407, -0.30470), (50, 0.18388, 0.27709, -0.32675),
    (60, 0.18494, 0.28021, -0.35156), (70, 0.18611, 0.28342, -0.37915),
    (80, 0.18740, 0.28668, -0.40955), (90, 0.18880, 0.28997, -0.44278),
    (100, 0.19032, 0.29326, -0.47888), (125, 0.19462, 0.30141, -0.58204),
    (150, 0.19962, 0.30921, -0.70471), (175, 0.20525, 0.31647, -0.84901),
    (200, 0.21142, 0.32312, -1.0182), (225, 0.21807, 0.32909, -1.2168),
    (250, 0.22511, 0.33439, -1.4512), (275, 0.23247, 0.33904, -1.7298),
    (300, 0.24010, 0.34308, -2.0637), (325, 0.24702, 0.34655, -2.4681),
    (350, 0.25591, 0.34951, -2.9641), (375, 0.26400, 0.35200, -3.5814),
    (400, 0.27218, 0.35407, -4.3633), (425, 0.28039, 0.35577, -5.3762),
    (450, 0.28863, 0.35714, -6.7262), (475, 0.29685, 0.35823, -8.5955),
    (500, 0.30505, 0.35907, -11.324), (525, 0.31320, 0.35968, -15.628),
    (550, 0.32129, 0.36011, -23.325), (575, 0.32931, 0.36038, -40.770),
    (600, 0.33724, 0.36051, -116.45),
)
_TINT = -3000.0
_LAMP, _DAYLIGHT = 2856.0, 6504.0
D50 = np.array([0.34567, 0.35850])
D65 = np.array([0.31271, 0.32902])

_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367],
                      [0.0389, -0.0685, 1.0296]])
_XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                         [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]])


def temperature(xy) -> tuple[float, float]:
    """Kelvin and Tint of a white point."""
    x, y = float(xy[0]), float(xy[1])
    u = 2 * x / (1.5 - x + 6 * y)
    v = 3 * y / (1.5 - x + 6 * y)
    distance0 = along_u0 = along_v0 = 0.0
    for number in range(1, len(_TABLE)):
        mired, u1, v1, slope = _TABLE[number]
        length = (1 + slope * slope) ** 0.5
        along_u, along_v = 1 / length, slope / length
        distance = (v - v1) * along_u - (u - u1) * along_v
        if distance <= 0 or number == len(_TABLE) - 1:
            distance = -min(distance, 0.0)
            part = 0.0 if number == 1 else distance / (distance0 + distance)
            mired0, u0, v0, _ = _TABLE[number - 1]
            kelvin = 1e6 / max(mired0 * part + mired * (1 - part), 1e-3)
            du = u - (u0 * part + u1 * (1 - part))
            dv = v - (v0 * part + v1 * (1 - part))
            along_u = along_u * (1 - part) + along_u0 * part
            along_v = along_v * (1 - part) + along_v0 * part
            length = (along_u**2 + along_v**2) ** 0.5
            return kelvin, (du * along_u + dv * along_v) / length * _TINT
        distance0, along_u0, along_v0 = distance, along_u, along_v
    raise AssertionError("not reached")


def matrix_at(camera: Camera, kelvin: float) -> np.ndarray:
    """How the camera sees colours at this temperature."""
    warm = np.array(camera.warm).reshape(3, 3)
    cool = np.array(camera.cool).reshape(3, 3)
    part = (1 / kelvin - 1 / _DAYLIGHT) / (1 / _LAMP - 1 / _DAYLIGHT)
    part = min(1.0, max(0.0, part))
    return part * warm + (1 - part) * cool


def white_point(neutral, camera: Camera, calibration: np.ndarray) -> np.ndarray:
    """The light in which this camera colour is grey.

    The matrix depends on the temperature and the temperature on the matrix, so it is
    worked out step by step.
    """
    neutral = np.asarray(neutral, float)
    xy = D50
    for _ in range(30):
        kelvin, _tint = temperature(xy)
        xyz = np.linalg.solve(calibration @ matrix_at(camera, kelvin), neutral)
        total = xyz.sum()
        if not np.isfinite(total) or total <= 0 or xyz[1] <= 0:
            return xy
        found = xyz[:2] / total
        if np.abs(found - xy).sum() < 1e-7:
            return found
        xy = found
    return xy


def to_srgb(neutral, camera: Camera, calibration: np.ndarray) -> np.ndarray:
    """Matrix from camera colours to normal colours, where `neutral` becomes white."""
    neutral = np.asarray(neutral, float)
    xy = white_point(neutral, camera, calibration)
    kelvin, _tint = temperature(xy)
    to_xyz = np.linalg.inv(calibration @ matrix_at(camera, kelvin))
    cone_here, cone_there = _BRADFORD @ _xyz(xy), _BRADFORD @ _xyz(D65)
    adapt = np.linalg.inv(_BRADFORD) @ np.diag(cone_there / cone_here) @ _BRADFORD
    whole = _XYZ_TO_SRGB @ adapt @ to_xyz
    return whole / (whole @ neutral)[:, None]  # grey is exactly grey


def _xyz(xy) -> np.ndarray:
    return np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])
