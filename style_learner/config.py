"""Reads config.toml, the list of folders used on this PC."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_DIR / "config.toml"


class ConfigError(Exception):
    """config.toml is missing or wrong. The message is written for the user."""


@dataclass(frozen=True)
class Config:
    catalogue: Path
    archive: Path
    cameras: tuple[str, ...] = ()  # empty: all cameras
    denoise_amount: int = 0  # Lightroom's AI Denoise, 0: never
    denoise_from: tuple[tuple[str, float], ...] = ()  # camera, lowest ISO that gets it
    denoise_label: str = ""  # colour label for those photos, to find them after import
    masking_amount: int = 0  # Sharpening Masking for noisy photos, 0: as Lightroom sets it
    masking_from: float = 0.0  # lowest ISO that gets it, any camera
    vibrance_change: int = 0  # added to the tool's own Vibrance

    def denoise(self, camera: str, iso: float) -> int:
        """How much Denoise a new photo gets: your own rule."""
        limit = dict(self.denoise_from).get(camera)
        return self.denoise_amount if limit is not None and iso >= limit else 0

    def masking(self, iso: float) -> int:
        """Sharpening Masking for a new photo, 0 if Lightroom's own value stays."""
        return self.masking_amount if self.masking_from and iso >= self.masking_from else 0


def load_config(path: Path = CONFIG_FILE) -> Config:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        raise ConfigError(
            f"{path.name} does not exist. Copy config.example.toml to config.toml "
            "and fill in your folders."
        ) from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(
            f"{path.name} cannot be read ({error}). Check that every path is "
            "between single quotes."
        ) from None

    paths = data.get("paths")
    if not isinstance(paths, dict):
        raise ConfigError(f"{path.name} has no [paths] part.")
    return Config(
        catalogue=_full_path(paths, "catalogue", path),
        archive=_full_path(paths, "archive", path),
        cameras=_cameras(data.get("learning", {}), path),
        **_denoise(data.get("denoise", {}), path),
        **_masking(data.get("masking", {}), path),
        **_adjust(data.get("adjust", {}), path),
    )


def _adjust(part, config_file: Path) -> dict:
    """[adjust]: vibrance = -5, added to what the tool would write."""
    change = part.get("vibrance", 0) if isinstance(part, dict) else None
    if not isinstance(change, int) or isinstance(change, bool) or not -100 <= change <= 100:
        raise ConfigError(f"[adjust] in {config_file.name} must hold vibrance = a number "
                          "from -100 to 100, for example vibrance = -5")
    return {"vibrance_change": change}


def _masking(part, config_file: Path) -> dict:
    """[masking]: amount = 20 and from_iso = 3200."""
    if not isinstance(part, dict):
        part = None
    amount = part.get("amount", 0) if part is not None else None
    limit = part.get("from_iso", 0) if part is not None else None
    if not (isinstance(amount, int) and not isinstance(amount, bool) and 0 <= amount <= 100
            and isinstance(limit, (int, float)) and not isinstance(limit, bool) and limit >= 0):
        raise ConfigError(f"[masking] in {config_file.name} must hold amount = a number from 0 "
                          "to 100 and from_iso = an ISO, for example from_iso = 3200")
    return {"masking_amount": amount, "masking_from": float(limit)}


def _denoise(part, config_file: Path) -> dict:
    """[denoise]: amount = 35, label = "Purple", and [denoise.from_iso]: camera = lowest ISO."""
    wrong = ConfigError(
        f"[denoise] in {config_file.name} must hold amount = a number from 0 to 100, and "
        "[denoise.from_iso] a number for each camera, for example \"NIKON Z 6\" = 3200")
    if not isinstance(part, dict):
        raise wrong
    amount, limits = part.get("amount", 0), part.get("from_iso", {})
    label = part.get("label", "")
    if (not isinstance(amount, int) or isinstance(amount, bool) or not 0 <= amount <= 100
            or not isinstance(limits, dict) or not isinstance(label, str)):
        raise wrong
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
               for v in limits.values()):
        raise wrong
    return {"denoise_amount": amount, "denoise_label": label.strip(),
            "denoise_from": tuple((camera, float(iso)) for camera, iso in limits.items())}


def _cameras(learning, config_file: Path) -> tuple[str, ...]:
    names = learning.get("cameras", []) if isinstance(learning, dict) else None
    if not isinstance(names, list) or not all(isinstance(n, str) and n for n in names):
        raise ConfigError(
            f"'cameras' in {config_file.name} must be a list of names, "
            "for example cameras = ['NIKON Z 6', 'E-P2']"
        )
    return tuple(names)


def _full_path(paths: dict, key: str, config_file: Path) -> Path:
    value = paths.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{config_file.name} does not say where '{key}' is.")
    result = Path(value.strip())
    if not result.is_absolute():
        raise ConfigError(
            f"'{key}' in {config_file.name} must be a full path with a drive "
            f"letter, for example D:\\Folder. It now says: {value}"
        )
    return result
