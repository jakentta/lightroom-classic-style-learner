"""Check that this PC has everything the project needs.

This only looks. It installs nothing, creates nothing, and never opens the
Lightroom catalogue: it only asks Windows for the file's size and date.
"""

from __future__ import annotations

import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import __version__
from .config import PROJECT_DIR, Config, ConfigError, load_config

OK = "OK"
NOTE = "NOTE"  # worth knowing, does not stop the work
LATER = "LATER"  # not needed yet
MISSING = "MISSING"  # must be fixed before the next phase

GB = 1024**3
MINIMUM_PYTHON = (3, 12)  # numpy needs it
MINIMUM_FREE_GB = 200

EXIFTOOL_COMMAND = "winget install --id OliverBetz.ExifTool --exact"


@dataclass(frozen=True)
class Check:
    name: str
    status: str
    detail: str
    label: str = ""  # what the command below does, in plain words
    command: str = ""


# ---------------------------------------------------------------- helpers


def run(*command: str, timeout: int = 30) -> str | None:
    """Output of a program, or None if it is not there or it fails."""
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def is_inside(path: Path, folder: Path) -> bool:
    """True if path is the folder itself or somewhere below it."""
    child = os.path.normcase(os.path.realpath(path))
    parent = os.path.normcase(os.path.realpath(folder))
    if child == parent:
        return True
    return child.startswith(parent.rstrip("\\/") + os.sep)


def cloud_folders() -> list[Path]:
    """Folders on this PC that are copied to the internet automatically."""
    found: list[Path] = []
    for variable in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        if os.environ.get(variable):
            found.append(Path(os.environ[variable]))
    for base in ("LOCALAPPDATA", "APPDATA"):
        info = Path(os.environ.get(base, "")) / "Dropbox" / "info.json"
        try:
            accounts = json.loads(info.read_text(encoding="utf-8"))
            found += [Path(account["path"]) for account in accounts.values()]
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return list(dict.fromkeys(found))


def cloud_folder_holding(path: Path, folders: list[Path]) -> Path | None:
    return next((folder for folder in folders if is_inside(path, folder)), None)


def parse_requirements(text: str) -> dict[str, str]:
    wanted = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line:
            name, _, version = line.partition("==")
            wanted[name.strip()] = version.strip()
    return wanted


# ----------------------------------------------------------------- checks


def check_windows() -> Check:
    build = sys.getwindowsversion().build
    name = "Windows 11" if build >= 22000 else f"Windows {platform.release()}"
    return Check("Windows", OK if build >= 22000 else NOTE, f"{name}, build {build}")


def check_python() -> Check:
    version = platform.python_version()
    good = sys.version_info >= MINIMUM_PYTHON and sys.maxsize > 2**32
    return Check(
        "Python",
        OK if good else MISSING,
        f"{version}, {'64' if sys.maxsize > 2**32 else '32'}-bit",
        "" if good else "Install Python",
        "" if good else "winget install --id Python.Python.3.13 --exact",
    )


def check_private_python(project: Path = PROJECT_DIR) -> Check:
    folder = project / ".venv"
    if not (folder / "Scripts" / "python.exe").exists():
        return Check(
            "Project's own Python folder",
            MISSING,
            "not created yet (it keeps this project's packages apart from other programs)",
            "Create the project's own Python folder",
            f'py -3.13 -m venv "{folder}"',
        )
    if not is_inside(Path(sys.prefix), folder):
        return Check(
            "Project's own Python folder",
            NOTE,
            "exists, but this check was started with a different Python. "
            "Use check-setup.cmd.",
        )
    return Check("Project's own Python folder", OK, str(folder))


def check_processor() -> Check:
    return Check("Processor", OK, f"{os.cpu_count()} threads (jobs it can do at once)")


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong),
        ("load", ctypes.c_ulong),
        ("total", ctypes.c_ulonglong),
        ("available", ctypes.c_ulonglong),
        ("total_page", ctypes.c_ulonglong),
        ("available_page", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("available_virtual", ctypes.c_ulonglong),
        ("available_extended", ctypes.c_ulonglong),
    ]


def check_memory() -> Check:
    status = _MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return Check("Memory", NOTE, "Windows did not say how much there is")
    total = status.total / GB
    return Check("Memory", OK if total >= 15 else NOTE, f"{total:.0f} GB")


def check_packages(project: Path = PROJECT_DIR) -> Check:
    requirements = project / "requirements.txt"
    wanted = parse_requirements(requirements.read_text(encoding="utf-8"))
    missing, different = [], []
    for name, version in wanted.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name)
            continue
        if version and installed != version:
            different.append(f"{name} {installed} (wanted {version})")
    if not missing and not different:
        return Check("Python packages", OK, f"all {len(wanted)} installed")
    parts = []
    if missing:
        parts.append("not installed: " + ", ".join(missing))
    if different:
        parts.append("other version: " + ", ".join(different))
    python = project / ".venv" / "Scripts" / "python.exe"
    return Check(
        "Python packages",
        MISSING,
        "; ".join(parts),
        "Install the Python packages",
        f'& "{python}" -m pip install -r "{requirements}"',
    )


def find_exiftool() -> str | None:
    on_path = shutil.which("exiftool")
    if on_path:
        return on_path
    # A window that was open during the install does not know about it yet.
    for base, rest in (
        ("LOCALAPPDATA", r"Programs\ExifTool\ExifTool.exe"),
        ("ProgramFiles", r"ExifTool\ExifTool.exe"),
        ("SystemRoot", "exiftool.exe"),
    ):
        candidate = Path(os.environ.get(base, "")) / rest
        if candidate.is_absolute() and candidate.exists():
            return str(candidate)
    return None


def check_exiftool() -> Check:
    path = find_exiftool()
    version = (run(path, "-ver") or "").strip() if path else ""
    if not version:
        return Check(
            "ExifTool",
            MISSING,
            "not installed" if not path else f"found at {path}, but it does not start",
            "Install ExifTool (reads all the camera information in a photo)",
            EXIFTOOL_COMMAND,
        )
    return Check("ExifTool", OK, f"version {version}")


class _Process(ctypes.Structure):
    """One line of Windows' list of processes (PROCESSENTRY32W)."""

    _fields_ = [
        ("size", wintypes.DWORD),
        ("usage", wintypes.DWORD),
        ("number", wintypes.DWORD),
        ("heap", ctypes.c_size_t),
        ("module", wintypes.DWORD),
        ("threads", wintypes.DWORD),
        ("parent", wintypes.DWORD),
        ("priority", wintypes.LONG),
        ("flags", wintypes.DWORD),
        ("name", wintypes.WCHAR * 260),
    ]


def processes(name: str) -> dict[int, int] | None:
    """The processes of a program: number and how many threads each has. None: not known."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    for step in (kernel32.Process32FirstW, kernel32.Process32NextW):
        step.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Process)]
    listing = kernel32.CreateToolhelp32Snapshot(2, 0)  # 2: all processes
    if listing in (None, wintypes.HANDLE(-1).value):
        return None
    try:
        entry = _Process(size=ctypes.sizeof(_Process))
        more = kernel32.Process32FirstW(listing, ctypes.byref(entry))
        if not more:
            return None
        found = {}
        while more:
            if entry.name.lower() == name.lower():
                found[entry.number] = entry.threads
            more = kernel32.Process32NextW(listing, ctypes.byref(entry))
        return found
    finally:
        kernel32.CloseHandle(listing)


def lightroom_is_running() -> bool | None:
    """None means Windows did not answer, so treat it as 'not sure'.

    When Lightroom stops answering, Windows makes a snapshot of it for its error report. That
    can stay in the list under Lightroom's name for hours after Lightroom has closed. It has no
    threads, so nothing in it can run, and it does not count.
    """
    found = processes("Lightroom.exe")
    return None if found is None else any(threads > 0 for threads in found.values())


def check_lightroom() -> Check:
    running = lightroom_is_running()
    if running is None:
        return Check("Lightroom Classic", NOTE, "could not tell whether it is open")
    if running:
        return Check(
            "Lightroom Classic",
            NOTE,
            "is open now. Close it before the catalogue is copied.",
        )
    return Check("Lightroom Classic", OK, "closed")


def check_catalogue(config: Config) -> Check:
    catalogue = config.catalogue
    if catalogue.suffix.lower() != ".lrcat" or not catalogue.is_file():
        return Check(
            "Catalogue", MISSING, f"no Lightroom catalogue at {catalogue}. Fix config.toml."
        )
    info = catalogue.stat()
    changed = datetime.fromtimestamp(info.st_mtime)
    parts = [
        str(catalogue),
        f"{info.st_size / GB:.2f} GB",
        f"last changed {changed.day} {changed:%B %Y}",
    ]
    status = OK
    if Path(f"{catalogue}-wal").exists():
        parts.append("has a .lrcat-wal file (recent changes), which will be copied too")
    if Path(f"{catalogue}.lock").exists():
        status = NOTE
        parts.append("has a .lock file, so Lightroom may still be using it")
    return Check("Catalogue", status, ", ".join(parts))


def check_archive(config: Config, clouds: list[Path]) -> Check:
    archive = config.archive
    cloud = cloud_folder_holding(archive, clouds)
    if cloud:
        return Check(
            "Archive folder",
            MISSING,
            f"{archive} is inside {cloud}, which is copied to the internet. Choose another.",
        )
    if is_inside(archive, config.catalogue.parent):
        return Check(
            "Archive folder",
            MISSING,
            f"{archive} is inside the Lightroom folder. Choose another.",
        )
    try:
        free = shutil.disk_usage(archive.anchor).free / GB
    except OSError:
        return Check("Archive folder", MISSING, f"drive {archive.anchor} was not found")
    state = "already exists" if archive.exists() else "will be created"
    return Check(
        "Archive folder",
        OK if free >= MINIMUM_FREE_GB else NOTE,
        f"{archive} ({state}), {free:.0f} GB free on that drive",
    )


def check_project_folder(clouds: list[Path], project: Path = PROJECT_DIR) -> Check:
    cloud = cloud_folder_holding(project, clouds)
    if cloud:
        return Check(
            "Project folder",
            MISSING,
            f"{project} is inside {cloud}, which is copied to the internet. Move it.",
        )
    return Check("Project folder", OK, f"{project}, not inside Dropbox or OneDrive")


# ----------------------------------------------------------------- report


def all_checks() -> list[Check]:
    clouds = cloud_folders()
    checks = [
        check_windows(),
        check_processor(),
        check_memory(),
        check_python(),
        check_private_python(),
        check_packages(),
        check_exiftool(),
        check_project_folder(clouds),
        check_lightroom(),
    ]
    try:
        config = load_config()
    except ConfigError as error:
        checks.append(Check("Your folders", MISSING, str(error)))
    else:
        checks += [check_catalogue(config), check_archive(config, clouds)]
    return checks


def report(checks: list[Check]) -> str:
    lines = [f"Lightroom Style Learner {__version__}: setup check", ""]
    lines += [f"  [{check.status:<7}] {check.name}: {check.detail}" for check in checks]

    missing = [check for check in checks if check.status == MISSING]
    if not missing:
        lines += ["", "Everything needed is in place."]
        return "\n".join(lines)

    lines += ["", f"Still to do: {len(missing)}"]
    for number, check in enumerate(missing, 1):
        lines += ["", f"{number}. {check.label or check.name}"]
        lines.append(f"   {check.command or check.detail}")
    return "\n".join(lines)


def main() -> int:
    # Folder names may hold letters the old Windows console cannot show.
    sys.stdout.reconfigure(errors="replace")
    checks = all_checks()
    print(report(checks))
    return 1 if any(check.status == MISSING for check in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
