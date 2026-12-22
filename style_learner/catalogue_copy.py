"""Makes a copy of the Lightroom catalogue, and opens only that copy.

The real catalogue is read byte by byte, like copying any file. It is never
opened as a database, because a database program may write to a file even when
it only wants to look something up.
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

from .check_setup import GB, is_inside, lightroom_is_running
from .config import PROJECT_DIR, ConfigError, load_config

WORK_DIR = PROJECT_DIR / "work" / "catalogue"
BLOCK = 8 * 1024 * 1024


class CopyRefused(Exception):
    """It is not safe to copy or open. The message is written for the user."""


@dataclass(frozen=True)
class CopyResult:
    catalogue: Path  # the copy
    size: int
    had_wal: bool


def wal_of(catalogue: Path) -> Path:
    """The file where Lightroom keeps its most recent changes, if there is one."""
    return catalogue.with_name(catalogue.name + "-wal")


def _refuse_if_open(catalogue: Path) -> None:
    running = lightroom_is_running()
    if running is None:
        raise CopyRefused("Windows did not say whether Lightroom is open. Try again.")
    if running:
        raise CopyRefused("Lightroom is open. Close it and try again.")
    lock = catalogue.with_name(catalogue.name + ".lock")
    if lock.exists():
        raise CopyRefused(
            f"{lock.name} exists, so Lightroom may still be using the catalogue. "
            "Open Lightroom, close it properly, and try again."
        )


def _state(path: Path) -> tuple[int, int] | None:
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return info.st_size, info.st_mtime_ns


def _copy_bytes(source: Path, target: Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as reader, target.open("wb") as writer:
        while block := reader.read(BLOCK):
            digest.update(block)
            writer.write(block)
        writer.flush()
        os.fsync(writer.fileno())
    return digest.hexdigest()


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        while block := reader.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


def make_copy(catalogue: Path, work_dir: Path = WORK_DIR) -> CopyResult:
    """Copy the catalogue and its -wal file, and check the copy is identical."""
    if is_inside(work_dir, catalogue.parent):
        raise CopyRefused(f"{work_dir} is inside the Lightroom folder. Not safe.")
    if not catalogue.is_file():
        raise CopyRefused(f"No catalogue at {catalogue}.")
    _refuse_if_open(catalogue)

    sources = [catalogue, wal_of(catalogue)]
    before = [_state(path) for path in sources]
    work_dir.mkdir(parents=True, exist_ok=True)

    finished: list[tuple[Path, Path]] = []
    try:
        for source, state in zip(sources, before):
            if state is None:
                continue
            part = work_dir / (source.name + ".part")
            finished.append((part, work_dir / source.name))
            if _copy_bytes(source, part) != _fingerprint(part):
                raise CopyRefused(f"The copy of {source.name} came out different.")
        if [_state(path) for path in sources] != before:
            raise CopyRefused("The catalogue changed while it was being copied.")
        _refuse_if_open(catalogue)

        # Old copies go first, so an old -wal never meets a new catalogue.
        target = work_dir / catalogue.name
        for old in (target, wal_of(target), target.with_name(target.name + "-shm")):
            old.unlink(missing_ok=True)
        for part, final in finished:
            part.rename(final)
    except BaseException:
        for part, _ in finished:
            part.unlink(missing_ok=True)
        raise
    return CopyResult(target, before[0][0], before[1] is not None)


def open_copy(copy: Path, work_dir: Path = WORK_DIR) -> sqlite3.Connection:
    """Open a copy for reading. Refuses anything outside the work folder."""
    if not is_inside(copy, work_dir):
        raise CopyRefused(f"{copy} is not in the work folder. Only copies are opened.")
    if not copy.is_file():
        raise CopyRefused(f"There is no copy at {copy}. Make the copy first.")
    # A copy with a -wal file must be opened normally, or SQLite would miss the
    # recent changes. query_only then blocks any change to the copy's contents.
    mode = "rw" if wal_of(copy).exists() else "ro"
    connection = sqlite3.connect(f"{copy.resolve().as_uri()}?mode={mode}", uri=True)
    connection.execute("PRAGMA query_only = ON")
    connection.row_factory = sqlite3.Row
    return connection


def main() -> int:
    try:
        config = load_config()
        print("Copying the catalogue. Please keep Lightroom closed.")
        before = _state(config.catalogue)
        result = make_copy(config.catalogue)
    except (ConfigError, CopyRefused, OSError) as problem:
        print(f"Stopped: {problem}")
        return 1
    print(f"Copied {result.size / GB:.2f} GB to {result.catalogue}")
    print("Recent-changes file (-wal): " + ("copied" if result.had_wal else "none"))
    same = _state(config.catalogue) == before
    print("Your real catalogue is " + ("unchanged." if same else "NOT the same as before!"))
    print("The copy is finished. You can open Lightroom again.")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
