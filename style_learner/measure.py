"""Measures every photo in the archive.

Only reads the archive, never the RAW files or the catalogue. The results go into
their own file next to it, so the collected material stays as it is. A new or improved
measurement only needs a new version number in its part: then just that part is done
again, for all photos.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import signal
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .archive import ArchiveError, now, unpack
from .collect import TEST_FOLDER, duration, short, stay_awake
from .config import ConfigError, load_config
from .measures import colour, detail, layout, lines, shot, tone
from .measures.photo import Photo, rounded

FILE = "measurements.sqlite"
PARTS = {"shot": shot, "tone": tone, "colour": colour, "detail": detail, "layout": layout,
         "lines": lines}
WITHOUT_IMAGE = ("shot",)  # parts that can do without the small image
WORKERS = max(1, min(10, (os.cpu_count() or 2) - 2))
TOGETHER = 8  # photos per piece of work
SAY_EVERY = 5  # seconds

TABLES = """
CREATE TABLE IF NOT EXISTS measured (
    sha256 TEXT, part TEXT, version INTEGER, source TEXT, data TEXT, problem TEXT, time TEXT,
    PRIMARY KEY (sha256, part)) WITHOUT ROWID;
"""


def open_index(folder: Path) -> sqlite3.Connection:
    """The archive, for reading only."""
    path = folder / "index.sqlite"
    if not path.is_file():
        raise ArchiveError(f"There is no archive in {folder} yet.")
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def open_results(folder: Path) -> sqlite3.Connection:
    db = sqlite3.connect(folder / FILE)
    db.execute("PRAGMA journal_mode = WAL")
    db.execute("PRAGMA synchronous = NORMAL")
    db.executescript(TABLES)
    db.commit()
    return db


# ------------------------------------------------------------ one photo


def source(row) -> str:
    """Changes when the photo is collected again, so it is also measured again."""
    return f"{row['decoder_version']} {row['collected']}"


def photo_from(folder: Path, row) -> Photo:
    image = None
    if row["before"]:
        from . import decode

        image = decode.from_png((folder / row["before"]).read_bytes())
    return Photo(image, json.loads(row["raw_info"] or "{}"), json.loads(unpack(row["exif"])),
                 row["path"], row["opcodes"], json.loads(row["lens"] or "{}"))


def measure_parts(photo: Photo, parts) -> dict[str, dict | Exception]:
    """The same function measures a photo from the archive and, later, a new photo."""
    results = {}
    for part in parts:
        try:
            results[part] = rounded(PARTS[part].measure(photo))
        except Exception as error:
            results[part] = error
    return results


_worker: dict = {}


def start_worker(folder: str) -> None:
    import cv2

    cv2.setNumThreads(1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _worker.update(folder=Path(folder), db=open_index(Path(folder)))
    threading.Thread(target=_leave_with_main, daemon=True).start()


def _leave_with_main() -> None:
    main_program = multiprocessing.parent_process()
    if main_program is not None:
        main_program.join()
        os._exit(1)


def work(tasks: list[tuple[str, tuple[str, ...]]]) -> list[tuple]:
    """Rows for the results file: sha256, part, version, source, data, problem, time."""
    rows = []
    for sha, parts in tasks:
        row = _worker["db"].execute("SELECT * FROM files WHERE sha256 = ?", (sha,)).fetchone()
        try:
            found = measure_parts(photo_from(_worker["folder"], row), parts)
        except Exception as error:  # the photo itself cannot be opened
            found = dict.fromkeys(parts, error)
        for part, result in found.items():
            bad = isinstance(result, Exception)
            rows.append((sha, part, PARTS[part].VERSION, source(row),
                         None if bad else json.dumps(result),
                         short(result) if bad else None, now()))
    return rows


# ------------------------------------------------------------- the run


def to_do(index: sqlite3.Connection, results: sqlite3.Connection) -> list[tuple]:
    """Photos with parts that are missing, out of date, or of an older measurement."""
    have = defaultdict(dict)
    for sha, part, version, made_from in results.execute(
            "SELECT sha256, part, version, source FROM measured"):
        have[sha][part] = (version, made_from)
    tasks = []
    for row in index.execute("SELECT sha256, before, decoder_version, collected FROM files "
                             "WHERE sha256 IN (SELECT sha256 FROM images) ORDER BY sha256"):
        wanted = PARTS if row["before"] else WITHOUT_IMAGE
        parts = tuple(p for p in wanted
                      if have[row["sha256"]].get(p) != (PARTS[p].VERSION, source(row)))
        if parts:
            tasks.append((row["sha256"], parts))
    return tasks


def forget_removed(index: sqlite3.Connection, results: sqlite3.Connection) -> int:
    """Results of photos that are no longer in the archive."""
    known = {row[0] for row in index.execute("SELECT sha256 FROM files")}
    gone = [(row[0],) for row in results.execute("SELECT DISTINCT sha256 FROM measured")
            if row[0] not in known]
    results.executemany("DELETE FROM measured WHERE sha256 = ?", gone)
    results.commit()
    return len(gone)


def new_pool(folder: Path, workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=start_worker, initargs=(str(folder),))


def run(folder: Path, results: sqlite3.Connection, tasks: list[tuple], say=print,
        workers: int = WORKERS, pool_maker=new_pool) -> tuple[int, int, bool]:
    """Photos done, problems, and whether it was stopped."""
    pieces = [tasks[i:i + TOGETHER] for i in range(0, len(tasks), TOGETHER)][::-1]
    done = problems = 0
    stopped = False
    started = said = time.monotonic()
    running: dict = {}
    pool = pool_maker(folder, workers)

    def keep(rows: list[tuple], photos: int) -> None:
        nonlocal done, problems
        results.executemany("INSERT OR REPLACE INTO measured VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        done += photos
        problems += len({row[0] for row in rows if row[5]})

    try:
        while pieces or running:
            broken = []
            while pieces and len(running) < workers * 2:
                piece = pieces.pop()
                try:
                    running[pool.submit(work, piece)] = piece
                except BrokenProcessPool:
                    broken.append(piece)
                    break
            finished, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
            for future in finished:
                piece = running.pop(future)
                try:
                    keep(future.result(), len(piece))
                except BrokenProcessPool:
                    broken.append(piece)
            if broken:
                # A photo made a worker crash. Do these one by one, to find which.
                broken += running.values()
                running.clear()
                pool.shutdown(wait=False, cancel_futures=True)
                for task in (task for piece in broken for task in piece):
                    with pool_maker(folder, 1) as single:
                        try:
                            keep(single.submit(work, [task]).result(), 1)
                        except BrokenProcessPool:
                            keep([(task[0], part, PARTS[part].VERSION, "", None,
                                   "the measuring crashed on this photo", now())
                                  for part in task[1]], 1)
                pool = pool_maker(folder, workers)
            clock = time.monotonic()
            if done and clock - said >= SAY_EVERY:
                results.commit()
                left = (clock - started) / done * (len(tasks) - done)
                say(f"  {done:,} of {len(tasks):,}, {done / (clock - started):.0f} per second, "
                    f"about {duration(left)} left, {problems:,} problems")
                said = clock
    except KeyboardInterrupt:
        stopped = True
        say("Stopping. Everything finished so far is saved.")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for future, piece in running.items():
            if future.done() and not future.cancelled() and future.exception() is None:
                keep(future.result(), len(piece))
        results.commit()
    return done, problems, stopped


# ------------------------------------------------- reading the results


@dataclass
class Table:
    """Everything measured, ready to calculate with. One row per file."""

    files: list[str]
    names: list[str]  # for example "tone.p50"
    numbers: np.ndarray  # missing is nan
    words: dict[str, list[str]]  # for example "shot.lens"

    def __post_init__(self):
        self.row = {sha: number for number, sha in enumerate(self.files)}
        self.column = {name: number for number, name in enumerate(self.names)}

    def get(self, name: str) -> np.ndarray:
        return self.numbers[:, self.column[name]]


def load(folder: Path) -> Table:
    """Photos with every part measured. Those without a small image are left out."""
    rows = defaultdict(dict)
    db = sqlite3.connect(f"{(folder / FILE).resolve().as_uri()}?mode=ro", uri=True)
    try:
        for sha, part, data in db.execute(
                "SELECT sha256, part, data FROM measured WHERE data IS NOT NULL"):
            rows[sha][part] = json.loads(data)
    finally:
        db.close()
    files = sorted(sha for sha, parts in rows.items() if len(parts) == len(PARTS))
    names, words = {}, {}
    for sha in files:
        for part in PARTS:
            for key, value in rows[sha][part].items():
                (words if isinstance(value, str) else names).setdefault(f"{part}.{key}")
    # A word that is missing somewhere must not become a number.
    names = [name for name in names if name not in words]
    numbers = np.full((len(files), len(names)), np.nan)
    for number, sha in enumerate(files):
        for column, name in enumerate(names):
            part, _, key = name.partition(".")
            value = rows[sha][part].get(key)
            if value is not None:
                numbers[number, column] = value
    listed = {name: [rows[sha][name.partition(".")[0]].get(name.partition(".")[2]) or ""
                     for sha in files] for name in words}
    return Table(files, names, numbers, listed)


def measure(test: bool, again: list[str], say=print) -> int:
    config = load_config()
    folder = config.archive / TEST_FOLDER if test else config.archive
    index = open_index(folder)
    results = open_results(folder)
    stay_awake(True)
    try:
        for part in again:
            results.execute("DELETE FROM measured WHERE part = ?", (part,))
        results.commit()
        forget_removed(index, results)
        tasks = to_do(index, results)
        total = index.execute("SELECT count(*) FROM files WHERE sha256 IN "
                              "(SELECT sha256 FROM images)").fetchone()[0]
        say(f"{total:,} photos, {len(tasks):,} to measure. Press Ctrl+C to stop at any time.")
        started = time.monotonic()
        done, problems, stopped = run(folder, results, tasks, say)
        say(f"{'Stopped' if stopped else 'Finished'}: {done:,} measured in "
            f"{duration(time.monotonic() - started)}, {problems:,} problems.")
        for problem, part, count in results.execute(
                "SELECT problem, part, count(*) FROM measured WHERE problem IS NOT NULL "
                "GROUP BY 1, 2 ORDER BY 3 DESC"):
            say(f"  {count:,} x {part}: {problem}")
        return 2 if stopped else 0
    finally:
        stay_awake(False)
        results.close()
        index.close()


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Measure the photos in the archive.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--test", action="store_true", help="the archive of the 50-photo test")
    which.add_argument("--all", action="store_true", help="the whole archive")
    parser.add_argument("--again", nargs="*", default=[], choices=list(PARTS),
                        help="measure these parts again, even if they are done")
    options = parser.parse_args(arguments)
    try:
        return measure(options.test, options.again, lambda text: print(text, flush=True))
    except (ConfigError, ArchiveError, OSError, sqlite3.Error) as problem:
        print(f"Stopped: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
