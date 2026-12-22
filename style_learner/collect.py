"""Collects everything about the edited photos into the archive folder.

Reads the copy of the catalogue, Lightroom's previews and the RAW files. Writes
only into the archive folder. It can be stopped at any time: the next run goes
on where it stopped, and later runs only do what is new or changed.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import multiprocessing
import multiprocessing.util
import os
import random
import signal
import sys
import threading
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from pathlib import Path

from . import previews as P
from .archive import Archive, ArchiveError, before_name, write_file
from .catalogue_copy import WORK_DIR, CopyRefused, open_copy
from .check_setup import GB, cloud_folder_holding, cloud_folders, is_inside
from .config import ConfigError, load_config
from .measures.cameras import same_as
from .missing import Folders, clean, nearby, plain, preference
from .missing import Missing as Wanted
from .survey import (
    CAMERA_DNG, CAMERA_RAW, DENOISED, HDR, IN_PLACE, OTHER_DRIVE, PANORAMA, RAW_KINDS, SUBFOLDER,
    TIMELAPSE, Photo, read_history, read_photos,
)

WORKERS = max(1, min(5, (os.cpu_count() or 2) // 2 - 1))
SAVE_EVERY = 5  # seconds
SAY_EVERY = 5
LOW_SPACE = 20 * GB
TEST_FOLDER = "test-50"
MAKING = "making the neutral image"
# LibRaw cannot read most merged photos, and gets others wrong without saying so.
MERGED = (HDR, PANORAMA)
MERGED_NOTE = "merged photo: no neutral image is made"


# ------------------------------------------------------------- choosing


def choose(photos: list[Photo], cameras: tuple[str, ...]) -> list[Photo]:
    """Edited RAW and DNG photos of the chosen cameras, and of cameras read as one of them
    (the Z6 II as the Z6).

    The RAW file of a denoised DNG comes along even if it is not edited itself:
    new photos arrive as RAW, so that is the "before" to learn from.
    """
    mine = [
        p for p in photos
        if p.kind in RAW_KINDS and p.kind != TIMELAPSE
        and (not cameras or p.camera in cameras or same_as(p.camera) in cameras)
    ]
    chosen = {p.id: p for p in mine if p.edited or p.marked_edited}
    partners = {
        (p.root, p.folder, p.base.lower().split("-enhanced")[0])
        for p in chosen.values() if p.kind == DENOISED
    }
    for p in mine:
        if p.kind in (CAMERA_RAW, CAMERA_DNG) and (p.root, p.folder, p.base.lower()) in partners:
            chosen[p.id] = p
    return sorted(chosen.values(), key=lambda p: p.id)


def no_longer_edited(photos: list[Photo], wanted: list[Photo], archive: Archive) -> list[Photo]:
    """Photos in the archive that were reset in Lightroom since. They must be brought up to
    date as well, or the old edit would be learned from for ever. A photo that is no longer in
    the catalogue keeps its edit."""
    chosen, stored = {p.uuid for p in wanted}, archive.image_fingerprints()
    return [p for p in photos if p.uuid in stored and p.uuid not in chosen
            and not (p.edited or p.marked_edited)]


def test_set(photos: list[Photo], amount: int = 50, seed: int = 50) -> list[Photo]:
    """A few of every camera and kind, and the rest at random. Always the same ones."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for photo in photos:
        groups[photo.camera, photo.kind].append(photo)
    chosen: dict[int, Photo] = {}
    for key in sorted(groups):
        for photo in rng.sample(groups[key], min(2, len(groups[key]))):
            chosen[photo.id] = photo
    rest = [photo for photo in photos if photo.id not in chosen]
    for photo in rng.sample(rest, max(0, min(amount - len(chosen), len(rest)))):
        chosen[photo.id] = photo
    return sorted(chosen.values(), key=lambda p: p.id)[:amount]


# ---------------------------------------------------- one photo (worker)


@dataclass(frozen=True)
class Task:
    uuids: tuple[str, ...]  # photos in the catalogue that use this file
    camera: str
    kind: str
    candidates: tuple[tuple[str, str], ...]  # path and kind of place, best first
    times: frozenset[str]
    balance: tuple[float, ...] | None
    archive: str
    old_sha: str = ""
    old_complete: bool = False
    old_problem: str = ""


@dataclass
class Outcome:
    uuids: tuple[str, ...]
    stage: str = ""  # empty: all went well
    message: str = ""
    path: str = ""
    place: str = ""
    size: int = 0
    mtime_ns: int = 0
    sha256: str = ""
    same: bool = False  # the file only moved, its content is already stored
    row: dict = field(default_factory=dict)


_tools: dict = {}


def start_worker(locks: dict) -> None:
    # Ctrl+C is handled by the main program, which lets workers finish.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _tools.update(locks=locks)
    threading.Thread(target=_leave_with_main, daemon=True).start()


def _leave_with_main() -> None:
    """Ends this worker if the main program is closed or killed."""
    main_program = multiprocessing.parent_process()
    if main_program is not None:
        main_program.join()
        os._exit(1)


def exif_tool():
    if "exif" not in _tools:
        from .exiftool import ExifTool

        _tools["exif"] = ExifTool()
        multiprocessing.util.Finalize(None, _tools["exif"].close, exitpriority=10)
    return _tools["exif"]


class _NoLock:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def read_file(path: str) -> tuple[bytes, os.stat_result]:
    """The whole file. Hard disks are slow if several programs read at once."""
    lock = _tools.get("locks", {}).get(path[:1].upper()) or _NoLock()
    with lock:
        before = os.stat(path)
        data = Path(path).read_bytes()
        after = os.stat(path)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise OSError("the file was changed while it was read")
    return data, after


def right_photo(dump: dict, camera: str, times: frozenset[str]) -> bool:
    """Do the date and camera inside the file belong to this photo?"""
    from .exiftool import values

    taken = {
        text[:19].replace(":", "-", 2).replace(" ", "T")
        for name in ("DateTimeOriginal", "CreateDate")
        for text in values(dump, name)
    }
    models = values(dump, "Model")
    return bool(taken & times) and (
        not models or camera == "Not recorded" or any(plain(m) == plain(camera) for m in models)
    )


def short(error: Exception) -> str:
    # The first part of an error of Windows is only a number.
    text = getattr(error, "strerror", None) or (error.args[0] if error.args else "")
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    return f"{type(error).__name__}: {text}"[:200]


def collect_file(task: Task) -> Outcome:
    """Everything that needs the file itself. Runs in a separate process."""
    result = Outcome(task.uuids)
    rejected = 0
    for path, place in task.candidates:
        if not os.path.isfile(path):
            continue
        try:
            data, info = read_file(path)
        except OSError as error:
            return _failed(result, "reading the file", short(error).replace(path, "(file)"))
        try:
            dump = exif_tool().everything(path)
        except Exception as error:
            dump, exif_problem = {}, short(error)
        else:
            exif_problem = ""
        # Lightroom's own link is trusted. A file found by name must prove itself.
        if place != IN_PLACE and not right_photo(dump, task.camera, task.times):
            rejected += 1
            continue
        break
    else:
        if rejected:
            return _failed(result, "finding the file",
                           "files with this name exist, but the date or camera differs")
        return _failed(result, "finding the file", "not found")

    result.path, result.place = path, place
    result.size, result.mtime_ns = info.st_size, info.st_mtime_ns
    result.sha256 = hashlib.sha256(data).hexdigest()
    if result.sha256 == task.old_sha and task.old_complete:
        result.same = True
        if task.old_problem and task.old_problem != MERGED_NOTE:
            return _failed(result, MAKING, task.old_problem)
        return result
    if exif_problem:
        return _failed(result, "reading camera information", exif_problem)

    from . import decode, lens

    row = {"sha256": result.sha256, "path": path, "size": result.size,
           "mtime_ns": result.mtime_ns, "decoder_version": decode.SETTINGS["version"],
           "before": None, "width": None, "height": None, "raw_info": None, "problem": None}
    row["exif"] = zlib.compress(json.dumps(dump, ensure_ascii=False).encode("utf-8"), 6)
    try:
        row["lens"] = json.dumps(lens.describe(dump), ensure_ascii=False)
    except Exception as error:
        row["lens"] = json.dumps({"problem": short(error)})
    row["opcodes"] = None
    if path.lower().endswith(".dng"):
        try:
            found = exif_tool().opcodes(path)
        except Exception:
            found = {}  # none inside
        if found:
            text = json.dumps({key: value.hex() for key, value in found.items()})
            row["opcodes"] = zlib.compress(text.encode("ascii"), 6)
    result.row = row
    if task.kind in MERGED:
        row["problem"] = MERGED_NOTE
        return result
    try:
        image = decode.neutral(data, list(task.balance) if task.balance else None)
        name = before_name(result.sha256)
        write_file(Path(task.archive) / name, decode.to_png(image.image))
        row.update(before=name, width=image.image.shape[1], height=image.image.shape[0],
                   raw_info=json.dumps(image.info))
    except OSError:
        raise  # a full or missing archive drive must stop the run
    except Exception as error:
        # The rest is still worth keeping, for example for merged HDR photos.
        row["problem"] = short(error)
        result.stage, result.message = MAKING, row["problem"]
    return result


def _failed(result: Outcome, stage: str, message: str) -> Outcome:
    result.stage, result.message = stage, message
    return result


# ------------------------------------------------------- what is to do


def candidates(photo: Photo, folders: Folders, others: dict, order) -> list[tuple[str, str]]:
    """Where the file may be: Lightroom's place first, then the likely places."""
    home = f"{photo.root}{photo.folder}{photo.base}.{photo.extension}"
    item = Wanted(photo, set())
    if item.name in folders.get(photo.root + photo.folder).files:
        return [(home, IN_PLACE)]
    found = sorted(set(nearby(item, folders, others)), key=lambda path: order(item, path))
    drive = photo.root[:1].upper()
    return [(p, SUBFOLDER if p[:1].upper() == drive else OTHER_DRIVE) for p in found]


def complete(known, folder: Path, version: int) -> bool:
    """Is everything about this file already in the archive?"""
    if known["decoder_version"] != version:
        return False
    if known["problem"]:
        return True  # nothing new to try with the same decoder
    return bool(known["before"]) and (folder / known["before"]).is_file()


def make_tasks(photos: list[Photo], times: dict[int, set[str]], archive: Archive,
               version: int) -> tuple[list[Task], int]:
    """What still needs its file read. Also says how many are already done."""
    folders, others = Folders(), {}
    order = preference(photos)
    known = archive.known_files()
    daylight = archive.daylight()
    groups: dict[str, list[Photo]] = defaultdict(list)
    for photo in photos:
        groups[f"{photo.root}{photo.folder}{photo.base}.{photo.extension}".lower()].append(photo)

    tasks, done = [], 0
    for group in groups.values():
        photo = group[0]
        options = candidates(photo, folders, others, order)
        rows = [known.get(p.uuid) for p in group]
        old = next((row for row in rows if row is not None), None)
        ready = old is not None and complete(old, archive.folder, version)
        if ready:
            here = next((place for path, place in options
                         if path == old["path"] and _unchanged(path, old)), None)
            if here is not None:
                # Also links a virtual copy that was made since the last run.
                archive.link([p.uuid for p in group], old["sha256"], here)
                done += 1
                continue
        balance = daylight.get(photo.camera)
        tasks.append(
            Task(
                uuids=tuple(p.uuid for p in group),
                camera=photo.camera,
                kind=photo.kind,
                candidates=tuple(options),
                times=frozenset().union(*(times.get(p.id, set()) for p in group)),
                balance=tuple(balance) if balance else None,
                archive=str(archive.folder),
                old_sha=old["sha256"] if old is not None else "",
                old_complete=ready,
                old_problem=(old["problem"] or "") if ready else "",
            )
        )
    # In the order they lie on the drives, which is much faster on hard disks.
    tasks.sort(key=lambda t: t.candidates[0][0].lower() if t.candidates else "")
    return tasks, done


def _unchanged(path: str, old) -> bool:
    try:
        info = os.stat(path)
    except OSError:
        return False
    return (info.st_size, info.st_mtime_ns) == (old["size"], old["mtime_ns"])


def find_daylight(photos: list[Photo], archive: Archive, say=print) -> None:
    """One fixed daylight white balance per camera, from one of its own RAW files."""
    from . import decode

    have = archive.daylight()
    for camera in sorted({p.camera for p in photos} - set(have)):
        mine = [p for p in photos if p.camera == camera]
        for photo in sorted(mine, key=lambda p: (p.kind not in (CAMERA_RAW, CAMERA_DNG), p.id)):
            path = f"{photo.root}{photo.folder}{photo.base}.{photo.extension}"
            try:
                values = decode.daylight_of(Path(path).read_bytes())
            except Exception:
                continue
            if any(values):
                archive.set_daylight(camera, values)
                break
        else:
            say(f"  no daylight value found for {camera}; each file's own is used")


# ---------------------------------------------------------- the passes


def catalogue_pass(db, archive: Archive, photos: list[Photo], say=print) -> int:
    """Settings, history and details. Quick, so it is done for all photos each time."""
    from .catalogue_rows import Details, record

    details = Details(db, photos)
    stored = archive.image_fingerprints()
    changed = 0
    for number, photo in enumerate(photos, 1):
        row, history = record(db, details, photo)
        if stored.get(photo.uuid) != row["fingerprint"]:
            archive.put_image(row, history)
            changed += 1
        if number % 500 == 0:
            archive.db.commit()
        if number % 5000 == 0:
            say(f"  {number:,} of {len(photos):,}")
    archive.db.commit()
    return changed


def preview_pass(archive: Archive, photos: list[Photo], folder: Path) -> Counter:
    """Copies Lightroom's own rendered pictures, where it has them."""
    index = P.index(folder)
    stored = archive.previews()
    counts = Counter()
    for number, photo in enumerate(photos):
        if photo.virtual:
            continue  # previews belong to the file, so this could be the wrong edit
        best = P.choose(index.get(photo.file_uuid, []), photo.digest)
        have = stored.get(photo.uuid)
        if best is None:
            if have is not None and bool(have[2]) != (have[0] == (photo.digest or "").lower()):
                archive.set_preview_current(photo.uuid, have[0] == (photo.digest or "").lower())
            counts["kept" if have else "none"] += 1
            continue
        if have is not None and have[0] == best.digest and have[1] >= best.size:
            if bool(have[2]) != best.current:
                archive.set_preview_current(photo.uuid, best.current)
            counts["already stored"] += 1
        else:
            data = P.read_whole(best.path)
            if data is None:
                counts["being written by Lightroom"] += 1
                continue
            archive.put_preview(photo.uuid, data, best.digest, best.size, best.current)
            counts["new"] += 1
        counts["shows the current edit" if best.current else "shows an older edit"] += 1
        if number % 200 == 0:
            archive.db.commit()
    archive.db.commit()
    return counts


def new_pool(workers: int = WORKERS) -> ProcessPoolExecutor:
    context = multiprocessing.get_context("spawn")
    locks = {letter: context.Lock() for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}
    return ProcessPoolExecutor(
        workers, mp_context=context, initializer=start_worker, initargs=(locks,)
    )


def save(archive: Archive, outcome: Outcome, decoder: int) -> None:
    if outcome.same:
        archive.move_file(outcome.sha256, outcome.path, outcome.size, outcome.mtime_ns)
    elif outcome.row:
        archive.put_file({**outcome.row, "decoder": decoder})
    if outcome.same or outcome.row:
        archive.link(outcome.uuids, outcome.sha256, outcome.place)
    if outcome.stage:
        archive.problem(outcome.uuids, outcome.stage, outcome.message)
    else:
        archive.solved(outcome.uuids)


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if minutes < 1:
        return "less than a minute"
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d} min"


def file_pass(archive: Archive, tasks: list[Task], decoder: int, say=print,
              pool_maker=new_pool, workers: int = WORKERS) -> tuple[int, int, bool]:
    """Reads the files. Returns how many were done, problems, and if it was stopped."""
    todo = list(reversed(tasks))
    done = problems = 0
    stopped = False
    started = said = saved = time.monotonic()
    pool = pool_maker(workers)
    running: dict = {}

    def handle(outcome: Outcome) -> None:
        nonlocal done, problems
        save(archive, outcome, decoder)
        done += 1
        problems += bool(outcome.stage)

    def crashed(task: Task) -> Outcome:
        return Outcome(task.uuids, MAKING, "the RAW reader crashed on this file")

    try:
        while todo or running:
            if os.path.exists(archive.folder) and _free(archive.folder) < LOW_SPACE:
                raise ArchiveError("Less than 20 GB is free on the archive drive.")
            broken = []
            while todo and len(running) < workers * 2:
                task = todo.pop()
                try:
                    running[pool.submit(collect_file, task)] = task
                except BrokenProcessPool:
                    broken.append(task)
                    break
            finished, _ = wait(running, timeout=1, return_when=FIRST_COMPLETED)
            for future in finished:
                task = running.pop(future)
                try:
                    handle(future.result())
                except BrokenProcessPool:
                    broken.append(task)
            if broken:
                # One file took a worker down with it. Do the unlucky ones one by
                # one, so that only the guilty file is marked.
                broken += running.values()
                running.clear()
                pool.shutdown(wait=False, cancel_futures=True)
                for task in broken:
                    with pool_maker(1) as single:
                        try:
                            handle(single.submit(collect_file, task).result())
                        except BrokenProcessPool:
                            handle(crashed(task))
                pool = pool_maker(workers)
            clock = time.monotonic()
            if clock - saved >= SAVE_EVERY:
                archive.db.commit()
                saved = clock
            if done and clock - said >= SAY_EVERY:
                left = (clock - started) / done * (len(tasks) - done)
                say(f"  {done:,} of {len(tasks):,}, {done / (clock - started):.1f} per second, "
                    f"about {duration(left)} left, {problems:,} problems")
                said = clock
    except KeyboardInterrupt:
        stopped = True
        say("Stopping. Everything finished so far is saved.")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for future in list(running):
            if future.done() and not future.cancelled() and future.exception() is None:
                handle(future.result())
        archive.db.commit()
    return done, problems, stopped


def _free(folder: Path) -> int:
    import shutil

    return shutil.disk_usage(folder).free


def stay_awake(on: bool) -> None:
    """Asks Windows not to sleep while this runs. It forgets when the run ends."""
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
    except (AttributeError, OSError):
        pass


def check_archive_place(folder: Path, catalogue: Path) -> None:
    cloud = cloud_folder_holding(folder, cloud_folders())
    if cloud:
        raise ArchiveError(f"{folder} is inside {cloud}, which is copied to the internet.")
    if is_inside(folder, catalogue.parent):
        raise ArchiveError(f"{folder} is inside the Lightroom folder.")


def catalogue_times(db) -> dict[int, set[str]]:
    return {
        row[0]: {text[:19] for text in row[1:] if text}
        for row in db.execute("SELECT id_local, captureTime, originalCaptureTime FROM Adobe_images")
    }


def collect(test: bool, say=print) -> int:
    from . import decode

    config = load_config()
    folder = config.archive / TEST_FOLDER if test else config.archive
    check_archive_place(folder, config.catalogue)
    db = open_copy(WORK_DIR / config.catalogue.name)
    archive = Archive(folder)
    stay_awake(True)
    try:
        say("Reading the copy of the catalogue...")
        photos = read_photos(db)
        read_history(db, photos)
        wanted = choose(photos, config.cameras)
        if test:
            wanted = test_set(wanted)
        say(f"  {len(wanted):,} photos to collect")
        archive.start_run("test" if test else "full")

        say("Saving settings, history and details...")
        changed = catalogue_pass(db, archive, wanted, say)
        say(f"  {changed:,} new or changed")
        reset = catalogue_pass(db, archive, no_longer_edited(photos, wanted, archive), say)
        if reset:
            say(f"  {reset:,} were reset in Lightroom, and are no longer learned from")

        say("Saving Lightroom's previews...")
        counts = preview_pass(archive, wanted, P.previews_folder(config.catalogue))
        say("  " + (", ".join(f"{k}: {n:,}" for k, n in counts.items()) or "none"))

        say("Saving small neutral images and camera information...")
        find_daylight(wanted, archive, say)
        tasks, ready = make_tasks(wanted, catalogue_times(db), archive, decode.SETTINGS["version"])
        say(f"  {ready:,} already done, {len(tasks):,} to do. Press Ctrl+C to stop at any time.")
        started = time.monotonic()
        done, problems, stopped = file_pass(archive, tasks, archive.decoder(decode.stamp()), say)
        archive.finish_run(done, problems)
        say(f"{'Stopped' if stopped else 'Finished'}: {done:,} done in "
            f"{duration(time.monotonic() - started)}, {problems:,} problems.")
        listed = archive.problem_counts()
        if listed:
            say("Problems now in the archive (the rest was collected normally):")
            for stage, message, count in listed:
                say(f"  {count:,} x {stage}: {message}")
        return 2 if stopped else 0
    finally:
        stay_awake(False)
        archive.close()
        db.close()


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Collect the edited photos into the archive.")
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--test", action="store_true", help="50 photos, in a separate folder")
    which.add_argument("--all", action="store_true", help="every edited photo")
    options = parser.parse_args(arguments)
    try:
        return collect(options.test, lambda text: print(text, flush=True))
    except (ConfigError, CopyRefused, ArchiveError, OSError) as problem:
        print(f"Stopped: {problem}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
