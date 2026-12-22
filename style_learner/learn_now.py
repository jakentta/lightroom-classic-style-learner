"""The plugin's "Learn from my newest edits": closes Lightroom, then runs update.

    python -m style_learner.learn_now

The catalogue may only be copied while Lightroom is closed. So this asks Lightroom to
close, exactly as a click on its X does: Lightroom saves, and may still ask something, for
example about a backup. It is never forced. If it stays open, nothing is learned.
"""

from __future__ import annotations

import ctypes
import csv
import sys
import time
import traceback
from pathlib import Path

from . import update
from .check_setup import lightroom_is_running, run
from .config import PROJECT_DIR, ConfigError, load_config

LOG = PROJECT_DIR / "reports" / "update-run.txt"
PATIENCE = 15 * 60  # seconds to wait for Lightroom
LOCK_WAIT = 30  # seconds; Lightroom removes its lock file as the last thing
STEP = 2
WM_CLOSE, GW_OWNER, ALREADY_EXISTS = 0x0010, 4, 183


def processes(name: str) -> set[int]:
    listing = run("tasklist", "/FI", f"IMAGENAME eq {name}", "/FO", "CSV", "/NH") or ""
    return {int(row[1]) for row in csv.reader(listing.splitlines())
            if len(row) > 1 and row[0].lower() == name.lower() and row[1].isdigit()}


def main_windows(name: str = "Lightroom.exe", title: str = "Lightroom") -> list[int]:
    """The windows of a program that have an X, not the small ones that belong to them."""
    wanted, found = processes(name), []
    if not wanted:
        return []
    user32 = ctypes.WinDLL("user32")
    user32.GetWindow.restype = ctypes.c_void_p
    user32.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kind = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)

    def look(window, _):
        owner = ctypes.c_ulong()
        handle = ctypes.c_void_p(window)
        user32.GetWindowThreadProcessId(handle, ctypes.byref(owner))
        if (owner.value in wanted and user32.IsWindowVisible(handle)
                and not user32.GetWindow(handle, GW_OWNER)):
            text = ctypes.create_unicode_buffer(300)
            user32.GetWindowTextW(handle, text, 300)
            if title in text.value:
                found.append(window)
        return 1

    user32.EnumWindows(kind(look), None)
    return found


def busy(window: int) -> bool:
    """A window with an open dialog in front of it does not take clicks."""
    return not ctypes.WinDLL("user32").IsWindowEnabled(ctypes.c_void_p(window))


def ask_to_close(window: int) -> None:
    ctypes.WinDLL("user32").PostMessageW(ctypes.c_void_p(window), WM_CLOSE, None, None)


def wait_until_closed(lock: Path, say=print, sleep=time.sleep) -> bool:
    asked = told = False
    waited = 0
    while lightroom_is_running() is not False:  # None: Windows did not say, so not sure
        if waited >= PATIENCE:
            say("Lightroom is still open, so nothing was learned. Try again when it suits you.")
            return False
        if not asked:
            windows = main_windows()
            if windows and not any(busy(w) for w in windows):
                for window in windows:
                    ask_to_close(window)
                asked = True
                say("Lightroom is asked to close. If it asks something, answer it there.")
            elif windows and not told:
                told = True
                say("Lightroom has a window open that waits for you. In the Plug-in Manager, "
                    "click Done.")
        sleep(STEP)
        waited += STEP
    waited = 0
    while lock.exists() and waited < LOCK_WAIT:
        sleep(STEP)
        waited += STEP
    return True


class Both:
    """Shows the text in the window and keeps it in a file."""

    def __init__(self, window, file):
        self.window, self.file = window, file

    def write(self, text: str) -> int:
        self.file.write(text)
        return self.window.write(text)

    def flush(self) -> None:
        self.file.flush()
        self.window.flush()

    def reconfigure(self, **options) -> None:
        self.window.reconfigure(**options)


def only_one() -> object | None:
    """Something to hold on to while this runs, or None if another one is running."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    handle = kernel32.CreateMutexW(None, 0, "StyleLearnerLearnNow")
    return None if ctypes.get_last_error() == ALREADY_EXISTS else handle


def main() -> int:
    sys.stdout.reconfigure(errors="replace")
    held = only_one()
    if held is None:
        print("The tool is already learning in another window.")
        return 1
    print("Style Learner: learning from your newest edits.\n", flush=True)
    try:
        catalogue = load_config().catalogue
    except ConfigError as problem:
        print(f"Stopped: {problem}")
        return 1
    say = lambda text: print(text, flush=True)  # noqa: E731
    if not wait_until_closed(catalogue.with_name(catalogue.name + ".lock"), say):
        return 1
    LOG.parent.mkdir(exist_ok=True)
    screen = sys.stdout
    with LOG.open("w", encoding="utf-8", errors="replace") as file:
        sys.stdout = Both(screen, file)
        try:
            return update.main([])
        except Exception:  # a fault in the tool itself: the window may be closed unread
            print(f"\n{traceback.format_exc()}\nStopped by a fault in the tool. "
                  f"The details are in {LOG}")
            return 1
        finally:
            sys.stdout = screen


if __name__ == "__main__":
    sys.exit(main())
