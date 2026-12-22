"""Learn from your newest edits, in one go.

    python -m style_learner.update

1. copies the catalogue (Lightroom must be closed; this is checked),
2. collects the edited photos that are new or changed since the last time,
3. measures them,
4. learns again, tests honestly, and writes the report.

Each step does only what is new, so little work means a short run. The plugin and the
apply command use what was learned from their next run on. With --no-copy the last copy
of the catalogue is used, for when Lightroom is open.

The plugin has a button for this (learn_now.py). Its panel shows the note that is left here.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

from . import catalogue_copy, collect, learn, measure
from .archive import ArchiveError
from .collect import duration
from .config import PROJECT_DIR, ConfigError, load_config

NOTE = PROJECT_DIR / "reports" / "last-learned.txt"  # the plugin reads this

STEPS = (
    ("Copying the catalogue", lambda: catalogue_copy.main()),
    ("Collecting new and changed edits", lambda: collect.main(["--all"])),
    ("Measuring them", lambda: measure.main(["--all"])),
    ("Learning again", lambda: learn.main([])),
)


def update(copy: bool = True, say=print) -> int:
    started = time.monotonic()
    steps = STEPS if copy else STEPS[1:]
    for number, (title, step) in enumerate(steps, 1):
        say(f"\n== Step {number} of {len(steps)}: {title}")
        code = step()
        if code != 0:
            say(f"\nStopped at step {number}. What the steps before it did is kept; running "
                "this again carries on from there.")
            return code
        if copy and number == 1:
            say("You can open Lightroom again now. The rest works from the copy.")
    say(f"\nAll done in {duration(time.monotonic() - started)}. The plugin and the apply "
        "command now use what was learned.")
    return 0


def words(change: dict[str, float]) -> str:
    return ", ".join(f"{learn.SLIDER[key].name} {value:+.{2 if key == 'Exposure2012' else 0}f}"
                     for key, value in change.items() if abs(value) > 1e-9) or "none"


def leave_note(note: Path = NOTE) -> None:
    """What is learned now, in a few lines for the plugin's panel."""
    config = load_config()
    _, usual, about = learn.load(config.archive / learn.FOLDER / "all")
    made = datetime.fromisoformat(about["made"])
    if made.tzinfo:
        made = made.astimezone()  # as the clock on this PC shows it
    lines = [f"Last learned: {made.day} {made:%B %Y, %H:%M}, from {about['photos']:,} edited photos.",
             f"Your usual changes after Auto: {words(usual[''].change)}."]
    if config.vibrance_change:
        lines.append(f"Your wish on top of that: Vibrance {config.vibrance_change:+d}.")
    note.parent.mkdir(exist_ok=True)
    note.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Learn from your newest edits, in one go.")
    parser.add_argument("--no-copy", action="store_true",
                        help="use the last copy of the catalogue, for when Lightroom is open")
    options = parser.parse_args(arguments)
    code = update(not options.no_copy, lambda text: print(text, flush=True))
    if code == 0:
        try:
            leave_note()
        except (ConfigError, ArchiveError, OSError) as problem:
            print(f"The note for the plugin could not be written: {problem}")
    return code


if __name__ == "__main__":
    sys.exit(main())
