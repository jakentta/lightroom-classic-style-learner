"""The survey of the catalogue from start to finish: survey, estimate and report."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import estimate, survey
from .catalogue_copy import WORK_DIR, CopyRefused, open_copy
from .config import PROJECT_DIR, ConfigError, load_config
from .report import write_report

REPORT = PROJECT_DIR / "reports" / "survey.html"

STORED_TEXT = """
    SELECT (SELECT coalesce(sum(length(text)), 0) FROM Adobe_imageDevelopSettings)
         + (SELECT coalesce(sum(length(text)), 0) FROM Adobe_libraryImageDevelopHistoryStep)
"""


def main(arguments: list[str] | None = None) -> int:
    sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="Survey the copy of the catalogue.")
    parser.add_argument("--no-estimate", action="store_true",
                        help="skip the test on real RAW files")
    options = parser.parse_args(arguments)
    try:
        connection = open_copy(WORK_DIR / load_config().catalogue.name)
    except (ConfigError, CopyRefused) as problem:
        print(f"Stopped: {problem}")
        return 1
    try:
        photos, tables = survey.run(connection)
        if not options.no_estimate:
            print("Testing a small sample of RAW files (nothing is saved)...")
            stored = connection.execute(STORED_TEXT).fetchone()[0]
            extra, models = estimate.plan(survey.learning_set(photos), stored)
            tables += extra
            print("  camera models in the sample:",
                  ", ".join(f"{name} ({n})" for name, n in models.most_common()))
    finally:
        connection.close()

    write_report(
        REPORT, "Catalogue survey",
        "What is in the Lightroom catalogue, counted from a copy of it.", tables,
    )
    data = REPORT.with_suffix(".json")
    data.write_text(json.dumps([asdict(t) for t in tables], indent=1), encoding="utf-8")
    print(f"Report: {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
