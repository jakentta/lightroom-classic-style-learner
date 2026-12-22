"""The archive folder: one index file (SQLite) and two folders of images.

    index.sqlite   settings, history, catalogue details, camera information
    before/        small neutral images made from the RAW files
    after/         Lightroom's own rendered previews

Everything another program would need is in here, so later steps never have to
read the RAW files or the catalogue again.
"""

from __future__ import annotations

import json
import os
import sqlite3
import zlib
from datetime import datetime, timezone
from pathlib import Path

from . import __version__

SCHEMA = 2

TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY, started TEXT, finished TEXT, tool TEXT, note TEXT,
    done INTEGER DEFAULT 0, problems INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS decoders (id INTEGER PRIMARY KEY, stamp TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS cameras (camera TEXT PRIMARY KEY, daylight TEXT);

-- One row per file, whatever its name or place is now.
CREATE TABLE IF NOT EXISTS files (
    sha256 TEXT PRIMARY KEY, path TEXT, size INTEGER, mtime_ns INTEGER,
    exif BLOB, opcodes BLOB, raw_info TEXT, lens TEXT,
    before TEXT, width INTEGER, height INTEGER, problem TEXT,
    decoder INTEGER, decoder_version INTEGER, collected TEXT, tool TEXT);

-- One row per photo in the catalogue.
CREATE TABLE IF NOT EXISTS images (
    uuid TEXT PRIMARY KEY, file_uuid TEXT, sha256 TEXT, kind TEXT, camera TEXT,
    taken TEXT, virtual INTEGER, marked INTEGER, edited INTEGER, parts TEXT,
    expected TEXT, place TEXT, orientation TEXT,
    settings BLOB, before_settings BLOB, xmp BLOB, metadata BLOB,
    digest TEXT, history_count INTEGER, fingerprint TEXT,
    after TEXT, after_digest TEXT, after_size INTEGER, after_current INTEGER,
    collected TEXT, tool TEXT);
CREATE INDEX IF NOT EXISTS images_sha ON images (sha256);

CREATE TABLE IF NOT EXISTS history (
    image TEXT, position INTEGER, uuid TEXT, name TEXT, value TEXT, change TEXT,
    created REAL, digest TEXT, text BLOB,
    PRIMARY KEY (image, position)) WITHOUT ROWID;

-- The newest problem of each photo. A solved one is removed.
CREATE TABLE IF NOT EXISTS problems (
    image TEXT PRIMARY KEY, stage TEXT, message TEXT, time TEXT, run INTEGER);
"""


class ArchiveError(Exception):
    """The message is written for the user."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def pack(text: str | None) -> bytes | None:
    return None if text is None else zlib.compress(text.encode("utf-8"), 6)


def unpack(blob: bytes | None) -> str | None:
    return None if blob is None else zlib.decompress(blob).decode("utf-8")


def write_file(path: Path, data: bytes) -> None:
    """Written under another name first, so a half-written file never counts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        part.write_bytes(data)
        os.replace(part, path)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def before_name(sha256: str) -> str:
    return f"before/{sha256[:2]}/{sha256}.png"


def after_name(uuid: str) -> str:
    return f"after/{uuid[:2].lower()}/{uuid.lower()}.jpg"


class Archive:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(folder / "index.sqlite")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.execute("PRAGMA synchronous = NORMAL")
        self.db.executescript(TABLES)
        self.db.execute("INSERT OR IGNORE INTO meta VALUES ('schema', ?)", (str(SCHEMA),))
        self.db.commit()
        found = self.db.execute("SELECT value FROM meta WHERE key = 'schema'").fetchone()[0]
        if found != str(SCHEMA):
            self.db.close()
            raise ArchiveError(f"The archive is version {found}, this tool needs {SCHEMA}.")
        self.run = None

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    # --- runs

    def start_run(self, note: str) -> None:
        self.run = self.db.execute(
            "INSERT INTO runs (started, tool, note) VALUES (?, ?, ?)", (now(), __version__, note)
        ).lastrowid
        self.db.commit()

    def finish_run(self, done: int, problems: int) -> None:
        self.db.execute(
            "UPDATE runs SET finished = ?, done = ?, problems = ? WHERE id = ?",
            (now(), done, problems, self.run),
        )
        self.db.commit()

    def decoder(self, stamp: dict) -> int:
        text = json.dumps(stamp, sort_keys=True)
        self.db.execute("INSERT OR IGNORE INTO decoders (stamp) VALUES (?)", (text,))
        return self.db.execute("SELECT id FROM decoders WHERE stamp = ?", (text,)).fetchone()[0]

    # --- camera daylight values

    def daylight(self) -> dict[str, list[float]]:
        return {
            row["camera"]: json.loads(row["daylight"])
            for row in self.db.execute("SELECT * FROM cameras")
        }

    def set_daylight(self, camera: str, values: list[float]) -> None:
        self.db.execute("INSERT OR IGNORE INTO cameras VALUES (?, ?)", (camera, json.dumps(values)))
        self.db.commit()

    # --- photos

    def image_fingerprints(self) -> dict[str, str]:
        return dict(self.db.execute("SELECT uuid, fingerprint FROM images"))

    def put_image(self, row: dict, history: list[tuple]) -> None:
        """Insert or refresh a photo. What was learned from its file is kept."""
        row = {**row, "history_count": len(history), "collected": now(), "tool": __version__}
        columns = list(row)
        updates = ", ".join(f"{c} = excluded.{c}" for c in columns if c != "uuid")
        self.db.execute(
            f"INSERT INTO images ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) "
            f"ON CONFLICT (uuid) DO UPDATE SET {updates}",
            [row[c] for c in columns],
        )
        self.db.execute("DELETE FROM history WHERE image = ?", (row["uuid"],))
        self.db.executemany(
            "INSERT INTO history VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(row["uuid"], position, *step) for position, step in enumerate(history)],
        )

    def put_preview(self, uuid: str, data: bytes, digest: str, size: int, current: bool) -> None:
        name = after_name(uuid)
        write_file(self.folder / name, data)
        self.db.execute(
            "UPDATE images SET after = ?, after_digest = ?, after_size = ?, after_current = ? "
            "WHERE uuid = ?",
            (name, digest, size, int(current), uuid),
        )

    def previews(self) -> dict[str, tuple]:
        return {
            row["uuid"]: (row["after_digest"], row["after_size"], row["after_current"])
            for row in self.db.execute(
                "SELECT uuid, after_digest, after_size, after_current FROM images "
                "WHERE after IS NOT NULL"
            )
        }

    def set_preview_current(self, uuid: str, current: bool) -> None:
        self.db.execute("UPDATE images SET after_current = ? WHERE uuid = ?", (int(current), uuid))

    # --- files

    def known_files(self) -> dict[str, sqlite3.Row]:
        """What is stored about each photo's file, by photo."""
        return {
            row["uuid"]: row
            for row in self.db.execute(
                "SELECT i.uuid, f.sha256, f.path, f.size, f.mtime_ns, f.before, f.problem, "
                "f.decoder_version FROM images i JOIN files f ON f.sha256 = i.sha256"
            )
        }

    def put_file(self, row: dict) -> None:
        row = {**row, "collected": now(), "tool": __version__}
        columns = list(row)
        self.db.execute(
            f"INSERT OR REPLACE INTO files ({', '.join(columns)}) "
            f"VALUES ({', '.join('?' * len(columns))})",
            [row[c] for c in columns],
        )

    def move_file(self, sha256: str, path: str, size: int, mtime_ns: int) -> None:
        self.db.execute(
            "UPDATE files SET path = ?, size = ?, mtime_ns = ? WHERE sha256 = ?",
            (path, size, mtime_ns, sha256),
        )

    def link(self, uuids, sha256: str, place: str) -> None:
        self.db.executemany(
            "UPDATE images SET sha256 = ?, place = ? WHERE uuid = ?",
            [(sha256, place, uuid) for uuid in uuids],
        )

    # --- problems

    def problem(self, uuids, stage: str, message: str) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO problems VALUES (?, ?, ?, ?, ?)",
            [(uuid, stage, message, now(), self.run) for uuid in uuids],
        )

    def solved(self, uuids) -> None:
        self.db.executemany("DELETE FROM problems WHERE image = ?", [(u,) for u in uuids])

    def problem_counts(self) -> list[tuple[str, str, int]]:
        return [
            tuple(row) for row in self.db.execute(
                "SELECT stage, message, count(*) FROM problems GROUP BY 1, 2 ORDER BY 3 DESC"
            )
        ]
