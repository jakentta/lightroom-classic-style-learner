"""Takes everything the catalogue says about the chosen photos, word for word."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
from collections import defaultdict

from .archive import pack
from .survey import Photo

# Stored in their own columns, so not repeated in the details.
SEPARATE = {
    "Adobe_libraryImageDevelopHistoryStep": None,  # whole table
    "AgTempImages": None,  # only what is on screen right now
    "Adobe_imageDevelopSettings": "text",
    "Adobe_AdditionalMetadata": "xmp",
}

# Change by themselves without the photo changing, so they must not count as news.
RESTLESS = {
    "AgLibraryImageChangeCounter", "AgLibraryCollectionImageChangeCounter",
    "AgLibraryImageSyncedAssetData", "AgMetadataSearchIndex", "AgLibraryImageOzAssetIds",
    "AgOzAssetSettings", "AgLibraryCollectionImageOzAlbumAssetIds",
}

NAMES = {  # column that points to a list of names -> that list
    "cameraModelRef": "AgInternedExifCameraModel",
    "lensRef": "AgInternedExifLens",
    "cameraSNRef": "AgInternedExifCameraSN",
    "cityRef": "AgInternedIptcCity",
    "countryRef": "AgInternedIptcCountry",
    "creatorRef": "AgInternedIptcCreator",
    "locationRef": "AgInternedIptcLocation",
    "stateRef": "AgInternedIptcState",
}


def plain(value):
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    return value


def columns(db: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in db.execute(f'PRAGMA table_info("{table}")')]


class Details:
    """All small tables that belong to photos, read once."""

    def __init__(self, db: sqlite3.Connection, photos: list[Photo]):
        self.db = db
        wanted = {photo.id for photo in photos}
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        self.rows: dict[int, dict[str, list[dict]]] = defaultdict(dict)
        for table in tables:
            names = columns(db, table)
            if SEPARATE.get(table, "") is None or "image" not in names:
                continue
            names = [n for n in names if n != SEPARATE.get(table)]
            listing = ", ".join(f'"{n}"' for n in names)
            for row in db.execute(f'SELECT {listing} FROM "{table}"'):
                if row["image"] in wanted:
                    self.rows[row["image"]].setdefault(table, []).append(
                        {n: plain(row[n]) for n in names}
                    )
        self.assets: dict[int, list[dict]] = defaultdict(list)
        if "AgLibraryFileAssetMetadata" in tables:
            for row in db.execute("SELECT * FROM AgLibraryFileAssetMetadata"):
                self.assets[row["fileId"]].append({k: plain(row[k]) for k in row.keys()})
        self.names = {
            column: dict(db.execute(f'SELECT id_local, value FROM "{table}"'))
            for column, table in NAMES.items()
            if table in tables and "value" in columns(db, table)
        }
        self.keywords = self._tree("AgLibraryKeyword") if "AgLibraryKeyword" in tables else {}
        self.collections = (
            self._tree("AgLibraryCollection") if "AgLibraryCollection" in tables else {}
        )

    def _tree(self, table: str) -> dict[int, str]:
        """Names with their parents, for example  places / airport."""
        rows = {r["id_local"]: r for r in self.db.execute(
            f'SELECT id_local, name, parent FROM "{table}"')}
        result = {}
        for key in rows:
            path, seen, at = [], set(), key
            while at in rows and at not in seen:
                seen.add(at)
                if rows[at]["name"]:
                    path.append(rows[at]["name"])
                at = rows[at]["parent"]
            result[key] = " / ".join(reversed(path))
        return result

    def of(self, photo: Photo) -> dict:
        tables = dict(self.rows.get(photo.id, {}))
        image = self.db.execute(
            "SELECT * FROM Adobe_images WHERE id_local = ?", (photo.id,)).fetchone()
        tables["Adobe_images"] = [{k: plain(image[k]) for k in image.keys()}]
        file = self.db.execute(
            "SELECT * FROM AgLibraryFile WHERE id_local = ?", (image["rootFile"],)).fetchone()
        tables["AgLibraryFile"] = [{k: plain(file[k]) for k in file.keys()}]
        if image["rootFile"] in self.assets:
            tables["AgLibraryFileAssetMetadata"] = self.assets[image["rootFile"]]
        named = {}
        for rows in tables.values():
            for row in rows:
                for column, names in self.names.items():
                    if row.get(column) is not None:
                        named[column.removesuffix("Ref")] = names.get(row[column])
        return {
            "root": photo.root,
            "folder": photo.folder,
            "names": named,
            "keywords": sorted(
                self.keywords.get(r["tag"], "")
                for r in tables.get("AgLibraryKeywordImage", [])
            ),
            "collections": sorted(
                self.collections.get(r["collection"], "")
                for r in tables.get("AgLibraryCollectionImage", [])
            ),
            "tables": tables,
        }


def history_of(db: sqlite3.Connection, image: int) -> list[tuple]:
    return [
        tuple(row) for row in db.execute(
            """SELECT id_global, name, valueString, relValueString, dateCreated, digest, text
               FROM Adobe_libraryImageDevelopHistoryStep WHERE image = ?
               ORDER BY dateCreated, id_local""",
            (image,),
        )
    ]


def record(db: sqlite3.Connection, details: Details, photo: Photo) -> tuple[dict, list[tuple]]:
    """One row for the archive, and the photo's history steps."""
    develop = db.execute(
        "SELECT id_local, text, digest FROM Adobe_imageDevelopSettings WHERE image = ?",
        (photo.id,),
    ).fetchone()
    before = db.execute(
        "SELECT beforeText FROM Adobe_imageDevelopBeforeSettings WHERE developSettings = ?",
        (develop["id_local"],),
    ).fetchone() if develop else None
    xmp = db.execute(
        "SELECT xmp FROM Adobe_AdditionalMetadata WHERE image = ?", (photo.id,)).fetchone()
    history = history_of(db, photo.id)
    metadata = details.of(photo)
    settings = develop["text"] if develop else None

    steady = {**metadata, "tables": {
        t: rows for t, rows in metadata["tables"].items() if t not in RESTLESS}}
    fingerprint = hashlib.sha256()
    for part in (
        settings or "",
        before[0] if before and before[0] else "",
        json.dumps(steady, sort_keys=True, ensure_ascii=False),
        json.dumps([(s[0], s[1], s[4], s[5]) for s in history]),
        ",".join(sorted(photo.groups)),
    ):
        fingerprint.update(part.encode("utf-8"))
        fingerprint.update(b"\0")

    return {
        "uuid": photo.uuid,
        "file_uuid": photo.file_uuid,
        "kind": photo.kind,
        "camera": photo.camera,
        "taken": photo.taken,
        "virtual": int(photo.virtual),
        "marked": int(photo.marked_edited),
        "edited": int(photo.edited and not photo.auto_unfinished),
        "parts": ",".join(sorted(photo.groups)),
        "expected": f"{photo.root}{photo.folder}{photo.base}.{photo.extension}",
        "settings": pack(settings),
        "before_settings": pack(before[0] if before else None),
        "xmp": xmp["xmp"] if xmp else None,
        "metadata": pack(json.dumps(metadata, ensure_ascii=False)),
        "digest": develop["digest"] if develop else None,
        "orientation": metadata["tables"]["Adobe_images"][0].get("orientation"),
        "fingerprint": fingerprint.hexdigest(),
    }, history
