"""The survey, on a small made-up catalogue with made-up files."""

import sqlite3
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from style_learner import report, survey
from style_learner import settings as S

TABLES = """
CREATE TABLE Adobe_images (id_local INTEGER PRIMARY KEY, fileFormat, captureTime,
    masterImage, rootFile, rating, pick, colorLabels, id_global, originalCaptureTime,
    orientation);
CREATE TABLE AgLibraryFile (id_local INTEGER PRIMARY KEY, baseName, extension, folder,
    id_global);
CREATE TABLE AgLibraryFolder (id_local INTEGER PRIMARY KEY, pathFromRoot, rootFolder);
CREATE TABLE AgLibraryRootFolder (id_local INTEGER PRIMARY KEY, absolutePath);
CREATE TABLE Adobe_imageDevelopSettings (id_local INTEGER PRIMARY KEY, image, text,
    hasDevelopAdjustmentsEx, hasMasks, hasAIMasks, hasPointColor, isHdrEditMode, digest);
CREATE TABLE Adobe_imageDevelopBeforeSettings (id_local INTEGER PRIMARY KEY,
    developSettings, beforeText);
CREATE TABLE Adobe_AdditionalMetadata (id_local INTEGER PRIMARY KEY, image, xmp);
CREATE TABLE AgHarvestedExifMetadata (image, cameraModelRef, hasGPS);
CREATE TABLE AgInternedExifCameraModel (id_local INTEGER PRIMARY KEY, value);
CREATE TABLE Adobe_libraryImageDevelopHistoryStep (id_local INTEGER PRIMARY KEY,
    image, name, relValueString, dateCreated, text, id_global, valueString, digest);
CREATE TABLE AgLibraryKeyword (id_local INTEGER PRIMARY KEY, name, parent);
CREATE TABLE AgLibraryKeywordImage (image, tag);
CREATE TABLE AgLibraryCollection (id_local INTEGER PRIMARY KEY, name, parent);
CREATE TABLE AgLibraryCollectionImage (image, collection);
INSERT INTO AgInternedExifCameraModel VALUES (1, 'Camera A');
"""


def lua(settings):
    def value(v):
        if isinstance(v, bool):
            return str(v).lower()
        return f'"{v}"' if isinstance(v, str) else str(v)

    return "s = { " + ", ".join(f"{k} = {value(v)}" for k, v in settings.items()) + " }"


def packed(settings):
    data = lua(settings).encode()
    return len(data).to_bytes(4, "big") + zlib.compress(data)


class Catalogue:
    def __init__(self, root):
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.executescript(TABLES)
        self.root = Path(root).as_posix() + "/"
        self.db.execute("INSERT INTO AgLibraryRootFolder VALUES (1, ?)", (self.root,))
        self.folders = {}
        self.images = self.steps = 0

    def folder(self, name):
        if name not in self.folders:
            self.folders[name] = len(self.folders) + 1
            self.db.execute(
                "INSERT INTO AgLibraryFolder VALUES (?, ?, 1)", (self.folders[name], name)
            )
        return self.folders[name]

    def add(self, name, final=None, history=(), folder="shoot/", file_format="RAW",
            marked=1.0, taken="2025-01-01T10:00:00", master=None):
        self.images += 1
        image = self.images
        base, _, extension = name.rpartition(".")
        self.db.execute("INSERT INTO AgLibraryFile VALUES (?, ?, ?, ?, ?)",
                        (image, base, extension, self.folder(folder), f"file-{image}"))
        self.db.execute(
            "INSERT INTO Adobe_images VALUES (?, ?, ?, ?, ?, NULL, 0, '', ?, ?, 'AB')",
            (image, file_format, taken, master, image, f"photo-{image}", taken))
        self.db.execute("INSERT INTO Adobe_AdditionalMetadata VALUES (?, ?, ?)",
                        (image, image, b"xmp"))
        self.db.execute("INSERT INTO Adobe_imageDevelopBeforeSettings VALUES (?, ?, ?)",
                        (image, image, "s = { before = 1 }"))
        self.db.execute("INSERT INTO AgHarvestedExifMetadata VALUES (?, 1, 0)", (image,))
        self.db.execute(
            "INSERT INTO Adobe_imageDevelopSettings VALUES (?, ?, ?, ?, 0, 0, 0, 0, ?)",
            (image, image, lua(final or {}), marked, f"digest-{image}"),
        )
        for step in history:
            step_name, settings, change = (*step, None)[:3]
            self.steps += 1
            self.db.execute(
                "INSERT INTO Adobe_libraryImageDevelopHistoryStep "
                "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?)",
                (self.steps, image, step_name, change, self.steps, packed(settings),
                 f"step-{self.steps}", f"d{self.steps}"),
            )
        return image

    def photos(self):
        photos = survey.read_photos(self.db)
        survey.read_history(self.db, photos)
        survey.check_disk(photos)
        return photos


IMPORT = ("Import (1/01/2025)", {})


class SurveyTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.disk = Path(holder.name)
        (self.disk / "shoot").mkdir()
        self.catalogue = Catalogue(self.disk)
        self.addCleanup(self.catalogue.db.close)
        # Other drives of the real PC must not matter here.
        mock.patch.object(survey, "other_places", return_value=[]).start()
        self.addCleanup(mock.patch.stopall)

    def file(self, name, size=10):
        path = self.disk / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * size)

    def one(self, *args, **kwargs):
        self.catalogue.add(*args, **kwargs)
        return self.catalogue.photos()[-1]

    # --- kinds

    def test_kinds(self):
        for expected, args in (
            (survey.CAMERA_RAW, ("RAW", "DSC_1")),
            (survey.CAMERA_DNG, ("DNG", "DJI_1")),
            (survey.DENOISED, ("DNG", "DSC_1-Enhanced-NR")),
            (survey.HDR, ("DNG", "DJI_1-HDR")),
            (survey.PANORAMA, ("DNG", "DJI_1-HDR-Pano")),
            (survey.TIMELAPSE, ("DNG", "x", "C:/LRTimelapse/a/")),
            (survey.PICTURE, ("JPG", "x")),
            (survey.PICTURE, ("TIFF", "x-Pano")),
            (survey.VIDEO, ("VIDEO", "x")),
        ):
            with self.subTest(args):
                self.assertEqual(survey.kind_of(*args), expected)

    # --- what counts as edited

    def test_untouched(self):
        self.assertFalse(self.one("a.NEF", {}, [IMPORT]).edited)

    def test_edited(self):
        photo = self.one("a.NEF", {"Exposure2012": 0.5}, [IMPORT])
        self.assertEqual(photo.groups, {S.TONE})

    def test_set_by_lightroom_at_import_is_not_an_edit(self):
        start = {"Exposure2012": 0.33, "Highlights2012": -21}
        photo = self.one("a.NEF", start, [("Import (1/01/2025)", start)])
        self.assertFalse(photo.edited)

    def test_import_preset_is_not_an_edit(self):
        photo = self.one("a.NEF", {"Vibrance": 10}, [("Import/Mine (x)", {"Vibrance": 10})])
        self.assertFalse(photo.edited)
        self.assertTrue(photo.start_by_preset)

    def test_denoised_photo_starts_from_its_raw_file(self):
        start = {"Exposure2012": 0.33}
        self.catalogue.add("a.NEF", start, [("Import (x)", start)])
        photo = self.one("a-Enhanced-NR.DNG", start,
                         [("Enhanced NR-35", start)], file_format="DNG")
        self.assertEqual(photo.start, start)
        self.assertFalse(photo.edited)

    def test_same_photo_twice(self):
        self.catalogue.add("a.NEF", {"Shadows2012": 5}, [IMPORT])
        self.catalogue.add("a-Enhanced-NR.DNG", {"Shadows2012": 9},
                           [("Enhanced NR-35", {})], file_format="DNG")
        self.assertEqual(survey.same_photo_twice(self.catalogue.photos()), 1)

    # --- the Auto button

    def auto(self, *steps, final=None):
        waiting = {key: survey.PLACEHOLDER for key in survey.AUTO_KEYS}
        return self.one("a.NEF", final or {}, [IMPORT, ("Auto Settings", waiting), *steps])

    def test_auto_value_is_worked_out_from_the_next_step(self):
        photo = self.auto(("Vibrance", {"Vibrance": 15, "Shadows2012": 40}, "-5"))
        self.assertEqual(photo.auto["Vibrance"], 20)
        self.assertEqual(photo.auto["Shadows2012"], 40)
        self.assertTrue(photo.used_auto)

    def test_unrelated_next_step(self):
        photo = self.auto(("Crop Rectangle", {"Vibrance": 15}))
        self.assertEqual(photo.auto["Vibrance"], 15)

    def test_auto_as_last_step(self):
        self.assertEqual(self.auto(final={"Vibrance": 12}).auto["Vibrance"], 12)

    def test_only_the_last_auto_counts(self):
        photo = self.auto(
            ("Vibrance", {"Vibrance": 15}, "-5"),
            ("Auto Settings", {"Vibrance": survey.PLACEHOLDER}),
            ("Crop Angle", {"Vibrance": 30}),
        )
        self.assertEqual(photo.auto["Vibrance"], 30)

    def test_no_guessing(self):
        for step in (
            ("Synchronize Settings", {"Vibrance": 3}),
            ("Paste Settings", {"Vibrance": 3}),
            ("Exposure", {"Vibrance": survey.PLACEHOLDER}, "+1"),
        ):
            with self.subTest(step):
                self.assertIsNone(self.auto(step).auto)

    def test_reset_forgets_auto(self):
        photo = self.auto(("Vibrance", {"Vibrance": 15}, "-5"), ("Reset Settings", {}))
        self.assertIsNone(photo.auto)

    def test_moved_slider_without_a_known_change_is_left_out(self):
        photo = self.auto(("Vibrance", {"Vibrance": 15, "Whites2012": 4}, None))
        self.assertNotIn("Vibrance", photo.auto)
        self.assertEqual(photo.auto["Whites2012"], 4)

    def test_unfinished_auto_is_not_learned_from(self):
        self.catalogue.add("a.NEF", {"Vibrance": survey.PLACEHOLDER}, [IMPORT])
        self.catalogue.add("b.NEF", {"Vibrance": 5}, [IMPORT])
        learn = survey.learning_set(self.catalogue.photos())
        self.assertEqual([photo.base for photo in learn], ["b"])

    # --- files on disk

    def test_in_place(self):
        self.file("shoot/A.nef", 123)
        self.file("shoot/a.xmp")
        photo = self.one("A.NEF")
        self.assertEqual((photo.place, photo.size), (survey.IN_PLACE, 123))
        self.assertTrue(photo.has_xmp)
        self.assertFalse(photo.has_jpg)
        self.assertTrue(Path(photo.path).exists())

    def test_one_folder_lower(self):
        self.file("shoot/RAW/a.NEF")
        photo = self.one("a.NEF")
        self.assertEqual(photo.place, survey.SUBFOLDER)
        self.assertTrue(Path(photo.path).exists())

    def test_two_possible_places_is_not_found(self):
        self.file("shoot/one/a.NEF")
        self.file("shoot/two/a.NEF")
        self.assertEqual(self.one("a.NEF").place, survey.NOWHERE)

    def test_missing(self):
        photo = self.one("a.NEF")
        self.assertEqual((photo.place, photo.path, photo.connected), ("", "", True))

    def test_other_drive(self):
        with tempfile.TemporaryDirectory() as other:
            (Path(other) / "shoot").mkdir()
            (Path(other) / "shoot" / "a.NEF").write_bytes(b"x")
            survey.other_places.return_value = [Path(other).as_posix() + "/"]
            self.assertEqual(self.one("a.NEF").place, survey.OTHER_DRIVE)

    def test_drive_not_connected(self):
        self.catalogue.db.execute("UPDATE AgLibraryRootFolder SET absolutePath = 'Q:/none/'")
        photo = self.one("a.NEF")
        self.assertEqual((photo.place, photo.connected), (survey.NOWHERE, False))

    def test_looking_changes_nothing(self):
        self.file("shoot/a.NEF")
        before = sorted((p, p.stat().st_mtime_ns) for p in self.disk.rglob("*"))
        self.one("a.NEF")
        self.assertEqual(sorted((p, p.stat().st_mtime_ns) for p in self.disk.rglob("*")), before)

    # --- counting

    def test_bursts(self):
        for second in ("00", "02", "05", "30"):
            self.catalogue.add("a.NEF", taken=f"2025-01-01T10:00:{second}.5")
        self.catalogue.add("b.NEF", taken="")
        self.assertEqual(survey.in_bursts(self.catalogue.photos()), 2)

    def test_spread(self):
        self.assertEqual(survey.spread(list(range(101))), (50, 10, 90))
        self.assertEqual(survey.spread([7]), (7, 7, 7))

    def test_totals_and_every_table(self):
        self.catalogue.add("a.NEF", {"Exposure2012": 1, "CropAngle": 1.5}, [IMPORT])
        self.catalogue.add("b.NEF", {}, [IMPORT], marked=-1.0)
        self.catalogue.add("c.JPG", {"Vibrance": 5}, [IMPORT], file_format="JPG")
        self.catalogue.add("a.NEF", {"Exposure2012": 2}, [IMPORT], master=1)
        photos = self.catalogue.photos()
        self.assertEqual(survey.totals(photos).rows[-1], ["All", 4, 3, 3])
        self.assertEqual(len(survey.learning_set(photos)), 1)
        tables = survey.all_tables(self.catalogue.db, photos)
        for table in tables:
            for row in table.rows:
                self.assertEqual(len(row), len(table.headers), table.title)
        page = self.disk / "report.html"
        report.write_report(page, "T <&>", "x", tables)
        self.assertIn("T &lt;&amp;&gt;", page.read_text(encoding="utf-8"))
        self.assertNotIn("http", page.read_text(encoding="utf-8"))

    def test_empty_catalogue(self):
        survey.all_tables(self.catalogue.db, [])


if __name__ == "__main__":
    unittest.main()
