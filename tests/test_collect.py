"""The collection run, on a made-up catalogue and tiny RAW files."""

import base64
import json
import os
import tempfile
import unittest
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from style_learner import archive as A
from style_learner import archive_check, catalogue_rows, collect, decode, missing, survey
from style_learner.survey import CAMERA_RAW, DENOISED
from tests.test_survey import IMPORT, Catalogue
from tests.tiny_dng import tiny_dng

TAKEN = "2025-03-01T10:00:00"


class FakeExif:
    """Answers like ExifTool, from what the test says is inside each file."""

    def __init__(self):
        self.inside = {}
        self.asked = []

    def everything(self, path):
        self.asked.append(path)
        date, model = self.inside.get(Path(path).name.lower(), ("2025:03:01 10:00:00", "Camera A"))
        return {"SourceFile": path, "IFD0:Model": {"val": model},
                "ExifIFD:DateTimeOriginal": {"val": date}}

    def opcodes(self, path):
        return {"SubIFD:OpcodeList3": b"\x01\x02"}


class Here:
    """Does the work at once, in this process."""

    def __init__(self, workers=1, crash_on=(), interrupt_after=None):
        self.crash_on, self.interrupt_after, self.count = crash_on, interrupt_after, 0

    def submit(self, work, task):
        future = Future()
        self.count += 1
        if self.interrupt_after is not None and self.count > self.interrupt_after:
            raise KeyboardInterrupt
        if any(path.lower().endswith(tuple(self.crash_on)) for path, _ in task.candidates):
            future.set_exception(BrokenProcessPool("gone"))
        else:
            try:
                future.set_result(work(task))
            except Exception as error:
                future.set_exception(error)
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class Stays:
    """The made-up catalogue, which is still needed after a run has closed it."""

    def __init__(self, db):
        self.db = db

    def __getattr__(self, name):
        return getattr(self.db, name)

    def close(self):
        pass


class CollectTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.disk = Path(holder.name) / "photos"
        (self.disk / "shoot").mkdir(parents=True)
        self.place = Path(holder.name) / "archive"
        self.catalogue = Catalogue(self.disk)
        self.addCleanup(self.catalogue.db.close)
        self.exif = FakeExif()
        mock.patch.dict(collect._tools, {"exif": self.exif}).start()
        mock.patch.object(missing, "other_places", return_value=[]).start()
        mock.patch.object(survey, "other_places", return_value=[]).start()
        self.addCleanup(mock.patch.stopall)
        self.said = []

    def file(self, name, level=0.5, folder="shoot"):
        path = self.disk / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(tiny_dng(level))
        return path

    def add(self, name="a.NEF", exposure=1, **extra):
        return self.catalogue.add(name, {"Exposure2012": exposure}, [IMPORT, ("Exposure", {})],
                                  **{"taken": TAKEN, **extra})

    def run_all(self, pool=None):
        photos = survey.read_photos(self.catalogue.db)
        survey.read_history(self.catalogue.db, photos)
        wanted = collect.choose(photos, ())
        archive = A.Archive(self.place)
        try:
            archive.start_run("test")
            changed = collect.catalogue_pass(self.catalogue.db, archive, wanted)
            collect.find_daylight(wanted, archive, self.said.append)
            tasks, ready = collect.make_tasks(
                wanted, collect.catalogue_times(self.catalogue.db), archive,
                decode.SETTINGS["version"])
            done, problems, stopped = collect.file_pass(
                archive, tasks, archive.decoder(decode.stamp()), self.said.append,
                pool_maker=pool or Here, workers=2)
            rows = {r["expected"].rpartition("/")[2]: dict(r) for r in archive.db.execute(
                "SELECT i.expected, i.place, i.sha256, i.settings, f.path, f.before, f.problem, "
                "f.exif, f.opcodes, f.raw_info, f.decoder FROM images i "
                "LEFT JOIN files f ON f.sha256 = i.sha256")}
            return {"changed": changed, "tasks": len(tasks), "ready": ready, "done": done,
                    "problems": problems, "stopped": stopped, "rows": rows,
                    "listed": archive.problem_counts()}
        finally:
            archive.close()

    def command(self, cameras=()):
        """The whole command, as update.py runs it."""
        config = SimpleNamespace(archive=self.place, catalogue=self.disk / "x.lrcat",
                                 cameras=cameras)
        with mock.patch.object(collect, "load_config", return_value=config), \
                mock.patch.object(collect, "check_archive_place"), \
                mock.patch.object(collect, "open_copy", return_value=Stays(self.catalogue.db)), \
                mock.patch.object(collect, "preview_pass", return_value={}), \
                mock.patch.object(collect, "file_pass",
                                  partial(collect.file_pass, pool_maker=Here)):
            self.assertEqual(collect.collect(False, self.said.append), 0)
        archive = A.Archive(self.place)
        try:
            return {row["expected"].rpartition("/")[2]: (row["edited"], A.unpack(row["settings"]))
                    for row in archive.db.execute("SELECT * FROM images")}
        finally:
            archive.close()

    def test_a_photo_that_was_reset(self):
        db = self.catalogue.db
        for name in ("a.NEF", "b.NEF", "gone.NEF"):
            self.file(name)
            self.add(name)
        self.assertEqual({name: edited for name, (edited, _) in self.command().items()},
                         {"a.NEF": 1, "b.NEF": 1, "gone.NEF": 1})
        db.execute("UPDATE Adobe_imageDevelopSettings SET text = 's = { }', "
                   "hasDevelopAdjustmentsEx = 0 WHERE image = 1")
        db.execute("DELETE FROM Adobe_images WHERE id_local = 3")
        found = self.command()
        self.assertEqual(found["a.NEF"], (0, "s = { }"))  # no longer learned from
        self.assertEqual(found["b.NEF"][0], 1)
        self.assertEqual(found["gone.NEF"][0], 1)  # no longer in Lightroom: keeps its edit
        self.assertEqual(sum("were reset" in text for text in self.said), 1)
        self.said.clear()
        self.command()
        self.assertFalse(any("were reset" in text for text in self.said))  # known by now
        # A camera that is not chosen any more: its photos still have their edits.
        db.execute("UPDATE Adobe_imageDevelopSettings SET text = 's = { Vibrance = 9 }' "
                   "WHERE image = 2")
        self.command(cameras=("Other camera",))
        self.assertFalse(any("were reset" in text for text in self.said))

    # --- choosing

    def test_choose(self):
        self.add("edited.NEF")
        self.catalogue.add("untouched.NEF", {}, [IMPORT], marked=-1.0)
        self.catalogue.add("picture.JPG", {"Vibrance": 5}, [IMPORT], file_format="JPG")
        self.catalogue.add("partner.NEF", {}, [IMPORT], marked=-1.0)
        self.catalogue.add("partner-Enhanced-NR.DNG", {"Vibrance": 5}, [("Enhanced NR-35", {})],
                           file_format="DNG")
        self.catalogue.add("frame.DNG", {"Vibrance": 5}, [IMPORT], folder="LRTimelapse/",
                           file_format="DNG")
        photos = survey.read_photos(self.catalogue.db)
        survey.read_history(self.catalogue.db, photos)
        self.assertEqual([p.base for p in collect.choose(photos, ())],
                         ["edited", "partner", "partner-Enhanced-NR"])
        self.assertEqual(collect.choose(photos, ("Other camera",)), [])
        self.assertEqual(len(collect.choose(photos, ("Camera A",))), 3)

    def test_a_camera_read_as_a_chosen_one(self):
        def photo(number, camera):
            return mock.Mock(id=number, camera=camera, kind=CAMERA_RAW, edited=True,
                             marked_edited=False, root="D:/", folder="x/", base=str(number))

        photos = [photo(1, "NIKON Z 6"), photo(2, "NIKON Z 6_2"), photo(3, "NIKON D7200")]
        # The Z6 II is learned as the Z6, so it comes along when the Z6 is chosen.
        self.assertEqual([p.id for p in collect.choose(photos, ("NIKON Z 6",))], [1, 2])
        self.assertEqual([p.id for p in collect.choose(photos, ("NIKON Z 6_2",))], [2])
        self.assertEqual(len(collect.choose(photos, ())), 3)

    def test_test_set(self):
        def photo(number, camera, kind):
            return mock.Mock(id=number, camera=camera, kind=kind)

        photos = [photo(n, "A", CAMERA_RAW) for n in range(500)]
        photos += [photo(1000 + n, "B", DENOISED) for n in range(3)]
        chosen = collect.test_set(photos)
        self.assertEqual(len({p.id for p in chosen}), 50)
        self.assertGreaterEqual(sum(p.camera == "B" for p in chosen), 2)
        self.assertEqual([p.id for p in chosen], [p.id for p in collect.test_set(photos)])
        self.assertEqual(len(collect.test_set(photos[:7])), 7)

    # --- collecting

    def test_everything_is_stored(self):
        self.file("a.NEF")
        self.add()
        result = self.run_all()
        self.assertEqual((result["done"], result["problems"]), (1, 0))
        row = result["rows"]["a.NEF"]
        self.assertTrue((self.place / row["before"]).is_file())
        self.assertIn("Exposure2012 = 1", A.unpack(row["settings"]))
        self.assertIn("IFD0:Model", json.loads(A.unpack(row["exif"])))
        self.assertIn("as_shot", json.loads(row["raw_info"]))
        self.assertIsNotNone(row["decoder"])

    def test_dng_correction_data(self):
        self.file("a.DNG")
        self.add("a.DNG", file_format="DNG")
        row = self.run_all()["rows"]["a.DNG"]
        self.assertEqual(json.loads(A.unpack(row["opcodes"])), {"SubIFD:OpcodeList3": "0102"})

    def test_originals_are_not_touched(self):
        path = self.file("a.NEF")
        self.add()
        before = path.read_bytes(), path.stat().st_mtime_ns
        self.run_all()
        self.assertEqual((path.read_bytes(), path.stat().st_mtime_ns), before)
        self.assertEqual([p.name for p in path.parent.iterdir()], ["a.NEF"])

    def test_second_run_does_nothing(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        result = self.run_all()
        self.assertEqual((result["changed"], result["tasks"], result["ready"]), (0, 0, 1))

    def test_new_photo_only(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        self.file("b.NEF", 0.3)
        self.add("b.NEF")
        result = self.run_all()
        self.assertEqual((result["changed"], result["done"], result["ready"]), (1, 1, 1))

    def test_new_edit_does_not_read_the_file_again(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        self.catalogue.db.execute("UPDATE Adobe_imageDevelopSettings SET text = 's = { Exposure2012 = 2 }'")
        result = self.run_all()
        self.assertEqual((result["changed"], result["tasks"]), (1, 0))
        self.assertIn("= 2", A.unpack(result["rows"]["a.NEF"]["settings"]))

    def test_changed_file_is_read_again(self):
        path = self.file("a.NEF", 0.5)
        self.add()
        first = self.run_all()["rows"]["a.NEF"]["sha256"]
        self.file("a.NEF", 0.9)
        os.utime(path, (1, 1))
        result = self.run_all()
        self.assertEqual(result["done"], 1)
        self.assertNotEqual(result["rows"]["a.NEF"]["sha256"], first)

    def test_moved_file_is_recognised(self):
        path = self.file("a.NEF")
        self.add()
        first = self.run_all()["rows"]["a.NEF"]
        (self.disk / "shoot" / "RAW").mkdir()
        path.rename(self.disk / "shoot" / "RAW" / "a.NEF")
        with mock.patch.object(decode, "neutral", side_effect=AssertionError("made again")):
            result = self.run_all()
        row = result["rows"]["a.NEF"]
        self.assertEqual((result["done"], result["problems"]), (1, 0))
        self.assertEqual((row["before"], row["problem"]), (first["before"], None))
        self.assertEqual(row["sha256"], first["sha256"])
        self.assertEqual(row["place"], survey.SUBFOLDER)
        self.assertIn("/RAW/", row["path"])

    def test_lost_small_image_is_made_again(self):
        self.file("a.NEF")
        self.add()
        row = self.run_all()["rows"]["a.NEF"]
        (self.place / row["before"]).unlink()
        self.assertEqual(self.run_all()["done"], 1)
        self.assertTrue((self.place / row["before"]).is_file())

    def test_new_decoder_version_makes_images_again(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        with mock.patch.dict(decode.SETTINGS, {"version": 99}):
            self.assertEqual(self.run_all()["done"], 1)
            self.assertEqual(self.run_all()["done"], 0)

    def test_virtual_copy_shares_the_file(self):
        self.file("a.NEF")
        first = self.add()
        self.run_all()
        self.add(exposure=2, master=first)
        result = self.run_all()
        self.assertEqual(result["tasks"], 0)
        archive = A.Archive(self.place)
        self.addCleanup(archive.close)
        rows = archive.db.execute("SELECT sha256, virtual FROM images ORDER BY virtual").fetchall()
        self.assertEqual(len({r["sha256"] for r in rows}), 1)
        self.assertEqual(len(rows), 2)

    # --- when something is wrong

    def test_missing_file_is_listed_and_the_rest_goes_on(self):
        self.file("b.NEF")
        self.add("a.NEF")
        self.add("b.NEF")
        result = self.run_all()
        self.assertEqual((result["done"], result["problems"]), (2, 1))
        self.assertEqual(result["listed"], [("finding the file", "not found", 1)])
        self.assertIsNotNone(result["rows"]["a.NEF"]["settings"])
        self.assertIsNotNone(result["rows"]["b.NEF"]["before"])

    def test_found_later(self):
        self.add()
        self.assertEqual(self.run_all()["problems"], 1)
        self.file("a.NEF")
        result = self.run_all()
        self.assertEqual((result["done"], result["listed"]), (1, []))

    def test_file_with_the_same_name_must_be_the_same_photo(self):
        self.file("a.NEF", folder="shoot/RAW")
        self.exif.inside["a.nef"] = ("2019:01:01 00:00:00", "Camera A")
        self.add()
        result = self.run_all()
        self.assertEqual(result["problems"], 1)
        self.assertIsNone(result["rows"]["a.NEF"]["sha256"])

    def test_the_right_one_of_two(self):
        self.file("a.NEF", 0.2, "shoot/RAW")
        self.file("a.NEF", 0.8, "shoot/zzz")
        wrong = (self.disk / "shoot" / "RAW" / "a.NEF").as_posix()

        def everything(path):
            date = "2019:01:01 00:00:00" if path == wrong else "2025:03:01 10:00:00"
            return {"IFD0:Model": {"val": "Camera A"}, "ExifIFD:DateTimeOriginal": {"val": date}}

        self.exif.everything = everything
        self.add()
        self.assertIn("/zzz/", self.run_all()["rows"]["a.NEF"]["path"])

    def test_other_camera_is_refused(self):
        self.file("a.NEF", folder="shoot/RAW")
        self.exif.inside["a.nef"] = ("2025:03:01 10:00:00", "Camera B")
        self.add()
        self.assertEqual(self.run_all()["problems"], 1)

    def test_unreadable_raw_keeps_the_rest(self):
        (self.disk / "shoot" / "a.NEF").write_bytes(b"not a photo")
        self.add()
        result = self.run_all()
        self.assertEqual(result["problems"], 1)
        row = result["rows"]["a.NEF"]
        self.assertIsNone(row["before"])
        self.assertTrue(row["problem"])
        self.assertIsNotNone(row["exif"])
        again = self.run_all()  # not tried again, but still listed
        self.assertEqual(again["tasks"], 0)
        self.assertEqual(len(again["listed"]), 1)

    def test_unreadable_raw_that_moved_is_still_listed(self):
        path = self.disk / "shoot" / "a.NEF"
        path.write_bytes(b"not a photo")
        self.add()
        self.run_all()
        (self.disk / "shoot" / "RAW").mkdir()
        path.rename(self.disk / "shoot" / "RAW" / "a.NEF")
        self.assertEqual(len(self.run_all()["listed"]), 1)

    def test_merged_photo_has_everything_but_the_image(self):
        self.file("a-HDR.DNG")
        self.add("a-HDR.DNG", file_format="DNG")
        result = self.run_all()
        row = result["rows"]["a-HDR.DNG"]
        self.assertEqual((result["problems"], result["listed"]), (0, []))
        self.assertIsNone(row["before"])
        self.assertIsNotNone(row["exif"])
        self.assertEqual(row["problem"], collect.MERGED_NOTE)
        self.assertEqual(self.run_all()["tasks"], 0)
        (self.disk / "shoot" / "RAW").mkdir()
        (self.disk / "shoot" / "a-HDR.DNG").rename(self.disk / "shoot" / "RAW" / "a-HDR.DNG")
        self.assertEqual(self.run_all()["listed"], [])

    def test_crash_marks_only_the_guilty_file(self):
        for name in ("a.NEF", "b.NEF", "c.NEF"):
            self.file(name, {"a": 0.2, "b": 0.4, "c": 0.6}[name[0]])
            self.add(name)
        result = self.run_all(lambda workers=1: Here(crash_on=("b.nef",)))
        self.assertEqual((result["done"], result["problems"]), (3, 1))
        self.assertIsNone(result["rows"]["b.NEF"]["sha256"])
        self.assertIsNotNone(result["rows"]["a.NEF"]["before"])
        self.assertIsNotNone(result["rows"]["c.NEF"]["before"])

    def test_stopped_and_continued(self):
        for number in range(6):
            self.file(f"{number}.NEF", 0.1 + number / 10)
            self.add(f"{number}.NEF")
        first = self.run_all(lambda workers=1: Here(interrupt_after=3))
        self.assertTrue(first["stopped"])
        self.assertTrue(0 < first["done"] < 6)
        second = self.run_all()
        self.assertEqual(second["ready"], first["done"])
        self.assertEqual(second["done"], 6 - first["done"])

    def test_full_archive_drive_stops_the_run(self):
        self.file("a.NEF")
        self.add()
        with mock.patch.object(collect, "_free", return_value=1):
            with self.assertRaises(A.ArchiveError):
                self.run_all()

    def test_archive_in_a_cloud_folder_is_refused(self):
        with mock.patch.object(collect, "cloud_folders", return_value=[self.place]):
            with self.assertRaises(A.ArchiveError):
                collect.check_archive_place(self.place / "x", Path("C:/L/a.lrcat"))
        with self.assertRaises(A.ArchiveError):
            collect.check_archive_place(Path("C:/L/archive"), Path("C:/L/a.lrcat"))

    # --- the checker

    def checked(self):
        archive = A.Archive(self.place)
        try:
            tally = archive_check.Tally()
            archive_check.check_images(archive, self.catalogue.db, tally)
            archive_check.check_files(archive, self.catalogue.db, tally)
            archive_check.check_previews(archive, tally)
            archive_check.check_folder(archive, tally)
            # A flat grey picture with four tags is fine in a test.
            for expected in ("Small image is not empty",
                             "Camera information is there (100 tags or more)"):
                tally.bad.pop(expected, None)
            page = archive_check.gallery(archive)
            archive_check.summary(archive)
            return set(tally.bad), page
        finally:
            archive.close()

    def damage(self, sql):
        archive = A.Archive(self.place)
        archive.db.execute(sql)
        archive.close()

    def test_checker_finds_nothing_wrong(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        bad, page = self.checked()
        self.assertEqual(bad, set())
        self.assertEqual(page.count("data:image/jpeg"), 1)

    def test_checker_finds_damage(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        self.damage("UPDATE history SET text = x'00' WHERE position = 0")
        self.assertIn("All history steps are the same, in order", self.checked()[0])
        self.catalogue.db.execute("UPDATE Adobe_imageDevelopSettings SET text = 's = { a = 1 }'")
        self.assertIn("Edit settings are word for word the same", self.checked()[0])
        image = next((self.place / "before").rglob("*.png"))
        (image.parent / "stranger.png").write_bytes(b"x")
        self.assertIn("Every image file belongs to a photo", self.checked()[0])
        image.write_bytes(b"damaged")
        self.assertIn("Small image opens and has 16 bits", self.checked_files())
        self.catalogue.db.execute(
            "UPDATE Adobe_images SET captureTime = '1999-01-01T00:00:00', "
            "originalCaptureTime = NULL")
        self.assertIn("Date and camera in the file match the catalogue", self.checked_files())

    def test_photos_with_a_problem_are_listed_but_not_printed(self):
        self.file("a.NEF")
        self.add()
        self.add("gone.NEF")
        self.run_all()
        archive = A.Archive(self.place)
        try:
            listed = archive_check.problem_list(archive)
            printed = archive_check.summary(archive)
        finally:
            archive.close()
        self.assertEqual([row[0] for table in listed for row in table.rows], ["gone.NEF"])
        self.assertNotIn("gone", str([table.rows for table in printed]))

    def test_no_list_without_problems(self):
        self.file("a.NEF")
        self.add()
        self.run_all()
        archive = A.Archive(self.place)
        try:
            self.assertEqual(archive_check.problem_list(archive), [])
        finally:
            archive.close()

    def checked_files(self):
        archive = A.Archive(self.place)
        try:
            tally = archive_check.Tally()
            archive_check.check_files(archive, self.catalogue.db, tally)
            return set(tally.bad)
        finally:
            archive.close()

    # --- previews

    def test_previews(self):
        self.add("a.NEF")
        self.add("b.NEF")
        folder = self.disk / "Previews"
        ids = [p.file_uuid for p in survey.read_photos(self.catalogue.db)]

        def photos():
            found = survey.read_photos(self.catalogue.db)
            for number, photo in enumerate(found):
                photo.file_uuid = f"00000000-0000-4000-8000-00000000000{number}"
                photo.digest = "a" * 32
            return found

        name = folder / f"00000000-0000-4000-8000-000000000000-{'a' * 32}_860"
        name.parent.mkdir()
        name.write_bytes(b"\xff\xd8x\xff\xd9")
        archive = A.Archive(self.place)
        self.addCleanup(archive.close)
        collect.catalogue_pass(self.catalogue.db, archive, photos())
        counts = collect.preview_pass(archive, photos(), folder)
        self.assertEqual((counts["new"], counts["none"]), (1, 1))
        self.assertEqual(collect.preview_pass(archive, photos(), folder)["already stored"], 1)
        # Lightroom throws old previews away. Ours must stay, marked as old if needed.
        name.unlink()
        changed = photos()
        changed[0].digest = "b" * 32
        self.assertEqual(collect.preview_pass(archive, changed, folder)["kept"], 1)
        row = archive.db.execute("SELECT after, after_current FROM images "
                                 "WHERE after IS NOT NULL").fetchone()
        self.assertTrue((archive.folder / row["after"]).is_file())
        self.assertEqual(row["after_current"], 0)
        self.assertEqual(len(ids), 2)

    # --- catalogue details

    def test_details(self):
        image = self.add()
        db = self.catalogue.db
        db.executescript("""
            INSERT INTO AgLibraryKeyword VALUES (1, NULL, NULL), (2, 'places', 1), (3, 'field', 2);
            INSERT INTO AgLibraryCollection VALUES (7, 'best', NULL);
            UPDATE Adobe_images SET rating = 4;
        """)
        db.execute("INSERT INTO AgLibraryKeywordImage VALUES (?, 3)", (image,))
        db.execute("INSERT INTO AgLibraryCollectionImage VALUES (?, 7)", (image,))
        photo, = survey.read_photos(db)
        row, history = catalogue_rows.record(db, catalogue_rows.Details(db, [photo]), photo)
        details = json.loads(A.unpack(row["metadata"]))
        self.assertEqual(details["keywords"], ["places / field"])
        self.assertEqual(details["collections"], ["best"])
        self.assertEqual(details["names"]["cameraModel"], "Camera A")
        self.assertEqual(details["tables"]["Adobe_images"][0]["rating"], 4)
        self.assertEqual(A.unpack(row["before_settings"]), "s = { before = 1 }")
        self.assertEqual(row["xmp"], b"xmp")
        self.assertEqual(len(history), 2)
        self.assertEqual(catalogue_rows.plain(b"x"), {"base64": base64.b64encode(b"x").decode()})
        # A new rating is news. The same photo again is not.
        same, _ = catalogue_rows.record(db, catalogue_rows.Details(db, [photo]), photo)
        self.assertEqual(same["fingerprint"], row["fingerprint"])
        db.execute("UPDATE Adobe_images SET rating = 5")
        other, _ = catalogue_rows.record(db, catalogue_rows.Details(db, [photo]), photo)
        self.assertNotEqual(other["fingerprint"], row["fingerprint"])

    def test_duration(self):
        self.assertEqual(collect.duration(10), "less than a minute")
        self.assertEqual(collect.duration(600), "10 min")
        self.assertEqual(collect.duration(7500), "2 h 05 min")


if __name__ == "__main__":
    unittest.main()
