"""Finding missing photos, on made-up folders."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from style_learner import missing as m
from style_learner.survey import CAMERA_RAW, Photo

TIME = "2025-03-01T10:00:00"


class MissingTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.disk = Path(holder.name)
        self.main = self.disk / "main"
        self.other = self.disk / "other"
        for place in (self.main, self.other):
            (place / "shoot").mkdir(parents=True)
        self.tags = {}
        self.number = 0
        self.places = []
        mock.patch.object(m, "other_places", side_effect=lambda root: self.places).start()
        self.addCleanup(mock.patch.stopall)

    def photo(self, base="a", folder="shoot/", root=None, **extra):
        self.number += 1
        return Photo(
            id=self.number, kind=CAMERA_RAW, extension="NEF", camera="NIKON Z 6", year="2025",
            taken=TIME, root=(root or self.main.as_posix() + "/"), folder=folder, base=base,
            marked_edited=True, settings={}, **{"virtual": False, "connected": True, **extra},
        )

    def file(self, path, date="2025:03:01 10:00:00", model="NIKON Z 6"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"raw")
        self.tags[path.as_posix().lower()] = {"DateTimeOriginal": date, "Model": model}
        return path.as_posix()

    def find(self, *photos, times=None, drives=()):
        times = times or {photo.id: {TIME} for photo in photos}
        return m.find(
            list(photos), times, list(drives), say=lambda text: None,
            read=lambda paths: {p.lower(): self.tags.get(p.lower(), {}) for p in paths},
        )

    def test_in_place_is_not_listed(self):
        self.file(self.main / "shoot" / "A.nef")
        self.assertEqual(self.find(self.photo("a")), [])

    def test_virtual_copy_is_not_listed_twice(self):
        self.assertEqual(self.find(self.photo("a", virtual=True)), [])

    def test_one_folder_lower(self):
        path = self.file(self.main / "shoot" / "RAW" / "a.NEF")
        item, = self.find(self.photo("a"))
        self.assertEqual((item.path, item.checked), (path, True))

    def test_the_right_one_of_two_with_the_same_name(self):
        self.file(self.main / "shoot" / "one" / "a.NEF", date="2019:01:01 00:00:00")
        right = self.file(self.main / "shoot" / "two" / "a.NEF")
        item, = self.find(self.photo("a"))
        self.assertEqual((item.path, item.checked), (right, True))

    def test_other_camera_is_not_accepted(self):
        self.file(self.main / "shoot" / "one" / "a.NEF", model="NIKON D7200")
        self.file(self.main / "shoot" / "two" / "a.NEF", date="2019:01:01 00:00:00")
        item, = self.find(self.photo("a"))
        self.assertEqual((item.path, item.checked), ("", False))

    def test_single_match_without_a_date_is_marked_unconfirmed(self):
        path = self.file(self.main / "shoot" / "RAW" / "a.NEF", date="")
        item, = self.find(self.photo("a"))
        self.assertEqual((item.path, item.checked), (path, False))

    def test_time_changed_in_lightroom(self):
        self.file(self.main / "shoot" / "RAW" / "a.NEF")
        photo = self.photo("a")
        item, = self.find(photo, times={photo.id: {"2025-03-01T21:00:00", TIME}})
        self.assertTrue(item.checked)

    def test_nearby_wins_over_another_drive(self):
        near = self.file(self.main / "shoot" / "RAW" / "a.NEF")
        self.file(self.other / "shoot" / "a.NEF")
        self.places = [self.other.as_posix() + "/"]
        item, = self.find(self.photo("a"))
        self.assertEqual(item.path, near)

    def test_far_away_on_the_drive(self):
        path = self.file(self.main / "somewhere" / "deep" / "down" / "a.NEF")
        item, = self.find(self.photo("a"), drives=[self.main.as_posix()])
        self.assertEqual((item.path, item.checked), (path, True))

    def test_program_folders_are_skipped(self):
        self.file(self.main / "Windows" / "a.NEF")
        self.file(self.main / "X Previews.lrdata" / "a.NEF")
        item, = self.find(self.photo("a"), drives=[self.main.as_posix()])
        self.assertEqual(item.path, "")

    def test_not_found(self):
        item, = self.find(self.photo("a"))
        self.assertEqual((item.path, item.checked), ("", False))

    def test_nothing_is_changed_on_disk(self):
        self.file(self.main / "shoot" / "RAW" / "a.NEF")
        before = sorted((p, p.stat().st_mtime_ns) for p in self.disk.rglob("*"))
        self.find(self.photo("a"), drives=[self.disk.as_posix()])
        self.assertEqual(sorted((p, p.stat().st_mtime_ns) for p in self.disk.rglob("*")), before)

    def test_report_groups(self):
        self.places = [self.other.as_posix() + "/"]
        self.file(self.other / "shoot" / "gone1.NEF")
        self.file(self.other / "shoot" / "gone2.NEF")
        self.file(self.main / "day" / "RAW" / "moved.NEF")
        missing = self.find(
            self.photo("gone1", root="Q:/Photos/", connected=False),
            self.photo("gone2", root="Q:/Photos/", connected=False),
            self.photo("moved", folder="day/"),
            self.photo("lost"),
        )
        tables = {table.title: table for table in m.tables(missing)}
        whole, = tables["Step 1: folders on a drive that is not connected"].rows
        self.assertEqual(whole[0], "Q:\\Photos\\shoot")
        self.assertEqual(whole[1], m.show((self.other / "shoot").as_posix()))
        self.assertEqual(whole[2:], [2, 2, 2])
        single, = tables["Step 2: folders whose files were moved"].rows
        self.assertEqual(single[2:], [1, 1, 1])
        self.assertTrue(single[1].endswith("day\\RAW"))
        lost, = tables["Not found on any connected drive"].rows
        self.assertEqual(lost[1:], [1, 1, "yes"])
        counts = dict(tables["Summary"].rows)
        self.assertEqual(counts["Not where Lightroom expects them"], 4)
        self.assertEqual(counts["Not found anywhere"], 1)

        target = self.disk / "out" / "list.csv"
        m.write_list(target, missing)
        with target.open(encoding="utf-8-sig", newline="") as file:
            self.assertEqual(len(list(csv.reader(file))), 5)

    def test_nothing_missing(self):
        self.assertEqual(len(m.tables([])), 1)


if __name__ == "__main__":
    unittest.main()
