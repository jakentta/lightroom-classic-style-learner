"""The checks and the report."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageCms

from style_learner import measure, measure_check
from style_learner.archive import Archive, pack
from style_learner.archive_check import Tally
from style_learner.measures import balance, cameras
from style_learner.measures.names import describe
from style_learner.survey import CAMERA_RAW, DENOISED
from tests.test_measure import Here, add


class Numbers(unittest.TestCase):
    def test_match(self):
        a = np.arange(100.0)
        self.assertAlmostEqual(measure_check.match(a, a**3), 1)
        self.assertAlmostEqual(measure_check.match(a, -a), -1)
        b = np.random.default_rng(1).permutation(a)
        self.assertLess(abs(measure_check.match(a, b)), 0.3)
        a[50:] = np.nan
        self.assertAlmostEqual(measure_check.match(a, np.arange(100.0)), 1)
        self.assertTrue(np.isnan(measure_check.match(a[:5], a[:5])))
        self.assertTrue(np.isnan(measure_check.match(np.ones(50), np.arange(50.0))))

    def test_number(self):
        self.assertEqual(measure_check.number(1.25, 1, True), "+1.2")
        self.assertEqual(measure_check.number(None), "-")
        self.assertEqual(measure_check.number(float("nan")), "-")


class Pictures(unittest.TestCase):
    def test_adobe_rgb_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.jpg"
            picture = Image.new("RGB", (64, 64), (118, 118, 118))
            picture.save(path, quality=95)
            self.assertIsNone(measure_check.look(path))  # unknown colours
            srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            picture.save(path, quality=95, icc_profile=srgb)
            self.assertIsNone(measure_check.look(path))
            with mock.patch.object(ImageCms, "getProfileDescription",
                                   return_value="Adobe RGB (1998)\n"):
                found = measure_check.look(path)
        self.assertAlmostEqual(found["middle"], np.log2((118 / 255) ** 2.2), delta=0.05)
        self.assertAlmostEqual(found["strength"], 0, delta=0.01)
        self.assertAlmostEqual(found["cast_red"], 0, delta=0.01)

    def test_coloured_picture(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.jpg"
            srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            Image.new("RGB", (64, 64), (180, 70, 60)).save(path, quality=95, icc_profile=srgb)
            with mock.patch.object(ImageCms, "getProfileDescription",
                                   return_value="Adobe RGB (1998)"):
                found = measure_check.look(path)
        self.assertGreater(found["cast_red"], 0.15)
        self.assertGreater(found["cast_yellow"], 0.03)
        self.assertGreater(found["red"], 0.5)  # how much red there is
        self.assertLess(found["yellow"], 0.05)


class Report(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def photo(self, number, kind=CAMERA_RAW, name=None, settings="", edited=1):
        sha = add(self.folder, number)
        archive = Archive(self.folder)
        archive.db.execute(
            "UPDATE images SET camera = 'NIKON Z 6', kind = ?, edited = ?, virtual = 0, "
            "expected = ?, settings = ?, before_settings = ? WHERE sha256 = ?",
            (kind, edited, f"C:\\x\\{name or number}.NEF", pack("s = {" + settings + "}"),
             pack("s = {}"), sha))
        archive.close()
        return sha

    def measured(self):
        index, results = measure.open_index(self.folder), measure.open_results(self.folder)
        measure.run(self.folder, results, measure.to_do(index, results), say=lambda _: None,
                    workers=1, pool_maker=Here)
        self.addCleanup(index.close)
        self.addCleanup(results.close)
        return index, results, measure.load(self.folder)

    def as_shot(self):
        camera = cameras.CAMERAS["NIKON Z 6"]
        return balance.temperature(
            balance.white_point((0.5, 1, 2 / 3), camera, np.eye(3)))

    def test_as_shot_check(self):
        kelvin, tint = self.as_shot()
        right = f'WhiteBalance = "As Shot", Temperature = {round(kelvin / 50) * 50}, '
        self.photo(1, settings=right + f"Tint = {round(tint)}")
        self.photo(2, settings=right + f"Tint = {round(tint) + 3}")
        self.photo(3, settings='WhiteBalance = "Custom", Temperature = 9000, Tint = 50')
        self.photo(4, settings=right.replace("s = ", "") + 'CameraProfile = "Embedded", Tint = 90')
        index, _, table = self.measured()
        tally = Tally()
        measure_check.check_balance(measure_check.Edits(index, table), tally)
        self.assertEqual(tally.good["As-shot Temperature is what Lightroom shows"], 2)
        self.assertEqual(tally.good["As-shot Tint is what Lightroom shows"], 1)
        self.assertEqual(tally.bad["As-shot Tint is what Lightroom shows"], 1)

    def test_pairs(self):
        self.photo(1, name="DSC_1")
        self.photo(2, name="dsc_1-Enhanced-NR", kind=DENOISED)
        self.photo(3, name="DSC_2-Enhanced-NR", kind=DENOISED)
        index, _, table = self.measured()
        edits = measure_check.Edits(index, table)
        found = measure_check.pairs(edits)
        self.assertEqual(len(found), 1)
        self.assertEqual([edits.kind[i] for i in found[0]], [CAMERA_RAW, DENOISED])
        self.assertEqual(edits.own.sum(), 1)  # denoised copies do not count twice

    def test_wrong_order_is_noticed(self):
        self.photo(1)
        _, _, table = self.measured()
        tally = Tally()
        measure_check.check_sense(table, tally)
        self.assertFalse(tally.bad)
        table.numbers[0, table.column["tone.p50"]] = 5
        table.numbers[0, table.column["colour.grey_share"]] = 2
        measure_check.check_sense(table, tally)
        self.assertEqual(len(tally.bad), 2)

    def test_every_measurement_has_a_name(self):
        self.photo(1)
        _, _, table = self.measured()
        self.assertEqual([n for n in table.names if describe(n) == n], [])
        names = [describe(n) for n in table.names]
        self.assertEqual(len(set(names)), len(names))

    def test_whole_report(self):
        for number in range(1, 9):
            self.photo(number, settings="Exposure2012 = 0.5, CropAngle = -1.2")
        self.measured()
        said = io.StringIO()
        with mock.patch.object(measure_check, "REPORTS", self.folder):
            measure_check.check(self.folder, "report", lambda text: print(text, file=said))
        page = (self.folder / "report.html").read_text(encoding="utf-8")
        self.assertIn("1.NEF", page)  # names are in the local page only
        self.assertNotIn("NEF", said.getvalue())
        self.assertNotIn("C:\\x", said.getvalue())
        self.assertIn("+1.2 degrees", page)

    def test_nothing_measured(self):
        self.photo(1)
        measure.open_results(self.folder).close()
        with self.assertRaises(measure.ArchiveError):
            measure_check.check(self.folder, "report", lambda _: None)


if __name__ == "__main__":
    unittest.main()
