"""The XMP files, and the test of what Lightroom does with them."""

import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

import numpy as np

from style_learner import xmp
from style_learner.survey import PLACEHOLDER

CRS = "{" + xmp.CRS + "}"
RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"


def read(text):
    """Settings in an XMP file, as plain text."""
    return next(ET.fromstring(text).iter(f"{RDF}Description"))


class Writing(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)
        self.photo = self.folder / "Ääkkönen (1).NEF"
        self.photo.write_bytes(b"raw")

    def test_numbers(self):
        for key, value, text in (
                ("Exposure2012", 0.5, "+0.50"), ("Exposure2012", -1.239, "-1.24"),
                ("Exposure2012", 0, "0"), ("Exposure2012", -0.001, "0"),
                ("Vibrance", 7.4, "+7"), ("Vibrance", np.float64(-7), "-7"),
                ("Temperature", 5050, "5050"), ("SharpenRadius", 1, "1.0"),
                ("CropTop", 0.0378181818, "0.037818"), ("CropAngle", -1.5, "-1.5"),
                ("AutoTone", True, "True"), ("CameraProfile", "Camera Vivid", "Camera Vivid"),
                ("Vibrance", PLACEHOLDER, "-999999")):
            self.assertEqual(xmp.value_text(key, value), text)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                xmp.value_text("Vibrance", bad)

    def test_whole_file(self):
        path = xmp.write(self.photo, {
            "Version": "19.0.1", "Exposure2012": 0.5, "CameraProfile": "A & \"B\" <C>",
            "ToneCurvePV2012": [0, 0, 128, 140, 255, 255],
            "Look": {"Name": "Adobe Color", "Amount": 1, "SupportsAmount": False,
                     "Group": {"x": "Profiles"}, "UUID": "B9",
                     "Parameters": {"CameraProfile": "Adobe Standard", "ToneCurveName2012": "",
                                    "ToneCurvePV2012": [0, 0, 22, 16, 255, 255],
                                    "ToneCurvePV2012Red": []}}})
        self.assertEqual(path.name, "Ääkkönen (1).xmp")
        found = read(path.read_text(encoding="utf-8"))
        self.assertEqual(found.get(f"{CRS}Exposure2012"), "+0.50")
        self.assertEqual(found.get(f"{CRS}CameraProfile"), "A & \"B\" <C>")
        self.assertEqual(found.get(f"{CRS}HasSettings"), "True")
        self.assertEqual(found.get("{http://ns.adobe.com/photoshop/1.0/}SidecarForExtension"),
                         "NEF")
        points = [e.text for e in found.find(f"{CRS}ToneCurvePV2012").iter(f"{RDF}li")]
        self.assertEqual(points, ["0, 0", "128, 140", "255, 255"])
        look = found.find(f"{CRS}Look/{RDF}Description")
        self.assertEqual(look.get(f"{CRS}Name"), "Adobe Color")
        self.assertEqual(look.get(f"{CRS}SupportsAmount"), "false")
        self.assertEqual(look.find(f"{CRS}Group").find(f".//{RDF}li").text, "Profiles")
        inside = look.find(f"{CRS}Parameters/{RDF}Description")
        self.assertEqual(inside.get(f"{CRS}CameraProfile"), "Adobe Standard")
        self.assertIsNone(inside.get(f"{CRS}ToneCurveName2012"))
        self.assertEqual(len(inside.findall(f"{CRS}ToneCurvePV2012")), 1)
        self.assertEqual(inside.findall(f"{CRS}ToneCurvePV2012Red"), [])
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()),
                         ["Ääkkönen (1).NEF", "Ääkkönen (1).xmp"])
        self.assertEqual(self.photo.read_bytes(), b"raw")

    def test_never_overwrites(self):
        for name in ("Ääkkönen (1).xmp", "ÄÄKKÖNEN (1).XMP", "Ääkkönen (1).NEF.xmp"):
            old = self.folder / name
            old.write_text("mine", encoding="utf-8")
            with self.assertRaises(xmp.XmpExists):
                xmp.write(self.photo, {"Vibrance": 1})
            self.assertEqual(old.read_text(encoding="utf-8"), "mine")
            old.unlink()
        self.assertEqual(len(list(self.folder.iterdir())), 1)

    def test_appears_while_writing(self):
        target = xmp.beside(self.photo)
        real = xmp.os.rename

        def rename(a, b):
            target.write_text("somebody else", encoding="utf-8")
            real(a, b)

        with mock.patch.object(xmp.os, "rename", rename), self.assertRaises(xmp.XmpExists):
            xmp.write(self.photo, {"Vibrance": 1})
        self.assertEqual(target.read_text(encoding="utf-8"), "somebody else")
        self.assertEqual(len(list(self.folder.iterdir())), 2)  # nothing half-made is left

    def test_stopped_while_writing(self):
        with mock.patch.object(xmp.os, "rename", side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            xmp.write(self.photo, {"Vibrance": 1})
        self.assertEqual([p.name for p in self.folder.iterdir()], [self.photo.name])


class Crop(unittest.TestCase):
    def corners(self, crop, width, height):
        """All four corners of the turned frame, in pixels."""
        turn = math.radians(crop["CropAngle"])
        a = np.array([crop["CropLeft"] * width, crop["CropTop"] * height])
        c = np.array([crop["CropRight"] * width, crop["CropBottom"] * height])
        middle, half = (a + c) / 2, (c - a) / 2
        x = np.array([math.cos(turn), math.sin(turn)])
        y = np.array([-math.sin(turn), math.cos(turn)])
        w, h = half @ x, half @ y
        return [middle + i * w * x + j * h * y for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], \
            2 * w, 2 * h

    def test_like_lightroom(self):
        # A crop of 1.54 degrees as Lightroom stores it, for a 3:2 photo.
        found = xmp.crop(-1.54, 6048, 4024)
        self.assertEqual(found["CropAngle"], 1.54)
        corners, w, h = self.corners(found, 6048, 4024)
        self.assertAlmostEqual(w / h, 6048 / 4024, 6)

    def test_stays_inside_and_touches_the_edge(self):
        for width, height in ((6000, 4000), (4000, 6000), (5184, 3888)):
            for angle in (-5, -1, 0.3, 4):
                corners, w, h = self.corners(xmp.crop(angle, width, height), width, height)
                for x, y in corners:
                    self.assertTrue(-0.01 <= x <= width + 0.01 and -0.01 <= y <= height + 0.01)
                self.assertLess(min(min(y, height - y, x, width - x) for x, y in corners), 0.01)
                self.assertAlmostEqual(w / h, width / height, 6)

    def test_frame_of_the_camera(self):
        # A 3:2 photo in a 4:3 file has room above and below, so only the sides limit it.
        frame = (0, 1 / 18, 1, 17 / 18)
        corners, w, h = self.corners(xmp.crop(2, 5184, 3888, frame), 5184, 3888)
        self.assertAlmostEqual(w / h, 1.5, 6)
        self.assertLess(min(min(x, 5184 - x) for x, y in corners), 0.01)
        self.assertGreater(min(min(y, 3888 - y) for x, y in corners), 10)
        # A small frame in the middle keeps its size.
        small = xmp.crop(2, 6000, 4000, (0.3, 0.3, 0.7, 0.7))
        _, w, h = self.corners(small, 6000, 4000)
        self.assertAlmostEqual(w, 2400, 3)
        self.assertAlmostEqual(h, 1600, 3)

    def test_direction(self):
        # Lightroom shows plus, stores minus, and then the top left corner goes up.
        plus, minus = xmp.crop(2, 6000, 4000), xmp.crop(-2, 6000, 4000)
        self.assertEqual(plus["CropAngle"], -2)
        self.assertAlmostEqual(plus["CropTop"], 1 - plus["CropBottom"])
        self.assertGreater(plus["CropTop"], minus["CropTop"])
        self.assertLess(plus["CropLeft"], minus["CropLeft"])

    def test_not_turned(self):
        found = xmp.crop(0, 6000, 4000)
        self.assertEqual([found[k] for k in ("CropLeft", "CropTop", "CropRight", "CropBottom")],
                         [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
