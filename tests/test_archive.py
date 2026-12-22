"""The pieces of collecting: image making, ExifTool, previews and the archive."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from style_learner import archive as A
from style_learner import decode, exiftool, lens
from style_learner import previews as P
from style_learner.check_setup import find_exiftool
from tests.tiny_dng import tiny_dng


class Folder(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)


class NeutralImage(unittest.TestCase):
    BALANCE = [2.0, 1.0, 1.5, 0.0]

    def middle(self, level, **extra):
        image = decode.neutral(tiny_dng(level, **extra), self.BALANCE).image
        return image[image.shape[0] // 2, image.shape[1] // 2].astype(float)

    def test_brightness_is_never_stretched(self):
        # Half the light must give half the number, also for a dark photo.
        bright, half, dark = self.middle(0.8), self.middle(0.4), self.middle(0.05)
        np.testing.assert_allclose(half / bright, 0.5, rtol=0.01)
        np.testing.assert_allclose(dark / bright, 0.0625, rtol=0.05)

    def test_fixed_white_balance_is_used(self):
        red, green, blue = self.middle(0.4)
        self.assertAlmostEqual(red / green, 2.0, delta=0.02)
        self.assertAlmostEqual(blue / green, 1.5, delta=0.02)

    def test_as_shot_white_balance_does_not_matter(self):
        a = self.middle(0.4, neutral=(0.5, 1.0, 0.6))
        b = self.middle(0.4, neutral=(0.9, 1.0, 0.3))
        np.testing.assert_allclose(a, b, rtol=0.001)

    def test_highlights_are_kept(self):
        # At full brightness only the strongest channel reaches the top.
        red, green, blue = self.middle(1.0)
        self.assertAlmostEqual(green / 65535, 0.5, delta=0.01)
        self.assertAlmostEqual(blue / 65535, 0.75, delta=0.01)

    def test_information_is_stored(self):
        info = decode.neutral(tiny_dng(), self.BALANCE).info
        self.assertEqual(info["applied"], [1.0, 0.5, 0.75])
        self.assertEqual(info["white"], 4096)
        self.assertAlmostEqual(info["as_shot"][0] / info["as_shot"][1], 2.0, delta=0.01)
        json.dumps(info)

    def test_size(self):
        image = decode.neutral(tiny_dng(width=4000, height=3000), self.BALANCE).image
        self.assertEqual(image.shape, (768, 1024, 3))
        self.assertEqual(image.dtype, np.uint16)

    def test_turned_photo_stands_up(self):
        image = decode.neutral(tiny_dng(orientation=6), self.BALANCE).image
        self.assertGreater(image.shape[0], image.shape[1])

    def test_not_a_photo(self):
        with self.assertRaises(Exception):
            decode.neutral(b"nothing", self.BALANCE)

    def test_packing_loses_nothing(self):
        image = np.random.default_rng(1).integers(0, 65536, (20, 30, 3), np.uint16)
        np.testing.assert_array_equal(decode.from_png(decode.to_png(image)), image)

    def test_viewable(self):
        result = decode.neutral(tiny_dng(0.3), self.BALANCE)
        picture = decode.viewable(result.image, result.info)
        self.assertEqual(picture.dtype, np.uint8)
        self.assertTrue(0 < picture.mean() < 255)


@unittest.skipUnless(find_exiftool(), "needs ExifTool")
class RealExifTool(Folder):
    def test_correction_data_comes_as_numbers_not_names(self):
        # One correction: lens distortion (1), DNG 1.3, no flags, 4 bytes of data.
        data = struct.pack(">IIIII", 1, 1, 0x01030000, 0, 4) + b"\x01\x02\x03\x04"
        path = self.folder / "a.dng"
        path.write_bytes(tiny_dng(opcodes=data))
        tool = exiftool.ExifTool()
        self.addCleanup(tool.close)
        self.assertEqual(list(tool.opcodes(str(path)).values()), [data])

    def test_reads_and_goes_on_after_a_bad_file(self):
        good = self.folder / "ä photo #1.dng"
        good.write_bytes(tiny_dng())
        bad = self.folder / "bad.dng"
        bad.write_bytes(b"nothing")
        before = good.read_bytes()
        tool = exiftool.ExifTool()
        try:
            dump = tool.everything(str(good))
            self.assertEqual(exiftool.value(dump, "Model"), "Tiny One")
            with self.assertRaises(exiftool.ExifToolError):
                tool.everything(str(self.folder / "missing.dng"))
            tool.everything(str(bad))  # no details, but no crash
            self.assertEqual(exiftool.value(tool.everything(str(good)), "Make"), "Tiny")
            self.assertEqual(tool.opcodes(str(good)), {})
            with self.assertRaisesRegex(exiftool.ExifToolError, "line break"):
                tool.everything("a\n-delete_original!\nb")
            # It starts again by itself if it was closed.
            tool._process.kill()
            tool._process.wait()
            self.assertEqual(exiftool.value(tool.everything(str(good)), "Make"), "Tiny")
        finally:
            tool.close()
        self.assertEqual(good.read_bytes(), before)


class Tags(unittest.TestCase):
    DUMP = {
        "SourceFile": "x",
        "IFD0:Model": {"desc": "Model", "val": "NIKON Z 6", "num": "NIKON Z 6"},
        "ExifIFD:FocalLength": {"val": "70.0 mm", "num": 70},
        "XMP:Copy1:Model": {"val": "Other"},
        "ExifIFD:Empty": {"val": ""},
    }

    def test_values(self):
        self.assertEqual(exiftool.values(self.DUMP, "Model"), ["NIKON Z 6", "Other"])
        self.assertEqual(exiftool.value(self.DUMP, "Nothing", "Empty", "Model"), "NIKON Z 6")
        self.assertEqual(exiftool.value(self.DUMP, "Nothing"), "")

    def test_number(self):
        self.assertEqual(exiftool.plain_number(self.DUMP, "FocalLength"), 70.0)
        self.assertIsNone(exiftool.plain_number(self.DUMP, "Model"))

    def test_unknown_camera_gets_no_lens(self):
        result = lens.describe({"IFD0:Make": "DJI", "IFD0:Model": "FC8482",
                                "ExifIFD:LensModel": {"val": "x"}})
        self.assertIsNone(result["lens"])

    def test_maker_spelled_differently(self):
        camera = lens.find_camera("OLYMPUS CORPORATION", "E-M1MarkII")
        self.assertEqual(camera.model, "E-M1MarkII")
        self.assertIsNone(lens.find_camera("OLYMPUS CORPORATION", "E-M1MarkXX"))
        self.assertIsNone(lens.find_camera("DJI", "E-M1MarkII"))
        self.assertIsNone(lens.find_camera("", ""))

    def test_known_camera(self):
        result = lens.describe({
            "IFD0:Make": "NIKON CORPORATION", "IFD0:Model": "NIKON Z 6",
            "ExifIFD:LensModel": {"val": "NIKKOR Z 24-70mm f/4 S"},
            "ExifIFD:FocalLength": {"val": "24.0 mm", "num": 24}})
        self.assertIn("24-70", result["lens"]["model"])
        self.assertIn("terms", result["distortion"])


class Previews(Folder):
    ID = "0A1B2C3D-0000-4000-8000-00000000ABCD"
    NOW, OLD = "a" * 32, "b" * 32

    def add(self, digest, size, uuid=ID):
        path = self.folder / "0" / "0A1B" / f"{uuid}-{digest}_{size}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\xff\xd8jpeg\xff\xd9")

    def chosen(self, digest=NOW):
        return P.choose(P.index(self.folder).get(self.ID, []), digest)

    def test_current_edit_wins_over_a_bigger_old_one(self):
        self.add(self.OLD, 2048)
        self.add(self.NOW, 320)
        self.assertEqual((self.chosen().size, self.chosen().current), (320, True))

    def test_not_bigger_than_needed(self):
        for size in (320, 860, 1720, 3440):
            self.add(self.NOW, size)
        self.assertEqual(self.chosen().size, 860)

    def test_old_edit_is_marked(self):
        self.add(self.OLD, 860)
        self.assertFalse(self.chosen().current)

    def test_none_and_other_files(self):
        (self.folder / "previews.db").write_bytes(b"x")
        self.assertIsNone(self.chosen())
        self.assertEqual(P.index(self.folder), {})

    def test_half_written(self):
        path = self.folder / "x"
        path.write_bytes(b"\xff\xd8half")
        self.assertIsNone(P.read_whole(str(path)))
        self.assertIsNone(P.read_whole(str(self.folder / "missing")))

    def test_folder_name(self):
        self.assertEqual(
            P.previews_folder(Path("C:/L/My Cat.lrcat")), Path("C:/L/My Cat Previews.lrdata"))


class ArchiveTest(Folder):
    def setUp(self):
        super().setUp()
        self.archive = A.Archive(self.folder / "archive")
        self.addCleanup(lambda: self.archive.close())

    def image(self, uuid="ONE", **extra):
        return {"uuid": uuid, "settings": A.pack("s = { }"), "fingerprint": "f", **extra}

    STEP = ("step", "Exposure", "+1", "+1", 1.0, "d", b"blob")

    def test_new_settings_keep_what_is_known_about_the_file(self):
        self.archive.put_image(self.image(), [self.STEP])
        self.archive.put_file({"sha256": "abc", "path": "p", "size": 1, "mtime_ns": 2,
                               "decoder_version": 1})
        self.archive.link(["ONE"], "abc", "in place")
        self.archive.put_preview("ONE", b"jpeg", "digest", 860, True)
        self.archive.put_image(self.image(settings=A.pack("new")), [self.STEP, self.STEP])
        row = self.archive.db.execute("SELECT * FROM images").fetchone()
        self.assertEqual((row["sha256"], row["after_size"]), ("abc", 860))
        self.assertEqual(A.unpack(row["settings"]), "new")
        self.assertEqual(row["history_count"], 2)
        self.assertEqual(self.archive.db.execute("SELECT count(*) FROM history").fetchone()[0], 2)
        self.assertTrue((self.archive.folder / row["after"]).is_file())

    def test_text_comes_back_word_for_word(self):
        text = 's = { a = "ä \\"x\\"",\r\n b = 1 }  '
        self.assertEqual(A.unpack(A.pack(text)), text)
        self.assertIsNone(A.unpack(A.pack(None)))

    def test_problem_is_removed_when_solved(self):
        self.archive.start_run("x")
        self.archive.problem(["ONE", "TWO"], "stage", "message")
        self.archive.solved(["ONE"])
        self.assertEqual(self.archive.problem_counts(), [("stage", "message", 1)])

    def test_daylight_never_changes_once_set(self):
        self.archive.set_daylight("A", [2, 1, 1.5])
        self.archive.set_daylight("A", [9, 9, 9])
        self.assertEqual(self.archive.daylight(), {"A": [2, 1, 1.5]})

    def test_decoder_is_stored_once(self):
        first = self.archive.decoder({"a": 1, "b": 2})
        self.assertEqual(self.archive.decoder({"b": 2, "a": 1}), first)
        self.assertNotEqual(self.archive.decoder({"a": 2}), first)

    def test_other_version_is_refused(self):
        self.archive.db.execute("UPDATE meta SET value = '99'")
        self.archive.db.commit()
        with self.assertRaises(A.ArchiveError):
            A.Archive(self.folder / "archive")

    def test_half_written_file_never_counts(self):
        target = self.folder / "x" / "y.png"
        A.write_file(target, b"good")
        with self.assertRaises(TypeError):
            A.write_file(target, None)
        # The power goes off just before the new file would take its place.
        with mock.patch.object(A.os, "replace", side_effect=OSError("stopped")):
            with self.assertRaises(OSError):
                A.write_file(target, b"new")
        self.assertEqual(target.read_bytes(), b"good")
        self.assertEqual([p.name for p in target.parent.iterdir()], ["y.png"])


if __name__ == "__main__":
    unittest.main()
