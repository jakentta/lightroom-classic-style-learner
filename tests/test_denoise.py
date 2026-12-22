"""AI Denoise in an XMP file, and your rules for noisy photos."""

import tempfile
import unittest
import zlib
from pathlib import Path


from style_learner import defaults, denoise, xmp
from style_learner.config import Config
from tests.test_xmp import CRS, RDF, read

# Written by Lightroom Classic 16 for Denoise 35 (Save Metadata to File).
LIGHTROOM_DIGEST = "AC6D260B8D433082CC2362B362862456"


class Settings(unittest.TestCase):
    def test_same_as_lightroom(self):
        digest, text = denoise.table(35)
        self.assertEqual(digest, LIGHTROOM_DIGEST)
        self.assertTrue(text.startswith("T5000pY/cq'KcVfG'+7/!ZTkTQ-YQK3Szw9'|!5("))
        self.assertEqual(len(text), 385)

    def test_amount(self):
        for amount in (0, 7, 35, 100):
            digest, text = denoise.table(amount)
            self.assertEqual(denoise.amount_of(text), amount)
            self.assertEqual(len(digest), 32)
        self.assertNotEqual(denoise.table(35)[0], denoise.table(36)[0])

    def test_code(self):
        for data in (b"", b"a", b"ab", b"abc", b"abcd", bytes(range(256)), b"\xff" * 9):
            text = denoise.encode(data)
            self.assertTrue(set(text) <= set(denoise.ALPHABET))
            self.assertEqual(denoise.decode(text), data)

    def test_packed(self):
        _, text = denoise.table(35)
        data = denoise.decode(text)
        inside = zlib.decompress(data[4:])
        self.assertEqual(int.from_bytes(data[:4], "little"), len(inside))
        self.assertIn(b'crs:DenoiseLumaAmount="35"', inside)

    def test_settings(self):
        found = denoise.settings(35, 6064, 4040, (8, 8, 4032, 6056))
        one = found["FilterList"][0]
        self.assertEqual(found["AllowFilters"], 1)
        self.assertEqual(found[f"Table_{LIGHTROOM_DIGEST}"], denoise.table(35)[1])
        self.assertEqual(one["CompressedSettings"], LIGHTROOM_DIGEST)
        self.assertEqual((one["SrcBoundsBottom"], one["SrcBoundsRight"]), (4040, 6064))
        self.assertEqual((one["DstDefaultCropAreaTop"], one["DstDefaultCropAreaRight"]),
                         (8, 6056))
        whole = denoise.settings(35, 4032, 3024)["FilterList"][0]
        self.assertEqual((whole["SrcDefaultCropAreaBottom"], whole["SrcDefaultCropAreaLeft"]),
                         (3024, 0))

    def test_in_the_xmp_file(self):
        text = xmp.text({"Version": "19.0.1", **denoise.settings(35, 6064, 4040)}, ".NEF")
        found = read(text)
        self.assertEqual(found.get(f"{CRS}AllowFilters"), "1")
        self.assertEqual(found.get(f"{CRS}Table_{LIGHTROOM_DIGEST}"), denoise.table(35)[1])
        one = found.find(f"{CRS}FilterList/{CRS}Filters/{RDF}Seq/{RDF}li/{RDF}Description")
        self.assertEqual(one.get(f"{CRS}Name"), "Enhance")
        self.assertEqual(one.get(f"{CRS}ShouldDeleteImagesDueToUpstream"), "true")
        self.assertEqual(one.get(f"{CRS}SrcBoundsRight"), "6064")
        self.assertEqual(one.get(f"{CRS}CompressedSettings"), LIGHTROOM_DIGEST)
        self.assertEqual(found.find(f".//{CRS}Images"), None)


    def test_photo_part_inside(self):
        images = [{"BlendType": 1, "BlendParams": ["1/2", "3/4"], "ColorVariations": [
            {"BlackLevels": [{"Black": "0,1"}], "ImageGroup": [{"SizeX": 6064}]}]}]
        found = denoise.settings(35, 6064, 4040)
        found["FilterList"][0]["Images"] = images
        one = read(xmp.text(found, ".NEF")).find(
            f"{CRS}FilterList/{CRS}Filters/{RDF}Seq/{RDF}li/{RDF}Description")
        image = one.find(f"{CRS}Images/{RDF}Seq/{RDF}li/{RDF}Description")
        self.assertEqual(image.get(f"{CRS}BlendType"), "1")
        self.assertEqual([li.text for li in image.find(f"{CRS}BlendParams").iter(f"{RDF}li")],
                         ["1/2", "3/4"])
        group = image.find(f".//{CRS}ImageGroup/{RDF}Seq/{RDF}li/{RDF}Description")
        self.assertEqual(group.get(f"{CRS}SizeX"), "6064")
        self.assertEqual(one.get(f"{CRS}CompressedSettings"), LIGHTROOM_DIGEST)


class Areas(unittest.TestCase):
    def test_learn_and_find(self):
        from style_learner.archive import Archive, pack

        with tempfile.TemporaryDirectory() as name:
            archive = Archive(Path(name))
            filters = ("s = { FilterList = { Filters = { { SrcBoundsRight = 6064, "
                       "SrcBoundsBottom = 4040, SrcDefaultCropAreaTop = 8, "
                       "SrcDefaultCropAreaLeft = 8, SrcDefaultCropAreaBottom = 4032, "
                       "SrcDefaultCropAreaRight = 6056 } } } }")
            for n, text in enumerate((filters, filters, "s = { Vibrance = 5 }")):
                archive.put_image({"uuid": str(n), "camera": "NIKON Z 6",
                                   "kind": "RAW from camera", "settings": pack(text),
                                   "taken": f"2026-01-0{n + 1}"}, [])
            archive.db.commit()
            learned = defaults.learn_areas(archive.db)
            archive.close()
        self.assertEqual(learned, {"NIKON Z 6": [[6064, 4040, 8, 8, 4032, 6056]]})
        self.assertEqual(defaults.area(learned, "NIKON Z 6", 6064, 4040), (8, 8, 4032, 6056))
        self.assertEqual(defaults.area(learned, "NIKON Z 6", 3000, 2000), (0, 0, 2000, 3000))
        self.assertEqual(defaults.area({}, "E-P2", 3000, 2000), (0, 0, 2000, 3000))


class Label(unittest.TestCase):
    def test_label_in_the_file(self):
        found = read(xmp.text({"Vibrance": 5, xmp.LABEL: "Purple & co"}, ".NEF"))
        self.assertEqual(found.get(f"{{{xmp.XMP}}}Label"), "Purple & co")
        self.assertIsNone(found.get(f"{CRS}{xmp.LABEL}"))
        self.assertIsNone(read(xmp.text({"Vibrance": 5}, ".NEF")).get(f"{{{xmp.XMP}}}Label"))


class Rules(unittest.TestCase):
    def test_masking(self):
        rules = Config(Path("a"), Path("b"), masking_amount=20, masking_from=3200)
        self.assertEqual((rules.masking(3200), rules.masking(3199)), (20, 0))
        self.assertEqual(Config(Path("a"), Path("b")).masking(25600), 0)

    def test_vibrance_setting(self):
        import tempfile

        from style_learner.config import ConfigError, load_config

        paths = "[paths]\ncatalogue = 'C:\\a.lrcat'\narchive = 'D:\\b'\n"
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "config.toml"
            file.write_text(paths, encoding="utf-8")
            self.assertEqual(load_config(file).vibrance_change, 0)
            file.write_text(paths + "[adjust]\nvibrance = -5\n", encoding="utf-8")
            self.assertEqual(load_config(file).vibrance_change, -5)
            for wrong in ("[adjust]\nvibrance = 'less'\n", "[adjust]\nvibrance = -500\n"):
                file.write_text(paths + wrong, encoding="utf-8")
                with self.assertRaises(ConfigError):
                    load_config(file)

    def test_label_setting(self):
        import tempfile

        from style_learner.config import ConfigError, load_config

        paths = "[paths]\ncatalogue = 'C:\\a.lrcat'\narchive = 'D:\\b'\n"
        with tempfile.TemporaryDirectory() as name:
            file = Path(name) / "config.toml"
            file.write_text(paths + '[denoise]\namount = 35\nlabel = " Purple "\n',
                            encoding="utf-8")
            self.assertEqual(load_config(file).denoise_label, "Purple")
            file.write_text(paths, encoding="utf-8")
            self.assertEqual(load_config(file).denoise_label, "")
            file.write_text(paths + "[denoise]\nlabel = 5\n", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_config(file)


if __name__ == "__main__":
    unittest.main()
