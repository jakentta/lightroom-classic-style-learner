"""The command for new photos, the camera-based defaults, and the visual test."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from style_learner import apply, defaults, learn, xmp
from style_learner.archive import Archive, ArchiveError, pack
from tests.test_learn import FAST, made
from tests.test_xmp import CRS, read


def dump(**tags):
    return {f"Group:{name}": {"val": value} for name, value in tags.items()}


class Defaults(unittest.TestCase):
    def test_learn_and_lookup(self):
        with tempfile.TemporaryDirectory() as name:
            archive = Archive(Path(name))
            rows = [("Standard", "40", 100, 26, "2026-01-01"),
                    ("Standard", "40", 400, 32, "2026-01-02"),
                    ("Standard", "40", 400, 32, "2026-01-03"),
                    ("Standard", "40", 400, 31, "2026-01-04"),
                    ("Neutral", "24", 400, 20, "2026-01-05"),
                    ("Standard", "40", 400, 99, "2019-01-01")]
            for n, (control, sharp, iso, noise, taken) in enumerate(rows):
                sha = f"{n:064x}"
                archive.put_file({"sha256": sha, "exif": pack(json.dumps(dump(
                    PictureControlName=control, Sharpness=sharp, ISO=iso)))})
                crop = ", CropTop = 0.05" if n in (1, 4) else ""  # one of three is too few
                start = f"s = {{ Sharpness = {sharp}, LuminanceSmoothing = {noise}{crop} }}"
                archive.put_image({"uuid": sha, "sha256": sha, "camera": "NIKON Z 6",
                                   "kind": "RAW from camera", "virtual": 0, "taken": taken,
                                   "before_settings": pack(start)}, [])
            archive.close()
            archive = Archive(Path(name))
            with mock.patch.object(defaults, "NEWEST", 5):  # the oldest is left out
                learned = defaults.learn(archive.db)
            archive.close()
        key = defaults.key_of(dump(PictureControlName="Standard", Sharpness="40", ISO=400))
        found = defaults.lookup(learned, "NIKON Z 6", key, 400)
        self.assertEqual(found, {"Sharpness": 40, "LuminanceSmoothing": 32})
        self.assertEqual(defaults.lookup(learned, "NIKON Z 6", key, 140)["LuminanceSmoothing"], 26)
        self.assertEqual(defaults.lookup(learned, "NIKON Z 6", key, 6400)["LuminanceSmoothing"], 32)
        other = defaults.key_of(dump(PictureControlName="Neutral", Sharpness="24"))
        self.assertEqual(defaults.lookup(learned, "NIKON Z 6", other, 100),
                         {"Sharpness": 24, "LuminanceSmoothing": 20, "CropTop": 0.05})
        unknown = defaults.key_of(dump(PictureControlName="Landscape", Sharpness="40"))
        self.assertEqual(defaults.lookup(learned, "NIKON Z 6", unknown, 400)["Sharpness"], 40)
        self.assertEqual(defaults.lookup(learned, "E-P2", key, 400), {})

    def test_iso(self):
        self.assertEqual(defaults.iso_of(dump(ISO=800)), 800)
        self.assertEqual(defaults.iso_of({}), 100)

    def test_z6_ii_is_read_as_the_z6(self):
        from style_learner.measures import cameras
        from style_learner.measures.photo import Photo

        self.assertEqual(cameras.same_as("NIKON Z 6_2"), "NIKON Z 6")
        self.assertEqual(cameras.same_as("E-M1MarkII"), "E-M1MarkII")
        photo = Photo(np.zeros((2, 2, 3), np.float32), {}, dump(Model="NIKON Z 6_2"), "x.nef")
        self.assertEqual(photo.model, "NIKON Z 6")
        self.assertIs(photo.camera, cameras.CAMERAS["NIKON Z 6"])
        self.assertEqual(cameras.profile_for("NIKON Z 6_2", "Camera Standard v2"),
                         "Camera Standard")
        self.assertEqual(cameras.profile_for("NIKON Z 6", "Camera Standard v2"),
                         "Camera Standard v2")
        self.assertEqual(cameras.profile_for("NIKON Z 6_2", "Adobe Standard"), "Adobe Standard")
        for model, profile, wanted in (
                ("NIKON Z 6_2", "Camera Standard", "Camera Standard v2"),
                ("NIKON Z 6_2", "Camera Vivid v2", "Camera Vivid v2"),
                ("NIKON Z 6_2", "Embedded", "Embedded"),
                ("E-M1MarkII", "Camera Vivid", "Camera Vivid")):
            self.assertEqual(cameras.learned_profile(model, profile), wanted)

    def test_turn_by_the_camera_level(self):
        nan = float("nan")
        self.assertEqual(apply.by_level({"shot.lean": 1.0, "lines.both_by_camera": 2.0}), 1.5)
        self.assertEqual(apply.by_level({"shot.lean": -1.0, "lines.both_by_camera": None}), -1.0)
        self.assertEqual(apply.by_level({"shot.lean": 1.0, "lines.both_by_camera": nan}), 1.0)
        self.assertEqual(apply.by_level({"shot.lean": 0.05}), 0.0)  # too small to bother
        self.assertEqual(apply.by_level({"shot.lean": 0.123}), 0.12)
        self.assertIsNone(apply.by_level({"shot.lean": None}))  # the camera has no level
        self.assertIsNone(apply.by_level({"shot.lean": nan}))
        self.assertIsNone(apply.by_level({}))
        self.assertIsNone(apply.by_level({"shot.lean": 12.0}))  # tilted on purpose
        # A quarter comes from the tool's own guess, made bolder as it is when used alone.
        both = {"shot.lean": 1.0, "lines.both_by_camera": 2.0}
        self.assertEqual(apply.by_level({**both, "guess": {learn.ANGLE: -0.4}}), 1.0)
        self.assertEqual(apply.by_level({**both, "guess": {learn.ANGLE: 0.1}}), 1.12)  # none
        self.assertIsNone(apply.by_level({"guess": {learn.ANGLE: 2.0}}))  # not without a level

    def test_picture_size(self):
        self.assertEqual(defaults.picture_size(dump(DefaultCropSize="8064 6048"), (1, 1)),
                         (8064, 6048))
        self.assertEqual(defaults.picture_size(dump(AspectFrame="0 216 5183 3671"), (1, 1)),
                         (5184, 3888))
        self.assertEqual(defaults.picture_size(dump(ImageSize="6064x4040"), (1, 1)), (6064, 4040))
        self.assertEqual(defaults.picture_size(dump(ImageSize="nonsense"), (3, 2)), (3, 2))
        self.assertEqual(defaults.picture_size({}, (3, 2)), (3, 2))


class Applying(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e = made(40, 20)
        with mock.patch.multiple(learn, **FAST):
            cls.models = learn.fit(cls.e, np.ones(len(cls.e), bool), say=lambda _: None)
        cls.usual = learn.newest(cls.e, np.ones(len(cls.e), bool))
        cls.usual["E-M1MarkII"].look = {"Name": "Adobe Color", "Amount": 1}
        cls.usual["E-M1MarkII"].remove_fringes = 0

    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)
        self.archive = self.root / "archive"
        self.new = self.root / "new"
        self.new.mkdir()
        archive = Archive(self.archive)
        archive.put_file({"sha256": "known", "path": str(self.root / "old" / "x.NEF")})
        archive.put_image({"uuid": "u", "sha256": "known",
                           "expected": str(self.new / "IN_LR.NEF")}, [])
        archive.close()
        about = {"defaults": {"NIKON Z 6": [[["Standard"], 400, {
            "Sharpness": 32, "LuminanceSmoothing": 40}]], "E-M1MarkII": [[[""], 200, {
                "CropTop": 1 / 18, "CropBottom": 17 / 18}]]},
            "versions": {"Version": "19.0.1", "ProcessVersion": "15.4"},
            "areas": {"NIKON Z 6": [[6064, 4040, 8, 8, 4032, 6056]]}}
        learn.save(self.archive / "learned" / "all", self.models, self.usual, about)

    def photo_values(self, i, camera="NIKON Z 6"):
        numbers = dict(zip(self.e.names, self.e.numbers[i].tolist()))
        return {"camera": camera, "key": ["Standard"], "iso": 400.0, "size": [6000.0, 4000.0],
                "raw_size": [6064, 4040],
                "numbers": numbers, "words": {"shot.lens": "lens A", "shot.camera": camera}}

    def fake_look(self, path):
        name = Path(path).stem
        found = {"sha256": "known" if name == "SAME" else name}
        if name == "BROKEN":
            return {**found, "problem": "reading camera information: no"}
        if name == "HIGH_OLY":
            return {**found, **self.photo_values(5, "E-M1MarkII"), "iso": 6400.0}
        if name.startswith("OLY"):
            return {**found, **self.photo_values(5, "E-M1MarkII")}
        if name.startswith("HIGH"):
            return {**found, **self.photo_values(3), "iso": 6400.0}
        if name == "NEWCAM":
            return {**found, **self.photo_values(5, "Z 8")}
        number = int(name[4:]) if name.startswith("DSC_") else 3
        return {**found, **self.photo_values(number)}

    def test_z6_ii_import_values(self):
        photo = apply.Photo(Path("x.NEF"), camera="NIKON Z 6", model="NIKON Z 6_2",
                            key=["Standard"], iso=400.0)
        about = {"versions": {}, "defaults": {
            "NIKON Z 6": [[["Standard"], 400, {"Sharpness": 32}]]}}
        apply.decide(photo, self.usual, about, level=False)
        self.assertEqual(photo.settings["Sharpness"], 32)  # the Z6's, until its own are known
        self.assertEqual(photo.settings["CameraProfile"], "Camera Standard")
        about["defaults"]["NIKON Z 6_2"] = [[["Standard"], 400, {"Sharpness": 50}]]
        apply.decide(photo, self.usual, about, level=False)
        self.assertEqual(photo.settings["Sharpness"], 50)

    def run_apply(self, **options):
        with mock.patch.object(apply, "look", self.fake_look):
            return apply.apply(self.new, self.archive, workers=1, say=lambda _: None, **options)

    def make(self, *names):
        for name in names:
            (self.new / name).write_bytes(b"raw")

    def test_what_is_written_and_what_is_left_alone(self):
        self.make("DSC_3.NEF", "OLY.ORF", "IN_LR.NEF", "SAME.NEF", "BROKEN.NEF", "NEWCAM.NEF",
                  "had.NEF", "had.xmp", "DSC_1-Enhanced-NR.dng", "x-HDR.dng", "note.txt",
                  "pic.JPG")
        (self.new / "inside").mkdir()
        (self.new / "inside" / "DSC_7.NEF").write_bytes(b"raw")
        outcome = self.run_apply()
        self.assertEqual(sorted(p.path.name for p in outcome.written), ["DSC_3.NEF", "OLY.ORF"])
        why = {p.path.name: p.skip for p in outcome.skipped}
        self.assertEqual(why["IN_LR.NEF"], "already in Lightroom")
        self.assertEqual(why["SAME.NEF"], "already in Lightroom")
        self.assertIn("reading camera information", why["BROKEN.NEF"])
        self.assertIn("not learned yet", why["NEWCAM.NEF"])
        self.assertIn("XMP file already", why["had.NEF"])
        self.assertIn("made by Lightroom", why["DSC_1-Enhanced-NR.dng"])
        self.assertIn("made by Lightroom", why["x-HDR.dng"])
        self.assertEqual(len(why), 7)  # not the JPG, the text, or the folder inside
        self.assertEqual((self.new / "had.xmp").read_bytes(), b"raw")  # not changed
        self.assertEqual((self.new / "DSC_3.NEF").read_bytes(), b"raw")
        written = read((self.new / "DSC_3.xmp").read_text(encoding="utf-8"))
        self.assertEqual(written.get(f"{CRS}AutoTone"), "True")
        self.assertEqual(written.get(f"{CRS}WhiteBalance"), "As Shot")
        self.assertEqual(written.get(f"{CRS}Sharpness"), "32")
        self.assertEqual(written.get(f"{CRS}LuminanceSmoothing"), "40")
        self.assertEqual(written.get(f"{CRS}CameraProfile"), "Camera Standard v2")
        self.assertEqual(written.get(f"{CRS}Version"), "19.0.1")
        self.assertIsNone(written.get(f"{CRS}Exposure2012"))  # Lightroom's own Auto
        self.assertEqual(written.get(f"{CRS}Vibrance"), "+10")  # Auto's 20, then -10
        self.assertEqual(written.get(f"{CRS}AutoLateralCA"), "1")
        self.assertIsNone(written.find(f"{CRS}Look"))
        olympus = read((self.new / "OLY.xmp").read_text(encoding="utf-8"))
        self.assertEqual(olympus.get(f"{CRS}AutoLateralCA"), "0")
        self.assertEqual(olympus.find(f".//{CRS}Look/*").get(f"{CRS}Name"), "Adobe Color")
        self.assertEqual(olympus.get(f"{CRS}CameraProfile"), "Camera Vivid")
        self.assertFalse((self.new / "IN_LR.xmp").exists())
        self.assertEqual(len(self.run_apply(below=True).written), 1)  # only the one inside

    def test_straightening(self):
        turned = int(np.argmax(np.abs(self.e.get("lines.both"))))
        self.make(f"DSC_{turned}.NEF", "OLY.ORF")
        outcome = self.run_apply(write=False)
        found = {p.path.suffix: p for p in outcome.written}
        settings = found[".NEF"].settings
        guessed = -settings["CropAngle"]
        wanted = -self.e.settings[turned]["CropAngle"]
        self.assertEqual(np.sign(guessed), np.sign(wanted))
        self.assertGreater(abs(guessed), 1)
        self.assertIn(f"turned {guessed:+.1f} degrees", found[".NEF"].summary)
        self.assertTrue(settings["HasCrop"])
        self.assertEqual(list(self.new.glob("*.xmp")), [])  # only looked
        if "CropAngle" in found[".ORF"].settings:
            # The frame of the camera's own 3:2 photo is turned, not the whole 4:3 file.
            mine = found[".ORF"].settings
            whole = xmp.crop(-mine["CropAngle"], 6000, 4000)
            self.assertNotAlmostEqual(mine["CropTop"], whole["CropTop"], 3)
        level = self.run_apply(write=False, level=True, balance="Auto")
        for photo in level.written:
            self.assertEqual(photo.settings["PerspectiveUpright"], 3)
            self.assertNotIn("CropAngle", photo.settings)
            self.assertEqual(photo.settings["WhiteBalance"], "Auto")
            self.assertIn("white balance Auto", photo.summary)
        # The tool's own angle is kept, to compare with Level.
        self.assertEqual({p.path.suffix: p.angle for p in level.written}[".NEF"], guessed)
        by_camera = {p.path.suffix: p for p in self.run_apply(
            write=False, camera_level=True).written}
        for photo in by_camera.values():
            wanted = apply.by_level(photo.numbers)
            self.assertIsNotNone(wanted)
            self.assertEqual(photo.turned_by, "level")
            self.assertEqual(photo.angle, wanted)
            if wanted:
                self.assertAlmostEqual(-photo.settings["CropAngle"], wanted)
                self.assertIn(f"turned {wanted:+.1f} degrees by the camera's level",
                              photo.summary)
            else:
                self.assertNotIn("CropAngle", photo.settings)
                self.assertIn("straight by the camera's level", photo.summary)
        self.assertEqual(found[".NEF"].turned_by, "")  # not asked

    def test_rules_for_noisy_photos(self):
        from style_learner import denoise
        from style_learner.config import Config

        self.make("DSC_3.NEF", "HIGH.NEF", "HIGH_OLY.ORF")
        rules = Config(self.root, self.archive, denoise_amount=35,
                       denoise_from=(("NIKON Z 6", 3200.0),), masking_amount=20,
                       masking_from=3200.0, denoise_label="Purple")
        found = {p.path.stem: p for p in self.run_apply(write=False, rules=rules).written}
        high = found["HIGH"]
        self.assertEqual(high.settings["SharpenEdgeMasking"], 20)
        self.assertEqual(high.settings["FilterList"][0]["SrcDefaultCropAreaTop"], 8)
        self.assertEqual(high.settings[f"Table_{denoise.table(35)[0]}"], denoise.table(35)[1])
        self.assertIn("Masking 20, Denoise 35, purple label", high.summary)
        self.assertEqual(high.settings[xmp.LABEL], "Purple")
        self.assertNotIn(xmp.LABEL, found["HIGH_OLY"].settings)  # no Denoise, no label
        self.assertNotIn("FilterList", found["DSC_3"].settings)  # ISO 400
        self.assertNotIn("SharpenEdgeMasking", found["DSC_3"].settings)
        self.assertNotIn("Denoise", found["DSC_3"].summary)
        # Without a rule for the camera there is no Denoise, but masking is for any camera.
        self.assertNotIn("FilterList", found["HIGH_OLY"].settings)
        self.assertEqual(found["HIGH_OLY"].settings["SharpenEdgeMasking"], 20)
        plain = {p.path.stem: p for p in self.run_apply(write=False).written}
        self.assertNotIn("FilterList", plain["HIGH"].settings)
        self.assertEqual(found["DSC_3"].settings["Vibrance"], plain["DSC_3"].settings["Vibrance"])
        calmer = Config(self.root, self.archive, vibrance_change=-5)
        lower = {p.path.stem: p for p in self.run_apply(write=False, rules=calmer).written}
        self.assertEqual(lower["DSC_3"].settings["Vibrance"],
                         plain["DSC_3"].settings["Vibrance"] - 5)
        self.assertIn("Vibrance +5", lower["DSC_3"].summary)

    def test_known_photos_for_the_visual_test(self):
        self.make("IN_LR.NEF")
        self.assertEqual(len(self.run_apply(allow_known=True).written), 1)

    def test_not_measured(self):
        self.make("DSC_3.NEF")
        with mock.patch.object(apply, "look", lambda p: {
                "sha256": "x", "camera": "NIKON Z 6", "key": ["Standard"], "iso": 400.0,
                "problem": "measuring: broken"}):
            outcome = apply.apply(self.new, self.archive, workers=1, say=lambda _: None)
        photo = outcome.written[0]
        self.assertEqual(photo.summary, "Auto, Camera Standard v2")
        self.assertNotIn("Vibrance", photo.settings)
        self.assertEqual(photo.note, "measuring: broken")

    def test_report(self):
        self.make("DSC_3.NEF", "had.NEF", "had.xmp")
        said = []
        apply.report(self.run_apply(), True, said.append)
        self.assertTrue(said[0].startswith("DSC_3.NEF: Auto (about "))
        self.assertIn("had.NEF: left alone, has an XMP file already (had.xmp)", said)
        self.assertEqual(said[-1], "\n1 XMP files written, 1 left alone.")

    def test_command(self):
        self.make("DSC_3.NEF")
        from style_learner.config import Config

        config = Config(self.root, self.archive)
        with mock.patch.object(apply, "load_config", return_value=config), \
                mock.patch.object(apply, "look", self.fake_look), \
                mock.patch.object(apply, "WORKERS", 1), redirect_stdout(io.StringIO()) as said:
            self.assertEqual(apply.main([str(self.new), "--look"]), 0)
            self.assertEqual(list(self.new.glob("*.xmp")), [])
            self.assertEqual(apply.main([str(self.root / "nowhere")]), 1)
            self.assertEqual(apply.main([str(self.new), "--look", "--camera-level"]), 0)
        self.assertIn("Stopped: There is no folder", said.getvalue())
        self.assertIn("by the camera's level", said.getvalue())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            apply.main([str(self.new), "--level", "--camera-level"])  # one or the other

    def test_nothing_learned(self):
        with self.assertRaises(ArchiveError):
            apply.apply(self.new, self.root, workers=1, say=lambda _: None)

    def test_names_of_files(self):
        self.assertEqual(apply.first_look(self.new / "DSC_1-Pano.dng"),
                         "made by Lightroom from other photos")
        self.make("a.NEF", "a.NEF.xmp")
        self.assertIn("a.NEF.xmp", apply.first_look(self.new / "a.NEF"))


if __name__ == "__main__":
    unittest.main()
