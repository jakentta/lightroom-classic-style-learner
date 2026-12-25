"""The tool's side of the Lightroom plugin."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np

from style_learner import apply, denoise, learn, plugin_bridge, update, xmp
from style_learner.config import Config
from style_learner.examples import PLUGIN_STEPS
from tests.test_apply import Applying
from tests.test_plugin_lua import NEEDS, engine, run_lua


class Changes(unittest.TestCase):
    def habit(self, **change):
        values = dict.fromkeys(learn.AUTO_KEYS, 0.0)
        values.update(change)
        return learn.Habits("NIKON Z 6", 8, 100, values, "Camera Standard v2", None, {"": 0}, 1)

    def test_changes_on_top_of_auto(self):
        habit = self.habit(Highlights2012=5.0, Vibrance=-10.0)
        self.assertEqual(plugin_bridge.changes(habit, None),
                         {"Highlights2012": 5.0, "Vibrance": -10.0})
        rules = Config(Path("a"), Path("b"), vibrance_change=-5)
        self.assertEqual(plugin_bridge.changes(habit, rules)["Vibrance"], -15)
        self.assertEqual(plugin_bridge.changes(self.habit(), rules), {"Vibrance": -5})
        self.assertEqual(plugin_bridge.changes(self.habit(), None), {})


class Bridge(Applying):
    """The whole answer, with the photos of the command's tests."""

    def rules(self):
        return Config(self.root, self.archive, denoise_amount=35,
                      denoise_from=(("NIKON Z 6", 3200.0),), masking_amount=20,
                      masking_from=3200.0, denoise_label="Purple", vibrance_change=-5)

    def names(self):
        """A photo that needs no turn, and one that does."""
        lines = np.abs(self.e.get("lines.both"))
        lines = np.where(self.e.camera == "NIKON Z 6", lines, np.nan)
        return f"DSC_{np.nanargmin(lines)}.NEF", f"DSC_{np.nanargmax(lines)}.NEF"

    def bridge(self, names, rules, camera_level=False, look=None):
        for name in names:
            (self.new / name).write_bytes(b"raw")
        paths = [self.new / name for name in names]
        with mock.patch.object(apply, "look", look or self.fake_look):
            return plugin_bridge.run(paths, self.archive, rules, workers=1, say=lambda _: None,
                                     camera_level=camera_level)

    def test_straighten_by_the_camera_level(self):
        def look(path):
            found = self.fake_look(path)
            if Path(path).stem == "DSC_4":
                found["numbers"]["shot.lean"] = None  # a camera without a level
            if Path(path).stem == "DSC_5":
                found["numbers"].update({"shot.lean": 1.0, "lines.both_by_camera": 2.0})
            return found

        with mock.patch.object(apply, "OWN_SHARE", 0):
            plain, none, turned = self.bridge(["DSC_3.NEF", "DSC_4.NEF", "DSC_5.NEF"], None,
                                              camera_level=True, look=look)
        self.assertEqual(none["turned_by"], "no level")
        self.assertIn("no usable level from the camera", none["summary"])
        self.assertEqual(turned["turned_by"], "level")
        self.assertEqual(turned["before"]["CropAngle"], -1.5)  # Lightroom's sign is the other
        self.assertIn("turned +1.5 degrees by the camera's level", turned["summary"])
        self.assertEqual(plain["turned_by"], "level")
        usual = self.bridge(["DSC_5.NEF"], None, look=look)[0]
        self.assertEqual(usual["turned_by"], "")
        self.assertNotIn("camera's level", usual["summary"])

    def test_answer(self):
        found = self.bridge(["DSC_3.NEF", "HIGH.NEF", "IN_LR.NEF", "x-HDR.dng", "NEWCAM.NEF",
                             "BROKEN.NEF", "gone.txt"], self.rules())
        self.assertEqual(len(found), 7)  # in the same order as asked
        low, high, known, hdr, new, broken, text = found
        # Photos already in Lightroom are just what the plugin is for.
        self.assertEqual(known["skip"], "")
        self.assertIn("made by Lightroom", hdr["skip"])
        self.assertIn("not learned", new["skip"])
        self.assertIn("reading camera information", broken["skip"])
        self.assertEqual(text["skip"], "not a RAW photo")
        self.assertEqual(low["changes"], {"Highlights2012": 10.0, "Vibrance": -15.0})
        self.assertNotIn("SharpenEdgeMasking", low["before"])  # the import's value stays
        self.assertNotIn("Sharpness", low["before"])
        self.assertEqual(low["before"]["CameraProfile"], "Camera Standard v2")
        self.assertNotIn("amount", low)
        self.assertEqual(low["label"], "")
        self.assertTrue(low["summary"].startswith("Auto, then Highlights +10, Vibrance -15"))
        self.assertNotIn("Vibrance +", low["summary"])
        self.assertEqual(high["before"]["SharpenEdgeMasking"], 20)
        self.assertEqual(high["label"], "Purple")
        self.assertEqual(high["amount"], {"value": 35, "digest": denoise.table(35)[0]})
        self.assertIn("Denoise 35", high["summary"])
        json.dumps(found)  # the plugin reads it as JSON

    def test_one_photo_that_cannot_be_read(self):
        real = apply.look

        def look(path):
            if Path(path).stem != "LOCKED":
                return self.fake_look(path)
            problem = PermissionError(13, "Permission denied", path)
            with mock.patch.object(Path, "read_bytes", side_effect=problem):
                return real(path)

        good, bad = self.bridge(["DSC_3.NEF", "LOCKED.NEF"], None, look=look)
        self.assertEqual(good["skip"], "")  # the others go on
        self.assertEqual(bad["skip"], "reading the file: PermissionError: Permission denied")

    def test_noisy_photo_that_cannot_be_measured(self):
        def look(path):
            return {"sha256": "x", "camera": "NIKON Z 6", "model": "NIKON Z 6", "iso": 6400.0,
                    "key": ["Standard"], "problem": "measuring: LibRawDataError: Data error"}

        found = self.bridge(["DAMAGED.NEF"], self.rules(), look=look)[0]
        self.assertEqual((found["skip"], found["label"]), ("", "Purple"))
        self.assertIn("Data error", found["note"])
        self.assertEqual(found["amount"]["value"], 35)  # Lightroom may still manage
        self.assertNotIn("CropAngle", found["before"])

    def test_a_turn_of_an_earlier_run(self):
        straight, crooked = self.names()

        def look(path):
            found = self.fake_look(path)
            found["numbers"].update({"shot.lean": 1.0, "lines.both_by_camera": 2.0})
            return found

        plain, turned = self.bridge([straight, crooked], None, look=look)
        whole = {"CropLeft": 0, "CropTop": 0, "CropRight": 1, "CropBottom": 1,
                 "CropAngle": 0, "HasCrop": False}
        self.assertEqual(plain["straight"], whole)
        # Three quarters of 1.5: the tool's own guess is no turn, and it counts for a quarter.
        self.assertEqual(plain["level_turn"], xmp.crop(1.12, 6000, 4000))
        # What the other menu item gives is exactly that.
        levelled = self.bridge([straight], None, camera_level=True, look=look)[0]
        self.assertEqual({k: levelled["before"][k] for k in plain["level_turn"]},
                         plain["level_turn"])
        for one in (turned, levelled):  # these get a turn, so nothing has to go
            self.assertNotIn("straight", one)
            self.assertNotIn("level_turn", one)
        # Level already, by the camera: then any turn goes, so none is named.
        with mock.patch.object(apply, "by_level", return_value=0.0):
            level = self.bridge([crooked], None, camera_level=True)[0]
        self.assertEqual((level["turned_by"], level["straight"]), ("level", whole))
        self.assertNotIn("level_turn", level)

    def test_straight_olympus_photo_keeps_the_frame_of_the_camera(self):
        with mock.patch.object(apply, "by_level", return_value=0.0):
            found = self.bridge(["OLY.ORF"], None, camera_level=True)[0]
        self.assertEqual(found["straight"], {
            "CropLeft": 0, "CropTop": 1 / 18, "CropRight": 1, "CropBottom": 17 / 18,
            "CropAngle": 0, "HasCrop": True})

    @unittest.skipUnless(engine(), NEEDS)
    def test_the_plugin_understands_the_answer(self):
        straight, crooked = self.names()
        found = self.bridge([straight, crooked, "HIGH.NEF", "x-HDR.dng"], self.rules())
        file = self.root / "answer.json"
        file.write_text(json.dumps({"photos": found, "problem": ""}), encoding="utf-8")
        lines = run_lua(file)
        self.assertIn("ok the tool's real answer", lines)
        photos = [line for line in lines if line.startswith("photo ")]
        steps = " > ".join(PLUGIN_STEPS)
        self.assertEqual(len(photos), 4)
        for line in photos[:3]:
            self.assertIn(steps, line)
            # The stand-in for Auto gives -40 and 18; the habit is +10 and -10, the wish -5.
            for value in ("Highlights2012=-30", "Vibrance=3", "CameraProfile=Camera Standard v2"):
                self.assertIn(value, line)
        self.assertNotIn("CropAngle", photos[0])
        self.assertIn(f"CropAngle={found[1]['before']['CropAngle']:g} ", photos[1])
        self.assertTrue(photos[2].startswith(f"photo 3 [Purple] {steps} > Denoise |"), photos[2])
        self.assertIn("SharpenEdgeMasking=20", photos[2])
        self.assertTrue(photos[3].startswith("photo 4 []  |"), photos[3])  # left alone
        self.assertIn("said 3 photos have your style. Denoise is done for 1 of 1 noisy photos. "
                      "1 left alone: made by Lightroom from other photos", lines)

    def test_command(self):
        (self.new / "DSC_3.NEF").write_bytes(b"raw")
        listing = self.root / "list.txt"
        listing.write_text(f"{self.new / 'DSC_3.NEF'}\n\n", encoding="utf-8")
        target = self.root / "answer.json"
        config = Config(self.root, self.archive)
        with mock.patch.object(plugin_bridge, "load_config", return_value=config), \
                mock.patch.object(apply, "look", self.fake_look), \
                mock.patch.object(apply, "WORKERS", 1):
            self.assertEqual(plugin_bridge.main([str(listing), str(target)]), 0)
        found = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(found["problem"], "")
        self.assertEqual(len(found["photos"]), 1)
        self.assertFalse((self.root / "answer.json.part").exists())
        broken = Config(self.root, self.root / "nowhere")
        with mock.patch.object(plugin_bridge, "load_config", return_value=broken):
            self.assertEqual(plugin_bridge.main([str(listing), str(target)]), 1)
        self.assertIn("Nothing is learned yet",
                      json.loads(target.read_text(encoding="utf-8"))["problem"])
        with mock.patch.object(plugin_bridge, "load_config", return_value=config), \
                mock.patch.object(apply, "look", self.fake_look), \
                mock.patch.object(apply, "WORKERS", 1):
            self.assertEqual(plugin_bridge.main([str(listing), str(target), "camera-level"]), 0)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["photos"][0]["turned_by"],
                         "level")
        self.assertEqual(plugin_bridge.main(["only one"]), 2)
        self.assertEqual(plugin_bridge.main([str(listing), str(target), "something"]), 2)
        # A fault in the tool still gives the plugin an answer, and the details go to the log.
        with mock.patch.object(plugin_bridge, "load_config", return_value=config), \
                mock.patch.object(plugin_bridge, "run", side_effect=ValueError("bad value")), \
                redirect_stderr(io.StringIO()) as log:
            self.assertEqual(plugin_bridge.main([str(listing), str(target)]), 1)
        problem = json.loads(target.read_text(encoding="utf-8"))["problem"]
        self.assertIn("The tool stopped (ValueError: bad value)", problem)
        self.assertIn("plugin-tool-log.txt", problem)
        self.assertIn("Traceback", log.getvalue())


class PluginFiles(unittest.TestCase):
    folder = Path(__file__).resolve().parent.parent / "lightroom-plugin" / "StyleLearner.lrplugin"

    def test_files_are_there(self):
        for name in ("Info.lua", "ApplyStyle.lua", "ApplyStyleByLevel.lua", "StyleRun.lua",
                     "Json.lua", "run.cmd", "Project.lua", "Learn.lua", "LearnFromEdits.lua",
                     "Panel.lua", "learn.cmd"):
            self.assertTrue((self.folder / name).is_file(), name)
        info = (self.folder / "Info.lua").read_text(encoding="utf-8")
        self.assertEqual(info.count('file = "ApplyStyle.lua"'), 2)  # Library and File menus
        self.assertEqual(info.count('file = "ApplyStyleByLevel.lua"'), 2)
        self.assertEqual(info.count('file = "LearnFromEdits.lua"'), 2)
        self.assertIn('LrPluginInfoProvider = "Panel.lua"', info)
        learn = (self.folder / "Learn.lua").read_text(encoding="utf-8")
        self.assertIn('"learn.cmd"', learn)
        self.assertIn("-m style_learner.learn_now",
                      (self.folder / "learn.cmd").read_text(encoding="utf-8"))
        self.assertIn(f'"{update.NOTE.name}"',
                      (self.folder / "Panel.lua").read_text(encoding="utf-8"))
        # Every file that is asked for with require is there.
        import re

        for path in self.folder.glob("*.lua"):
            for name in re.findall(r'require "(\w+)"', path.read_text(encoding="utf-8")):
                self.assertTrue((self.folder / f"{name}.lua").is_file(), name)
        version = re.search(r"major = (\d+), minor = (\d+)", info).groups()
        script = (self.folder / "StyleRun.lua").read_text(encoding="utf-8")
        self.assertIn(f'PLUGIN_VERSION = "{version[0]}.{version[1]}"', script)
        self.assertIn(f'" {plugin_bridge.CAMERA_LEVEL}"', script)
        self.assertIn("StyleRun.run(false)",
                      (self.folder / "ApplyStyle.lua").read_text(encoding="utf-8"))
        self.assertIn("StyleRun.run(true)",
                      (self.folder / "ApplyStyleByLevel.lua").read_text(encoding="utf-8"))
        runner = (self.folder / "run.cmd").read_text(encoding="utf-8")
        self.assertIn("-m style_learner.plugin_bridge %1 %2 %3", runner)
        # With nothing selected Lightroom gives the whole filmstrip: the plugin must stop.
        self.assertIn("active == nil", script)
        # Learning knows the plugin's work by the names of its history steps.
        for name in PLUGIN_STEPS:
            self.assertIn(f'"{name}"', script)
        # A null in a list keeps its place, so answers stay with their photos.
        self.assertIn("list[count] = value",
                      (self.folder / "Json.lua").read_text(encoding="utf-8"))

    def test_blocks_are_closed(self):
        """For a PC without Lua, where test_plugin_lua.py is skipped."""
        import re

        for path in self.folder.glob("*.lua"):
            text = path.read_text(encoding="utf-8")
            plain, i = [], 0
            while i < len(text):
                if text.startswith("--[[", i):
                    i = text.index("]]", i) + 2
                elif text.startswith("--", i):
                    i = text.find("\n", i) if "\n" in text[i:] else len(text)
                elif text[i] in "\"'":
                    end = i + 1
                    while text[end] != text[i]:
                        end += 2 if text[end] == "\\" else 1
                    plain.append('""')
                    i = end + 1
                else:
                    plain.append(text[i])
                    i += 1
            code = "".join(plain)
            words = re.findall(r"\b(function|if|do|end|repeat|until)\b", code)
            opened = sum(w in ("function", "if", "do", "repeat") for w in words)
            self.assertEqual(opened, len(words) - opened, path.name)
            for a, b in ("()", "{}", "[]"):
                self.assertEqual(code.count(a), code.count(b), f"{path.name} {a}{b}")


if __name__ == "__main__":
    unittest.main()
