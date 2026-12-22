"""The tool's side of the Lightroom plugin."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

import numpy as np

from style_learner import apply, denoise, learn, plugin_bridge, update
from style_learner.config import Config
from style_learner.examples import PLUGIN_STEPS
from tests.test_apply import Applying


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

    def test_denoise_as_in_the_catalogue(self):
        settings = {"Vibrance": 5, **denoise.settings(35, 6064, 4040)}
        found = plugin_bridge.filter_list(settings)
        digest, text = denoise.table(35)
        self.assertEqual(found["AllowFilters"], 1)
        one = found["FilterList"]["Filters"][0]
        self.assertEqual(one[f"Table_{digest}"], text)  # inside the filter, as Lightroom keeps it
        self.assertEqual(one["CompressedSettings"], digest)
        self.assertIsNone(plugin_bridge.filter_list({"Vibrance": 5}))


class Bridge(Applying):
    """The whole answer, with the photos of the command's tests."""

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
        rules = Config(self.root, self.archive, denoise_amount=35,
                       denoise_from=(("NIKON Z 6", 3200.0),), masking_amount=20,
                       masking_from=3200.0, denoise_label="Purple", vibrance_change=-5)
        found = self.bridge(["DSC_3.NEF", "HIGH.NEF", "IN_LR.NEF", "x-HDR.dng", "NEWCAM.NEF",
                             "BROKEN.NEF", "gone.txt"], rules)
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
        self.assertIsNone(low["denoise"])
        self.assertEqual(low["label"], "")
        self.assertTrue(low["summary"].startswith("Auto, then Highlights +10, Vibrance -15"))
        self.assertNotIn("Vibrance +", low["summary"])
        self.assertEqual(high["before"]["SharpenEdgeMasking"], 20)
        self.assertEqual(high["label"], "Purple")
        self.assertEqual(high["amount"]["value"], 35)
        self.assertEqual(high["amount"]["digest"], denoise.table(35)[0])
        self.assertIn("FilterList", high["denoise"])
        self.assertIn("Denoise 35", high["summary"])
        json.dumps(found)  # the plugin reads it as JSON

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
        self.assertIn("catalog:getTargetPhoto() == nil", script)
        # Learning knows the plugin's work by the names of its history steps.
        for name in PLUGIN_STEPS:
            self.assertIn(f'"{name}"', script)
        # A null in a list keeps its place, so answers stay with their photos.
        self.assertIn("list[count] = value",
                      (self.folder / "Json.lua").read_text(encoding="utf-8"))

    def test_blocks_are_closed(self):
        """Lightroom is the only Lua there is here, so at least the blocks are counted."""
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
