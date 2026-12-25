import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from style_learner import check_setup as cs
from style_learner.config import Config, ConfigError, load_config


class TempFolder(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)


class ReadingProgramOutput(unittest.TestCase):
    def test_requirements_ignore_comments(self):
        text = "# note\nnumpy==2.5.5\n\npillow==13.0.0  # images\n"
        self.assertEqual(
            cs.parse_requirements(text), {"numpy": "2.5.5", "pillow": "13.0.0"}
        )

    def test_missing_program_is_not_a_crash(self):
        self.assertIsNone(cs.run("no-such-program-here"))


class FolderSafety(TempFolder):
    def test_inside(self):
        self.assertTrue(cs.is_inside(self.folder / "a" / "b", self.folder))
        self.assertTrue(cs.is_inside(self.folder, self.folder))
        self.assertTrue(cs.is_inside(Path("D:\\x"), Path("D:\\")))

    def test_similar_name_is_not_inside(self):
        self.assertFalse(
            cs.is_inside(Path(f"{self.folder}Extra") / "a", self.folder)
        )

    def test_upper_and_lower_case_are_the_same_folder(self):
        self.assertTrue(cs.is_inside(Path("C:\\DROPBOX\\a"), Path("c:\\dropbox")))

    def test_archive_in_dropbox_is_refused(self):
        config = Config(Path("C:\\Lightroom\\x.lrcat"), self.folder / "archive")
        self.assertEqual(cs.check_archive(config, [self.folder]).status, cs.MISSING)

    def test_archive_in_lightroom_folder_is_refused(self):
        config = Config(self.folder / "x.lrcat", self.folder / "archive")
        self.assertEqual(cs.check_archive(config, []).status, cs.MISSING)

    def test_archive_check_creates_nothing(self):
        archive = self.folder / "archive"
        cs.check_archive(Config(Path("C:\\Lightroom\\x.lrcat"), archive), [])
        self.assertFalse(archive.exists())

    def test_dropbox_folder_is_found(self):
        (self.folder / "Dropbox").mkdir()
        (self.folder / "Dropbox" / "info.json").write_text(
            '{"personal": {"path": "C:\\\\MyDropbox"}}', encoding="utf-8"
        )
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.folder)}):
            self.assertIn(Path("C:\\MyDropbox"), cs.cloud_folders())

    def test_damaged_dropbox_file_is_not_a_crash(self):
        (self.folder / "Dropbox").mkdir()
        (self.folder / "Dropbox" / "info.json").write_text("[1, 2", encoding="utf-8")
        with mock.patch.dict(os.environ, {"LOCALAPPDATA": str(self.folder)}):
            cs.cloud_folders()


class Catalogue(TempFolder):
    def config(self, name="x.lrcat"):
        return Config(self.folder / name, Path("D:\\archive"))

    def test_missing(self):
        self.assertEqual(cs.check_catalogue(self.config()).status, cs.MISSING)

    def test_wrong_kind_of_file(self):
        (self.folder / "x.txt").write_text("hello")
        self.assertEqual(cs.check_catalogue(self.config("x.txt")).status, cs.MISSING)

    def test_found_and_not_changed(self):
        file = self.folder / "x.lrcat"
        file.write_bytes(b"catalogue")
        before = file.stat().st_mtime_ns
        self.assertEqual(cs.check_catalogue(self.config()).status, cs.OK)
        self.assertEqual(file.read_bytes(), b"catalogue")
        self.assertEqual(file.stat().st_mtime_ns, before)
        self.assertEqual([entry.name for entry in self.folder.iterdir()], ["x.lrcat"])

    def test_never_opened(self):
        (self.folder / "x.lrcat").write_bytes(b"catalogue")
        with mock.patch("builtins.open", side_effect=AssertionError("opened")), \
             mock.patch("io.open", side_effect=AssertionError("opened")):
            cs.check_catalogue(self.config())

    def test_recent_changes_file_and_lock_are_mentioned(self):
        for name in ("x.lrcat", "x.lrcat-wal", "x.lrcat.lock"):
            (self.folder / name).write_bytes(b"")
        check = cs.check_catalogue(self.config())
        self.assertEqual(check.status, cs.NOTE)
        self.assertIn(".lrcat-wal", check.detail)


class ConfigFile(TempFolder):
    def write(self, text):
        file = self.folder / "config.toml"
        file.write_text(text, encoding="utf-8")
        return file

    def test_good(self):
        config = load_config(
            self.write("[paths]\ncatalogue = 'C:\\a.lrcat'\narchive = 'D:\\b'\n")
        )
        self.assertEqual(config.catalogue, Path("C:\\a.lrcat"))
        self.assertEqual(config.archive, Path("D:\\b"))

    def test_problems_give_a_clear_message(self):
        for text in (
            "",
            "[paths]\n",
            "paths = 3\n",
            "[paths]\ncatalogue = 'a.lrcat'\narchive = 'D:\\b'\n",
            "[paths]\ncatalogue = \"C:\\Users\"\n",
        ):
            with self.subTest(text), self.assertRaises(ConfigError):
                load_config(self.write(text))

    def test_missing_file(self):
        with self.assertRaises(ConfigError):
            load_config(self.folder / "none.toml")

    def test_denoise(self):
        paths = "[paths]\ncatalogue = 'C:\\a.lrcat'\narchive = 'D:\\b'\n"
        config = load_config(self.write(paths))
        self.assertEqual(config.denoise("NIKON Z 6", 25600), 0)  # never, if not asked for
        config = load_config(self.write(
            paths + "[denoise]\namount = 35\n[denoise.from_iso]\n\"NIKON Z 6\" = 3200\n"
            "FC8482 = 101\n"))
        self.assertEqual(config.denoise("NIKON Z 6", 3200), 35)
        self.assertEqual(config.denoise("NIKON Z 6", 2800), 0)
        self.assertEqual(config.denoise("FC8482", 100), 0)
        self.assertEqual(config.denoise("FC8482", 110), 35)
        self.assertEqual(config.denoise("E-P2", 6400), 0)
        for wrong in ("[denoise]\namount = 'a lot'\n", "[denoise]\namount = 135\n",
                      "[denoise]\namount = true\n",
                      "[denoise]\namount = 35\nfrom_iso = 3200\n",
                      "[denoise]\namount = 35\n[denoise.from_iso]\nFC8482 = 'high'\n"):
            with self.subTest(wrong), self.assertRaises(ConfigError):
                load_config(self.write(paths + wrong))
        with self.assertRaises(ConfigError):
            load_config(self.write("denoise = 3\n" + paths))

    def test_example_file_is_good(self):
        from style_learner.config import PROJECT_DIR

        config = load_config(PROJECT_DIR / "config.example.toml")
        self.assertEqual(config.denoise("E-M1MarkII", 640), config.denoise_amount)


class LightroomState(unittest.TestCase):
    def state(self, found):
        with mock.patch.object(cs, "processes", return_value=found):
            return cs.check_lightroom().status

    def test_open_closed_and_unknown(self):
        self.assertEqual(self.state({1: 90}), cs.NOTE)
        self.assertEqual(self.state({}), cs.OK)
        self.assertEqual(self.state(None), cs.NOTE)

    def test_what_windows_left_behind_after_a_hang(self):
        self.assertEqual(self.state({1: 0}), cs.OK)
        self.assertEqual(self.state({1: 0, 2: 90}), cs.NOTE)  # Lightroom itself is still there

    def test_the_list_of_processes(self):
        me = Path(sys.executable).name
        started = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        try:
            found = {**cs.processes("python.exe"), **cs.processes(me.upper())}
            self.assertGreater(found[os.getpid()], 0)
            self.assertGreater(found[started.pid], 0)
        finally:
            started.communicate(b"\n")
        self.assertEqual(cs.processes("no such program.exe"), {})


class Report(unittest.TestCase):
    def test_one_command_per_line(self):
        text = cs.report(
            [
                cs.Check("A", cs.OK, "fine"),
                cs.Check("B", cs.MISSING, "gone", "Install B", "install b"),
                cs.Check("C", cs.MISSING, "gone", "Install C", "install c"),
            ]
        )
        self.assertIn("\n   install b\n", text)
        self.assertTrue(text.endswith("\n   install c"))

    def test_all_good(self):
        self.assertIn("Everything needed", cs.report([cs.Check("A", cs.OK, "fine")]))


if __name__ == "__main__":
    unittest.main()
