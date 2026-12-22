"""Checks that photos, catalogues and other private files can never be uploaded."""

import shutil
import subprocess
import unittest

from style_learner.config import PROJECT_DIR

PRIVATE = [
    "photo.NEF",
    "photo.ORF",
    "photo.DNG",
    "photo.xmp",
    "docs/photo.jpg",
    "style_learner/preview.png",
    "tests/sample.tif",
    "Lightroom Catalog.lrcat",
    "Lightroom Catalog.lrcat-wal",
    "Previews.lrdata/a.lrprev",
    "archive/index.sqlite",
    "work/copy.db",
    "reports/report.html",
    "docs/report.html",
    "docs/photos.csv",
    "docs/dump.json",
    "reports/summary.md",
    "archive/notes.py",
    "config.toml",
    ".env",
    ".venv/Lib/site-packages/thing.py",
    "some-new-kind-of-file.xyz",
    "file-without-ending",
    "lightroom-plugin/StyleLearner.lrplugin/notes.txt",
    "lightroom-plugin/other.cmd",
    "tests/other.lua",
]

PUBLIC = [
    "README.md",
    "LICENSE",
    "requirements.txt",
    "config.example.toml",
    "check-setup.cmd",
    "style_learner/check_setup.py",
    "style_learner/deeper/module.py",
    "tests/test_check_setup.py",
    "tests/plugin_run.lua",
    "lightroom-plugin/StyleLearner.lrplugin/Info.lua",
    "lightroom-plugin/StyleLearner.lrplugin/run.cmd",
    "lightroom-plugin/StyleLearner.lrplugin/learn.cmd",
]


@unittest.skipUnless(
    shutil.which("git") and (PROJECT_DIR / ".git").exists(), "needs the git repository"
)
class UploadSafety(unittest.TestCase):
    def blocked(self, name):
        # --no-index: judge by the rules alone, even for files already uploaded.
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--quiet", name],
            cwd=PROJECT_DIR,
        )
        self.assertIn(result.returncode, (0, 1))
        return result.returncode == 0

    def test_private_files_are_blocked(self):
        for name in PRIVATE:
            with self.subTest(name):
                self.assertTrue(self.blocked(name))

    def test_program_files_are_allowed(self):
        for name in PUBLIC:
            with self.subTest(name):
                self.assertFalse(self.blocked(name))

    def test_nothing_private_is_tracked(self):
        tracked = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=PROJECT_DIR, capture_output=True, text=True, encoding="utf-8",
        ).stdout.split("\0")
        for name in filter(None, tracked):
            with self.subTest(name):
                self.assertFalse(self.blocked(name))


if __name__ == "__main__":
    unittest.main()
