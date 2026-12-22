"""Which wish for Vibrance was in use when."""

import json
import math
import tempfile
import time
import unittest
from pathlib import Path

from style_learner import wishes


class Wishes(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def test_only_a_new_wish_is_written_down(self):
        self.assertTrue(math.isnan(wishes.at(wishes.load(self.folder), time.time())))
        wishes.note(self.folder, -5)
        wishes.note(self.folder, -5)
        known = wishes.load(self.folder)
        self.assertEqual(known, [{"from": 0.0, "vibrance": -5.0}])  # also for the time before
        start = time.time()
        wishes.note(self.folder, 0)
        known = wishes.load(self.folder)
        self.assertEqual([w["vibrance"] for w in known], [-5, 0])
        self.assertEqual(wishes.at(known, start - 60), -5)
        self.assertEqual(wishes.at(known, time.time() + 1), 0)

    def test_no_archive_yet(self):
        wishes.note(self.folder / "nowhere", -5)
        self.assertFalse((self.folder / "nowhere").exists())

    def test_a_damaged_file(self):
        for text in ("", "\0\0\0", "[1]", '{"from": 1}', json.dumps([{"from": 1}])):
            (self.folder / wishes.FILE).write_text(text)
            self.assertEqual(wishes.load(self.folder), [], text)
        wishes.note(self.folder, -5)
        known = wishes.load(self.folder)
        # Nothing is known about the time before, so nothing is claimed about it.
        self.assertTrue(math.isnan(wishes.at(known, time.time() - 3600)))
        self.assertEqual(wishes.at(known, time.time() + 1), -5)


if __name__ == "__main__":
    unittest.main()
