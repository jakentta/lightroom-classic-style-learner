import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from style_learner import catalogue_copy as cc


class CopyTest(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        root = Path(holder.name)
        self.lightroom = root / "Lightroom"
        self.lightroom.mkdir()
        self.work = root / "work"
        self.real = self.lightroom / "Cat.lrcat"
        connection = sqlite3.connect(self.real)
        connection.execute("CREATE TABLE photos (name)")
        connection.execute("INSERT INTO photos VALUES ('first')")
        connection.commit()
        connection.close()
        self.running = mock.patch.object(
            cc, "lightroom_is_running", return_value=False
        ).start()
        self.addCleanup(mock.patch.stopall)

    def snapshot(self):
        return {
            entry.name: (entry.read_bytes(), entry.stat().st_mtime_ns)
            for entry in self.lightroom.iterdir()
        }

    def names(self, sql="SELECT name FROM photos"):
        connection = cc.open_copy(self.work / "Cat.lrcat", self.work)
        try:
            return [row["name"] for row in connection.execute(sql)]
        finally:
            connection.close()

    def test_copy_is_identical_and_real_one_untouched(self):
        before = self.snapshot()
        result = cc.make_copy(self.real, self.work)
        self.assertEqual(result.catalogue.read_bytes(), self.real.read_bytes())
        self.assertFalse(result.had_wal)
        self.assertEqual(self.names(), ["first"])
        self.assertEqual(self.snapshot(), before)

    def test_recent_changes_are_included(self):
        writer = sqlite3.connect(self.real)
        self.addCleanup(writer.close)
        writer.execute("PRAGMA journal_mode = WAL")
        writer.execute("INSERT INTO photos VALUES ('recent')")
        writer.commit()
        self.assertTrue(cc.wal_of(self.real).exists())
        before = {"Cat.lrcat": self.real.read_bytes()}
        result = cc.make_copy(self.real, self.work)
        self.assertTrue(result.had_wal)
        self.assertEqual(self.names(), ["first", "recent"])
        self.assertEqual(self.real.read_bytes(), before["Cat.lrcat"])

    def test_old_recent_changes_do_not_meet_a_new_catalogue(self):
        self.work.mkdir()
        (self.work / "Cat.lrcat-wal").write_bytes(b"old")
        cc.make_copy(self.real, self.work)
        self.assertFalse((self.work / "Cat.lrcat-wal").exists())

    def test_refuses_while_lightroom_is_open_or_unknown(self):
        for answer in (True, None):
            self.running.return_value = answer
            with self.subTest(answer), self.assertRaises(cc.CopyRefused):
                cc.make_copy(self.real, self.work)
            self.assertFalse(self.work.exists())

    def test_refuses_when_locked(self):
        (self.lightroom / "Cat.lrcat.lock").write_bytes(b"")
        with self.assertRaises(cc.CopyRefused):
            cc.make_copy(self.real, self.work)

    def test_refuses_to_copy_into_the_lightroom_folder(self):
        with self.assertRaises(cc.CopyRefused):
            cc.make_copy(self.real, self.lightroom / "work")
        self.assertEqual([p.name for p in self.lightroom.iterdir()], ["Cat.lrcat"])

    def test_throws_the_copy_away_if_lightroom_is_opened_meanwhile(self):
        self.running.side_effect = [False, True]
        with self.assertRaises(cc.CopyRefused):
            cc.make_copy(self.real, self.work)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_throws_the_copy_away_if_the_catalogue_changes_meanwhile(self):
        original = cc._copy_bytes

        def copy_then_change(source, target):
            digest = original(source, target)
            source.write_bytes(source.read_bytes() + b"x")
            return digest

        with mock.patch.object(cc, "_copy_bytes", copy_then_change):
            with self.assertRaises(cc.CopyRefused):
                cc.make_copy(self.real, self.work)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_a_failed_copy_keeps_the_previous_good_one(self):
        cc.make_copy(self.real, self.work)
        with mock.patch.object(cc, "_copy_bytes", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                cc.make_copy(self.real, self.work)
        self.assertEqual(self.names(), ["first"])

    def test_never_opens_the_real_catalogue_as_a_database(self):
        with self.assertRaises(cc.CopyRefused):
            cc.open_copy(self.real, self.work)
        with mock.patch.object(cc.sqlite3, "connect", side_effect=AssertionError):
            cc.make_copy(self.real, self.work)

    def test_even_the_copy_cannot_be_changed(self):
        cc.make_copy(self.real, self.work)
        connection = cc.open_copy(self.work / "Cat.lrcat", self.work)
        self.addCleanup(connection.close)
        with self.assertRaises(sqlite3.OperationalError):
            connection.execute("DELETE FROM photos")

    def test_names_with_special_letters(self):
        odd = self.lightroom / "Cat #1 100% ä?.lrcat".replace("?", "")
        self.real.rename(odd)
        result = cc.make_copy(odd, self.work)
        connection = cc.open_copy(result.catalogue, self.work)
        self.addCleanup(connection.close)
        self.assertEqual(
            connection.execute("SELECT count(*) FROM photos").fetchone()[0], 1
        )


if __name__ == "__main__":
    unittest.main()
