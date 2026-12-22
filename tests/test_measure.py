"""The run over the whole archive."""

import json
import os
import tempfile
import unittest
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from unittest import mock

import numpy as np

from style_learner import decode, measure
from style_learner.archive import Archive, ArchiveError, before_name, pack, write_file
from style_learner.measures import tone


def add(folder: Path, number: int, image=True, collected="2026-01-01") -> str:
    sha = f"{number:064x}"
    archive = Archive(folder)
    row = {
        "sha256": sha, "path": f"photo{number}.NEF", "size": 1, "mtime_ns": 1,
        "exif": pack(json.dumps({"IFD0:Model": {"val": "NIKON Z 6"},
                                 "ExifIFD:ISO": {"num": 400}})),
        "opcodes": None, "lens": json.dumps({"names": ["A lens"], "lens": None}),
        "before": None, "width": None, "height": None, "raw_info": None, "problem": None,
        "decoder": 1, "decoder_version": 2,
    }
    if image:
        light = np.random.default_rng(number).integers(500, 30000, (96, 128, 3), np.uint16)
        row["before"] = before_name(sha)
        write_file(folder / row["before"], decode.to_png(light))
        row["raw_info"] = json.dumps({
            "as_shot": [2.0, 1.0, 1.5, 0], "balance": [2.0, 1.0, 1.5, 0],
            "applied": [1.0, 0.5, 0.75], "black": [1008] * 4, "white": 16383,
            "xyz_to_camera": np.eye(4)[:, :3].tolist(), "sizes": {"flip": 0}})
    archive.put_file(row)
    archive.db.execute("UPDATE files SET collected = ? WHERE sha256 = ?", (collected, sha))
    archive.db.execute("INSERT OR REPLACE INTO images (uuid, sha256) VALUES (?, ?)", (sha, sha))
    archive.close()
    return sha


class Here:
    """Does the work in this program, so that tests need no other one."""

    def __init__(self, folder, workers):
        with mock.patch.object(measure.signal, "signal"), \
                mock.patch.object(measure.threading, "Thread"):
            measure.start_worker(str(folder))

    def submit(self, action, *arguments):
        future = Future()
        try:
            future.set_result(action(*arguments))
        except BaseException as error:
            future.set_exception(error)
        return future

    def shutdown(self, **_):
        measure._worker["db"].close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.shutdown()


class Runs(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def run_all(self, pool=Here):
        index, results = measure.open_index(self.folder), measure.open_results(self.folder)
        try:
            measure.forget_removed(index, results)
            tasks = measure.to_do(index, results)
            outcome = measure.run(self.folder, results, tasks, say=lambda _: None, workers=2,
                                  pool_maker=pool)
            return tasks, outcome
        finally:
            index.close()
            results.close()

    def rows(self, what="sha256, part, version, data, problem"):
        results = measure.open_results(self.folder)
        try:
            return results.execute(f"SELECT {what} FROM measured").fetchall()
        finally:
            results.close()

    def test_all_parts_and_then_nothing_to_do(self):
        for number in range(1, 12):
            add(self.folder, number)
        before = (self.folder / "index.sqlite").stat().st_mtime_ns
        tasks, outcome = self.run_all()
        self.assertEqual(outcome, (11, 0, False))
        self.assertEqual(len(self.rows()), 11 * len(measure.PARTS))
        tasks, outcome = self.run_all()
        self.assertEqual(tasks, [])
        self.assertEqual((self.folder / "index.sqlite").stat().st_mtime_ns, before)

    def test_photo_without_image_gets_the_camera_part_only(self):
        sha = add(self.folder, 1, image=False)
        self.run_all()
        self.assertEqual([row[:2] for row in self.rows()], [(sha, "shot")])
        self.assertEqual(self.run_all()[0], [])
        self.assertEqual(measure.load(self.folder).files, [])

    def test_new_version_repeats_only_that_part(self):
        add(self.folder, 1)
        self.run_all()
        with mock.patch.object(tone, "VERSION", tone.VERSION + 1):
            tasks, _ = self.run_all()
            self.assertEqual([parts for _, parts in tasks], [("tone",)])
            self.assertEqual(self.run_all()[0], [])

    def test_collected_again_is_measured_again(self):
        add(self.folder, 1)
        add(self.folder, 2)
        self.run_all()
        sha = add(self.folder, 2, collected="2026-02-02")
        tasks, _ = self.run_all()
        self.assertEqual([task[0] for task in tasks], [sha])

    def test_bad_photo_is_noted_and_the_others_go_on(self):
        bad, good = add(self.folder, 1), add(self.folder, 2)
        (self.folder / before_name(bad)).write_bytes(b"nothing")
        _, outcome = self.run_all()
        self.assertEqual(outcome, (2, 1, False))
        problems = {row[0] for row in self.rows() if row[4]}
        self.assertEqual(problems, {bad})
        self.assertEqual(measure.load(self.folder).files, [good])

    def test_one_bad_measurement_does_not_spoil_the_rest(self):
        add(self.folder, 1)
        with mock.patch.object(tone, "measure", side_effect=ValueError("odd")):
            self.run_all()
        failed = [(row[1], row[4]) for row in self.rows() if row[4]]
        self.assertEqual(failed, [("tone", "ValueError: odd")])
        self.assertEqual(sum(row[3] is not None for row in self.rows()), len(measure.PARTS) - 1)

    def test_removed_photo_is_forgotten(self):
        add(self.folder, 1)
        kept = add(self.folder, 2)
        self.run_all()
        archive = Archive(self.folder)
        archive.db.execute("DELETE FROM files WHERE sha256 != ?", (kept,))
        archive.db.execute("DELETE FROM images WHERE sha256 != ?", (kept,))
        archive.close()
        self.run_all()
        self.assertEqual({row[0] for row in self.rows()}, {kept})

    def test_crash_marks_only_the_guilty_photo(self):
        shas = [add(self.folder, number) for number in range(1, 12)]
        guilty = shas[4]

        class Crashing(Here):
            def submit(self, action, tasks):
                if any(sha == guilty for sha, _ in tasks):
                    future = Future()
                    future.set_exception(BrokenProcessPool())
                    return future
                return super().submit(action, tasks)

        _, outcome = self.run_all(Crashing)
        self.assertEqual(outcome, (11, 1, False))
        crashed = {row[0] for row in self.rows() if row[4]}
        self.assertEqual(crashed, {guilty})
        self.assertEqual(len(measure.load(self.folder).files), 10)

    def test_stopping_keeps_what_is_done(self):
        for number in range(1, 40):
            add(self.folder, number)
        calls = []

        class Stopped(Here):
            def submit(self, action, tasks):
                calls.append(tasks)
                if len(calls) == 3:
                    raise KeyboardInterrupt
                return super().submit(action, tasks)

        _, (done, _, stopped) = self.run_all(Stopped)
        self.assertTrue(stopped)
        saved = len({row[0] for row in self.rows()})
        self.assertGreater(saved, 0)
        self.assertLess(saved, 39)
        self.assertEqual(saved, done)
        tasks, _ = self.run_all()
        self.assertEqual(len(tasks), 39 - saved)

    def test_load(self):
        shas = sorted(add(self.folder, number) for number in (1, 2, 3))
        self.run_all()
        table = measure.load(self.folder)
        self.assertEqual(table.files, shas)
        self.assertEqual(table.numbers.shape, (3, len(table.names)))
        self.assertEqual(table.words["shot.camera"], ["NIKON Z 6"] * 3)
        self.assertEqual(table.words["shot.lens"], ["A lens"] * 3)
        self.assertTrue(np.allclose(table.get("shot.iso"), np.log2(400), atol=1e-3))
        self.assertTrue(np.isnan(table.get("shot.aperture")).all())
        self.assertFalse(set(table.names) & set(table.words))

    def test_missing_word_is_not_a_number(self):
        add(self.folder, 1)
        add(self.folder, 2)
        self.run_all()
        results = measure.open_results(self.folder)
        sha, data = results.execute(
            "SELECT sha256, data FROM measured WHERE part = 'shot'").fetchone()
        results.execute("UPDATE measured SET data = ? WHERE sha256 = ? AND part = 'shot'",
                        (json.dumps({**json.loads(data), "lens": None}), sha))
        results.commit()
        results.close()
        table = measure.load(self.folder)
        self.assertNotIn("shot.lens", table.names)
        self.assertEqual(sorted(table.words["shot.lens"]), ["", "A lens"])

    def test_no_archive(self):
        with self.assertRaises(ArchiveError):
            measure.open_index(self.folder)

    def test_archive_cannot_be_changed(self):
        add(self.folder, 1)
        index = measure.open_index(self.folder)
        self.addCleanup(index.close)
        with self.assertRaises(measure.sqlite3.OperationalError):
            index.execute("DELETE FROM files")

    @unittest.skipUnless(os.name == "nt", "the real thing, on this PC")
    def test_with_real_workers(self):
        for number in range(1, 4):
            add(self.folder, number)
        _, outcome = self.run_all(measure.new_pool)
        self.assertEqual(outcome, (3, 0, False))


if __name__ == "__main__":
    unittest.main()
