"""Which photos are learned from, and which are kept for testing."""

import json
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

from style_learner import examples, measure, wishes
from style_learner.archive import Archive, pack
from style_learner.survey import CAMERA_RAW, DENOISED
from tests.test_measure import Here, add

DAY = 86400.0


def step(name, text="", change=None, created=0.0):
    data = text.encode("utf-8")
    blob = len(data).to_bytes(4, "big") + zlib.compress(data) if text else None
    return ("step", name, None, change, created, "", blob)


def table(**values):
    return "s = {" + ", ".join(f"{k} = {v}" for k, v in values.items()) + "}"


AUTO = dict(Exposure2012=0.5, Contrast2012=5, Highlights2012=-60, Shadows2012=40,
            Whites2012=10, Blacks2012=-10, Vibrance=20, Saturation=3)
WAITING = dict.fromkeys(AUTO, -999999)


class Reading(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.folder = Path(holder.name)

    def photo(self, number, settings=None, history=(), kind=CAMERA_RAW, name=None, edited=1,
              virtual=0, taken="2026-01-01T10:00:00", after=None, after_current=1,
              camera="NIKON Z 6"):
        sha = add(self.folder, number)
        archive = Archive(self.folder)
        archive.put_image({
            "uuid": sha, "sha256": sha, "camera": camera, "kind": kind, "edited": edited,
            "virtual": virtual, "expected": f"D:/x/{name or number}.NEF", "taken": taken,
            "orientation": "AB", "settings": pack(settings or table(**AUTO)),
            "before_settings": pack(table(Exposure2012=0)), "metadata": pack(json.dumps({})),
            "after": after, "after_current": after_current}, list(history))
        archive.close()
        return sha

    def read(self):
        index, results = measure.open_index(self.folder), measure.open_results(self.folder)
        try:
            measure.run(self.folder, results, measure.to_do(index, results),
                        say=lambda _: None, workers=1, pool_maker=Here)
        finally:
            index.close()
            results.close()
        return examples.read(self.folder)

    def test_order_and_what_is_left_out(self):
        later = self.photo(1, table(Exposure2012=1), taken="2026-03-01T10:00:00")
        earlier = self.photo(2, taken="2026-02-01T10:00:00.25")
        self.photo(3, edited=0)
        self.photo(4, virtual=1)
        self.photo(5, kind="Merged HDR DNG")
        found = self.read()
        self.assertEqual(found.uuid, [earlier, later])
        self.assertEqual([t["Exposure2012"] for t in found.settings], [0.5, 1])
        self.assertEqual(found.start[0]["Exposure2012"], 0)
        self.assertEqual(found.numbers.shape, (2, len(found.names)))
        self.assertFalse(np.isnan(found.get("tone.p50")).any())

    def test_the_z6_ii_is_learned_as_the_z6(self):
        self.photo(1, camera="NIKON Z 6_2")
        self.photo(2, camera="E-M1MarkII", taken="2026-01-02T10:00:00")
        self.assertEqual(self.read().camera.tolist(), ["NIKON Z 6", "E-M1MarkII"])

    def styled(self, *later, exposure=0.5, vibrance=5, when=0.0):
        given = {**AUTO, "Highlights2012": -55, "Vibrance": 5, "CropAngle": -0.5}
        history = [step("Import"), step("My style", table(CropAngle=-0.5), created=when),
                   step("Auto Settings", table(**AUTO, CropAngle=-0.5)),
                   step("My usual changes", table(**given)), *later]
        final = {**given, "Exposure2012": exposure, "Vibrance": vibrance}
        return table(**final), history

    def test_a_photo_the_plugin_styled(self):
        self.photo(1, *self.styled(step("Exposure", table(Exposure2012=0.8)), exposure=0.8))
        self.photo(2, taken="2026-01-02T10:00:00")
        found = self.read()
        self.assertEqual(found.by_plugin.tolist(), [True, False])
        # Auto as it really was, not as it was after the plugin's own changes.
        self.assertEqual(found.auto[0], AUTO)
        self.assertEqual(found.plugin[0]["Vibrance"], 5)
        self.assertEqual(found.plugin[0]["Exposure2012"], 0.5)  # before your step
        self.assertEqual(found.settings[0]["Exposure2012"], 0.8)

    def test_the_wish_in_a_photo_the_plugin_styled(self):
        self.photo(1, *self.styled(when=100.0))
        self.photo(2, *self.styled(when=900.0), taken="2026-01-02T10:00:00")
        self.photo(3, taken="2026-01-03T10:00:00")
        # You pressed Auto again, so what the plugin added is gone.
        self.photo(4, *self.styled(step("Auto Settings", table(**WAITING)), when=100.0),
                   taken="2026-01-04T10:00:00")
        unknown = self.read().wish
        self.assertEqual(np.isnan(unknown).tolist(), [True, True, False, False])
        zero = examples.LIGHTROOM_ZERO
        (self.folder / wishes.FILE).write_text(json.dumps(
            [{"from": 0, "vibrance": -5}, {"from": zero + 500, "vibrance": 3}]))
        self.assertEqual(examples.read(self.folder).wish.tolist(), [-5, 3, 0, 0])

    def test_auto_or_reset_after_the_plugin_is_not_the_plugins(self):
        self.photo(1, *self.styled(step("Auto Settings", table(**WAITING))))
        self.photo(2, *self.styled(step("Reset Settings")), taken="2026-01-02T10:00:00")
        found = self.read()
        self.assertEqual(found.by_plugin.tolist(), [True, False])
        self.assertEqual(found.plugin[0]["Vibrance"], 5)
        self.assertEqual(found.auto[0]["Vibrance"], 5)  # the last Auto gave the final values

    def test_z6_ii_profile_has_the_z6_name(self):
        named = 's = { CameraProfile = "Camera Standard", Vibrance = 5 }'
        self.photo(1, named, camera="NIKON Z 6_2")
        self.photo(2, named, camera="E-M1MarkII", taken="2026-01-02T10:00:00")
        self.assertEqual([s["CameraProfile"] for s in self.read().settings],
                         ["Camera Standard v2", "Camera Standard"])

    def test_auto_is_found_in_the_history(self):
        mine = dict(AUTO, Highlights2012=-50)
        sha = self.photo(1, table(**mine), [
            step("Import (1/1/2026)", table(Exposure2012=0), created=1),
            step("Auto Settings", table(**WAITING), created=2),
            step("Highlights", table(**mine), change="+10", created=3)])
        self.photo(2, history=[step("Import (1/1/2026)", table(Exposure2012=0))])
        found = self.read()
        self.assertEqual(found.auto[found.uuid.index(sha)], AUTO)
        self.assertIsNone(found.auto[1 - found.uuid.index(sha)])

    def test_auto_as_the_last_step(self):
        self.photo(1, table(**AUTO), [step("Auto Settings", table(**WAITING), created=2)])
        self.assertEqual(self.read().auto, [AUTO])

    def test_reset_undoes_auto(self):
        self.photo(1, table(Exposure2012=1), [
            step("Auto Settings", table(**WAITING), created=2),
            step("Highlights", table(**AUTO), change="+10", created=3),
            step("Reset Settings", table(Exposure2012=0), created=4),
            step("Exposure", table(Exposure2012=1), change="+1", created=5)])
        self.assertEqual(self.read().auto, [None])

    def test_the_denoised_copy_counts_if_worked_on_last(self):
        raw = self.photo(1, table(**AUTO), [
            step("Auto Settings", table(**WAITING), created=2),
            step("Export - Hard Drive (2026)", table(**AUTO), created=99)], name="DSC_1")
        copy = self.photo(2, table(**dict(AUTO, Exposure2012=0.9)),
                          [step("Exposure", table(**dict(AUTO, Exposure2012=0.9)),
                                change="+0.4", created=9)],
                          kind=DENOISED, name="dsc_1-Enhanced-NR", after="after/x.jpg")
        found = self.read()
        self.assertEqual(found.uuid, [raw])  # measured as the RAW file
        self.assertEqual(found.sha256, [raw])
        self.assertEqual(found.edited, [copy])
        self.assertEqual(found.settings[0]["Exposure2012"], 0.9)
        self.assertEqual(found.after, ["after/x.jpg"])
        # The copy has no history of Auto, but it started with the RAW file's edit.
        self.assertEqual(found.auto, [AUTO])

    def test_the_raw_file_counts_if_worked_on_last(self):
        raw = self.photo(1, table(**AUTO), [step("Exposure", table(**AUTO), "+0.1", 20)],
                         name="DSC_1")
        self.photo(2, table(**dict(AUTO, Exposure2012=0.9)),
                   [step("Exposure", table(**AUTO), "+0.4", 9)], kind=DENOISED,
                   name="DSC_1-Enhanced-NR")
        found = self.read()
        self.assertEqual(found.edited, [raw])
        self.assertEqual(found.settings[0]["Exposure2012"], 0.5)

    def test_raw_file_whose_copy_alone_is_edited(self):
        self.photo(1, table(Exposure2012=0), name="DSC_1", edited=0)
        copy = self.photo(2, table(**AUTO), kind=DENOISED, name="DSC_1-Enhanced-NR")
        self.assertEqual(self.read().edited, [copy])

    def test_old_picture_is_not_used(self):
        self.photo(1, after="after/x.jpg", after_current=0)
        self.assertEqual(self.read().after, [None])


class Shoots(unittest.TestCase):
    def test_break_makes_a_new_shoot(self):
        taken = np.array([0, 3600, 20 * 3600, 60 * 3600.0])
        self.assertEqual(list(examples.shoots(taken, ["a", "b", "c", "d"])), [0, 0, 0, 1])

    def test_one_folder_is_one_shoot(self):
        taken = np.array([0, 5, 10, 15]) * DAY
        self.assertEqual(list(examples.shoots(taken, ["a", "b", "c", "a"])), [0, 1, 2, 0])

    def test_folders_join_further_shoots(self):
        taken = np.array([0, 5, 10, 15]) * DAY
        self.assertEqual(list(examples.shoots(taken, ["a", "b", "a", "b"])), [0, 1, 0, 1])
        taken = np.array([0, 5, 5.1, 10]) * DAY
        self.assertEqual(list(examples.shoots(taken, ["a", "a", "b", "b"])), [0, 0, 0, 0])

    def test_no_photos(self):
        self.assertEqual(len(examples.shoots(np.array([]), [])), 0)

    def test_dates(self):
        self.assertEqual(examples.seconds("2026-01-01T10:00:01.25")
                         - examples.seconds("2026-01-01T10:00:00"), 1)
        self.assertEqual(examples.seconds(None), 0)
        self.assertEqual(examples.seconds("sometime"), 0)

    def test_base_name(self):
        self.assertEqual(examples.base_name("D:/a.b/DSC_1-Enhanced-NR.dng"),
                         examples.base_name("D:/a.b/dsc_1.NEF"))
        self.assertNotEqual(examples.base_name("D:/a/1.NEF"), examples.base_name("D:/b/1.NEF"))


class Parts(unittest.TestCase):
    def made(self, sizes, cameras):
        uuid, camera, shoot, taken = [], [], [], []
        for number, (size, name) in enumerate(zip(sizes, cameras)):
            for photo in range(size):
                uuid.append(f"{number:03d}-{photo:04d}")
                camera.append(name)
                shoot.append(number)
                taken.append(number * 10 * DAY + photo)
        n = len(uuid)
        return examples.Examples(
            uuid, uuid, np.array(camera, dtype=object), np.array(taken), ["x"] * n, uuid,
            [{}] * n, uuid, [{}] * n, [None] * n, [None] * n, ["AB"] * n, np.zeros((n, 0)), [],
            {}, shoot=np.array(shoot))

    def test_whole_shoots_of_every_camera(self):
        e = self.made([20] * 100, ["A", "B"] * 50)
        part = examples.parts(e)
        for shoot in range(100):
            self.assertEqual(len(set(part[e.shoot == shoot])), 1)
        self.assertTrue((part[-160:] == examples.LATEST).all())  # 8% at the end
        self.assertTrue((part[:-160] != examples.LATEST).all())
        for camera in ("A", "B"):
            mine = (e.camera == camera) & (part != examples.LATEST)
            share = np.mean(part[mine] == examples.TEST)
            self.assertAlmostEqual(share, 0.1, delta=0.025)
        self.assertEqual(list(part), list(examples.parts(e)))  # the same every time

    def test_the_plugins_shoots_are_not_for_testing(self):
        e = self.made([10] * 60, ["A"] * 60)
        e.plugin = [{} if s >= 40 else None for s in e.shoot]
        part = examples.parts(e)
        self.assertTrue((part[e.shoot >= 40] == examples.LEARN).all())
        self.assertTrue((part == examples.TEST).any())
        self.assertTrue((part[e.shoot == 39] == examples.LATEST).all())  # the newest by hand

    def test_a_big_shoot_is_learned_from(self):
        e = self.made([150] * 20 + [20] * 60, ["A"] * 80)
        self.assertTrue((examples.parts(e)[e.shoot < 20] == examples.LEARN).all())

    def test_test_shoots_are_spread_over_time(self):
        e = self.made([20] * 200, ["A"] * 200)
        tested = set(e.shoot[examples.parts(e) == examples.TEST].tolist())
        self.assertLess(min(tested), 60)
        self.assertGreater(max(tested), 120)


if __name__ == "__main__":
    unittest.main()
