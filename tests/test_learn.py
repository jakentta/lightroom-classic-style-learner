"""Learning, guessing, and the comparison with the real edits."""

import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from style_learner import learn, learn_check
from style_learner.archive import Archive, ArchiveError, pack
from style_learner.examples import LATEST, LEARN, TEST, Examples, parts
from style_learner.survey import AUTO_KEYS

DAY = 86400.0
NAMES = ["tone.p5", "tone.p50", "tone.p95", "shot.focal", "shot.focal_full_frame",
         "detail.sky_share", "shot.scene_light", "colour.as_shot_temperature",
         "colour.as_shot_tint", "shot.lean", "lines.both", "lines.both_agree",
         "lines.both_length", "lines.leaning_amount", "lines.count", "shot.focus_x"]
FAST = {"AUTO_WAY": ({"learning_rate": 0.1, "min_data_in_leaf": 10}, 80),
        "ANGLE_WAY": ({"learning_rate": 0.1, "min_data_in_leaf": 10}, 80),
        "EXTRA_WAY": ({"learning_rate": 0.1, "min_data_in_leaf": 10}, 20)}


def made(shoots=40, size=20, seed=1) -> Examples:
    """Photos with a simple style: Auto follows the brightness, and lines say the angle."""
    rng = np.random.default_rng(seed)
    n = shoots * size
    shoot = np.repeat(np.arange(shoots), size)
    camera = np.where(shoot % 4 == 0, "E-M1MarkII", "NIKON Z 6").astype(object)
    numbers = {name: rng.normal(size=n) for name in NAMES}
    numbers["tone.p50"] = rng.uniform(-6, -1, n)
    numbers["tone.p5"], numbers["tone.p95"] = numbers["tone.p50"] - 3, numbers["tone.p50"] + 2
    numbers["lines.both"] = rng.uniform(-3, 3, n)
    numbers["colour.as_shot_temperature"] = rng.uniform(4000, 6000, n)
    numbers["colour.as_shot_tint"] = rng.uniform(-5, 15, n)
    numbers["shot.focal"] = numbers["shot.focal_full_frame"] = rng.choice([5.0, 6.0, 8.0], n)
    settings, start, auto = [], [], []
    for i in range(n):
        given = dict(Exposure2012=round(-0.4 * (numbers["tone.p50"][i] + 3), 2),
                     Contrast2012=6, Highlights2012=-60 + round(5 * numbers["tone.p95"][i]),
                     Shadows2012=45, Whites2012=10, Blacks2012=-12, Vibrance=20, Saturation=3)
        edit = dict(given, Highlights2012=given["Highlights2012"] + 10, Vibrance=10)
        edit["CropAngle"] = -round(float(numbers["lines.both"][i]), 2)
        edit.update(WhiteBalance="As Shot", Temperature=5000, Tint=0, AutoLateralCA=1,
                    LensProfileEnable=int(camera[i] != "NIKON Z 6"), SharpenEdgeMasking=20,
                    CameraProfile="Camera Vivid" if camera[i] == "E-M1MarkII"
                    else "Camera Standard v2")
        settings.append(edit)
        start.append({"CameraProfile": "Adobe Standard", "Shadows2012": 5})
        auto.append(given if i % 10 else None)
    uuid = [f"{i:036d}" for i in range(n)]
    e = Examples(
        uuid, uuid, camera, np.array([s * 10 * DAY + i % size * 60 for i, s in enumerate(shoot)]),
        [f"D:/{s}" for s in shoot], [f"D:/{s}/secret{i}.NEF" for i, s in enumerate(shoot)],
        settings, uuid, start, auto, [None] * n, ["AB"] * n,
        np.column_stack([numbers[name] for name in NAMES]), list(NAMES),
        {"shot.camera": list(camera), "shot.lens": ["lens A"] * n}, shoot)
    e.part = parts(e)
    return e


class WhatYouDid(unittest.TestCase):
    def level(self, degrees, shape=1.5):
        c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        matrix = [c, -s / shape, 0, s * shape, c, 0, 0, 0, 1]
        return {"PerspectiveUpright": 3,
                "UprightTransform_3": ",".join(f"{v:.9f}" for v in matrix)}

    def test_level(self):
        for degrees in (0.1, -2.5, 4):
            for shape in (1.5, 4 / 3, 2 / 3):
                self.assertAlmostEqual(learn.level_turn(self.level(degrees, shape)), degrees, 5)
        self.assertEqual(learn.level_turn({"PerspectiveUpright": 3}), 0)
        self.assertEqual(learn.level_turn({**self.level(2), "PerspectiveUpright": 0}), 0)
        self.assertEqual(learn.level_turn({**self.level(2), "EnableTransform": False}), 0)

    def test_angle_is_both_turns_together(self):
        self.assertAlmostEqual(learn.angle({**self.level(1), "CropAngle": 0.25}), 0.75, 5)
        self.assertEqual(learn.angle({"CropAngle": -1.5}), 1.5)
        self.assertEqual(learn.angle({}), 0)
        self.assertIsNone(learn.angle({"CropAngle": 12}))  # not straightening
        self.assertIsNone(learn.angle({"PerspectiveUpright": 5}))

    def test_white_balance(self):
        e = made(1, 4)
        e.numbers[:, NAMES.index("colour.as_shot_temperature")] = 5000
        e.numbers[:, NAMES.index("colour.as_shot_tint")] = 3
        e.settings[1].update(WhiteBalance="Custom", Temperature=5500, Tint=10)
        e.settings[2].update(WhiteBalance="Custom", Temperature=5500, CameraProfile="Embedded")
        warm, tint = learn.warmer(e)
        self.assertEqual((warm[0], tint[0]), (0, 0))
        self.assertAlmostEqual(warm[1], 200 - 1e6 / 5500)
        self.assertGreater(warm[1], 0)
        self.assertEqual(tint[1], 7)
        self.assertTrue(np.isnan(warm[2]) and np.isnan(tint[2]))

    def test_auto_that_is_not_known(self):
        found = learn.auto(made(2, 20))
        self.assertTrue(np.isnan(found["Vibrance"][0]))
        self.assertEqual(found["Vibrance"][1], 20)


class HabitsTest(unittest.TestCase):
    def test_only_the_newest_shoots(self):
        e = made(40, 20)
        for i in range(len(e)):
            if e.shoot[i] < 20:  # an old habit
                e.settings[i] = dict(e.settings[i], Vibrance=0, CameraProfile="Old")
        now = learn.habits(e, np.ones(len(e), bool), "NIKON Z 6")
        self.assertEqual(now.change["Vibrance"], -10)
        self.assertEqual(now.change["Highlights2012"], 10)
        self.assertEqual(now.profile, "Camera Standard v2")
        self.assertEqual(now.shoots, learn.CHOICE_SHOOTS)
        then = learn.habits(e, np.ones(len(e), bool), "NIKON Z 6", before=20 * 10 * DAY)
        self.assertEqual(then.change["Vibrance"], -20)
        self.assertEqual(then.profile, "Old")

    def test_lens_corrections_per_lens(self):
        e = made(10, 20)
        lens = e.words["shot.lens"]
        for i in range(0, len(e), 4):
            lens[i] = "lens B"
            e.settings[i] = dict(e.settings[i], LensProfileEnable=1, AutoLateralCA=0)
        found = learn.habits(e, np.ones(len(e), bool), "NIKON Z 6")
        self.assertEqual([found.lens(x) for x in ("lens A", "lens B", "new lens")], [0, 1, 0])
        self.assertEqual(found.remove_fringes, 1)

    def test_look(self):
        e = made(10, 20)
        for s in e.settings:
            s.update(CameraProfile="Adobe Standard", Look={"Name": "Adobe Color", "Amount": 1})
        found = learn.habits(e, np.ones(len(e), bool), "NIKON Z 6")
        self.assertEqual((found.profile, found.look["Name"]), ("Adobe Standard", "Adobe Color"))

    def test_first_shoots_use_later_ones(self):
        e = made(40, 20)
        found = learn.habits(e, np.ones(len(e), bool), "NIKON Z 6", before=-1)
        self.assertEqual(found.shoots, learn.FEW_SHOOTS)
        self.assertEqual(found.change["Vibrance"], -10)

    def test_cameras_share_one_style_but_not_their_profile(self):
        e = made(40, 20)
        e.camera[21] = "E-P2"
        e.settings[21] = dict(e.settings[21], Vibrance=90, CameraProfile="Camera Natural")
        found = learn.habits(e, np.ones(len(e), bool), "E-P2")
        self.assertEqual(found.change["Vibrance"], -10)
        self.assertEqual(found.profile, "Camera Natural")
        olympus = e.camera == "E-M1MarkII"
        for i in np.flatnonzero(olympus):
            e.settings[i] = dict(e.settings[i], Vibrance=0)
        found = learn.habits(e, np.ones(len(e), bool), "E-M1MarkII")
        self.assertEqual(found.change["Vibrance"], -10)  # what most photos have
        self.assertEqual(found.profile, "Camera Vivid")

    def test_the_drone_has_its_own_style(self):
        e = made(40, 20)
        for i in np.flatnonzero(e.shoot % 3 == 0):
            e.camera[i] = "FC8482"
            e.settings[i] = dict(e.settings[i], Vibrance=20)
        everything = np.ones(len(e), bool)
        self.assertEqual(learn.habits(e, everything, "FC8482").change["Vibrance"], 0)
        self.assertEqual(learn.habits(e, everything, "NIKON Z 6").change["Vibrance"], -10)
        # Too few drone photos: then the style of the others is better than nothing.
        usable = (e.camera != "FC8482") | (np.arange(len(e)) < 10)
        self.assertEqual(learn.habits(e, usable, "FC8482").change["Vibrance"], -10)

    def test_a_new_camera(self):
        e = made(40, 20)
        found = learn.newest(e, np.ones(len(e), bool))
        self.assertEqual(set(found), {"", "E-M1MarkII", "NIKON Z 6"})
        self.assertEqual(found[""].profile, "")
        self.assertEqual(found[""].change["Highlights2012"], 10)
        self.assertEqual(found[""].lens("any"), 0)

    def test_the_shoot_itself_is_never_used(self):
        e = made(40, 20)
        for i in np.flatnonzero(np.isin(e.shoot, (1, 30))):
            e.settings[i] = dict(e.settings[i], CameraProfile="Only here")
        usual = learn.habits_for(e, (e.shoot == 1) | (e.shoot == 30))
        # Without other photos of the camera there is no profile to use.
        self.assertEqual({usual[i].profile for i in np.flatnonzero(e.shoot == 1)}, {"Only here"})
        usual = learn.habits_for(e, e.shoot < 3)
        self.assertNotIn("Only here", {usual[i].profile for i in np.flatnonzero(e.shoot == 1)})
        usual = learn.habits_for(e, np.ones(len(e), bool))
        self.assertNotIn("Only here", {usual[i].profile for i in np.flatnonzero(e.shoot == 30)})
        # Nor later shoots, if there are enough before.
        for i in np.flatnonzero(e.shoot > 30):
            e.settings[i] = dict(e.settings[i], Vibrance=90)
        usual = learn.habits_for(e, np.ones(len(e), bool))
        self.assertEqual(usual[int(np.flatnonzero(e.shoot == 30)[0])].change["Vibrance"], -10)

    def rounds(self, corrected, wish):
        """The plugin does shoot after shoot, each with what was learned before it, and you
        correct its Vibrance. Gives the habit before each shoot, from the 21st on."""
        e = made(60, 10)
        e.plugin, e.wished = [None] * len(e), np.zeros(len(e))
        found = []
        for s in range(20, 60):
            habit = learn.habits(e, e.shoot < s, "NIKON Z 6").change
            found.append(habit["Vibrance"])
            for i in np.flatnonzero(e.shoot == s):
                e.auto[i] = e.auto[i] or dict(e.auto[i - 1])
                left = {**e.settings[i], **{k: e.auto[i][k] + habit[k] for k in AUTO_KEYS}}
                left["Vibrance"] += wish(s)
                e.plugin[i], e.wished[i] = left, wish(s)
                e.settings[i] = {**left, "Vibrance": left["Vibrance"] + corrected(s, left)}
        return found

    def test_the_habit_stays_if_nothing_is_corrected(self):
        self.assertEqual(set(self.rounds(lambda s, left: 0, lambda s: -5)), {-10})

    def test_the_habit_follows_corrections_and_then_stays(self):
        # From the 26th shoot on you want 6 more than the habit had been, and move the
        # slider only as long as the plugin does not do that by itself.
        reached = {}

        def corrected(s, left):
            missing = 6 - reached.get(s, 0)
            return missing if s >= 26 else 0

        e = made(60, 10)
        e.plugin, e.wished = [None] * len(e), np.zeros(len(e))
        found = []
        for s in range(20, 60):
            habit = learn.habits(e, e.shoot < s, "NIKON Z 6").change["Vibrance"]
            found.append(habit)
            reached[s] = habit + 10
            for i in np.flatnonzero(e.shoot == s):
                e.auto[i] = e.auto[i] or dict(e.auto[i - 1])
                left = e.auto[i]["Vibrance"] + habit - 5
                e.plugin[i], e.wished[i] = {**e.settings[i], "Vibrance": left}, -5
                e.settings[i] = {**e.settings[i], "Vibrance": left + corrected(s, None)}
        self.assertEqual(found[0], -10)
        self.assertEqual(found[-1], -4)
        self.assertEqual(sorted(found), found)  # it goes there and never past it or back
        self.assertEqual(found.index(-4) + 20, 33)  # when most of the plugin's shoots say so
        self.assertGreater(found[10], -10)  # but it moves before that

    def corrected(self, up, down, by=20.0, key="Highlights2012"):
        """The habit after ten shoots by hand (+10) and ten that the plugin did with +10, when
        this share of the plugin's photos is corrected."""
        e = made(20, 20)
        e.plugin, e.wished = [None] * len(e), np.zeros(len(e))
        for i in np.flatnonzero(e.shoot >= 10):
            e.auto[i] = e.auto[i] or dict(e.auto[i - 1])
            e.plugin[i] = {**e.settings[i], **{k: e.auto[i][k] for k in AUTO_KEYS},
                           "Highlights2012": e.auto[i]["Highlights2012"] + 10}
            share = (i % 20) / 20
            move = by if share < up else -by if share >= 1 - down else 0
            e.settings[i] = {**e.plugin[i], key: e.plugin[i][key] + move}
        return learn.habits(e, np.ones(len(e), bool), "NIKON Z 6").change

    def test_corrections_on_less_than_half_of_the_photos_count(self):
        self.assertEqual(self.corrected(0, 0)["Highlights2012"], 10)
        self.assertEqual(self.corrected(.3, .3)["Highlights2012"], 10)  # both ways: it stays
        some, many = (self.corrected(up, 0)["Highlights2012"] for up in (.2, .45))
        self.assertTrue(10 < some < many < 15, (some, many))
        self.assertEqual(self.corrected(0, .45)["Highlights2012"], 20 - many)
        self.assertEqual(self.corrected(.7, 0)["Highlights2012"], 30)  # most of them: all the way

    def test_a_very_small_change_is_left_out(self):
        self.assertEqual(self.corrected(.2, 0, key="Shadows2012")["Shadows2012"], 0)
        self.assertGreater(self.corrected(.45, 0, key="Shadows2012")["Shadows2012"], 2)
        self.assertEqual(self.corrected(.1, 0, .5, "Exposure2012")["Exposure2012"], 0)
        exposure = self.corrected(.45, 0, .5, "Exposure2012")["Exposure2012"]
        self.assertTrue(.05 <= exposure <= .1, exposure)

    def test_older_photos_do_not_count_twice(self):
        # By hand Vibrance was 10 less than Auto; the plugin gave no change and nobody minded.
        self.assertEqual(self.corrected(0, 0)["Vibrance"], 0)

    def test_another_wish_does_not_change_the_habit(self):
        self.assertEqual(set(self.rounds(lambda s, left: 0, lambda s: -5 if s < 40 else 8)), {-10})

    def test_a_wish_that_is_not_known(self):
        e = made(40, 20)
        e.plugin = [dict(s) if n >= 20 else None for s, n in zip(e.settings, e.shoot)]
        for i in np.flatnonzero(e.by_plugin):
            e.settings[i] = {**e.settings[i], "Vibrance": e.settings[i]["Vibrance"] - 5}
        e.wished = np.where(e.by_plugin, np.nan, 0.0)
        found = learn.habits(e, np.ones(len(e), bool), "NIKON Z 6").change
        self.assertEqual(found["Vibrance"], -10)  # those photos are left out

    def test_the_plugins_own_work_is_not_a_habit(self):
        e = made(40, 20)
        everything = np.ones(len(e), bool)
        # The plugin did the newest 20 shoots: the habit (-10) and the wish for 5 less.
        e.plugin, e.wished = [None] * len(e), np.where(e.shoot >= 20, -5.0, 0.0)
        for i in np.flatnonzero(e.shoot >= 20):
            given = e.settings[i]["Vibrance"] - 5
            e.settings[i] = {**e.settings[i], "Vibrance": given}
            e.plugin[i] = dict(e.settings[i])
        self.assertEqual(learn.habits(e, everything, "NIKON Z 6").change["Vibrance"], -10)
        # Without taking the wish off the habit would move by 5, each time again.
        e.wished = None
        self.assertEqual(learn.habits(e, everything, "NIKON Z 6").change["Vibrance"], -15)
        first, second = np.flatnonzero(e.by_plugin)[:2]
        e.settings[first] = {**e.settings[first], "CropAngle": 4.0, "Exposure2012": 3.0}
        e.plugin[first] = {**e.plugin[first], "Exposure2012": 2.5}
        angles = learn.real(e)[learn.ANGLE]
        self.assertEqual(angles[first], -4)  # Your own turn
        self.assertTrue(np.isnan(angles[second]))  # the tool's guess, left as it was
        self.assertFalse(np.isnan(angles[~e.by_plugin]).any())
        said = "\n".join(learn.after_plugin(e))
        self.assertIn("400 photos were styled by the plugin", said)
        self.assertIn("the turn on 1", said)
        self.assertIn("Exposure on 1 (1 up, 0 down), mostly by +0.50", said)
        self.assertNotIn("Vibrance", said)
        e.plugin = None
        self.assertEqual(learn.after_plugin(e), [])

    def test_nothing_to_learn_from(self):
        e = made(2, 20)
        with self.assertRaises(ArchiveError):
            learn.habits(e, np.zeros(len(e), bool), "NIKON Z 6")


class InputsTest(unittest.TestCase):
    def test_rare_and_unknown_words(self):
        e = made(10, 20)
        e.words["shot.lens"][:3] = ["rare lens"] * 3
        inputs = learn.Inputs.learn(e, np.ones(len(e), bool))
        self.assertEqual(inputs.words["shot.lens"], ["lens A"])
        table = inputs.table(["tone.p50"], np.array([[-3.0], [-2.0]]),
                             {"shot.lens": ["lens A", "other"]}, ["Camera Vivid", "x"])
        column = {name: n for n, name in enumerate(inputs.columns)}
        self.assertEqual(list(table[:, column["tone.p50"]]), [-3, -2])
        self.assertTrue(np.isnan(table[:, column["tone.p95"]]).all())  # not measured
        self.assertEqual(table[0, column["shot.lens"]], 0)
        self.assertTrue(np.isnan(table[1, column["shot.lens"]]))
        self.assertTrue(np.isnan(table[0, column["shot.camera"]]))
        self.assertFalse(np.isnan(table[0, column["profile"]]))
        self.assertTrue(np.isnan(table[1, column["profile"]]))

    def test_only_usable_photos_count(self):
        e = made(10, 20)
        usable = e.camera == "NIKON Z 6"
        self.assertEqual(learn.Inputs.learn(e, usable).words["shot.camera"], ["NIKON Z 6"])

    def test_mirror(self):
        columns = ["shot.lean", "lines.both", "lines.both_agree", "lines.both_length",
                   "lines.leaning_amount", "lines.count", "shot.focus_x", "tone.p50"]
        table = np.array([[1.0, 2, 3, 4, 5, 6, 0.2, 7]])
        seen = learn.mirrored(columns, table)
        np.testing.assert_allclose(seen, [[-1, -2, 3, 4, 5, 6, 0.8, 7]])
        np.testing.assert_allclose(learn.mirrored(columns, seen), table)

    def test_tidy(self):
        values = np.array([0.1234, 7.0, -7.0])
        np.testing.assert_allclose(learn.tidy("Exposure2012", values), [0.12, 5, -5])
        np.testing.assert_allclose(learn.tidy("Shadows2012", np.array([12.6, 130, -130])),
                                   [13, 100, -100])
        np.testing.assert_allclose(learn.tidy("SharpenEdgeMasking", np.array([-4.0])), [0])
        np.testing.assert_allclose(learn.tidy_angle(np.array([0.19, -0.19, 0.212, -1.2])),
                                   [0, 0, 0.26, -1.5])


class Learning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with mock.patch.multiple(learn, **FAST):
            cls.e = made(60, 20)
            cls.models = learn.fit(cls.e, cls.e.part == LEARN, say=lambda _: None,
                                   extras=True)
        cls.c = learn_check.Comparison.make(cls.e, cls.models)

    def test_comes_closer_than_the_usual_value(self):
        here = self.c.part(TEST)
        self.assertGreater(here.sum(), 50)
        for key, room in (("Exposure2012", 0.3), ("Highlights2012", 0.5)):
            off = learn_check.miss(self.c.guess.alone[key], self.c.real[key], here)
            usual = learn_check.miss(np.full(len(self.e), self.c.usual[key]),
                                     self.c.real[key], here)
            self.assertLess(off, room * usual)

    def test_after_auto_it_is_exact_here(self):
        known = self.c.tested & self.c.with_auto
        for key in AUTO_KEYS:
            self.assertEqual(learn_check.miss(self.c.guess.after_auto[key], self.c.real[key],
                                              known), 0)
        unknown = ~self.c.with_auto
        self.assertTrue(np.isnan(self.c.guess.after_auto["Vibrance"][unknown]).all())

    def test_angle(self):
        here = self.c.part(TEST)
        off = np.abs(self.c.guess.alone["angle"] - self.c.real["angle"])[here]
        self.assertLess(np.median(off), 0.25)

    def test_angle_is_the_opposite_in_a_mirror(self):
        table = self.models.table(self.e, ["Camera Vivid"] * len(self.e))
        there = self.models.guess(table)["angle"]
        back = self.models.guess(learn.mirrored(self.models.inputs.columns, table))["angle"]
        np.testing.assert_allclose(there, -back, atol=1e-9)

    def test_choices(self):
        z6 = self.e.camera == "NIKON Z 6"
        self.assertEqual({self.c.guess.profile[i] for i in np.flatnonzero(z6)},
                         {"Camera Standard v2"})
        self.assertEqual(set(self.c.guess.lens_profile[z6].tolist()), {0})
        self.assertEqual(set(self.c.guess.lens_profile[~z6].tolist()), {1})

    def test_habits_of_test_photos_are_not_used(self):
        e = made(60, 20)
        for i in np.flatnonzero(e.part != LEARN):
            e.settings[i] = dict(e.settings[i], CameraProfile="Only in test", Vibrance=90)
        c = learn_check.Comparison.make(e, self.models)
        self.assertNotIn("Only in test", c.guess.profile)
        self.assertEqual(c.usual["Vibrance"], 10)
        self.assertLess(np.nanmax(c.guess.after_auto["Vibrance"]), 50)

    def test_test_photos_are_not_learned_from(self):
        seen = []

        def spy(table, target, *rest):
            seen.append(len(target))
            return mock.Mock()

        with mock.patch.object(learn, "train", spy):
            learn.fit(self.e, self.e.part == LEARN, say=lambda _: None)
        count = int((self.e.part == LEARN).sum())
        self.assertEqual(set(seen), {count, 2 * count})  # the angle: each also in a mirror
        wrong = learn.real(self.e)
        self.assertLess(count, len(wrong["Vibrance"]))

    def test_saving_and_loading_gives_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            place = Path(folder) / "kansio ä" / "test"
            usual = learn.newest(self.e, self.e.part == LEARN)
            learn.save(place, self.models, usual, {"photos": 1})
            learn.save(place, self.models, usual, {"photos": 2})  # replaces the old one
            models, habits, about = learn.load(place)
            self.assertEqual(about["photos"], 2)
            self.assertEqual(habits["NIKON Z 6"], usual["NIKON Z 6"])
            table = self.models.table(self.e, ["Camera Vivid"] * len(self.e))
            for key, values in self.models.guess(table).items():
                np.testing.assert_allclose(models.guess(models.table(
                    self.e, ["Camera Vivid"] * len(self.e)))[key], values)
            self.assertEqual([p.name for p in place.parent.iterdir()], ["test"])
            about_file = json.loads((place / "learned.json").read_text(encoding="utf-8"))
            self.assertNotIn("secret", json.dumps(about_file))
            about_file["version"] = -1
            (place / "learned.json").write_text(json.dumps(about_file), encoding="utf-8")
            with self.assertRaises(ArchiveError):
                learn.load(place)
            with self.assertRaises(ArchiveError):
                learn.load(Path(folder) / "nothing")

    def test_newest_versions(self):
        e = made(1, 4)
        e.settings = [{"Version": "9.10", "ProcessVersion": "11.0"},
                      {"Version": "18.2.2", "ProcessVersion": "15.4"},
                      {"Version": "18.10", "ProcessVersion": "15.5"}, {"Version": "20.0"}]
        self.assertEqual(learn.newest_versions(e), {"Version": "18.10", "ProcessVersion": "15.5"})
        e.settings = [{}] * 4
        self.assertEqual(learn.newest_versions(e)["ProcessVersion"], "15.4")

    def test_says_what_is_missing(self):
        e = made(40, 20)
        learn.check_enough(e, e.part == LEARN)
        with self.assertRaisesRegex(ArchiveError, "800 edited photos in 40 shoots, 720 started"):
            learn.check_enough(e, np.zeros(len(e), bool))
        e.auto = [None] * len(e)
        with self.assertRaisesRegex(ArchiveError, "only understands Lightroom in English"):
            learn.check_enough(e, e.part == LEARN)

    def test_too_few_photos(self):
        e = made(1, 10)
        with self.assertRaises(ArchiveError):
            learn.fit(e, np.ones(len(e), bool), say=lambda _: None)

    # --- the comparison

    def test_miss_and_close(self):
        guessed, wanted = np.arange(20.0), np.arange(20.0) + 1
        everywhere = np.ones(20, bool)
        self.assertEqual(learn_check.miss(guessed, wanted, everywhere), 1)
        self.assertEqual(learn_check.close(guessed, wanted, everywhere, 1), 100)
        self.assertEqual(learn_check.close(guessed, wanted, everywhere, 0.9), 0)
        wanted[:5] = np.nan
        self.assertEqual(learn_check.miss(guessed, wanted, everywhere), 1)
        wanted[:15] = np.nan  # too few are left to say anything
        self.assertTrue(np.isnan(learn_check.miss(guessed, wanted, everywhere)))

    def test_twins(self):
        e = made(1, 4)
        for name in ("tone.p5", "tone.p50", "tone.p95", "shot.focal"):
            e.numbers[:, NAMES.index(name)] = 1
        e.taken[:] = [0, 1, 2, 10]
        e.numbers[2, NAMES.index("tone.p50")] = 2
        self.assertEqual(learn_check.twins(e), [(0, 1)])
        e.camera[:] = ["a", "b", "a", "b"]
        self.assertEqual(learn_check.twins(e), [])

    def test_kinds(self):
        e = made(1, 5)
        e.camera[:] = ["FC8482"] + ["NIKON Z 6"] * 4
        for name, values in (("shot.focal_full_frame", [4, 8, 8, 5, 5]),
                             ("detail.sky_share", [0, 0.9, 0.1, 0.9, 0.9]),
                             ("shot.scene_light", [12, 12, 12, 3, 12])):
            e.numbers[:, NAMES.index(name)] = values
        self.assertEqual(list(learn_check.kinds(e)), [
            "Drone", "Long lens, mostly sky", "Long lens", "Dark place", "Other photos"])

    def test_level_table_compares_with_the_turn_of_level(self):
        e = made(60, 20)
        test = WhatYouDid()
        for i in range(len(e)):
            e.settings[i] = {**e.settings[i], **test.level(1.0), "CropAngle": 0}
        table = learn_check.level_table(learn_check.Comparison.make(e, self.models))
        self.assertEqual(len(table.rows), 1)  # none was turned after Level
        self.assertEqual(table.rows[0][2], "1.00")  # left alone
        self.assertEqual(table.rows[0][4], "0.00")  # Level itself

    def test_styles_table_sees_a_style_of_its_own(self):
        e = made(60, 20)
        e.numbers[:, NAMES.index("shot.scene_light")] = 12
        e.numbers[:, NAMES.index("shot.focal_full_frame")] = np.where(
            np.arange(len(e)) % 3 == 0, 9, 4)
        e.numbers[:, NAMES.index("detail.sky_share")] = 0
        for i in range(0, len(e), 3):  # long lens photos get other Highlights
            if e.auto[i]:
                e.settings[i] = dict(e.settings[i], Highlights2012=e.auto[i][
                    "Highlights2012"] + 40)
        c = learn_check.Comparison.make(e, self.models)
        self.assertIsNone(learn_check.styles_table(c, "Drone"))
        rows = {row[0]: row for row in learn_check.styles_table(c).rows}
        self.assertGreater(float(rows["One style for everything"][2]), 8)
        self.assertEqual(float(rows["A style per kind of photo"][2]), 0)
        self.assertLess(float(rows["A style per camera and kind"][2]), 4)

    def test_summary(self):
        rows = {row[0]: row[1] for row in learn_check.summary_table(self.c).rows}
        self.assertIn("in 100% (newest shoots 100%) of the photos",
                      rows["Brightness and colour sliders, if Lightroom does Auto first"])
        self.assertIn("Right in 100% (newest shoots 100%)", rows["Camera profile"])
        self.assertRegex(rows["Straightening"], r"turns [89]\d% .* further away")
        # Bolder turns (learn.BOLD) may overshoot on a few made-up photos.
        self.assertRegex(rows["Straightening"], r"and [0-2]% \(newest shoots [0-2]%\) further away")

    def test_whole_report(self):
        e = made(60, 20)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            archive = Archive(folder)
            for number, uuid in enumerate(e.uuid):
                archive.put_image({"uuid": uuid, "metadata": pack(json.dumps(
                    {"keywords": ["place / secret word"] if number < 12 else []}))}, [])
            archive.put_image({"uuid": "another", "metadata": pack(json.dumps(
                {"keywords": ["x"], "collections": ["y"]}))}, [])  # not one of the examples
            archive.close()
            Image.new("RGB", (90, 60), (200, 10, 10)).save(folder / "a.jpg")
            tested = np.flatnonzero(e.part != LEARN)
            for i in tested[:30]:
                e.after[i], e.orientation[i] = "a.jpg", "DA"
            e.after[tested[30]] = "gone.jpg"
            said = io.StringIO()
            with mock.patch.object(learn_check, "REPORTS", folder):
                learn_check.check(folder, e, self.models, "report",
                                  lambda text: print(text, file=said))
            page = (folder / "report.html").read_text(encoding="utf-8")
        self.assertIn("secret", page)  # photo names are in the local page only
        self.assertNotIn("secret", said.getvalue())
        self.assertNotIn("secret word", page)
        self.assertEqual(page.count("<section class='shot'>"), 30)
        self.assertIn("Photos with a keyword | 12 | 1.0", said.getvalue())
        for text in ("Straightening", "What you change after Auto", "Are separate styles needed",
                     "Choices: how often right", "kept for testing", "the newest shoots"):
            self.assertIn(text, page)
        self.assertNotIn(" nan", said.getvalue())

    def test_command(self):
        e = made(60, 20)
        with tempfile.TemporaryDirectory() as name, mock.patch.multiple(learn, **FAST), \
                mock.patch.object(learn, "read", return_value=e), \
                mock.patch.object(learn.measure, "open_index"), \
                mock.patch.object(learn.defaults, "learn", return_value={"NIKON Z 6": []}), \
                mock.patch.object(learn_check, "check") as check:
            self.assertEqual(learn.learn(Path(name), "report", say=lambda _: None), 0)
            check.assert_called_once()
            tested, _, about = learn.load(Path(name) / "learned" / "test")
            _, usual, everything = learn.load(Path(name) / "learned" / "all")
        self.assertEqual(about["photos"], int((e.part == LEARN).sum()))
        self.assertEqual(everything["photos"], len(e))
        self.assertEqual(everything["defaults"], {"NIKON Z 6": []})
        self.assertEqual(about["versions"], {"Version": "19.0.1", "ProcessVersion": "15.4"})
        self.assertEqual(set(tested.boosters), {*AUTO_KEYS, "angle", *learn.EXTRAS})
        self.assertEqual(everything["models"], [*AUTO_KEYS, "angle"])
        self.assertIn(LATEST, e.part)
        self.assertEqual(usual["E-M1MarkII"].profile, "Camera Vivid")


if __name__ == "__main__":
    unittest.main()
