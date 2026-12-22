import unittest

from style_learner import settings as s

SLIDER = {slider.key: slider for slider in s.SLIDERS}


class Sliders(unittest.TestCase):
    def test_names_are_unique(self):
        self.assertEqual(len(SLIDER), len(s.SLIDERS))

    def test_missing_means_untouched(self):
        self.assertFalse(s.is_moved({}, SLIDER["Exposure2012"]))
        self.assertFalse(s.is_moved({"PerspectiveScale": 100}, SLIDER["PerspectiveScale"]))
        self.assertTrue(s.is_moved({"PerspectiveScale": 101}, SLIDER["PerspectiveScale"]))

    def test_panel_switched_off_does_not_count(self):
        settings = {"RedHue": 20, "EnableCalibration": False}
        self.assertFalse(s.is_moved(settings, SLIDER["RedHue"]))
        self.assertTrue(s.is_moved({"RedHue": 20}, SLIDER["RedHue"]))

    def test_crop(self):
        self.assertFalse(s.is_cropped({"CropLeft": 0, "CropRight": 1}))
        self.assertTrue(s.is_cropped({"CropRight": 0.9}))


class ChangedGroups(unittest.TestCase):
    def test_nothing_changed(self):
        self.assertEqual(s.changed_groups({}, {}), set())

    def test_what_lightroom_set_at_import_is_not_an_edit(self):
        start = {"Exposure2012": 0.33, "Highlights2012": -21}
        self.assertEqual(s.changed_groups(dict(start), start), set())
        self.assertEqual(
            s.changed_groups({"Exposure2012": 0.5, "Highlights2012": -21}, start),
            {s.TONE},
        )

    def test_putting_it_back_to_zero_is_an_edit(self):
        self.assertEqual(s.changed_groups({}, {"Exposure2012": 0.33}), {s.TONE})

    def test_groups(self):
        self.assertEqual(s.changed_groups({"CropAngle": 1.5}, {}), {s.STRAIGHT})
        self.assertEqual(s.changed_groups({"PerspectiveUpright": 4}, {}), {s.STRAIGHT})
        self.assertEqual(s.changed_groups({"RedHue": 5}, {}), {s.COLOUR})
        self.assertEqual(s.changed_groups({"ConvertToGrayscale": True}, {}), {s.COLOUR})
        self.assertEqual(
            s.changed_groups({"ToneCurvePV2012": [0, 0, 128, 140, 255, 255]}, {}), {s.TONE}
        )

    def test_profile_and_lens_do_not_count(self):
        self.assertEqual(
            s.changed_groups({"CameraProfile": "x", "LensProfileEnable": 1}, {}), set()
        )

    def test_white_balance(self):
        as_shot = {"WhiteBalance": "As Shot"}
        self.assertEqual(
            s.changed_groups({"WhiteBalance": "As Shot", "Temperature": 5200}, as_shot), set()
        )
        self.assertEqual(
            s.changed_groups({"WhiteBalance": "Custom", "Temperature": 5200}, as_shot),
            {s.BALANCE},
        )
        custom = {"WhiteBalance": "Custom", "Temperature": 5200, "Tint": 1}
        self.assertEqual(s.changed_groups(dict(custom), custom), set())
        self.assertEqual(
            s.changed_groups({**custom, "Temperature": 5300}, custom), {s.BALANCE}
        )


if __name__ == "__main__":
    unittest.main()
