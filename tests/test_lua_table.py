import unittest
import zlib

from style_learner.lua_table import SettingsError, parse, unpack


class Parse(unittest.TestCase):
    def test_like_lightroom_writes_it(self):
        text = (
            's = { AILook = {  },\nBlacks2012 = -12,\nCameraProfile = "Camera Standard v2",\n'
            "ConvertToGrayscale = false,\nExposure2012 = 1.18,\n"
            "ToneCurvePV2012 = { 0,\n0,\n255,\n255 },\n"
            'WhiteBalance = "As Shot" }\n'
        )
        self.assertEqual(
            parse(text),
            {
                "AILook": [],
                "Blacks2012": -12,
                "CameraProfile": "Camera Standard v2",
                "ConvertToGrayscale": False,
                "Exposure2012": 1.18,
                "ToneCurvePV2012": [0, 0, 255, 255],
                "WhiteBalance": "As Shot",
            },
        )

    def test_tables_inside_tables(self):
        self.assertEqual(
            parse('s = { A = { B = { { C = 1 }, { C = 2 } }, D = "x" } }'),
            {"A": {"B": [{"C": 1}, {"C": 2}], "D": "x"}},
        )

    def test_numbers(self):
        self.assertEqual(
            parse("s = { a = -0.5, b = 1e-05, c = .25, d = +5, e = 7. }"),
            {"a": -0.5, "b": 1e-05, "c": 0.25, "d": 5, "e": 7.0},
        )

    def test_text_with_special_characters(self):
        self.assertEqual(
            parse(r's = { a = "say \"hi\"", b = "C:\\x", c = "1\n2", d = "\065", e = "{,}=" }'),
            {"a": 'say "hi"', "b": "C:\\x", "c": "1\n2", "d": "A", "e": "{,}="},
        )
        self.assertEqual(parse('s = { a = "one\\\ntwo" }'), {"a": "one\ntwo"})

    def test_keys_in_brackets_and_mixed_tables(self):
        self.assertEqual(
            parse('s = { ["my key"] = 1, x = { 5, name = "n", 6 } }'),
            {"my key": 1, "x": {"name": "n", 1: 5, 2: 6}},
        )

    def test_empty(self):
        for text in ("", None, "  \n", "s = {  }"):
            self.assertEqual(parse(text), {})

    def test_damaged_text_is_an_error_not_a_guess(self):
        for text in ("s = { a = 1", "s = { a 1 }", "s = { a = }", "s = { a = 1 } x",
                     's = { a = "x }', "s = { a = 1 b = 2 }", "s = { a = run() }", "?"):
            with self.subTest(text), self.assertRaises(SettingsError):
                parse(text)


class Unpack(unittest.TestCase):
    def pack(self, text):
        data = text.encode("utf-8")
        return len(data).to_bytes(4, "big") + zlib.compress(data)

    def test_round_trip(self):
        self.assertEqual(unpack(self.pack("s = { a = 1 } ä")), "s = { a = 1 } ä")

    def test_nothing_stored(self):
        self.assertEqual(unpack(None), "")
        self.assertEqual(unpack(b""), "")

    def test_wrong_length(self):
        with self.assertRaises(SettingsError):
            unpack(b"\x00\x00\x00\x01" + zlib.compress(b"two"))


if __name__ == "__main__":
    unittest.main()
