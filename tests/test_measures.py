"""The measurements themselves, on pictures made by the tests."""

import json
import math
import struct
import unittest

import cv2
import numpy as np

from style_learner.archive import pack
from style_learner.measures import (
    balance, cameras, colour, detail, layout, lines, opcodes, shot, tone,
)
from style_learner.measures.photo import Photo, rounded, upright

Z6 = cameras.CAMERAS["NIKON Z 6"]
NEUTRAL = (0.5, 1.0, 0.7)


def info(white=15520, as_shot=None, flip=0):
    levels = as_shot or [1 / v for v in NEUTRAL]
    return {"as_shot": [*levels, 0], "balance": [2.0, 1.0, 1.5, 0], "applied": [1.0, 0.5, 0.75],
            "black": [1008] * 4, "white": white, "xyz_to_camera": np.eye(4)[:, :3].tolist(),
            "sizes": {"flip": flip}}


def made(light, path="a.dng", dump=None, details=None, colours=None, **more):
    """A photo with this much light in each place. 1 is white. Grey unless told otherwise."""
    light = np.asarray(light, np.float64)
    if light.ndim == 2:
        light = light[:, :, None] * np.array(colours or NEUTRAL)
    details = details or info()
    image = np.clip(light * np.array(details["applied"]) * 65535, 0, 65535).round()
    dump = {"IFD0:Model": {"val": "NIKON Z 6"}, "IFD0:BaselineExposure": {"num": 0}, **(dump or {})}
    return Photo(image.astype(np.uint16), details, dump, path, **more)


def noise(shape, seed=1, low=0.02, high=0.4):
    return np.random.default_rng(seed).uniform(low, high, shape)


class Balance(unittest.TestCase):
    def test_known_lights(self):
        for xy, kelvin in ((balance.D50, 5001), (balance.D65, 6504), ((0.44757, 0.40745), 2856)):
            found, tint = balance.temperature(xy)
            self.assertAlmostEqual(found / kelvin, 1, delta=0.005)
            self.assertLess(abs(tint), 15)

    def test_lamp_light_has_no_tint(self):
        self.assertAlmostEqual(balance.temperature((0.44757, 0.40745))[1], 0, delta=0.5)

    def test_greener_light_gets_more_tint(self):
        # In Lightroom a plus Tint adds magenta, which makes up for green light.
        x, y = balance.D50
        self.assertGreater(balance.temperature((x, y + 0.01))[1], balance.temperature((x, y))[1])

    def test_there_and_back(self):
        for kelvin, xy in ((3000, (0.4369, 0.4041)), (5500, (0.3325, 0.3411))):
            xyz = np.array([xy[0] / xy[1], 1, (1 - sum(xy)) / xy[1]])
            seen = balance.matrix_at(Z6, balance.temperature(xy)[0]) @ xyz
            found = balance.white_point(seen / seen.max(), Z6, np.eye(3))
            np.testing.assert_allclose(found, xy, atol=1e-4)

    def test_less_red_in_grey_means_colder_light(self):
        warm = balance.temperature(balance.white_point((0.6, 1, 0.5), Z6, np.eye(3)))[0]
        cold = balance.temperature(balance.white_point((0.4, 1, 0.8), Z6, np.eye(3)))[0]
        self.assertLess(warm, cold)

    def test_grey_stays_grey(self):
        matrix = balance.to_srgb(NEUTRAL, Z6, np.eye(3))
        np.testing.assert_allclose(matrix @ np.array(NEUTRAL), 1, atol=1e-9)

    def test_lamp_light_uses_the_warm_matrix(self):
        np.testing.assert_allclose(balance.matrix_at(Z6, 2856).ravel(), Z6.warm)
        np.testing.assert_allclose(balance.matrix_at(Z6, 2000).ravel(), Z6.warm)
        np.testing.assert_allclose(balance.matrix_at(Z6, 6504).ravel(), Z6.cool)
        np.testing.assert_allclose(balance.matrix_at(Z6, 9000).ravel(), Z6.cool)

    def test_colours_stay_the_same_in_lamp_light(self):
        # An orange cloth in lamp light must come out as the same orange as in daylight.
        cloth = np.array([0.4, 0.2, 0.1])
        to_xyz = np.linalg.inv(balance._XYZ_TO_SRGB)
        lamp = np.array([0.44757, 0.40745])
        day, night = balance._xyz(balance.D65), balance._xyz(lamp)
        cones = balance._BRADFORD
        there = np.linalg.inv(cones) @ np.diag((cones @ night) / (cones @ day)) @ cones
        sees = balance.matrix_at(Z6, balance.temperature(lamp)[0])
        neutral, sensor = sees @ night, sees @ (there @ (to_xyz @ cloth))
        matrix = balance.to_srgb(neutral, Z6, np.eye(3))
        np.testing.assert_allclose(matrix @ sensor, cloth, atol=0.004)

    def test_impossible_colour_does_not_stop_the_run(self):
        self.assertTrue(np.isfinite(balance.white_point((1, 0.001, 1), Z6, np.eye(3))).all())


class Cameras(unittest.TestCase):
    def test_raw_and_dng_end_up_equally_bright(self):
        # The same light on the sensor, as stored in a RAW file and in a denoised DNG.
        sensor = 8000
        raw = (sensor - 1008) / (16383 - 1008)
        dng = (sensor - 1008) / (15520 - 1008)
        a = raw * cameras.brightness_scale(Z6, info(16383), dng=False)
        b = dng * cameras.brightness_scale(Z6, info(15520), dng=True)
        self.assertAlmostEqual(a, b, places=9)

    def test_twelve_bit_files(self):
        twelve = {"black": [252] * 4, "white": 4095}
        self.assertAlmostEqual(cameras.brightness_scale(Z6, twelve, False), 1.0595, delta=0.001)

    def test_olympus_body(self):
        camera = cameras.CAMERAS["E-M1MarkII"]
        dump = {"Olympus:WB_RBLevels5300K": {"val": "512 462 256 256"}}
        np.testing.assert_allclose(np.diag(cameras.calibration(camera, dump)),
                                   (0.957, 1, 0.965), atol=0.001)
        dump = {"IFD0:CameraCalibration1": {"val": "1.07 0 0 0 1 0 0 0 0.85"}}
        np.testing.assert_allclose(np.diag(cameras.calibration(camera, dump)), (1.07, 1, 0.85))
        np.testing.assert_allclose(cameras.calibration(Z6, {}), np.eye(3))

    def test_unknown_camera(self):
        camera = cameras.camera_for("NEW ONE", info())
        self.assertEqual(camera.warm, tuple(np.eye(3).ravel()))
        self.assertEqual(cameras.brightness_scale(camera, info(16383), False), 1)
        cameras.camera_for("NEW ONE", {})

    def test_the_drone_lifts_each_photo_differently(self):
        drone = cameras.CAMERAS["FC8482"]
        self.assertEqual(cameras.lift(drone, {"IFD0:BaselineExposure": {"num": 0.66}}), 0.66)
        self.assertEqual(cameras.lift(Z6, {}), 0.2)


def gain_map(values, plane=0, planes=1):
    values = np.asarray(values, ">f4")
    rows, columns = values.shape
    return (struct.pack(">10I", 0, 0, 100, 100, plane, planes, 1, 1, rows, columns)
            + struct.pack(">4d", 1 / (rows - 1), 1 / (columns - 1), 0, 0)
            + struct.pack(">I", 1) + values.tobytes())


def warp(*terms):
    return struct.pack(">I", 1) + struct.pack(">6d", *terms, 0, 0) + struct.pack(">2d", 0.5, 0.5)


def opcode_list(*items, key="SubIFD:OpcodeList3"):
    data = struct.pack(">I", len(items))
    for number, body in items:
        data += struct.pack(">IIII", number, 0x01030000, 0, len(body)) + body
    return pack(json.dumps({key: data.hex()}))


class Corrections(unittest.TestCase):
    def test_nothing_there(self):
        self.assertEqual(opcodes.read(None), [])
        self.assertIsNone(opcodes.gain([], 10, 10))
        self.assertIsNone(opcodes.bend([]))

    def test_list_of_another_picture_is_left_alone(self):
        blob = opcode_list((9, gain_map([[2, 2], [2, 2]])), key="SubIFD5:OpcodeList3")
        self.assertEqual(opcodes.read(blob), [])

    def test_gain_map(self):
        found = opcodes.read(opcode_list((9, gain_map([[1, 1], [3, 3]], planes=3))))
        gain = opcodes.gain(found, 100, 60)
        self.assertEqual(gain.shape, (100, 60, 3))
        self.assertAlmostEqual(float(gain[0, 30, 1]), 1, delta=0.02)
        self.assertAlmostEqual(float(gain[50, 30, 2]), 2, delta=0.02)
        self.assertAlmostEqual(float(gain[99, 30, 0]), 3, delta=0.02)

    def test_gain_map_for_one_colour(self):
        found = opcodes.read(opcode_list((9, gain_map([[2, 2], [2, 2]], plane=1))))
        np.testing.assert_allclose(opcodes.gain(found, 4, 4)[0, 0], (1, 2, 1))

    def test_bending(self):
        found = opcodes.read(opcode_list((9, gain_map([[1, 1], [1, 1]])), (1, warp(1, 0.1, 0, 0))))
        self.assertEqual(opcodes.bend(found), (1, 0.1, 0, 0))

    def test_gain_follows_an_upright_photo(self):
        # The sensor's left side is dark. Turned to the left, that is the bottom.
        blob = opcode_list((9, gain_map([[4, 1], [4, 1]], planes=3)))
        photo = made(np.full((60, 40), 0.1), details=info(flip=5), corrections=blob)
        self.assertGreater(photo.sensor[-1].mean(), 3 * photo.sensor[0].mean())
        photo = made(np.full((60, 40), 0.1), details=info(flip=6), corrections=blob)
        self.assertGreater(photo.sensor[0].mean(), 3 * photo.sensor[-1].mean())


class Prepared(unittest.TestCase):
    def test_grey(self):
        photo = made(np.full((40, 60), 0.18))
        self.assertAlmostEqual(float(photo.stops.mean()), math.log2(0.18), delta=0.01)
        self.assertLess(float(photo.strength.max()), 0.005)
        self.assertFalse(photo.full.any())

    def test_lift(self):
        photo = made(np.full((40, 60), 0.18), dump={"IFD0:BaselineExposure": {"num": 1}})
        self.assertAlmostEqual(float(photo.stops.mean()), math.log2(0.18) + 1, delta=0.01)

    def test_full(self):
        light = np.full((40, 60), 0.3)
        light[:, :30] = 1.2
        photo = made(light)
        self.assertTrue(photo.full[5, 5, 1])
        self.assertFalse(photo.full[5, 50].any())
        self.assertFalse(photo.good[5, 5])
        self.assertTrue(photo.good[5, 25])

    def test_brightness_does_not_change_the_colour(self):
        dark = made(np.full((40, 60), 0.05), colours=(0.4, 0.5, 0.2)).tint.mean(axis=(0, 1))
        light = made(np.full((40, 60), 0.4), colours=(0.4, 0.5, 0.2)).tint.mean(axis=(0, 1))
        np.testing.assert_allclose(dark, light, atol=0.002)

    def test_share(self):
        photo = made(noise((200, 300)))
        for percent in (1, 25, 50, 90, 99):
            self.assertAlmostEqual(photo.share(percent), np.percentile(photo.stops, percent),
                                   delta=0.02)

    def test_no_as_shot_balance(self):
        photo = made(np.full((40, 60), 0.18), details=info(as_shot=[0, 0, 0]))
        np.testing.assert_allclose(photo.neutral, (0.5, 1, 2 / 3))

    def test_places_turn_along(self):
        self.assertEqual(upright(0.1, 0.2, 0), (0.1, 0.2))
        self.assertEqual(upright(0.25, 0.5, 1), (0.5, 0.75))  # to the left: left goes down
        self.assertEqual(upright(0.25, 0.5, 2), (0.75, 0.5))
        self.assertEqual(upright(0.25, 0.5, 3), (0.5, 0.25))  # to the right: left goes up

    def test_orientation_without_image(self):
        photo = Photo(None, {}, {"IFD0:Orientation": {"num": 8}}, "a.NEF")
        self.assertEqual(photo.quarters, 1)

    def test_rounded(self):
        self.assertEqual(rounded({"a": np.float32(1 / 3), "b": None, "c": "x", "d": math.nan}),
                         {"a": 0.33333, "b": None, "c": "x", "d": None})


class Shot(unittest.TestCase):
    def test_scene_light(self):
        # Full sun: f/16 and 1/100 at ISO 100.
        dump = {"ExifIFD:ISO": {"num": 100}, "ExifIFD:ExposureTime": {"num": 0.01},
                "ExifIFD:FNumber": {"num": 16}}
        self.assertAlmostEqual(shot.scene_light(dump), 14.64, delta=0.01)
        dump["ExifIFD:ISO"] = {"num": 400}
        self.assertAlmostEqual(shot.scene_light(dump), 12.64, delta=0.01)
        dump["ExifIFD:FNumber"] = {"num": 0}  # a lens without electronics
        self.assertIsNone(shot.scene_light(dump))

    def lean(self, flip=0, **tags):
        dump = {name.replace("_", ":"): {"num": v} for name, v in tags.items()}
        return shot.lean(Photo(None, info(flip=flip), dump, "a"))

    def test_lean(self):
        self.assertAlmostEqual(self.lean(Nikon_RollAngle=1.5), -1.5)
        self.assertAlmostEqual(self.lean(flip=5, Nikon_RollAngle=92), -2)
        self.assertAlmostEqual(self.lean(flip=6, Nikon_RollAngle=-89), -1)
        self.assertAlmostEqual(self.lean(flip=3, Nikon_RollAngle=-179), -1)
        self.assertIsNone(self.lean(Nikon_RollAngle=80))
        self.assertIsNone(self.lean(Nikon_RollAngle="n/a"))  # a camera without a level
        self.assertAlmostEqual(self.lean(Olympus_RollAngle=1.5), 1.5)
        self.assertIsNone(self.lean())

    def test_pitch(self):
        turned = Photo(None, info(flip=5), {"Nikon:PitchAngle": {"num": 4}}, "a")
        self.assertIsNone(shot.pitch(turned))
        level = Photo(None, info(), {"Nikon:PitchAngle": {"num": 4}}, "a")
        self.assertEqual(shot.pitch(level), 4)
        drone = Photo(None, info(), {"XMP-drone-dji:GimbalPitchDegree": "-90.0"}, "a")
        self.assertEqual(shot.pitch(drone), -90)

    def test_focus_point(self):
        z6 = {"Nikon:AFAreaXPosition": {"num": 1512}, "Nikon:AFAreaYPosition": {"num": 2012},
              "Nikon:AFImageWidth": {"num": 6048}, "Nikon:AFImageHeight": {"num": 4024}}
        self.assertEqual(shot.focus_point(Photo(None, info(), z6, "a")), (0.25, 0.5))
        self.assertEqual(shot.focus_point(Photo(None, info(flip=5), z6, "a")), (0.5, 0.75))
        olympus = {"Olympus:AFPointSelected": {"val": "(40%,60%)", "num": "0.4 0.6 0.4 0.6"}}
        self.assertEqual(shot.focus_point(Photo(None, info(), olympus, "a")), (0.4, 0.6))
        none = {"Olympus:AFPointSelected": {"val": "n/a", "num": "undef undef undef undef"}}
        self.assertIsNone(shot.focus_point(Photo(None, info(), none, "a")))
        d7200 = {"IFD0:Model": "NIKON D7200", "Nikon:PrimaryAFPoint": {"val": "C6 (Center)"}}
        self.assertEqual(shot.focus_point(Photo(None, info(), d7200, "a")), (0.5, 0.5))
        d7200["Nikon:PrimaryAFPoint"] = {"val": "A1"}
        x, y = shot.focus_point(Photo(None, info(), d7200, "a"))
        self.assertTrue(x < 0.3 and y < 0.4)
        self.assertIsNone(shot.focus_point(Photo(None, info(), {}, "a")))

    def test_time(self):
        hour, month = shot.time_of_day({"ExifIFD:DateTimeOriginal": {"val": "2025:07:16 18:30:00"}})
        self.assertAlmostEqual(hour, 18.5)
        self.assertAlmostEqual(month, 7.48, delta=0.01)
        self.assertEqual(shot.time_of_day({}), (None, None))

    def test_everything_missing(self):
        result = shot.measure(Photo(None, {}, {}, "a"))
        self.assertIsNone(result["iso"])
        self.assertEqual(result["lens"], "")


class Tone(unittest.TestCase):
    def test_known_brightness(self):
        result = tone.measure(made(np.full((60, 90), 2.0**-4)))
        self.assertAlmostEqual(result["p50"], -4, delta=0.02)
        self.assertAlmostEqual(result["mean"], -4, delta=0.02)
        self.assertEqual(result["full_any"], 0)
        self.assertAlmostEqual(result["room_green"], 4, delta=0.02)

    def test_twice_the_light_is_one_stop(self):
        a, b = (tone.measure(made(noise((60, 90)) * k)) for k in (0.5, 1))
        for name in ("p10", "p50", "p90", "mean", "centre"):
            self.assertAlmostEqual(b[name] - a[name], 1, delta=0.02, msg=name)
        for name in ("spread", "contrast_most", "apart", "top_more"):
            self.assertAlmostEqual(b[name], a[name], delta=0.03, msg=name)

    def test_against_the_light(self):
        light = np.full((90, 90), 2.0**-7)
        light[:30] = 2.0**-1
        result = tone.measure(made(light))
        self.assertAlmostEqual(result["apart"], 6, delta=0.1)
        self.assertAlmostEqual(result["bright_share"], 1 / 3, delta=0.02)
        self.assertAlmostEqual(result["top_more"], 6, delta=0.1)
        self.assertAlmostEqual(result["share_m7"] + result["share_m8"], 2 / 3, delta=0.02)

    def test_shares_add_up(self):
        result = tone.measure(made(noise((60, 90), low=1e-5, high=1.5)))
        self.assertAlmostEqual(sum(v for k, v in result.items() if k.startswith("share_")), 1,
                               delta=1e-6)

    def test_full_colours(self):
        light = np.full((60, 90), 0.1)
        light[:, :45] = 1.1
        result = tone.measure(made(light))
        self.assertAlmostEqual(result["full_green"], 0.5, delta=0.01)
        self.assertEqual(result["full_red"], 0)  # red reaches only half of it
        self.assertEqual(result["full_all"], 0)

    def test_black_photo(self):
        result = rounded(tone.measure(made(np.zeros((60, 90)))))
        self.assertTrue(all(v is None or math.isfinite(v) for v in result.values()))

    def test_scene(self):
        dump = {"ExifIFD:ISO": {"num": 100}, "ExifIFD:ExposureTime": {"num": 1},
                "ExifIFD:FNumber": {"num": 4}}
        self.assertAlmostEqual(tone.measure(made(np.full((60, 90), 0.25), dump=dump))["scene"],
                               4 - 2, delta=0.02)


class Colour(unittest.TestCase):
    def painted(self, rgb, shape=(60, 90)):
        """A photo of one normal (sRGB, linear) colour."""
        sensor = np.linalg.inv(balance.to_srgb(NEUTRAL, Z6, np.eye(3))) @ np.array(rgb, float)
        return made(np.broadcast_to(np.maximum(sensor, 0), (*shape, 3)))

    def test_order_of_the_colours(self):
        self.assertTrue((np.diff(colour.CENTRES) > 0).all())
        self.assertAlmostEqual(float(colour.CENTRES[0]), 29, delta=1)  # red
        self.assertAlmostEqual(float(colour.CENTRES[5]), 264, delta=1)  # blue

    def test_every_hue_is_shared_out(self):
        hue = np.arange(0, 360, 0.5, np.float32)
        parts = colour.belongs(hue)
        np.testing.assert_allclose(parts.sum(axis=1), 1, atol=1e-5)
        self.assertTrue((parts >= -1e-6).all())
        for number, centre in enumerate(colour.CENTRES):
            self.assertAlmostEqual(float(colour.belongs(np.array([centre]))[0, number]), 1,
                                   delta=1e-4)

    def test_names(self):
        for name, rgb in (("red", (0.3, 0.03, 0.03)), ("green", (0.05, 0.3, 0.05)),
                          ("blue", (0.03, 0.03, 0.3)), ("yellow", (0.3, 0.3, 0.03)),
                          ("magenta", (0.3, 0.03, 0.3)), ("aqua", (0.05, 0.3, 0.3))):
            result = colour.measure(self.painted(rgb))
            shares = {n: result[f"{n}_share"] for n in colour.NAMES}
            self.assertEqual(max(shares, key=shares.get), name, shares)

    def test_grey_photo(self):
        result = colour.measure(made(noise((60, 90))))
        self.assertGreater(result["grey_share"], 0.99)
        self.assertAlmostEqual(result["average_warmer"], 0, delta=3)
        self.assertAlmostEqual(result["grey_greener"], 0, delta=3)

    def test_warm_and_green_photos(self):
        warm = colour.measure(self.painted((0.3, 0.2, 0.1)))
        self.assertGreater(warm["average_warmer"], 20)
        self.assertGreater(warm["cast_yellow_all"], 0.02)
        cold = colour.measure(self.painted((0.15, 0.2, 0.3)))
        self.assertLess(cold["average_warmer"], -20)
        green = colour.measure(self.painted((0.2, 0.28, 0.2)))
        self.assertGreater(green["average_greener"], 10)
        self.assertLess(green["cast_red_all"], 0)

    def test_as_shot(self):
        result = colour.measure(made(np.full((60, 90), 0.2)))
        self.assertAlmostEqual(result["as_shot_warmth"], 1e6 / result["as_shot_temperature"])
        self.assertTrue(2000 < result["as_shot_temperature"] < 12000)

    def test_full_places_have_no_colour(self):
        light = np.full((60, 90), 0.1)
        light[:, :45] = 1.1  # green is full, so this would look magenta
        result = colour.measure(made(light))
        self.assertLess(result["magenta_share"], 0.01)
        self.assertAlmostEqual(result["good_share"], 0.5, delta=0.02)

    def test_black_and_white_photos_do_not_stop_the_run(self):
        for light in (np.zeros((60, 90)), np.full((60, 90), 3.0)):
            result = rounded(colour.measure(made(light)))
            self.assertTrue(all(v is None or math.isfinite(v) for v in result.values()))


class Detail(unittest.TestCase):
    def half_sky(self):
        light = np.full((256, 384), 0.5)
        light[128:] = noise((128, 384), high=0.1)
        return made(light)

    def test_sky(self):
        result = detail.measure(self.half_sky())
        self.assertAlmostEqual(result["sky_share"], 0.5, delta=0.1)
        self.assertGreater(result["smooth_top"], 0.9)
        self.assertLess(result["smooth_bottom"], 0.1)
        self.assertGreater(result["sky_stops"], result["below_sky_stops"] + 2)

    def test_smooth_road_is_not_sky(self):
        photo = self.half_sky()
        photo.image = photo.image[::-1].copy()
        self.assertLess(detail.measure(photo)["sky_share"], 0.05)

    def test_subject(self):
        light = noise((256, 384), low=0.18, high=0.22)  # a little grain everywhere
        light[128:192, 256:320] = noise((64, 64))
        result = detail.measure(made(light))
        self.assertAlmostEqual(result["subject_x"], 0.75, delta=0.04)
        self.assertAlmostEqual(result["subject_y"], 0.625, delta=0.04)
        self.assertLess(result["subject_spread"], 0.15)
        self.assertGreater(result["sharp_ratio"], 2)

    def test_brightness_does_not_change_detail(self):
        a, b = (detail.measure(made(noise((256, 384)) * k)) for k in (0.3, 1))
        self.assertAlmostEqual(a["detail_0"], b["detail_0"], delta=0.01)

    def test_haze(self):
        clear = detail.measure(made(noise((256, 384), low=0.001, high=0.4)))
        hazy = detail.measure(made(0.3 + noise((256, 384), low=0.001, high=0.1)))
        self.assertGreater(hazy["haze_p50"], clear["haze_p50"] + 0.3)

    def test_strong_colour_is_not_haze(self):
        light = np.zeros((256, 384, 3))
        light[...] = (0.4, 0.06, 0.04)  # red has no blue in it, so there is no veil
        self.assertLess(detail.measure(made(light))["haze_p50"], 0.1)

    def test_empty_photo(self):
        for light in (np.zeros((96, 128)), np.full((96, 128), 0.2)):
            result = rounded(detail.measure(made(light)))
            self.assertTrue(all(v is None or math.isfinite(v) for v in result.values()))


class Layout(unittest.TestCase):
    def test_places(self):
        light = np.full((90, 120), 0.05)
        light[:30, :40] = 0.4
        result = layout.measure(made(light))
        self.assertAlmostEqual(result["top_left_light"], 3, delta=0.2)
        self.assertAlmostEqual(result["bottom_right_light"], 0, delta=0.05)

    def test_focus_area(self):
        light = np.full((200, 300), 0.05)
        light[80:120, 60:90] = 0.2
        dump = {"Nikon:AFAreaXPosition": {"num": 25}, "Nikon:AFAreaYPosition": {"num": 50},
                "Nikon:AFImageWidth": {"num": 100}, "Nikon:AFImageHeight": {"num": 100}}
        photo = made(light, dump=dump)
        result = layout.measure(photo)
        self.assertGreater(result["focus_light"], 0.8)
        self.assertIsNone(layout.measure(made(light))["focus_light"])


def drawn(tilt, upright=True, level=True, size=(600, 900), converge=0.0):
    """Light lines on a dark ground, turned clockwise by this many degrees."""
    height, width = size
    picture = np.full(size, 40, np.uint8)
    turn = np.radians(tilt)
    for place in np.linspace(-0.35, 0.35, 8):
        for wanted, x, y, angle in (
            (upright, place * width, 0, turn + np.pi / 2 + np.radians(converge) * place),
            (level, 0, place * height, turn),
        ):
            if not wanted:
                continue
            dx, dy = np.cos(angle) * height * 0.4, np.sin(angle) * height * 0.4
            a = (round((width / 2 + x - dx) * 16), round((height / 2 + y - dy) * 16))
            b = (round((width / 2 + x + dx) * 16), round((height / 2 + y + dy) * 16))
            cv2.line(picture, a, b, 200, 5, cv2.LINE_AA, 4)
    return picture


class Lines(unittest.TestCase):
    def found(self, level=None, **how):
        return lines.from_lines(lines.segments(drawn(**how)), level)

    def test_leaning_to_the_right_needs_a_minus_angle(self):
        for tilt in (-3, -0.7, 0, 1.2, 4):
            result = self.found(tilt=tilt)
            for name in ("upright", "level", "both", "leaning"):
                self.assertAlmostEqual(result[name], -tilt, delta=0.25, msg=(tilt, name))

    def test_only_one_kind(self):
        result = self.found(tilt=2, level=None, upright=True)
        self.assertAlmostEqual(result["upright"], -2, delta=0.2)
        result = lines.from_lines(lines.segments(drawn(2, upright=False)), None)
        self.assertIsNone(result["upright"])
        self.assertEqual(result["upright_agree"], 0)
        self.assertAlmostEqual(result["level"], -2, delta=0.2)

    def test_nothing_to_see(self):
        result = lines.from_lines(lines.segments(np.full((300, 400), 90, np.uint8)), 1.0)
        self.assertEqual(result["count"], 0)
        self.assertIsNone(result["upright"])
        self.assertIsNone(result["leaning_by_camera"])
        rounded(result)

    def test_converging_lines(self):
        result = lines.from_lines(lines.segments(drawn(1, level=False, converge=18)), None)
        self.assertAlmostEqual(result["leaning"], -1, delta=0.5)
        self.assertGreater(abs(result["leaning_amount"]), 8)
        self.assertGreater(result["leaning_agree"], result["upright_agree"])

    def test_the_cameras_level_decides_between_two(self):
        both = np.concatenate([lines.segments(drawn(tilt, level=False)) for tilt in (0.5, 4)])
        self.assertAlmostEqual(lines.from_lines(both, -4.2)["upright_by_camera"], -4, delta=0.3)
        self.assertAlmostEqual(lines.from_lines(both, -0.3)["upright_by_camera"], -0.5, delta=0.3)

    def test_camera_held_crooked_on_purpose(self):
        result = lines.from_lines(lines.segments(drawn(1)), 30.0)
        self.assertAlmostEqual(result["upright_by_camera"], -1, delta=0.2)
        self.assertIsNone(result["leaning_from_camera"])

    def test_straightening(self):
        # Where the picture shows its own left-right place, the bending can be read off.
        across = np.tile(np.linspace(0, 255, 901, dtype=np.float32), (601, 1))
        bent = lines.straight(across, lambda r: 1 + 0.1 * r**2)
        x, corner = 300, math.hypot(450, 300)
        factor = (1 + 0.1 * (x / corner) ** 2) / 1.1
        expected = 255 * (450 + x * factor) / 900
        self.assertAlmostEqual(float(bent[300, 450 + x]), expected, delta=0.3)

    def test_nonsense_bending_is_left_alone(self):
        grey = drawn(1)
        for bend in (None, lambda r: 1 + 40 * r, lambda r: 1 - 0.9 * r,
                     lambda r: float("nan")):
            np.testing.assert_array_equal(lines.straight(grey, bend), grey)

    def test_where_the_bending_comes_from(self):
        light = np.full((60, 90), 0.1)
        photo = made(light, corrections=opcode_list((1, warp(1, 0.05, 0, 0))))
        self.assertAlmostEqual(lines.bending(photo)(1), 1.05)
        nikon = {f"Nikon:RadialDistortionCoefficient{i}": {"num": v}
                 for i, v in ((1, 0.01), (2, 0.02), (3, 0.04))}
        bend = lines.bending(made(light, dump=nikon))
        self.assertAlmostEqual(bend(0.5), 1 + 0.04 * 0.25 + 0.02 * 0.125 + 0.01 * 0.0625)
        zero = {name: {"num": 0} for name in nikon}
        self.assertIsNone(lines.bending(made(light, dump=zero)))
        known = {"lens": {"crop": 1.0}, "crop": 1.0,
                 "distortion": {"model": "LENSFUN_DIST_MODEL_POLY3", "terms": [0.02, 0, 0]}}
        bend = lines.bending(made(light, dump=zero, lens=known))
        short = 60 / math.hypot(60, 90)
        self.assertAlmostEqual(bend(short), 1)  # 1 for lensfun is the middle of the long side
        self.assertAlmostEqual(bend(0), 0.98)

    def test_whole_photo(self):
        light = (drawn(1.5) / 255.0) ** 2.2 * 0.5
        result = lines.measure(made(light))
        self.assertAlmostEqual(result["both"], -1.5, delta=0.25)


if __name__ == "__main__":
    unittest.main()
