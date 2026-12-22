import unittest

from style_learner import estimate
from style_learner.survey import CAMERA_RAW, IN_PLACE, NOWHERE, Photo


def photo(number, extension="NEF", place=IN_PLACE):
    return Photo(
        id=number, kind=CAMERA_RAW, extension=extension, camera="A", year="2025",
        taken="", root="H:/", folder="", base=str(number), marked_edited=True,
        virtual=False, settings={}, place=place, path=f"H:/{number}.{extension}",
    )


class Sample(unittest.TestCase):
    def test_every_file_type_is_tested(self):
        photos = [photo(n) for n in range(1000)] + [photo(n, "ORF") for n in range(2)]
        chosen = estimate.pick(photos, 60)
        self.assertEqual(sum(p.extension == "ORF" for p in chosen), 2)
        self.assertEqual(sum(p.extension == "NEF" for p in chosen), 60)

    def test_photos_that_were_not_found_are_skipped(self):
        self.assertEqual(estimate.pick([photo(1, place=NOWHERE)], 60), [])

    def test_a_new_sample_every_time(self):
        photos = [photo(n) for n in range(10000)]
        first, second = (
            {p.id for p in estimate.pick(photos, 60)} for _ in range(2)
        )
        self.assertNotEqual(first, second)

    def test_unreadable_photo_is_reported_without_its_name(self):
        sample = estimate.measure(photo(1, place=IN_PLACE))
        self.assertTrue(sample.problem)
        self.assertNotIn("H:/1.NEF", sample.problem)

    def test_small_image_of_something_that_is_not_a_photo(self):
        with self.assertRaises(Exception):
            estimate.neutral_image(b"not a photo")


if __name__ == "__main__":
    unittest.main()
