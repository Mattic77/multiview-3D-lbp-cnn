import unittest

import numpy as np
from PIL import Image

from common.lbp import descriptor, distance


class LBPTests(unittest.TestCase):
    def test_identical_images_have_zero_histogram_distance(self):
        image = Image.new("RGB", (48, 24), "white")
        feature = descriptor(image)
        self.assertAlmostEqual(distance(feature, feature, "chi2"), 0.0)

    def test_spatial_descriptor_preserves_more_regions_than_global(self):
        image = Image.new("RGB", (48, 24), "black")
        image.paste("white", (0, 0, 24, 12))
        self.assertGreater(
            descriptor(image, "grid2").size,
            descriptor(image, "global").size,
        )

    def test_all_supported_metrics_return_finite_values(self):
        left = np.array([0.25, 0.75])
        right = np.array([0.6, 0.4])
        for metric in (
            "l1", "l2", "chi2", "intersection",
            "bhattacharyya", "cosine", "hellinger",
        ):
            with self.subTest(metric=metric):
                self.assertTrue(np.isfinite(distance(left, right, metric)))


if __name__ == "__main__":
    unittest.main()
