"""A configured foreground may not be replaced by its surrounding background."""
import unittest
import numpy as np
import matcher


class ExplicitPaletteBackgroundTests(unittest.TestCase):
    def test_dark_configured_paint_survives_a_background_winning_the_original_vote(self):
        rgb = np.full((80, 100, 3), 25, np.uint8)
        rgb[10:71, np.arange(10, 90, 10)] = (81, 12, 15)
        palette = {'up': '#510c0f', 'down': '#60a18b'}
        for antialias in (False, True):
            with self.subTest(antialias=antialias):
                automatic = matcher._colour_masks(rgb, antialias=antialias)[0]
                metadata = {}
                configured = matcher._colour_masks(rgb, palette, antialias=antialias,
                                                   palette_metadata=metadata)[0]
                self.assertEqual(metadata['palette_rgb'][0], [81, 12, 15])
                self.assertEqual(int(configured.sum()), 8*61)
                np.testing.assert_array_equal(configured, automatic)
        # A configured colour that itself remains background-like must still
        # fail the original foreground-distance guard; no new colour is found.
        near_background = {'up': '#1a1a1a', 'down': '#60a18b'}
        metadata = {}
        masks = matcher._colour_masks(rgb, near_background, palette_metadata=metadata)
        self.assertFalse(masks[0].any())
        self.assertIsNone(metadata['palette_rgb'][0])


if __name__ == '__main__':
    unittest.main()
