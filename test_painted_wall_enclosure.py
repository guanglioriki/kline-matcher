"""Literal closed-wall uncertainty; never restores prices or hidden endpoints."""
import io
import unittest
import numpy as np
from PIL import Image
import matcher


class PaintedWallEnclosureTests(unittest.TestCase):
    def test_offset_painted_wall_gaps_cannot_authorize_a_lower_cap_as_doji(self):
        rgb = np.full((140, 430, 3), 25, np.uint8)
        colour = np.array([250, 48, 48])
        weak = np.rint(25*.4 + colour*.6).astype(np.uint8)
        target = 8
        for i in range(20):
            x = 15+20*i
            if i != target:
                rgb[20:111, x] = colour
                rgb[60:73, x-4:x+5] = colour
                continue
            # Independently specified hollow body 60..72: the two crossing
            # annotations cover different wall rows and do not fill its core.
            rgb[20:73, x] = weak
            rgb[73:111, x] = colour
            rgb[60:73, [x-4, x+4]] = weak
            rgb[60, x-4:x+5] = weak
            rgb[72, x-4:x+5] = colour
            rgb[61:72, x] = 25
            rgb[62:64, x-4] = 230
            rgb[64:66, x+4] = 230
        # The existing suspected-body caller intentionally runs only on a
        # scattered palette. A one-level literal variation exercises that
        # existing JPEG/resampling route without changing geometric edges.
        for y in range(len(rgb)):
            strict = (rgb[y] == colour).all(axis=1)
            rgb[y, strict, 0] += y % 3
        output = io.BytesIO(); Image.fromarray(rgb).save(output, 'PNG')
        palette = {'up': '#fa3030', 'down': '#00bd80'}
        layout = {}
        result = matcher.extract_candles(output.getvalue(), allow_partial=True,
                    candle_colors=palette, grid_provenance=layout)
        self.assertTrue(result.get('pixel_verified'), result.get('error'))
        self.assertEqual((len(result['candles']), layout['length']), (20, 20))
        self.assertEqual(sum(c is not None for c in result['candles']), 19)
        self.assertIsNone(result['candles'][target])
        for i, candle in enumerate(result['candles']):
            if i == target:
                continue
            for key, y in (('open', 72), ('close', 60), ('high', 20), ('low', 110)):
                self.assertAlmostEqual(candle['pixel'][key+'_y']*140, y)


if __name__ == '__main__':
    unittest.main()
