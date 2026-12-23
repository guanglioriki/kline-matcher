"""One synthetic pixel/control-DB regression; never inferred query OHLC."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

import matcher
import test_grid_forward_w2 as grid_controls

FIXTURES = Path(__file__).parent / 'tests' / 'fixtures' / 'kline'


class DarkPaletteMatchTests(unittest.TestCase):
    def test_explicit_dark_ink_stays_visible_and_ranks_its_source(self):
        controls = json.loads((FIXTURES / 'long-upper-wick-controls.json').read_text())
        source = np.asarray(controls['source_ohlc'], float)
        opposite = np.asarray(controls['decoy_ohlc'], float)
        # Source values are used only for these draw commands and the candidate
        # database. The query helper receives raw pixels, a scope and a palette.
        lo, hi = source[:, 2].min(), source[:, 1].max()
        def y(value):
            return round(380-(value-lo)/(hi-lo)*360)
        image = Image.new('RGB', (768, 400), (25, 25, 25))
        draw = ImageDraw.Draw(image)
        for i, (op, high, low, close) in enumerate(source):
            x = 6+12*i
            draw.line((x, y(high), x, y(low)), fill='#510c0f')
            top, bottom = sorted((y(op), y(close)))
            draw.rectangle((x-3, top, x+3, bottom), fill='#510c0f')
        stream = io.BytesIO(); image.save(stream, 'PNG'); raw = stream.getvalue()
        palette = {'up': '#510c0f', 'down': '#510c0f'}
        pixels = np.asarray(image)
        masks = matcher._colour_masks(pixels, palette)
        np.testing.assert_array_equal(np.stack(masks).any(axis=0), (pixels != 25).any(axis=2))
        profile = matcher.image_x_profile(raw, [0, 0, 768, 400], palette)
        self.assertEqual(profile['observed_bins'], list(range(32)))
        self.assertGreater(sum(profile['pixel_counts']), 0)
        self.assertIsNone(profile['query_candle_count']); self.assertIsNone(profile['query_ohlc'])
        before = copy.deepcopy(profile)
        with tempfile.TemporaryDirectory() as temporary:
            db = Path(temporary) / 'synthetic.sqlite'
            grid_controls.GridForwardW2Tests.database(db, [('SYN_SOURCE', source, 'CONTROL', False),
                                            ('SYN_OPPOSITE', opposite, 'CONTROL', False)])
            result = matcher.search_image_x_profile(db, profile, candidate_window_length=64,
                                                    top_k=2, min_followup_bars=0)
        self.assertEqual(profile, before)
        self.assertEqual([r['symbol'] for r in result['results']], ['SYN_SOURCE', 'SYN_OPPOSITE'])
        first, second = result['results']
        self.assertGreater(first['reference_index'], second['reference_index'])
        self.assertEqual(first['candidate_window_length'], 64)
        self.assertEqual(result['searched_windows'], 2)
        for field in ('query_candle_count', 'query_length', 'query_ohlc', 'query_positions'):
            self.assertIsNone(result[field])
        self.assertEqual(result['score_unit'], 'reference_index')


if __name__ == '__main__':
    unittest.main()
