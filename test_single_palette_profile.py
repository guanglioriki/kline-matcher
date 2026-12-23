"""An API-observed single-colour theme is ink evidence, never OHLC direction."""
import io
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import server


class SinglePaletteProfileTests(unittest.TestCase):
    def test_valid_equal_API_palette_reaches_only_unknown_count_profile(self):
        root = Path(__file__).resolve().parent
        with Image.open(root / 'tests/fixtures/kline/long-upper-wick-native.png') as image:
            original = image.convert('RGB')
        rgb = np.asarray(original).astype(int)
        r, g, b = np.moveaxis(rgb, -1, 0)
        ink = ((r > g + 24) & (r > b + 24) & (r > 75)) | (
               (g > r + 16) & (g > b + 8) & (g > 65))
        # Only recolour observed image pixels. No bar data or time grid is
        # used to construct this deliberately monochrome-blue test theme.
        blue = np.asarray(original.convert('L').convert('RGB')).copy()
        blue[ink] = (39, 110, 241)
        output = io.BytesIO()
        Image.fromarray(blue).save(output, 'PNG')
        raw = output.getvalue()
        width, height = original.size
        scope = [0, 0, 1, 1]
        colors = {'up': '#276ef1', 'down': '#276ef1'}
        reading = {'is_candlestick': True, 'start_to_end': 'up',
                   'trend': '可见主图整体上涨', 'plot_bounds': scope, 'candle_colors': colors}
        expected = server.read_image_x_reference(raw, scope, reading, colors)
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', return_value=reading) as api, \
             patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
             patch.object(server, 'extract_candles', wraps=server.extract_candles) as physical, \
             patch.object(server, 'api_price_calibration', side_effect=AssertionError('no OHLC price API')):
            result = server.deepseek_extract(raw, None, 'red')
        self.assertEqual(api.call_count, 1)
        self.assertEqual(result['analysis_kind'], 'image_x_profile_v1')
        self.assertEqual(result['image_profile'], expected['image_profile'])
        self.assertEqual(result['image_profile']['primary_plot_bounds_px'], [0, 0, width, height])
        self.assertEqual(len(result['image_profile']['observed_bins']), 32)
        for field in ('candles', 'query_candle_count', 'query_length', 'query_positions', 'query_ohlc',
                      'query_dates', 'query_returns', 'query_range_change_pct', 'date', 'price',
                      'price_calibration', 'range_change_pct', 'coverage'):
            self.assertIsNone(result[field], field)
        for call in physical.call_args_list:
            palette = call.kwargs.get('candle_colors')
            if palette:
                self.assertNotEqual(palette['up'].lower(), palette['down'].lower())
        with patch.object(server, 'deepseek_read', side_effect=AssertionError('invalid user request must stop before API')):
            with self.assertRaises(server.APIError):
                server.deepseek_extract(raw, None, 'red', colors)


if __name__ == '__main__':
    unittest.main()
