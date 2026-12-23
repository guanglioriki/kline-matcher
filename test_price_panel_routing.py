"""Foreign volume pixels cannot preempt the API-authorized price reference."""
import copy
import io
from pathlib import Path
import unittest
from unittest.mock import patch
from PIL import Image, ImageDraw
import server


class PricePanelRoutingTests(unittest.TestCase):
    def test_foreign_volume_does_not_block_authorised_gray_price_reference(self):
        root = Path(__file__).resolve().parent
        with Image.open(root / 'tests/fixtures/kline/long-upper-wick-native.png') as source:
            price = source.convert('L').convert('RGB')
        width, height = price.size
        volume_height = height // 4
        image = Image.new('RGB', (width, height + volume_height), '#191919')
        image.paste(price, (0, 0))
        pen = ImageDraw.Draw(image)
        pen.line((0, height, width - 1, height), fill='#888888')
        pen.text((12, height + 8), 'VOL', fill='white')
        for i in range(40):
            pen.rectangle((20 + i * (width - 40) // 40, height + volume_height // 2,
                           30 + i * (width - 40) // 40, height + volume_height - 8), fill='#ff3232')
        output = io.BytesIO(); image.save(output, 'PNG'); raw = output.getvalue()
        initial = server.extract_candles(raw)
        observed = [c for c in initial['candles'] if c]
        self.assertTrue(initial['pixel_verified'])
        self.assertEqual(len(observed), 40)
        self.assertTrue(all(c['bounds'][1] * image.height > height for c in observed))
        reading = {'is_candlestick': True, 'start_to_end': 'up', 'trend': '主图上涨',
                   'plot_bounds': [0, 0, 1, height / image.height]}
        with patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', side_effect=[reading]) as api, \
             patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
             patch.object(server, 'api_price_calibration', side_effect=AssertionError('no fabricated monetary prices')):
            result = server.deepseek_extract(raw, None, 'red')
        self.assertEqual(api.call_count, 1, 'never submit the detached volume to a second API')
        self.assertEqual(result['analysis_kind'], 'image_x_profile_v1')
        self.assertEqual(result['image_profile']['primary_plot_bounds_px'], [0, 0, width, height])
        self.assertTrue(all(0 <= y < height for y in result['image_profile']['y_px']))
        self.assertIsNone(result['candles'])
        for key in ('query_candle_count', 'query_length', 'query_positions', 'query_ohlc',
                    'query_dates', 'query_returns', 'price', 'date', 'price_calibration', 'range_change_pct'):
            self.assertIsNone(result[key], key)


    def test_partial_overlap_with_later_null_fields_preserves_original_reverification(self):
        image = Image.new('RGB', (425, 145), '#191919')
        pen = ImageDraw.Draw(image)
        for i in range(20):
            x = 20 + i * 20
            pen.line((x, 28, x, 115), fill='#ff3232')
            pen.rectangle((x - 4, 52 - i // 2, x + 5, 92 - i // 2), outline='#ff3232')
        output = io.BytesIO(); image.save(output, 'PNG'); raw = output.getvalue()
        layout = {}
        original = server.extract_candles(raw, grid_provenance=layout)
        self.assertTrue(original['pixel_verified'])
        self.assertEqual(len(original['candles']), 20)
        self.assertEqual(layout['kind'], 'supported_candle_layout_v1')
        later = {'error': 'later primary-bound fields remain unknown', 'pixel_verified': False,
                 'candles': [None] * 20, 'width': 425, 'height': 145, 'bounds': original['bounds']}
        def extract(*args, **kwargs):
            if kwargs.get('primary_plot_bounds') is None and not kwargs.get('allow_partial'):
                return copy.deepcopy(original)
            if kwargs.get('grid_provenance') is not None:
                kwargs['grid_provenance'].update(copy.deepcopy(layout))
            return copy.deepcopy(later)
        first = {'is_candlestick': True, 'start_to_end': 'up', 'trend': '主图上涨',
                 'plot_bounds': [0, 0, 1, .4]}
        second = {**first, 'plot_bounds': [0, 0, 1, 1]}
        with patch.object(server, 'extract_candles', side_effect=extract), \
             patch.object(server, 'deepseek_key', return_value='offline-test'), \
             patch.object(server, 'deepseek_read', side_effect=[first, second]) as api, \
             patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
             patch.object(server, 'api_price_calibration', side_effect=server.APIError('offline axis', 422)):
            result = server.deepseek_extract(raw, None, 'red')
        self.assertEqual(api.call_count, 2)
        self.assertNotIn('analysis_kind', result, 'late null fields cannot preempt existing scalar proof')
        self.assertEqual(len(result['candles']), 20)
        self.assertEqual(sum(c is not None for c in result['candles']), 20)
        for before, after in zip(original['candles'], result['candles']):
            for field in ('x', 'pixel', 'bounds', 'body_bounds'):
                self.assertEqual(before[field], after[field])


if __name__ == '__main__':
    unittest.main()
