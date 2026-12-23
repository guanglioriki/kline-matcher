"""Partial extraction preserves empty slots and never promotes uncertain bars."""
import io
import unittest

from PIL import Image, ImageDraw

from matcher import extract_candles, _screenshot_image
from test_image_variants import make_chart


def encoded(image, **options):
    output = io.BytesIO()
    image.save(output, **options)
    return output.getvalue()


class PartialPixelTests(unittest.TestCase):
    def _assert_geometry(self, data, x, ys):
        result = extract_candles(data, allow_partial=True)
        self.assertNotIn('error', result, result.get('error'))
        bar = min(filter(None, result['candles']), key=lambda c: abs(c['x'] * result['width'] - x))
        self.assertAlmostEqual(bar['x'] * result['width'], x, delta=2.5)
        for field, y in zip(('high_y', 'low_y', 'open_y', 'close_y'), ys):
            self.assertAlmostEqual(bar['pixel'][field] * result['height'], y, delta=2.5, msg=field)

    def test_recovers_weak_jpeg_wick_from_observed_pixels(self):
        raw, _, expected, _, _ = make_chart(theme='dark', scale=.6)
        raw = encoded(_screenshot_image(raw), format='JPEG', quality=70, subsampling=2)
        truth = expected[10]  # Drawing inputs, not extractor-generated OHLC.
        self._assert_geometry(raw, truth['x'], [truth[k] for k in ('high_y', 'low_y', 'open_y', 'close_y')])

    def test_missing_candles_keep_their_time_slots(self):
        raw, size, expected, options, tolerance = make_chart(clutter=False)
        image = Image.open(io.BytesIO(raw))
        draw = ImageDraw.Draw(image)
        missing = [10, 11, 18]
        for index in missing:
            x = expected[index]['x']
            draw.rectangle((x - 10, 0, x + 10, image.height), fill='#171b24')
        raw = encoded(image, format='PNG')
        self.assertIn('error', extract_candles(raw))
        result = extract_candles(raw, allow_partial=True)
        self.assertNotIn('error', result, result.get('error'))
        self.assertTrue(result['partial'])
        self.assertTrue(result['pixel_verified'])
        self.assertEqual(result['coverage'], {'verified_count': 21, 'total_count': 24,
                                             'missing_indices': missing})
        for i, candle in enumerate(result['candles']):
            if i in missing:
                self.assertIsNone(candle)
                continue
            self.assertAlmostEqual(candle['x'] * size[0], expected[i]['x'], delta=tolerance)
            for field in ('high_y', 'low_y', 'open_y', 'close_y'):
                self.assertAlmostEqual(candle['pixel'][field] * size[1], expected[i][field], delta=tolerance)

    def test_off_grid_coloured_stroke_does_not_become_an_extra_bar(self):
        raw, size, expected, _, _ = make_chart(clutter=False)
        image = Image.open(io.BytesIO(raw))
        draw = ImageDraw.Draw(image)
        x = round((expected[10]['x'] + expected[11]['x']) / 2)
        draw.line((x, 50, x, 100), fill='#13a678')
        draw.rectangle((x - 6, 60, x + 6, 85), fill='#13a678')
        result = extract_candles(encoded(image, format='PNG'), allow_partial=True)
        self.assertNotIn('error', result, result.get('error'))
        self.assertEqual(result['coverage']['total_count'], 24)
        self.assertTrue(result['partial'])
        for candle in result['candles']:
            if candle is not None:
                self.assertGreater(abs(candle['x'] * size[0] - x), 10)

    def test_blank_and_grid_only_still_fail(self):
        for grid in (False, True):
            image = Image.new('RGB', (600, 400), '#191919')
            if grid:
                draw = ImageDraw.Draw(image)
                for y in range(20, 400, 30):
                    draw.line((0, y, 599, y), fill='#555555')
                for x in range(20, 600, 30):
                    draw.line((x, 0, x, 399), fill='#555555')
            result = extract_candles(encoded(image, format='PNG'), allow_partial=True)
            self.assertIn('error', result)
            self.assertEqual(result['candles'], [])


if __name__ == '__main__':
    unittest.main()
