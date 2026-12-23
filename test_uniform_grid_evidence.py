"""A uniform colour subset must not turn twenty drawn bars into ten candles."""
import hashlib
import unittest
from unittest.mock import patch
import matcher
import server

CASES = (
    ('hollow-fragmented-uniform-jpeg85.jpg', 'b71febcef936f1dfd0e7146a939f9eec25ad35d96d7f807e8cf53a1a6a033b6b'),
    ('hollow-fragmented-white-uniform-jpeg85.jpg', '5f2dfc120c078ff4a2be2e0c0005af84396f51ebcb405d7a40cd53a986d98a17'),
)
PALETTES = (None, {'up': '#510c0f', 'down': '#60a18b'})


class UniformGridEvidenceTests(unittest.TestCase):
    def raw(self, name, sha):
        raw = (server.ROOT/'tests/fixtures/kline'/name).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)
        return raw

    def assert_true_grid_if_measured(self, result):
        # The twenty draw commands are evaluation only, never extraction input.
        self.assertEqual(len(result['candles']), 20)
        self.assertGreaterEqual(sum(c is not None for c in result['candles']), 8)
        for i, candle in enumerate(result['candles']):
            if candle is None:
                continue
            self.assertAlmostEqual(candle['x']*500, 12+24*i, delta=2)
            op, cl = (70, 60) if i % 2 == 0 else (60, 70)
            for field, expected in (('open_y', op), ('close_y', cl), ('high_y', 20), ('low_y', 110)):
                if candle['pixel'][field] is not None:
                    self.assertAlmostEqual(candle['pixel'][field]*144, expected, delta=3)

    def test_equal_spacing_cannot_authorize_half_the_actual_time_grid(self):
        for name, sha in CASES:
            raw = self.raw(name, sha)
            for palette in PALETTES:
                for partial in (False, True):
                    with self.subTest(image=name, palette=palette, partial=partial):
                        provenance = {}
                        result = matcher.extract_candles(raw, candle_colors=palette,
                            allow_partial=partial, grid_provenance=provenance)
                        if result.get('error'):
                            self.assertFalse(result.get('pixel_verified'))
                            self.assertFalse(result.get('candles'))
                            self.assertEqual(provenance, {})
                        else:
                            self.assert_true_grid_if_measured(result)

    def test_original_server_routes_keep_unknown_count_and_pixels_without_an_exception(self):
        for name, sha in CASES:
            for palette in PALETTES:
                reading = {'is_candlestick': True, 'start_to_end': 'flat',
                           'trend': 'OFFLINE horizontal candle control', 'plot_bounds': [0, 0, 1, 1]}
                if palette:
                    reading['candle_colors'] = palette
                with self.subTest(image=name, palette=palette), \
                     patch.object(server, 'deepseek_key', return_value='offline-test'), \
                     patch.object(server, 'deepseek_read', return_value=reading), \
                     patch.object(server, 'title_source', return_value={'status': 'unknown'}), \
                     patch.object(server, 'api_price_calibration', side_effect=server.APIError('no readable axis', 422)):
                    result = server.deepseek_extract(self.raw(name, sha), None, 'red')
                    if result.get('analysis_kind') == 'image_x_profile_v1':
                        for key in ('candles', 'query_candle_count', 'query_length', 'query_positions',
                                    'query_ohlc', 'query_dates', 'date', 'price', 'price_calibration', 'coverage'):
                            self.assertIsNone(result[key], key)
                        self.assertFalse(result['time_grid_verified'])
                        self.assertGreaterEqual(len(result['image_profile']['observed_bins']), 8)
                    else:
                        self.assert_true_grid_if_measured(result)
                        self.assertEqual(result['price_basis'], 'shape_only')
                    saved = server.remember_analysis(result)
                    self.assertEqual(server.verified_analysis(saved['analysis_id']), result)
                    server._ANALYSES.clear()


if __name__ == '__main__':
    unittest.main()
